//! Windows Named-Pipe `AgentServer` (`\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`) + `CLI` & `MCP`
//! JSON-RPC 2.0 client/dispatcher implementing all 16 `agent_tools()` in `spk_contracts::model`.
//!
//! Enforces the `allow_agent_access` gate dynamically on every request and returns exact exit codes:
//! - `0`: tool call succeeded
//! - `2`: caller / schema / read-only / stock-pairing / `allow_agent_access` gate refusal (`AgentError::Refused`)
//! - `1`: runtime / offline / named-pipe connection failure (`AgentError::Failed`)

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use parking_lot::Mutex;
use serde_json::{json, Map, Value};
use windows::core::PCWSTR;
use windows::Win32::Foundation::{
    CloseHandle, ERROR_NO_DATA, ERROR_PIPE_BUSY, ERROR_PIPE_CONNECTED, GENERIC_READ, GENERIC_WRITE,
    HANDLE, INVALID_HANDLE_VALUE,
};
use windows::Win32::Storage::FileSystem::{
    CreateFileW, ReadFile, WriteFile, FILE_ATTRIBUTE_NORMAL, FILE_FLAG_FIRST_PIPE_INSTANCE,
    FILE_SHARE_NONE, OPEN_EXISTING, PIPE_ACCESS_DUPLEX,
};
use windows::Win32::System::Pipes::{
    ConnectNamedPipe, CreateNamedPipeW, DisconnectNamedPipe, WaitNamedPipeW, PIPE_READMODE_BYTE,
    PIPE_TYPE_BYTE, PIPE_UNLIMITED_INSTANCES, PIPE_WAIT,
};

use spk_contracts::model::{
    agent_tools, validate_agent_call, AgentError, ColourLabel, ExportFormat, ExportRecipe,
};

use crate::catalog_db::{
    colour_to_name, name_to_colour, split_source_and_image, unique_destination_path, CatalogError,
    ExtendedImageQuery, ImportMode, COL_ALL_IMAGES,
};
use crate::SpkStorageService;

pub const MCP_PROTOCOL_VERSION: &str = "2025-06-18";
pub const AGENT_ACCESS_OFF_MESSAGE: &str =
    "Agent access is off: turn it on in Settings › General › Agents";

const PIPE_BUFFER_BYTES: u32 = 65_536;

/// Returns the default Windows Named Pipe path `\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`
/// (honoring `SPEKTRALAB_AGENT_PIPE` override when set).
pub fn default_agent_pipe_name() -> String {
    if let Ok(custom) = std::env::var("SPEKTRALAB_WINRUST_AGENT_PIPE").or_else(|_| std::env::var("SPEKTRALAB_AGENT_PIPE")) {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return normalize_pipe_path(trimmed);
        }
    }
    let raw_user = std::env::var("USERNAME")
        .or_else(|_| std::env::var("USER"))
        .unwrap_or_else(|_| "User".to_owned());
    let safe_user: String = raw_user
        .chars()
        .map(|c| if matches!(c, '\\' | '/' | ':') { '_' } else { c })
        .collect();
    let user = if safe_user.is_empty() {
        "User"
    } else {
        &safe_user
    };
    format!(r"\\.\pipe\SpektraLab-WinRust-Agent-{user}")
}

pub fn normalize_pipe_path(name: &str) -> String {
    if name.starts_with(r"\\.\pipe\") {
        name.to_owned()
    } else {
        format!(r"\\.\pipe\{}", name.trim_start_matches(['\\', '/']))
    }
}

fn to_wide_null(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// Custom frame export hook that `spk-app` can attach so `export_images` renders through the live GPU pipeline.
pub type FrameExportHook =
    Arc<dyn Fn(&Path, &ExportRecipe, &Path) -> Result<PathBuf, String> + Send + Sync>;

/// Server-side handler callback taking `(tool_name, arguments_opt)` and returning `Result<Value, AgentError>`.
pub type AgentHandlerFn =
    Arc<dyn Fn(&str, Option<&Value>) -> Result<Value, AgentError> + Send + Sync>;

#[derive(Debug)]
struct OwnedPipeHandle {
    raw: isize,
    server_side: bool,
}

impl OwnedPipeHandle {
    fn handle(&self) -> HANDLE {
        HANDLE(self.raw as *mut core::ffi::c_void)
    }
}

impl Drop for OwnedPipeHandle {
    fn drop(&mut self) {
        unsafe {
            let h = self.handle();
            if !h.is_invalid() {
                if self.server_side {
                    let _ = DisconnectNamedPipe(h);
                }
                let _ = CloseHandle(h);
            }
        }
    }
}

// ============================================================================
// 1. Windows Named Pipe `AgentServer` (`CreateNamedPipeW`)
// ============================================================================

/// Multi-client Windows Named Pipe server (`\\.\pipe\SpektraLab-WinRust-Agent-<USERNAME>`).
pub struct AgentServer {
    pipe_name: String,
    stop_flag: Arc<AtomicBool>,
    accept_thread: Mutex<Option<JoinHandle<()>>>,
}

impl std::fmt::Debug for AgentServer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentServer")
            .field("pipe_name", &self.pipe_name)
            .field("running", &!self.stop_flag.load(Ordering::Relaxed))
            .finish()
    }
}

impl AgentServer {
    /// Starts listening on `pipe_name` using `CreateNamedPipeW`.
    ///
    /// Binds the initial pipe instance synchronously with `FILE_FLAG_FIRST_PIPE_INSTANCE` before returning:
    /// 1. Refuses duplicate servers on the same pipe name cleanly (`Err(AgentError::Failed)`).
    /// 2. Guarantees zero race conditions when clients connect immediately after `start` returns!
    pub fn start(pipe_name: impl Into<String>, handler: AgentHandlerFn) -> Result<Self, AgentError> {
        let pipe_name = normalize_pipe_path(&pipe_name.into());
        let first_handle = create_server_pipe_instance(&pipe_name, true)?;
        let stop_flag = Arc::new(AtomicBool::new(false));
        let stop_clone = Arc::clone(&stop_flag);
        let pipe_clone = pipe_name.clone();
        // App-wide turn lock (`AgentServer.swift:29`): serializes tool execution across concurrent pipe clients.
        let turn_lock = Arc::new(Mutex::new(()));

        let accept_thread = thread::Builder::new()
            .name("spk-agent-pipe-accept".to_owned())
            .spawn(move || {
                accept_loop(first_handle, pipe_clone, stop_clone, handler, turn_lock);
            })
            .map_err(|e| AgentError::Failed(format!("Failed to spawn agent pipe listener: {e}")))?;

        Ok(Self {
            pipe_name,
            stop_flag,
            accept_thread: Mutex::new(Some(accept_thread)),
        })
    }

    /// Starts listening on `pipe_name` backed directly by an [`AgentDispatcher`].
    pub fn start_with_dispatcher(
        pipe_name: impl Into<String>,
        dispatcher: Arc<AgentDispatcher>,
    ) -> Result<Self, AgentError> {
        Self::start(
            pipe_name,
            Arc::new(move |tool, args| dispatcher.execute(tool, args)),
        )
    }

    pub fn pipe_name(&self) -> &str {
        &self.pipe_name
    }

    /// Signals the accept loop to stop, pokes the Named Pipe via `CreateFileW` to unblock `ConnectNamedPipe`,
    /// and joins the listener thread cleanly.
    pub fn stop(&self) {
        if !self.stop_flag.swap(true, Ordering::SeqCst) {
            let wide = to_wide_null(&self.pipe_name);
            unsafe {
                if let Ok(h) = CreateFileW(
                    PCWSTR(wide.as_ptr()),
                    (GENERIC_READ | GENERIC_WRITE).0,
                    FILE_SHARE_NONE,
                    None,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                ) {
                    if !h.is_invalid() {
                        let _ = CloseHandle(h);
                    }
                }
            }
        }
        if let Some(join) = self.accept_thread.lock().take() {
            let _ = join.join();
        }
    }
}

impl Drop for AgentServer {
    fn drop(&mut self) {
        self.stop();
    }
}

fn create_server_pipe_instance(
    pipe_name: &str,
    first_instance_only: bool,
) -> Result<OwnedPipeHandle, AgentError> {
    let wide = to_wide_null(pipe_name);
    let open_mode = if first_instance_only {
        PIPE_ACCESS_DUPLEX | FILE_FLAG_FIRST_PIPE_INSTANCE
    } else {
        PIPE_ACCESS_DUPLEX
    };
    let pipe_mode = PIPE_TYPE_BYTE | PIPE_READMODE_BYTE | PIPE_WAIT;
    let handle = unsafe {
        CreateNamedPipeW(
            PCWSTR(wide.as_ptr()),
            open_mode,
            pipe_mode,
            PIPE_UNLIMITED_INSTANCES,
            PIPE_BUFFER_BYTES,
            PIPE_BUFFER_BYTES,
            0,
            None,
        )
    };
    if handle == INVALID_HANDLE_VALUE || handle.is_invalid() {
        return Err(AgentError::Failed(format!(
            "Could not create named pipe '{pipe_name}' (another SpektraLab-WinRust instance may already own it)"
        )));
    }
    Ok(OwnedPipeHandle {
        raw: handle.0 as isize,
        server_side: true,
    })
}

fn accept_loop(
    initial_pipe: OwnedPipeHandle,
    pipe_name: String,
    stop_flag: Arc<AtomicBool>,
    handler: AgentHandlerFn,
    turn_lock: Arc<Mutex<()>>,
) {
    let mut current = Some(initial_pipe);
    let mut workers: Vec<JoinHandle<()>> = Vec::new();

    while !stop_flag.load(Ordering::Acquire) {
        let pipe = match current.take() {
            Some(p) => p,
            None => match create_server_pipe_instance(&pipe_name, false) {
                Ok(p) => p,
                Err(_) => break,
            },
        };

        let connected = unsafe {
            match ConnectNamedPipe(pipe.handle(), None) {
                Ok(()) => true,
                Err(e) => e.code() == ERROR_PIPE_CONNECTED.to_hresult(),
            }
        };

        if stop_flag.load(Ordering::Acquire) {
            drop(pipe);
            break;
        }

        if !connected {
            drop(pipe);
            continue;
        }

        // Pre-create the next listening instance BEFORE handing off `pipe` so concurrent clients never see ENOENT!
        current = create_server_pipe_instance(&pipe_name, false).ok();

        let h_clone = Arc::clone(&handler);
        let lock_clone = Arc::clone(&turn_lock);
        if let Ok(jh) = thread::Builder::new()
            .name("spk-agent-pipe-conn".to_owned())
            .spawn(move || serve_pipe_connection(pipe, h_clone, lock_clone))
        {
            workers.retain(|w| !w.is_finished());
            workers.push(jh);
        }
    }

    for w in workers {
        let _ = w.join();
    }
}

fn serve_pipe_connection(
    pipe: OwnedPipeHandle,
    handler: AgentHandlerFn,
    turn_lock: Arc<Mutex<()>>,
) {
    let mut reader = PipeLineReader::new(pipe.handle());
    while let Ok(Some(line)) = reader.next_line() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let reply_val = process_wire_request_line(trimmed, &handler, &turn_lock);
        let mut out_bytes = serde_json::to_vec(&reply_val).unwrap_or_else(|_| b"{}".to_vec());
        out_bytes.push(b'\n');
        if write_all_handle(pipe.handle(), &out_bytes).is_err() {
            break;
        }
    }
}

fn process_wire_request_line(
    line: &str,
    handler: &AgentHandlerFn,
    turn_lock: &Mutex<()>,
) -> Value {
    let Ok(Value::Object(req)) = serde_json::from_str::<Value>(line) else {
        return json!({
            "id": null,
            "ok": false,
            "refused": true,
            "error": "The request is not a JSON object."
        });
    };
    let id = req.get("id").cloned().unwrap_or(Value::Null);
    let Some(tool) = req.get("tool").and_then(Value::as_str) else {
        return json!({
            "id": id,
            "ok": false,
            "refused": true,
            "error": "The request names no tool."
        });
    };
    let args = req.get("arguments");

    let _guard = turn_lock.lock();
    match handler(tool, args) {
        Ok(result) => json!({
            "id": id,
            "ok": true,
            "result": result,
        }),
        Err(err) => json!({
            "id": id,
            "ok": false,
            "refused": err.is_refusal(),
            "error": err.to_string(),
        }),
    }
}

// ============================================================================
// 2. Windows Named Pipe Client (`CreateFileW` / `WaitNamedPipeW`)
// ============================================================================

/// Synchronous Windows Named Pipe client (`AgentConnection` parity).
#[derive(Clone, Debug)]
pub struct AgentPipeClient {
    pipe_name: String,
    connect_timeout: Duration,
}

impl Default for AgentPipeClient {
    fn default() -> Self {
        Self::new(default_agent_pipe_name())
    }
}

impl AgentPipeClient {
    pub fn new(pipe_name: impl Into<String>) -> Self {
        Self {
            pipe_name: normalize_pipe_path(&pipe_name.into()),
            connect_timeout: Duration::from_secs(3),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.connect_timeout = timeout;
        self
    }

    pub fn pipe_name(&self) -> &str {
        &self.pipe_name
    }

    fn connect_handle(&self) -> Result<OwnedPipeHandle, AgentError> {
        let wide = to_wide_null(&self.pipe_name);
        let deadline = Instant::now() + self.connect_timeout;

        loop {
            let res = unsafe {
                CreateFileW(
                    PCWSTR(wide.as_ptr()),
                    (GENERIC_READ | GENERIC_WRITE).0,
                    FILE_SHARE_NONE,
                    None,
                    OPEN_EXISTING,
                    FILE_ATTRIBUTE_NORMAL,
                    None,
                )
            };
            match res {
                Ok(h) if !h.is_invalid() => {
                    return Ok(OwnedPipeHandle {
                        raw: h.0 as isize,
                        server_side: false,
                    });
                }
                Ok(_) => {
                    return Err(AgentError::Failed(format!(
                        "SpektraLab-WinRust is not running (nothing at {}).",
                        self.pipe_name
                    )));
                }
                Err(e) => {
                    if e.code() == ERROR_PIPE_BUSY.to_hresult() && Instant::now() < deadline {
                        let wait_ms = deadline
                            .saturating_duration_since(Instant::now())
                            .as_millis()
                            .min(250) as u32;
                        unsafe {
                            let _ = WaitNamedPipeW(PCWSTR(wide.as_ptr()), wait_ms.max(10));
                        }
                        continue;
                    }
                    return Err(AgentError::Failed(format!(
                        "SpektraLab-WinRust is not running (nothing at {}): {e}",
                        self.pipe_name
                    )));
                }
            }
        }
    }

    /// Sends one newline-delimited JSON tool request over the Windows Named Pipe and parses the reply envelope.
    pub fn call_raw(&self, id: u64, tool: &str, arguments: &Value) -> Result<Value, AgentError> {
        let pipe = self.connect_handle()?;
        let req = json!({
            "id": id,
            "tool": tool,
            "arguments": arguments,
        });
        let mut req_bytes = serde_json::to_vec(&req)
            .map_err(|e| AgentError::Failed(format!("Encode request failed: {e}")))?;
        req_bytes.push(b'\n');

        write_all_handle(pipe.handle(), &req_bytes)?;
        let mut reader = PipeLineReader::new(pipe.handle());
        let Some(reply_line) = reader.next_line()? else {
            return Err(AgentError::Failed(
                "SpektraLab-WinRust closed the named pipe before replying.".to_owned(),
            ));
        };
        let parsed: Value = serde_json::from_str(&reply_line)
            .map_err(|e| AgentError::Failed(format!("Invalid JSON reply from SpektraLab-WinRust: {e}")))?;
        if !parsed.is_object() {
            return Err(AgentError::Failed(
                "SpektraLab-WinRust's reply was not a JSON object.".to_owned(),
            ));
        }
        Ok(parsed)
    }

    /// High-level typed call returning `Ok(result_value)` or `Err(AgentError::{Refused, Failed})`.
    pub fn call(&self, tool: &str, arguments: &Value) -> Result<Value, AgentError> {
        let reply = self.call_raw(1, tool, arguments)?;
        if reply.get("ok").and_then(Value::as_bool) == Some(true) {
            return Ok(reply.get("result").cloned().unwrap_or(Value::Null));
        }
        let why = reply
            .get("error")
            .and_then(Value::as_str)
            .unwrap_or("Unknown agent error")
            .to_owned();
        if reply.get("refused").and_then(Value::as_bool) == Some(true) {
            Err(AgentError::Refused(why))
        } else {
            Err(AgentError::Failed(why))
        }
    }
}

struct PipeLineReader {
    handle: HANDLE,
    buf: Vec<u8>,
}

impl PipeLineReader {
    fn new(handle: HANDLE) -> Self {
        Self {
            handle,
            buf: Vec::with_capacity(4096),
        }
    }

    fn next_line(&mut self) -> Result<Option<String>, AgentError> {
        loop {
            if let Some(pos) = self.buf.iter().position(|&b| b == b'\n') {
                let mut line_bytes: Vec<u8> = self.buf.drain(..=pos).collect();
                if line_bytes.last() == Some(&b'\n') {
                    line_bytes.pop();
                }
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let text = String::from_utf8(line_bytes)
                    .map_err(|e| AgentError::Failed(format!("Non-UTF8 pipe frame: {e}")))?;
                return Ok(Some(text));
            }

            let mut chunk = [0u8; 8192];
            let mut bytes_read: u32 = 0;
            let res = unsafe {
                ReadFile(
                    self.handle,
                    Some(&mut chunk[..]),
                    Some(&mut bytes_read),
                    None,
                )
            };
            match res {
                Ok(()) if bytes_read > 0 => {
                    self.buf.extend_from_slice(&chunk[..(bytes_read as usize)]);
                }
                Ok(()) => {
                    if self.buf.is_empty() {
                        return Ok(None);
                    }
                    let tail = std::mem::take(&mut self.buf);
                    let text = String::from_utf8(tail)
                        .map_err(|e| AgentError::Failed(format!("Non-UTF8 pipe frame: {e}")))?;
                    return Ok(Some(text));
                }
                Err(e) => {
                    if e.code() == ERROR_NO_DATA.to_hresult() && self.buf.is_empty() {
                        return Ok(None);
                    }
                    if !self.buf.is_empty() {
                        let tail = std::mem::take(&mut self.buf);
                        if let Ok(text) = String::from_utf8(tail) {
                            return Ok(Some(text));
                        }
                    }
                    return Ok(None);
                }
            }
        }
    }
}

fn write_all_handle(handle: HANDLE, mut data: &[u8]) -> Result<(), AgentError> {
    while !data.is_empty() {
        let mut written: u32 = 0;
        let res = unsafe { WriteFile(handle, Some(data), Some(&mut written), None) };
        match res {
            Ok(()) if written > 0 => {
                data = &data[(written as usize)..];
            }
            Ok(()) => {
                return Err(AgentError::Failed(
                    "Named pipe write made zero progress.".to_owned(),
                ))
            }
            Err(e) => {
                return Err(AgentError::Failed(format!("Named pipe write failed: {e}")))
            }
        }
    }
    Ok(())
}

// ============================================================================
// 3. `AgentDispatcher`: All 16 `agent_tools()` over `SpkStorageService`
// ============================================================================

/// Production executor for all 16 `AgentTool`s (`AgentExecutor.swift` 1:1 parity).
pub struct AgentDispatcher {
    storage: Arc<SpkStorageService>,
    allow_agent_access: AtomicBool,
    export_in_progress: AtomicBool,
    export_hook: Mutex<Option<FrameExportHook>>,
}

impl std::fmt::Debug for AgentDispatcher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AgentDispatcher")
            .field(
                "allow_agent_access",
                &self.allow_agent_access.load(Ordering::Relaxed),
            )
            .field(
                "export_in_progress",
                &self.export_in_progress.load(Ordering::Relaxed),
            )
            .finish()
    }
}

impl AgentDispatcher {
    pub fn new(storage: Arc<SpkStorageService>, allow_agent_access: bool) -> Self {
        Self {
            storage,
            allow_agent_access: AtomicBool::new(allow_agent_access),
            export_in_progress: AtomicBool::new(false),
            export_hook: Mutex::new(None),
        }
    }

    pub fn allow_agent_access(&self) -> bool {
        self.allow_agent_access.load(Ordering::SeqCst)
    }

    pub fn set_allow_agent_access(&self, enabled: bool) {
        self.allow_agent_access.store(enabled, Ordering::SeqCst);
    }

    pub fn set_export_in_progress(&self, running: bool) {
        self.export_in_progress.store(running, Ordering::SeqCst);
    }

    pub fn set_export_hook(&self, hook: Option<FrameExportHook>) {
        *self.export_hook.lock() = hook;
    }

    /// Executes one validated tool call, enforcing:
    /// 1. `allow_agent_access` gate (`AgentError::Refused`, exit code `2`)
    /// 2. `validate_agent_call` schema validation (`AgentError::Refused`, exit code `2`)
    /// 3. `export_in_progress` gate for `touches_frames` tools (`AgentError::Refused`, exit code `2`)
    /// 4. All 16 tools against `SpkStorageService`!
    pub fn execute(&self, name: &str, arguments: Option<&Value>) -> Result<Value, AgentError> {
        if !self.allow_agent_access() {
            return Err(AgentError::Refused(AGENT_ACCESS_OFF_MESSAGE.to_owned()));
        }
        let args = validate_agent_call(name, arguments)?;
        let touches_frames = agent_tools()
            .iter()
            .find(|t| t.name == name)
            .is_some_and(|t| t.touches_frames);
        if touches_frames && self.export_in_progress.load(Ordering::SeqCst) {
            return Err(AgentError::Refused(
                "An export is under way in SpektraLab-WinRust. Try again when it has finished.".to_owned(),
            ));
        }

        match name {
            "list_sources" => self.exec_list_sources(),
            "open_source" => self.exec_open_source(&args),
            "create_catalog" => self.exec_create_source(&args, false),
            "create_session" => self.exec_create_source(&args, true),
            "list_collections" => self.exec_list_collections(&args),
            "list_images" => self.exec_list_images(&args),
            "import_images" => self.exec_import_images(&args),
            "trash_images" => self.exec_trash(&args, true),
            "restore_images" => self.exec_trash(&args, false),
            "set_rating" => self.exec_set_rating(&args),
            "set_color_label" => self.exec_set_color_label(&args),
            "list_recipes" => Ok(self.exec_list_recipes()),
            "export_images" => self.exec_export_images(&args),
            "list_stocks" => Ok(self.exec_list_stocks()),
            "get_develop" => self.exec_get_develop(&args),
            "set_develop" => self.exec_set_develop(&args),
            _ => Err(AgentError::Refused(format!("No tool named {name}."))),
        }
    }

    fn source_json(s: &spk_contracts::model::SourceSummary) -> Value {
        json!({
            "id": s.id,
            "name": s.name,
            "kind": s.kind,
            "status": if s.offline { "offline" } else { "ready" },
            "problem": Value::Null,
            "image_count": s.image_count,
            "read_only": s.read_only,
            "accepts_imports": matches!(s.kind, spk_contracts::model::SourceKind::SpektraCatalog | spk_contracts::model::SourceKind::SpektraSession),
            "selected": s.selected,
            "path": s.path,
        })
    }

    fn exec_list_sources(&self) -> Result<Value, AgentError> {
        let sources = self
            .storage
            .list_sources_internal()
            .map_err(classify_catalog_err)?;
        Ok(json!({
            "sources": sources.iter().map(Self::source_json).collect::<Vec<_>>(),
        }))
    }

    fn exec_open_source(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let id_opt = args.get("id").and_then(Value::as_str);
        let path_opt = args.get("path").and_then(Value::as_str);
        let summary = match (id_opt, path_opt) {
            (Some(id), None) => self
                .storage
                .select_source(id)
                .map_err(classify_catalog_err)?,
            (None, Some(raw_path)) => {
                let abs = require_absolute_path(raw_path, "path")?;
                if !abs.exists() {
                    return Err(AgentError::Refused(format!(
                        "Nothing is at {}.",
                        abs.display()
                    )));
                }
                self.storage
                    .open_source_path(&abs)
                    .map_err(|e| AgentError::Refused(e.to_string()))?
            }
            _ => {
                return Err(AgentError::Refused(
                    "open_source needs one of id or path.".to_owned(),
                ))
            }
        };
        Ok(json!({ "source": Self::source_json(&summary) }))
    }

    fn exec_create_source(
        &self,
        args: &Map<String, Value>,
        session: bool,
    ) -> Result<Value, AgentError> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim();
        if name.is_empty()
            || name.contains('/')
            || name.contains('\\')
            || name.starts_with('.')
        {
            return Err(AgentError::Refused(
                "name must be a plain name, with no /, \\, or leading dot.".to_owned(),
            ));
        }
        let folder_str = args.get("folder").and_then(Value::as_str).unwrap_or("");
        let folder = require_absolute_path(folder_str, "folder")?;
        if !folder.is_dir() {
            return Err(AgentError::Refused(format!(
                "No folder at {}.",
                folder.display()
            )));
        }
        let summary = if session {
            self.storage
                .create_session(name, &folder)
                .map_err(classify_catalog_err)?
        } else {
            self.storage
                .create_catalog(name, &folder)
                .map_err(classify_catalog_err)?
        };
        Ok(json!({ "source": Self::source_json(&summary) }))
    }

    fn resolve_target_source(&self, source_arg: Option<&str>) -> Result<String, AgentError> {
        if let Some(sid) = source_arg {
            let summary = self
                .storage
                .select_source(sid)
                .map_err(|_| {
                    AgentError::Refused(format!(
                        "No source {sid}: list_sources gives their ids."
                    ))
                })?;
            return Ok(summary.id);
        }
        self.storage.selected_source_id().ok_or_else(|| {
            AgentError::Refused(
                "No source is selected: name one (list_sources), or open_source first.".to_owned(),
            )
        })
    }

    fn exec_list_collections(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let sid = self.resolve_target_source(args.get("source").and_then(Value::as_str))?;
        let cols = self
            .storage
            .list_collections_internal(Some(&sid))
            .map_err(classify_catalog_err)?;
        let rows: Vec<Value> = cols
            .iter()
            .enumerate()
            .map(|(idx, c)| {
                json!({
                    "id": c.id,
                    "name": c.name,
                    "kind": c.kind,
                    "depth": c.depth,
                    "image_count": c.count,
                    "selected": idx == 0,
                })
            })
            .collect();
        Ok(json!({
            "source": sid,
            "collections": rows,
        }))
    }

    fn exec_list_images(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let sid = self.resolve_target_source(args.get("source").and_then(Value::as_str))?;
        let col = args.get("collection").and_then(Value::as_str);
        let offset = args.get("offset").and_then(Value::as_u64).unwrap_or(0) as usize;
        let limit = args.get("limit").and_then(Value::as_u64).unwrap_or(100) as usize;

        let mut query = ExtendedImageQuery {
            text: args
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            min_rating: args
                .get("min_rating")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u8,
            include_subfolders: true,
            ..ExtendedImageQuery::default()
        };
        if let Some(arr) = args.get("color_labels").and_then(Value::as_array) {
            query.color_labels = arr
                .iter()
                .filter_map(Value::as_str)
                .filter_map(name_to_colour)
                .collect();
        }

        let (records, total) = self
            .storage
            .query_images_extended(Some(&sid), col, &query, offset, limit)
            .map_err(classify_catalog_err)?;

        let images_json: Vec<Value> = records
            .into_iter()
            .map(|r| {
                json!({
                    "id": format!("{}/{}", r.source_id, r.id),
                    "file_name": r.file_name,
                    "path": r.path,
                    "rating": r.rating,
                    "color_label": colour_to_name(r.color_label),
                    "captured": r.capture_time_iso,
                    "trashed": r.trashed,
                    "offline": r.offline,
                    "film": r.film_stock,
                    "paper": r.paper_stock,
                    "developed": "developed",
                })
            })
            .collect();

        Ok(json!({
            "source": sid,
            "collection": col.unwrap_or(COL_ALL_IMAGES),
            "total": total,
            "offset": offset,
            "images": images_json,
        }))
    }

    fn exec_import_images(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let sid = self.resolve_target_source(args.get("source").and_then(Value::as_str))?;
        let mode_opt = match args.get("mode").and_then(Value::as_str) {
            Some("copy") => Some(ImportMode::Copy),
            Some("reference") => Some(ImportMode::Reference),
            _ => None,
        };
        let raw_paths = args
            .get("paths")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut checked_paths = Vec::with_capacity(raw_paths.len());
        for p_val in raw_paths {
            let s = p_val.as_str().unwrap_or("");
            let abs = require_absolute_path(s, "paths")?;
            if !abs.exists() {
                return Err(AgentError::Refused(format!(
                    "Nothing is at {}.",
                    abs.display()
                )));
            }
            checked_paths.push(abs);
        }
        let (rep, effective_mode) = self
            .storage
            .import_into_source(&sid, &checked_paths, mode_opt, true)
            .map_err(classify_catalog_err)?;

        Ok(json!({
            "source": sid,
            "asked": rep.asked,
            "added": rep.added,
            "skipped_duplicates": rep.skipped_duplicates,
            "mode": effective_mode.as_str(),
        }))
    }

    fn parse_and_verify_picture_refs(
        &self,
        raw_ids: &[String],
    ) -> Result<Vec<(String, String)>, AgentError> {
        let mut resolved = Vec::with_capacity(raw_ids.len());
        for raw in raw_ids {
            let (src_opt, img_part) = split_source_and_image(raw);
            if img_part.is_empty() {
                return Err(AgentError::Refused(format!("{raw} names no picture.")));
            }
            let sid = match src_opt {
                Some(s) => s.to_owned(),
                None => self.resolve_target_source(None)?,
            };
            let exists = self
                .storage
                .has_image(&sid, img_part)
                .map_err(classify_catalog_err)?;
            if !exists {
                return Err(AgentError::Refused(format!(
                    "No picture {raw} in that source."
                )));
            }
            resolved.push((sid, img_part.to_owned()));
        }
        Ok(resolved)
    }

    fn extract_string_list(args: &Map<String, Value>, key: &str) -> Vec<String> {
        args.get(key)
            .and_then(Value::as_array)
            .map(|arr| {
                arr.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect()
            })
            .unwrap_or_default()
    }

    fn group_refs_by_source(refs: Vec<(String, String)>) -> Vec<(String, Vec<String>)> {
        let mut grouped: Vec<(String, Vec<String>)> = Vec::new();
        for (sid, img_id) in refs {
            if let Some((_, list)) = grouped.iter_mut().find(|(s, _)| *s == sid) {
                list.push(img_id);
            } else {
                grouped.push((sid, vec![img_id]));
            }
        }
        grouped
    }

    fn exec_trash(&self, args: &Map<String, Value>, trashed: bool) -> Result<Value, AgentError> {
        let raw_ids = Self::extract_string_list(args, "images");
        let refs = self.parse_and_verify_picture_refs(&raw_ids)?;
        let grouped = Self::group_refs_by_source(refs);

        // Check Capture One read-only refusal across all named sources BEFORE changing any row!
        for (sid, _) in &grouped {
            let summary = self
                .storage
                .source_summary(sid)
                .map_err(classify_catalog_err)?;
            if summary.kind.is_read_only_capture_one() {
                return Err(AgentError::Refused(format!(
                    "{} is Capture One's, read one way: it has no Trash of SpektraLab-WinRust's.",
                    summary.name
                )));
            }
        }

        let mut total = 0usize;
        for (sid, img_ids) in grouped {
            total += self
                .storage
                .set_trashed(&sid, &img_ids, trashed)
                .map_err(classify_catalog_err)?;
        }
        if trashed {
            Ok(json!({ "trashed": total }))
        } else {
            Ok(json!({ "restored": total }))
        }
    }

    fn exec_set_rating(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let raw_ids = Self::extract_string_list(args, "images");
        let refs = self.parse_and_verify_picture_refs(&raw_ids)?;
        let grouped = Self::group_refs_by_source(refs);
        let rating_opt: Option<u8> = match args.get("rating") {
            Some(Value::Null) | None => None,
            Some(v) => Some(v.as_u64().unwrap_or(0) as u8),
        };
        let mut count = 0usize;
        for (sid, img_ids) in grouped {
            count += self
                .storage
                .set_rating(&sid, &img_ids, rating_opt)
                .map_err(classify_catalog_err)?;
        }
        Ok(json!({
            "rated": count,
            "rating": rating_opt,
        }))
    }

    fn exec_set_color_label(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let raw_ids = Self::extract_string_list(args, "images");
        let refs = self.parse_and_verify_picture_refs(&raw_ids)?;
        let grouped = Self::group_refs_by_source(refs);
        let color_opt: Option<ColourLabel> = match args.get("color") {
            Some(Value::Null) | None => None,
            Some(Value::String(s)) => name_to_colour(s),
            _ => None,
        };
        let mut count = 0usize;
        for (sid, img_ids) in grouped {
            count += self
                .storage
                .set_color_label(&sid, &img_ids, color_opt)
                .map_err(classify_catalog_err)?;
        }
        Ok(json!({
            "labelled": count,
            "color": color_opt.map(colour_to_name),
        }))
    }

    fn exec_list_recipes(&self) -> Value {
        let recipes = self.storage.list_export_recipes();
        let rows: Vec<Value> = recipes
            .iter()
            .map(|r| {
                json!({
                    "name": r.name(),
                    "format": r.format,
                    "colour": r.colour,
                    "quality": r.quality,
                })
            })
            .collect();
        json!({ "recipes": rows })
    }

    fn exec_export_images(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let all_recipes = self.storage.list_export_recipes();
        let recipe = if let Some(req_name) = args.get("recipe").and_then(Value::as_str) {
            all_recipes
                .iter()
                .find(|r| r.name().eq_ignore_ascii_case(req_name))
                .cloned()
                .ok_or_else(|| {
                    let names: Vec<String> = all_recipes.iter().map(ExportRecipe::name).collect();
                    AgentError::Refused(format!(
                        "No recipe named {req_name}. The recipes: {}.",
                        names.join(", ")
                    ))
                })?
        } else {
            all_recipes
                .into_iter()
                .next()
                .ok_or_else(|| AgentError::Failed("There are no export recipes.".to_owned()))?
        };

        let folder_str = args.get("folder").and_then(Value::as_str).unwrap_or("");
        let folder = require_absolute_path(folder_str, "folder")?;
        if folder.exists() && !folder.is_dir() {
            return Err(AgentError::Refused(format!(
                "{} is a file, not a folder.",
                folder.display()
            )));
        }

        let raw_ids = Self::extract_string_list(args, "images");
        let refs = self.parse_and_verify_picture_refs(&raw_ids)?;

        std::fs::create_dir_all(&folder)
            .map_err(|e| AgentError::Failed(format!("The folder could not be made: {e}")))?;

        self.export_in_progress.store(true, Ordering::SeqCst);
        let export_res = (|| -> Result<Value, AgentError> {
            let hook = self.export_hook.lock().clone();
            let mut saved = 0usize;
            let mut pictures = Vec::with_capacity(refs.len());

            for (sid, img_id) in refs {
                let full_id = format!("{sid}/{img_id}");
                let rec = self
                    .storage
                    .find_image_record(&sid, &img_id)
                    .map_err(classify_catalog_err)?;
                let src_path = PathBuf::from(&rec.path);
                if !src_path.is_file() {
                    pictures.push(json!({
                        "image": full_id,
                        "name": rec.file_name,
                        "state": "failed",
                        "problem": "Original file is offline",
                    }));
                    continue;
                }

                let outcome = match hook {
                    Some(ref h) => h(&src_path, &recipe, &folder),
                    None => standalone_export_fallback(&src_path, &recipe, &folder),
                };

                match outcome {
                    Ok(written_path) => {
                        saved += 1;
                        pictures.push(json!({
                            "image": full_id,
                            "name": rec.file_name,
                            "state": "saved",
                            "file": written_path.to_string_lossy(),
                        }));
                    }
                    Err(problem) => {
                        pictures.push(json!({
                            "image": full_id,
                            "name": rec.file_name,
                            "state": "failed",
                            "problem": problem,
                        }));
                    }
                }
            }

            Ok(json!({
                "recipe": recipe.name(),
                "folder": folder.to_string_lossy(),
                "saved": saved,
                "pictures": pictures,
            }))
        })();
        self.export_in_progress.store(false, Ordering::SeqCst);
        export_res
    }

    fn exec_list_stocks(&self) -> Value {
        let cat = self.storage.stock_catalog();
        let row = |s: &spk_contracts::catalog::StockEntry| {
            json!({
                "id": s.id,
                "name": s.name,
                "kind": s.kind,
                "positive": s.is_slide(),
                "monochrome": s.is_monochrome(),
            })
        };
        let films: Vec<Value> = cat.filming_stocks().map(row).collect();
        let papers: Vec<Value> = cat.printing_stocks().map(row).collect();
        json!({
            "films": films,
            "papers": papers,
            "digital_intermediate": {
                "id": "digital_intermediate",
                "about": "Instead of a paper: the negative scanned as a Digital Intermediate. Colour negative films only; set_develop's digital_intermediate.",
            }
        })
    }

    fn exec_get_develop(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let raw_img = args.get("image").and_then(Value::as_str).unwrap_or("");
        let refs = self.parse_and_verify_picture_refs(&[raw_img.to_owned()])?;
        let (sid, img_id) = &refs[0];
        self.build_develop_json(sid, img_id)
    }

    fn exec_set_develop(&self, args: &Map<String, Value>) -> Result<Value, AgentError> {
        let film_opt = args.get("film").and_then(Value::as_str);
        let paper_opt = args.get("paper").and_then(Value::as_str);
        let di_opt = args.get("digital_intermediate").and_then(Value::as_bool);
        let ev_opt = args.get("film_exposure_ev").and_then(Value::as_f64);

        if film_opt.is_none() && paper_opt.is_none() && di_opt.is_none() && ev_opt.is_none() {
            return Err(AgentError::Refused(
                "set_develop needs at least one of film, paper, digital_intermediate, film_exposure_ev."
                    .to_owned(),
            ));
        }

        let cat = self.storage.stock_catalog();
        if let Some(film_id) = film_opt {
            if !cat.get(film_id).is_some_and(|s| s.is_filming()) {
                return Err(AgentError::Refused(format!(
                    "No film {film_id}: list_stocks gives their ids."
                )));
            }
        }
        if let Some(paper_id) = paper_opt {
            if paper_id == "digital_intermediate" {
                return Err(AgentError::Refused(
                    "The Digital Intermediate is not a paper: set digital_intermediate to true."
                        .to_owned(),
                ));
            }
            if !cat.get(paper_id).is_some_and(|s| s.is_printing()) {
                return Err(AgentError::Refused(format!(
                    "No paper {paper_id}: list_stocks gives their ids."
                )));
            }
        }
        if paper_opt.is_some() && di_opt == Some(true) {
            return Err(AgentError::Refused(
                "Choose a paper or the Digital Intermediate, not both.".to_owned(),
            ));
        }

        let raw_img = args.get("image").and_then(Value::as_str).unwrap_or("");
        let refs = self.parse_and_verify_picture_refs(&[raw_img.to_owned()])?;
        let (sid, img_id) = &refs[0];
        let composite_key = format!("{sid}/{img_id}");

        let mut edit = self
            .storage
            .load_frame_edit_in_source(sid, img_id)
            .map_err(classify_catalog_err)?;

        let held_film = film_opt.unwrap_or(&edit.film_stock).to_owned();
        let held_entry = cat.get(&held_film);
        let held_name = held_entry
            .map(|s| s.name.as_str())
            .unwrap_or(held_film.as_str());

        if let Some(paper_id) = paper_opt {
            if held_entry.is_some_and(|s| s.is_slide()) {
                return Err(AgentError::Refused(format!(
                    "{held_name} is a slide film: it is scanned, never printed."
                )));
            }
            if let Some(why) = cat.why_not_printed(&held_film, paper_id) {
                return Err(AgentError::Refused(format!(
                    "{} cannot print {held_name}: {why}",
                    cat.get(paper_id).map(|s| s.name.as_str()).unwrap_or(paper_id)
                )));
            }
        }

        if di_opt == Some(true) {
            let is_colour_neg =
                held_entry.is_some_and(|s| !s.is_slide() && !s.is_monochrome());
            if !is_colour_neg {
                return Err(AgentError::Refused(format!(
                    "The Digital Intermediate is for a colour negative film, and {held_name} is not one."
                )));
            }
        }

        if let Some(film_id) = film_opt {
            edit.film_stock = film_id.to_owned();
            if cat.get(film_id).is_some_and(|s| s.is_slide()) {
                edit.scan_film = true;
                edit.digital_intermediate = false;
            } else if paper_opt.is_none()
                && !edit.digital_intermediate
                && cat.why_not_printed(film_id, &edit.print_stock).is_some()
            {
                if let Some(def_paper) = cat.default_print_for_film(film_id) {
                    edit.print_stock = def_paper.to_owned();
                    edit.scan_film = false;
                }
            }
        }
        if let Some(paper_id) = paper_opt {
            edit.print_stock = paper_id.to_owned();
            edit.scan_film = false;
            edit.digital_intermediate = false;
        }
        if di_opt == Some(true) {
            edit.scan_film = false;
            edit.digital_intermediate = true;
        } else if di_opt == Some(false) && edit.digital_intermediate {
            edit.digital_intermediate = false;
            if let Some(def_paper) = cat.default_print_for_film(&edit.film_stock) {
                edit.print_stock = def_paper.to_owned();
            }
        }
        if let Some(ev) = ev_opt {
            edit.exposure_compensation_ev = ev as f32;
        }

        self.storage
            .save_frame_edit_for_source(sid, img_id, &edit, "Agent set_develop", "agent")
            .map_err(|e| AgentError::Failed(e.to_string()))?;

        let _ = composite_key;
        self.build_develop_json(sid, img_id)
    }

    fn build_develop_json(&self, sid: &str, img_id: &str) -> Result<Value, AgentError> {
        let edit = self
            .storage
            .load_frame_edit_in_source(sid, img_id)
            .map_err(classify_catalog_err)?;
        let cat = self.storage.stock_catalog();
        let film_entry = cat.get(&edit.film_stock);
        let is_slide = film_entry.is_some_and(|s| s.is_slide());
        let scanned = is_slide || edit.scan_film;
        let di = edit.digital_intermediate && !scanned;
        let paper_id = if scanned || di {
            None
        } else {
            Some(edit.print_stock.as_str())
        };
        let paper_name = paper_id.and_then(|p| cat.get(p).map(|s| s.name.clone()));

        Ok(json!({
            "image": format!("{sid}/{img_id}"),
            "has_frame": true,
            "film": edit.film_stock,
            "film_name": film_entry.map(|s| s.name.clone()),
            "paper": paper_id,
            "paper_name": paper_name,
            "scanned": scanned,
            "digital_intermediate": di,
            "film_exposure_ev": edit.exposure_compensation_ev,
            "applies_film": edit.applies_film(),
            "developed": "developed",
        }))
    }
}

fn classify_catalog_err(err: CatalogError) -> AgentError {
    match err {
        CatalogError::ReadOnly
        | CatalogError::LastVariant
        | CatalogError::NotFound(_)
        | CatalogError::Conflict { .. }
        | CatalogError::InvalidParam(_) => AgentError::Refused(err.to_string()),
        CatalogError::NewerSchema { .. }
        | CatalogError::Sqlite(_)
        | CatalogError::Json(_)
        | CatalogError::Io(_) => AgentError::Failed(err.to_string()),
    }
}

fn require_absolute_path(raw: &str, key: &str) -> Result<PathBuf, AgentError> {
    let trimmed = raw.trim();
    let p = Path::new(trimmed);
    let is_win_abs = trimmed.len() >= 3
        && trimmed.as_bytes()[0].is_ascii_alphabetic()
        && trimmed.as_bytes()[1] == b':'
        && matches!(trimmed.as_bytes()[2], b'\\' | b'/');
    let is_unc = trimmed.starts_with(r"\\");
    if !(p.is_absolute() || is_win_abs || is_unc) {
        return Err(AgentError::Refused(format!(
            "{key} must be an absolute path; got {raw}."
        )));
    }
    Ok(p.to_path_buf())
}

fn standalone_export_fallback(
    src_path: &Path,
    recipe: &ExportRecipe,
    dest_folder: &Path,
) -> Result<PathBuf, String> {
    let stem = src_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("export");
    let ext = recipe.format.file_extension();
    let dest_path = unique_destination_path(dest_folder, &format!("{stem}.{ext}"));

    if let Ok(decoded) = image::open(src_path) {
        let fmt = match recipe.format {
            ExportFormat::JPEG => image::ImageFormat::Jpeg,
            ExportFormat::PNG => image::ImageFormat::Png,
            ExportFormat::TIFF => image::ImageFormat::Tiff,
            ExportFormat::HEIF => image::ImageFormat::Png,
        };
        decoded
            .save_with_format(&dest_path, fmt)
            .map_err(|e| format!("Save export failed: {e}"))?;
    } else {
        std::fs::copy(src_path, &dest_path).map_err(|e| format!("Copy fallback failed: {e}"))?;
    }
    Ok(dest_path)
}

// ============================================================================
// 4. `AgentCli` & `McpServer` (JSON-RPC 2.0)
// ============================================================================

/// Returns the MCP / CLI JSON array of all 16 tool definitions (`name`, `description`, `inputSchema`).
pub fn agent_tools_listing_json() -> Value {
    let items: Vec<Value> = agent_tools()
        .into_iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.summary,
                "inputSchema": t.input_schema,
            })
        })
        .collect();
    Value::Array(items)
}

/// CLI entrypoint (`SpektraLab-WinRust cli <tool> ['{...}']`, `AgentClient.swift:44-98` parity).
pub struct AgentCli;

impl AgentCli {
    pub fn usage_text() -> String {
        let names: Vec<&'static str> = agent_tools().iter().map(|t| t.name).collect();
        format!(
            "usage: SpektraLab-WinRust cli <tool> ['{{json arguments}}']\n       \
             SpektraLab-WinRust cli tools        every tool, its summary and its JSON input schema\n       \
             SpektraLab-WinRust cli help\n       \
             SpektraLab-WinRust mcp              serve the Model Context Protocol on stdio\n\n\
             The reply is one JSON object; exit 0 is done, 1 failed, 2 refused.\n\n\
             tools: {}",
            names.join(", ")
        )
    }

    /// Executes a CLI invocation against `client`, returning `(exit_code, stdout_text)`.
    ///
    /// Exact exit codes:
    /// - `0`: success (`help`, `tools`, or `ok: true` reply)
    /// - `2`: validation or gate refusal (`AgentError::Refused`)
    /// - `1`: runtime / pipe connection / offline error (`AgentError::Failed`)
    pub fn run_with_client(argv: &[String], client: &AgentPipeClient) -> (i32, String) {
        let Some(cmd) = argv.first().map(String::as_str) else {
            return (0, format!("{}\n", Self::usage_text()));
        };
        if matches!(cmd, "help" | "-h" | "--help") {
            return (0, format!("{}\n", Self::usage_text()));
        }
        if cmd == "tools" {
            let pretty = serde_json::to_string_pretty(&agent_tools_listing_json())
                .unwrap_or_else(|_| "[]".to_owned());
            return (0, format!("{pretty}\n"));
        }

        if argv.len() > 2 {
            let err_json = json!({
                "ok": false,
                "refused": true,
                "error": format!("{cmd} takes one JSON object of arguments, quoted as one word."),
            });
            return (2, format!("{}\n", serde_json::to_string_pretty(&err_json).unwrap()));
        }

        let parsed_args: Value = if argv.len() == 2 {
            match serde_json::from_str(&argv[1]) {
                Ok(v) => v,
                Err(_) => {
                    let err_json = json!({
                        "ok": false,
                        "refused": true,
                        "error": format!("The arguments are not JSON: {}", argv[1]),
                    });
                    return (
                        2,
                        format!("{}\n", serde_json::to_string_pretty(&err_json).unwrap()),
                    );
                }
            }
        } else {
            json!({})
        };

        // Pre-flight local validation BEFORE connecting to the named pipe (`AgentCLI.swift:80-81`)!
        if let Err(err) = validate_agent_call(cmd, Some(&parsed_args)) {
            let err_json = json!({
                "ok": false,
                "refused": err.is_refusal(),
                "error": err.to_string(),
            });
            return (
                err.exit_code(),
                format!("{}\n", serde_json::to_string_pretty(&err_json).unwrap()),
            );
        }

        match client.call_raw(1, cmd, &parsed_args) {
            Ok(mut reply) => {
                if let Value::Object(ref mut m) = reply {
                    m.remove("id");
                }
                let ok = reply.get("ok").and_then(Value::as_bool) == Some(true);
                let refused = reply.get("refused").and_then(Value::as_bool) == Some(true);
                let code = if ok {
                    0
                } else if refused {
                    2
                } else {
                    1
                };
                let text = serde_json::to_string_pretty(&reply).unwrap_or_else(|_| "{}".to_owned());
                (code, format!("{text}\n"))
            }
            Err(err) => {
                let err_json = json!({
                    "ok": false,
                    "refused": err.is_refusal(),
                    "error": err.to_string(),
                });
                (
                    err.exit_code(),
                    format!("{}\n", serde_json::to_string_pretty(&err_json).unwrap()),
                )
            }
        }
    }
}

/// Model Context Protocol (MCP) newline-delimited JSON-RPC 2.0 server (`MCPServer` in `AgentClient.swift:102-208`).
#[derive(Clone, Debug)]
pub struct McpServer {
    client: AgentPipeClient,
}

impl Default for McpServer {
    fn default() -> Self {
        Self::new(AgentPipeClient::default())
    }
}

impl McpServer {
    pub const INSTRUCTIONS: &'static str =
        "SpektraLab-WinRust is a photo library and an analogue darkroom on Windows 11. \
         Start with list_sources, then list_collections and list_images; a picture's id is \"<source id>/<image id>\". \
         Every tool is refused until the user enables Settings › General › Agents in SpektraLab-WinRust.";

    pub fn new(client: AgentPipeClient) -> Self {
        Self { client }
    }

    /// Serves newline-delimited JSON-RPC 2.0 requests from `reader` into `writer` until EOF.
    pub fn serve_stdio<R: BufRead, W: Write>(&self, reader: R, mut writer: W) -> i32 {
        for line_res in reader.lines() {
            let Ok(line) = line_res else {
                break;
            };
            if let Some(reply) = self.handle_line(&line) {
                if writeln!(writer, "{reply}").is_err() || writer.flush().is_err() {
                    break;
                }
            }
        }
        0
    }

    /// Processes a single JSON-RPC 2.0 line, returning `None` for notifications (`notifications/initialized`, etc.)
    /// or blank lines, and `Some(json_line)` for requests and parse errors.
    pub fn handle_line(&self, line: &str) -> Option<String> {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return None;
        }
        let Ok(Value::Object(msg)) = serde_json::from_str::<Value>(trimmed) else {
            return Some(Self::jsonrpc_error(None, -32700, "Parse error"));
        };
        let id_opt = msg.get("id").cloned();
        let Some(method) = msg.get("method").and_then(Value::as_str) else {
            return id_opt.map(|id| Self::jsonrpc_error(Some(id), -32600, "Invalid Request"));
        };
        // JSON-RPC 2.0 notifications (`notifications/initialized`, `notifications/cancelled`, ...) carry no `id` and expect no reply.
        let id = id_opt?;
        let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));

        match method {
            "initialize" => {
                let asked_ver = params
                    .get("protocolVersion")
                    .and_then(Value::as_str)
                    .unwrap_or(MCP_PROTOCOL_VERSION);
                Some(Self::jsonrpc_result(
                    id,
                    json!({
                        "protocolVersion": asked_ver,
                        "capabilities": { "tools": {} },
                        "serverInfo": {
                            "name": spk_contracts::identity::MCP_NAME,
                            "title": spk_contracts::identity::NAME,
                            "version": env!("CARGO_PKG_VERSION"),
                        },
                        "instructions": Self::INSTRUCTIONS,
                    }),
                ))
            }
            "ping" => Some(Self::jsonrpc_result(id, json!({}))),
            "tools/list" => Some(Self::jsonrpc_result(
                id,
                json!({ "tools": agent_tools_listing_json() }),
            )),
            "tools/call" => {
                let Some(tool_name) = params.get("name").and_then(Value::as_str) else {
                    return Some(Self::jsonrpc_error(
                        Some(id),
                        -32602,
                        "tools/call needs a name",
                    ));
                };
                let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
                let call_result = self.call_tool_for_mcp(tool_name, &args);
                Some(Self::jsonrpc_result(id, call_result))
            }
            _ => Some(Self::jsonrpc_error(
                Some(id),
                -32601,
                &format!("Method not found: {method}"),
            )),
        }
    }

    fn call_tool_for_mcp(&self, name: &str, args: &Value) -> Value {
        if let Err(err) = validate_agent_call(name, Some(args)) {
            return Self::mcp_tool_failure(err.is_refusal(), &err.to_string());
        }
        match self.client.call(name, args) {
            Ok(result) => {
                let text = serde_json::to_string_pretty(&result).unwrap_or_else(|_| "null".to_owned());
                json!({
                    "content": [{ "type": "text", "text": text }],
                    "isError": false,
                })
            }
            Err(err) => Self::mcp_tool_failure(err.is_refusal(), &err.to_string()),
        }
    }

    fn mcp_tool_failure(refused: bool, why: &str) -> Value {
        let prefix = if refused { "Refused: " } else { "Failed: " };
        json!({
            "content": [{ "type": "text", "text": format!("{prefix}{why}") }],
            "isError": true,
        })
    }

    fn jsonrpc_result(id: Value, result: Value) -> String {
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "result": result,
        }))
        .unwrap_or_else(|_| "{}".to_owned())
    }

    fn jsonrpc_error(id: Option<Value>, code: i32, message: &str) -> String {
        serde_json::to_string(&json!({
            "jsonrpc": "2.0",
            "id": id.unwrap_or(Value::Null),
            "error": {
                "code": code,
                "message": message,
            }
        }))
        .unwrap_or_else(|_| "{}".to_owned())
    }
}
