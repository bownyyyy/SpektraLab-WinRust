//! 2-worker coalescing priority `RenderQueue`, online EMA `CostModel`, `BandGeometry`,
//! and Win32 (`GlobalMemoryStatusEx` / `GetProcessMemoryInfo`) + cached DXGI (`QueryVideoMemoryInfo`)
//! `MemoryBudget` (`RenderQueue.swift`, `CostModel.swift`, `MemoryBudget.swift`).

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::Receiver;
use parking_lot::{Condvar, Mutex};
use uuid::Uuid;

// ============================================================================
// 1. Win32 + DXGI `MemoryProbe` & `MemoryBudget` (`MemoryBudget.swift`)
// ============================================================================

/// Live host RAM + DXGI local VRAM telemetry snapshot (`MemoryProbe.read()`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryReading {
    pub total_phys_bytes: u64,
    pub avail_phys_bytes: u64,
    pub process_working_set_bytes: u64,
    pub vram_budget_bytes: u64,
    pub vram_usage_bytes: u64,
}

impl MemoryReading {
    pub fn avail_vram_bytes(&self) -> u64 {
        self.vram_budget_bytes.saturating_sub(self.vram_usage_bytes)
    }
}

#[cfg(windows)]
struct CachedDxgiAdapter(Option<windows::Win32::Graphics::Dxgi::IDXGIAdapter3>);

// SAFETY: `IDXGIAdapter3` is an agile free-threaded DXGI 1.4 COM interface whose
// `QueryVideoMemoryInfo` method is documented thread-safe across worker threads.
#[cfg(windows)]
unsafe impl Send for CachedDxgiAdapter {}
#[cfg(windows)]
unsafe impl Sync for CachedDxgiAdapter {}

#[cfg(windows)]
fn primary_dxgi_adapter3() -> Option<&'static windows::Win32::Graphics::Dxgi::IDXGIAdapter3> {
    use windows::core::Interface;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter3, IDXGIFactory4, DXGI_ADAPTER_FLAG_SOFTWARE,
        DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
    };

    static ADAPTER: OnceLock<CachedDxgiAdapter> = OnceLock::new();
    ADAPTER
        .get_or_init(|| {
            let mut best_hw: Option<(u64, IDXGIAdapter3)> = None;
            let mut best_any: Option<(u64, IDXGIAdapter3)> = None;
            unsafe {
                if let Ok(factory) = CreateDXGIFactory1::<IDXGIFactory4>() {
                    let mut idx = 0u32;
                    while let Ok(adapter1) = factory.EnumAdapters1(idx) {
                        idx += 1;
                        let is_software = adapter1
                            .GetDesc1()
                            .map(|d| (d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32) != 0)
                            .unwrap_or(false);
                        if let Ok(adapter3) = adapter1.cast::<IDXGIAdapter3>() {
                            let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                            if adapter3
                                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                                .is_ok()
                                && info.Budget > 0
                            {
                                if !is_software
                                    && best_hw.as_ref().is_none_or(|(b, _)| info.Budget > *b)
                                {
                                    best_hw = Some((info.Budget, adapter3.clone()));
                                }
                                if best_any.as_ref().is_none_or(|(b, _)| info.Budget > *b) {
                                    best_any = Some((info.Budget, adapter3));
                                }
                            }
                        }
                    }
                }
            }
            CachedDxgiAdapter(best_hw.or(best_any).map(|(_, a)| a))
        })
        .0
        .as_ref()
}

/// Queries Win32 `GlobalMemoryStatusEx`, `GetProcessMemoryInfo`, and cached DXGI `IDXGIAdapter3::QueryVideoMemoryInfo`.
pub struct MemoryProbe;

impl MemoryProbe {
    pub fn read() -> MemoryReading {
        #[cfg(windows)]
        {
            use windows::Win32::Graphics::Dxgi::{
                DXGI_MEMORY_SEGMENT_GROUP_LOCAL, DXGI_QUERY_VIDEO_MEMORY_INFO,
            };
            use windows::Win32::System::ProcessStatus::{
                GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
            };
            use windows::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
            use windows::Win32::System::Threading::GetCurrentProcess;

            let mut total_phys = 16 * 1024 * 1024 * 1024u64;
            let mut avail_phys = 8 * 1024 * 1024 * 1024u64;
            let mut working_set = 256 * 1024 * 1024u64;
            let mut vram_budget = 0u64;
            let mut vram_usage = 0u64;

            // SAFETY: Win32 POD structs initialized with `dwLength` / `cb` per MSDN contract;
            // `primary_dxgi_adapter3()` enumerates DXGI adapters once and reuses `IDXGIAdapter3`.
            unsafe {
                let mut mem = MEMORYSTATUSEX {
                    dwLength: std::mem::size_of::<MEMORYSTATUSEX>() as u32,
                    ..Default::default()
                };
                if GlobalMemoryStatusEx(&mut mem).is_ok() {
                    total_phys = mem.ullTotalPhys;
                    avail_phys = mem.ullAvailPhys;
                }

                let mut pmc = PROCESS_MEMORY_COUNTERS {
                    cb: std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                    ..Default::default()
                };
                if GetProcessMemoryInfo(
                    GetCurrentProcess(),
                    &mut pmc,
                    std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
                )
                .is_ok()
                {
                    working_set = pmc.WorkingSetSize as u64;
                }

                if let Some(adapter3) = primary_dxgi_adapter3() {
                    let mut info = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
                    if adapter3
                        .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut info)
                        .is_ok()
                    {
                        vram_budget = info.Budget;
                        vram_usage = info.CurrentUsage;
                    }
                }
            }

            if vram_budget == 0 {
                // Fallback for headless software adapters: cap at half of available physical RAM
                vram_budget = (total_phys / 2).max(1024 * 1024 * 1024);
                vram_usage = working_set.min(vram_budget / 2);
            }

            MemoryReading {
                total_phys_bytes: total_phys,
                avail_phys_bytes: avail_phys,
                process_working_set_bytes: working_set,
                vram_budget_bytes: vram_budget,
                vram_usage_bytes: vram_usage,
            }
        }
        #[cfg(not(windows))]
        {
            MemoryReading {
                total_phys_bytes: 16 * 1024 * 1024 * 1024,
                avail_phys_bytes: 8 * 1024 * 1024 * 1024,
                process_working_set_bytes: 256 * 1024 * 1024,
                vram_budget_bytes: 8 * 1024 * 1024 * 1024,
                vram_usage_bytes: 512 * 1024 * 1024,
            }
        }
    }
}

/// Scheduler memory safety tuning (`BudgetTuning` in `MemoryBudget.swift`).
#[derive(Clone, Copy, Debug)]
pub struct BudgetTuning {
    /// Minimum OS RAM reserve left untouched (`default = 512 MiB`).
    pub ram_headroom_bytes: u64,
    /// Minimum DXGI VRAM reserve left untouched (`default = 256 MiB`).
    pub vram_headroom_bytes: u64,
    /// Fraction of remaining usable memory a single render job may claim (`default = 0.75`).
    pub usable_share: f64,
    /// Bytes per pixel needed for a full-frame darkroom working set (`default = 64` B/px).
    pub whole_bytes_per_px: u64,
    /// Fixed session overhead in bytes (`default = 48 MiB`).
    pub fixed_overhead_bytes: u64,
}

impl Default for BudgetTuning {
    fn default() -> Self {
        Self {
            ram_headroom_bytes: 512 * 1024 * 1024,
            vram_headroom_bytes: 256 * 1024 * 1024,
            usable_share: 0.75,
            whole_bytes_per_px: 64,
            fixed_overhead_bytes: 48 * 1024 * 1024,
        }
    }
}

/// Execution mode chosen by [`MemoryBudget::compute`] (`RenderQueue.swift:5-6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RenderMode {
    Whole,
    Bands { band_rows: u32, band_count: u32 },
}

/// Computed band geometry rounded to multiples of 8 rows (`BandGeometry`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BandGeometry {
    pub band_rows: u32,
    pub band_count: u32,
    pub peak_bytes: u64,
}

impl BandGeometry {
    pub const MIN_BAND_ROWS: u32 = 64;

    pub fn for_rows(width: u32, height: u32, raw_band_rows: u32, tuning: &BudgetTuning) -> Self {
        let aligned = ((raw_band_rows / 8) * 8)
            .max(Self::MIN_BAND_ROWS)
            .min(height.max(8));
        let band_count = height.div_ceil(aligned.max(1));
        let peak_bytes = tuning.fixed_overhead_bytes
            + (width as u64) * (aligned as u64) * tuning.whole_bytes_per_px;
        Self {
            band_rows: aligned,
            band_count,
            peak_bytes,
        }
    }
}

/// Computes safe per-job memory allowance and picks `Whole` vs `Bands` (`MemoryBudget.swift`).
#[derive(Clone, Copy, Debug)]
pub struct MemoryBudget {
    pub allowance_bytes: u64,
    pub mode: Option<RenderMode>,
    pub estimated_peak_bytes: u64,
}

impl MemoryBudget {
    pub fn compute(
        reading: &MemoryReading,
        width: u32,
        height: u32,
        tuning: &BudgetTuning,
    ) -> Self {
        let ram_free = reading
            .avail_phys_bytes
            .saturating_sub(tuning.ram_headroom_bytes);
        let vram_free = reading
            .avail_vram_bytes()
            .saturating_sub(tuning.vram_headroom_bytes);
        let bottleneck = ram_free.min(vram_free);
        let allowance = ((bottleneck as f64) * tuning.usable_share.clamp(0.1, 1.0)) as u64;

        let whole_peak = tuning.fixed_overhead_bytes
            + (width as u64) * (height as u64) * tuning.whole_bytes_per_px;
        if whole_peak <= allowance {
            return Self {
                allowance_bytes: allowance,
                mode: Some(RenderMode::Whole),
                estimated_peak_bytes: whole_peak,
            };
        }

        let per_row = ((width as u64) * tuning.whole_bytes_per_px).max(1);
        let avail_for_rows = allowance.saturating_sub(tuning.fixed_overhead_bytes);
        let max_rows = (avail_for_rows / per_row) as u32;
        if max_rows < BandGeometry::MIN_BAND_ROWS {
            let min_geom =
                BandGeometry::for_rows(width, height, BandGeometry::MIN_BAND_ROWS, tuning);
            return Self {
                allowance_bytes: allowance,
                mode: None,
                estimated_peak_bytes: min_geom.peak_bytes,
            };
        }

        let geom = BandGeometry::for_rows(width, height, max_rows.min(height), tuning);
        Self {
            allowance_bytes: allowance,
            mode: Some(RenderMode::Bands {
                band_rows: geom.band_rows,
                band_count: geom.band_count,
            }),
            estimated_peak_bytes: geom.peak_bytes,
        }
    }
}

// ============================================================================
// 2. Online EMA `CostModel` (`CostModel.swift`)
// ============================================================================

/// Priority-ordered job categories (`JobKind` in `RenderQueue.swift`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum JobKind {
    /// Highest priority: active viewport / canvas grade or develop.
    Canvas,
    /// Film / paper strip preview card (`foregroundSnapshots` filters this out to prevent UI churn).
    StockPreview,
    /// Zoomed `.spkfull` full-resolution render (`FullRender`).
    FullView,
    /// Background batch file export.
    Export,
}

impl JobKind {
    /// Lower rank = higher scheduling priority (`Canvas` runs before everything else).
    pub const fn priority_rank(self) -> u8 {
        match self {
            Self::Canvas => 0,
            Self::StockPreview => 1,
            Self::FullView => 2,
            Self::Export => 3,
        }
    }
}

/// Online exponential moving average (`alpha = 0.3`, clamped `[0.5x..2.0x]`) render duration predictor.
#[derive(Debug)]
pub struct CostModel {
    mp_per_sec: Mutex<HashMap<(JobKind, bool), f64>>,
}

impl Default for CostModel {
    fn default() -> Self {
        Self::new()
    }
}

impl CostModel {
    pub const EMA_ALPHA: f64 = 0.3;

    pub fn new() -> Self {
        Self {
            mp_per_sec: Mutex::new(HashMap::new()),
        }
    }

    fn default_mp_per_sec(kind: JobKind, banded: bool) -> f64 {
        let base = match kind {
            JobKind::Canvas => 180.0,
            JobKind::StockPreview => 220.0,
            JobKind::FullView => 45.0,
            JobKind::Export => 40.0,
        };
        if banded {
            base * 0.82
        } else {
            base
        }
    }

    pub fn predict_seconds(&self, kind: JobKind, width: u32, height: u32, mode: RenderMode) -> f64 {
        let banded = matches!(mode, RenderMode::Bands { .. });
        let rate = self
            .mp_per_sec
            .lock()
            .get(&(kind, banded))
            .copied()
            .unwrap_or_else(|| Self::default_mp_per_sec(kind, banded));
        let mp = ((width as f64) * (height as f64) / 1_000_000.0).max(0.05);
        (mp / rate.max(1e-3)).max(0.001)
    }

    pub fn observe(
        &self,
        kind: JobKind,
        width: u32,
        height: u32,
        mode: RenderMode,
        elapsed: Duration,
    ) {
        let secs = elapsed.as_secs_f64();
        if secs <= 1e-5 {
            return;
        }
        let banded = matches!(mode, RenderMode::Bands { .. });
        let mp = ((width as f64) * (height as f64) / 1_000_000.0).max(0.05);
        let measured_rate = mp / secs;
        let def = Self::default_mp_per_sec(kind, banded);
        let clamped = measured_rate.clamp(def * 0.5, def * 2.0);
        let mut map = self.mp_per_sec.lock();
        let prev = map.get(&(kind, banded)).copied().unwrap_or(def);
        let updated = (1.0 - Self::EMA_ALPHA) * prev + Self::EMA_ALPHA * clamped;
        map.insert((kind, banded), updated.clamp(def * 0.5, def * 2.0));
    }
}

// ============================================================================
// 3. 2-Worker Coalescing Priority `RenderQueue` (`RenderQueue.swift`)
// ============================================================================

/// Cooperative cancellation token passed to every scheduled job closure.
#[derive(Clone, Debug)]
pub struct CancelToken {
    flag: Arc<AtomicBool>,
}

impl Default for CancelToken {
    fn default() -> Self {
        Self::new()
    }
}

impl CancelToken {
    pub fn new() -> Self {
        Self {
            flag: Arc::new(AtomicBool::new(false)),
        }
    }

    #[inline]
    pub fn cancel(&self) {
        self.flag.store(true, Ordering::Release);
    }

    #[inline]
    pub fn is_cancelled(&self) -> bool {
        self.flag.load(Ordering::Acquire)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum JobOutcome<T> {
    Finished(T),
    Cancelled,
    Failed(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    Queued,
    WaitingMemory,
    Running(RenderMode),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JobSnapshot {
    pub id: Uuid,
    pub kind: JobKind,
    pub coalesce_key: String,
    pub width: u32,
    pub height: u32,
    pub state: JobState,
}

#[derive(Clone, Debug)]
pub struct JobRecord {
    pub id: Uuid,
    pub kind: JobKind,
    pub mode: RenderMode,
    pub allowance_bytes: u64,
    pub predicted_secs: f64,
    pub measured_secs: f64,
    pub cancelled: bool,
}

type BoxedTask = Box<dyn FnOnce(RenderMode, &CancelToken) -> Result<(), String> + Send + 'static>;
type CancelNotifier = Box<dyn FnOnce() + Send + 'static>;

struct QueuedTask {
    id: Uuid,
    seq: u64,
    kind: JobKind,
    coalesce_key: String,
    width: u32,
    height: u32,
    enqueued_at: Instant,
    cancel: CancelToken,
    work: BoxedTask,
    notify_cancelled: CancelNotifier,
}

struct RunningEntry {
    id: Uuid,
    kind: JobKind,
    coalesce_key: String,
    width: u32,
    height: u32,
    mode: RenderMode,
    started_at: Instant,
    predicted_secs: f64,
    cancel: CancelToken,
}

struct QueueShared {
    pending: VecDeque<QueuedTask>,
    running: Vec<RunningEntry>,
    records: VecDeque<JobRecord>,
    seq_counter: u64,
    shutting_down: bool,
    tuning: BudgetTuning,
    force_after: Duration,
    yield_threshold_secs: f64,
    memory_reader: Arc<dyn Fn() -> MemoryReading + Send + Sync>,
    on_reclaim: Option<Arc<dyn Fn() + Send + Sync>>,
    on_trim_pool: Option<Arc<dyn Fn() + Send + Sync>>,
}

/// 2-worker priority `RenderQueue` with latest-wins slot coalescing, preemption of lower-priority
/// `StockPreview`/`Export` work under `Canvas` edits, `CostModel` learning, and 200-job history.
pub struct RenderQueue {
    shared: Arc<(Mutex<QueueShared>, Condvar)>,
    pub cost_model: Arc<CostModel>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl std::fmt::Debug for RenderQueue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RenderQueue")
            .field("snapshots", &self.snapshots())
            .finish()
    }
}

impl Default for RenderQueue {
    fn default() -> Self {
        Self::new(2)
    }
}

impl RenderQueue {
    pub const MAX_RECORDS: usize = 200;

    pub fn new(worker_count: usize) -> Self {
        Self::with_memory_reader(worker_count, Arc::new(MemoryProbe::read))
    }

    pub fn with_memory_reader(
        worker_count: usize,
        memory_reader: Arc<dyn Fn() -> MemoryReading + Send + Sync>,
    ) -> Self {
        let shared = Arc::new((
            Mutex::new(QueueShared {
                pending: VecDeque::new(),
                running: Vec::new(),
                records: VecDeque::with_capacity(Self::MAX_RECORDS),
                seq_counter: 0,
                shutting_down: false,
                tuning: BudgetTuning::default(),
                force_after: Duration::from_millis(1500),
                yield_threshold_secs: 0.4,
                memory_reader,
                on_reclaim: None,
                on_trim_pool: None,
            }),
            Condvar::new(),
        ));
        let cost_model = Arc::new(CostModel::new());
        let n_workers = worker_count.clamp(1, 4);
        let mut handles = Vec::with_capacity(n_workers);

        for wi in 0..n_workers {
            let sh = shared.clone();
            let cm = cost_model.clone();
            let handle = thread::Builder::new()
                .name(format!("spk-render-q-{wi}"))
                .spawn(move || Self::worker_loop(sh, cm))
                .expect("spawn spk-render-q worker");
            handles.push(handle);
        }

        Self {
            shared,
            cost_model,
            workers: Mutex::new(handles),
        }
    }

    pub fn set_tuning(&self, tuning: BudgetTuning) {
        self.shared.0.lock().tuning = tuning;
        self.shared.1.notify_all();
    }

    pub fn set_force_after(&self, force_after: Duration) {
        self.shared.0.lock().force_after = force_after;
        self.shared.1.notify_all();
    }

    pub fn set_on_reclaim(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        self.shared.0.lock().on_reclaim = Some(cb);
    }

    pub fn set_on_trim_pool(&self, cb: Arc<dyn Fn() + Send + Sync>) {
        self.shared.0.lock().on_trim_pool = Some(cb);
    }

    /// Submits a typed render job with `(kind, coalesce_key)` with ZERO extra thread/channel spawns.
    /// - Latest-wins coalescing: any queued job with the same `(kind, coalesce_key)` is immediately
    ///   cancelled and replaced by this newer intent (`RenderQueue.swift` rule G2).
    /// - If a running job has the same `(kind, coalesce_key)` (for `Canvas` / `StockPreview` / `FullView`),
    ///   or if a `Canvas` edit arrives while a `StockPreview` or long `Export` is running, its
    ///   `CancelToken` is signalled immediately so the worker yields without wasting GPU time.
    pub fn submit<T, F>(
        &self,
        kind: JobKind,
        coalesce_key: impl Into<String>,
        width: u32,
        height: u32,
        f: F,
    ) -> Receiver<JobOutcome<T>>
    where
        T: Send + 'static,
        F: FnOnce(RenderMode, &CancelToken) -> Result<T, String> + Send + 'static,
    {
        let key = coalesce_key.into();
        let id = Uuid::new_v4();
        let cancel = CancelToken::new();
        let (res_tx, res_rx) = crossbeam_channel::bounded::<JobOutcome<T>>(1);
        let res_tx_work = res_tx.clone();
        let notify_cancelled: CancelNotifier = Box::new(move || {
            let _ = res_tx.send(JobOutcome::Cancelled);
        });

        let wrapped: BoxedTask = Box::new(move |mode, tok| {
            if tok.is_cancelled() {
                let _ = res_tx_work.send(JobOutcome::Cancelled);
                return Err("__cancelled__".into());
            }
            match f(mode, tok) {
                Ok(_val) if tok.is_cancelled() => {
                    let _ = res_tx_work.send(JobOutcome::Cancelled);
                    Err("__cancelled__".into())
                }
                Ok(val) => {
                    let _ = res_tx_work.send(JobOutcome::Finished(val));
                    Ok(())
                }
                Err(err) => {
                    if tok.is_cancelled() {
                        let _ = res_tx_work.send(JobOutcome::Cancelled);
                    } else {
                        let _ = res_tx_work.send(JobOutcome::Failed(err.clone()));
                    }
                    Err(err)
                }
            }
        });

        let mut cancelled_notifiers: Vec<CancelNotifier> = Vec::new();
        {
            let mut st = self.shared.0.lock();
            if st.shutting_down {
                notify_cancelled();
                return res_rx;
            }
            st.seq_counter += 1;
            let seq = st.seq_counter;

            // 1. Coalesce superseded queued jobs with identical `(kind, coalesce_key)` (when key is non-empty)
            if !key.is_empty() {
                let mut i = 0;
                while i < st.pending.len() {
                    if st.pending[i].kind == kind && st.pending[i].coalesce_key == key {
                        let superseded = st.pending.remove(i).expect("in bounds");
                        superseded.cancel.cancel();
                        cancelled_notifiers.push(superseded.notify_cancelled);
                    } else {
                        i += 1;
                    }
                }
            }

            // 2. Signal running jobs that should yield (`RenderQueue.swift` G2 + `yieldThreshold`)
            let yield_thresh = st.yield_threshold_secs;
            let now = Instant::now();
            for run in &st.running {
                let same_interactive_slot = !key.is_empty()
                    && run.kind == kind
                    && run.coalesce_key == key
                    && matches!(
                        kind,
                        JobKind::Canvas | JobKind::StockPreview | JobKind::FullView
                    );
                let canvas_preempts_bg = kind == JobKind::Canvas
                    && (run.kind == JobKind::StockPreview
                        || (run.kind == JobKind::Export
                            && (run.predicted_secs
                                - now.duration_since(run.started_at).as_secs_f64())
                                > yield_thresh));
                if same_interactive_slot || canvas_preempts_bg {
                    run.cancel.cancel();
                }
            }

            st.pending.push_back(QueuedTask {
                id,
                seq,
                kind,
                coalesce_key: key,
                width: width.max(1),
                height: height.max(1),
                enqueued_at: now,
                cancel,
                work: wrapped,
                notify_cancelled,
            });
        }

        // Notify coalesced callers outside the queue mutex.
        for notify in cancelled_notifiers {
            notify();
        }
        self.shared.1.notify_all();

        res_rx
    }

    pub fn cancel_all(&self) {
        let mut notifiers = Vec::new();
        {
            let mut st = self.shared.0.lock();
            while let Some(q) = st.pending.pop_front() {
                q.cancel.cancel();
                notifiers.push(q.notify_cancelled);
            }
            for r in &st.running {
                r.cancel.cancel();
            }
        }
        for notify in notifiers {
            notify();
        }
        self.shared.1.notify_all();
    }

    pub fn snapshots(&self) -> Vec<JobSnapshot> {
        let st = self.shared.0.lock();
        let mut out = Vec::with_capacity(st.running.len() + st.pending.len());
        for r in &st.running {
            out.push(JobSnapshot {
                id: r.id,
                kind: r.kind,
                coalesce_key: r.coalesce_key.clone(),
                width: r.width,
                height: r.height,
                state: JobState::Running(r.mode),
            });
        }
        for q in &st.pending {
            out.push(JobSnapshot {
                id: q.id,
                kind: q.kind,
                coalesce_key: q.coalesce_key.clone(),
                width: q.width,
                height: q.height,
                state: JobState::Queued,
            });
        }
        out
    }

    /// Foreground snapshots excluding `JobKind::StockPreview` (`RenderQueue.swift:68-76`).
    pub fn foreground_snapshots(&self) -> Vec<JobSnapshot> {
        self.snapshots()
            .into_iter()
            .filter(|s| s.kind != JobKind::StockPreview)
            .collect()
    }

    pub fn records(&self) -> Vec<JobRecord> {
        self.shared.0.lock().records.iter().cloned().collect()
    }

    fn worker_loop(shared: Arc<(Mutex<QueueShared>, Condvar)>, cost_model: Arc<CostModel>) {
        let idle_timeout = Duration::from_secs(5);
        loop {
            let (task, mode, allowance, predicted) = {
                let mut st = shared.0.lock();
                loop {
                    if st.shutting_down {
                        return;
                    }
                    if st.pending.is_empty() {
                        let trim_cb = st.on_trim_pool.clone();
                        let res = shared.1.wait_for(&mut st, idle_timeout);
                        if res.timed_out() && st.pending.is_empty() && st.running.is_empty() {
                            if let Some(cb) = trim_cb {
                                drop(st);
                                cb();
                                st = shared.0.lock();
                            }
                        }
                        continue;
                    }

                    // Pick highest-priority (`priority_rank`), breaking ties FIFO by `seq`
                    let best_idx = st
                        .pending
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, q)| (q.kind.priority_rank(), q.seq))
                        .map(|(i, _)| i)
                        .expect("non-empty");

                    let reading = (st.memory_reader)();
                    let tuning = st.tuning;
                    let w = st.pending[best_idx].width;
                    let h = st.pending[best_idx].height;
                    let waited = st.pending[best_idx].enqueued_at.elapsed();
                    let force_after = st.force_after;

                    let budget = MemoryBudget::compute(&reading, w, h, &tuning);
                    let chosen_mode = match budget.mode {
                        Some(m) => Some(m),
                        None if waited >= force_after => {
                            // Never starve a user-awaited job (`RenderQueue.swift:114-125`): start in smallest band mode
                            let geom = BandGeometry::for_rows(
                                w,
                                h,
                                BandGeometry::MIN_BAND_ROWS,
                                &tuning,
                            );
                            Some(RenderMode::Bands {
                                band_rows: geom.band_rows,
                                band_count: geom.band_count,
                            })
                        }
                        None => {
                            if let Some(reclaim) = st.on_reclaim.clone() {
                                drop(st);
                                reclaim();
                                st = shared.0.lock();
                            }
                            let _ = shared.1.wait_for(&mut st, Duration::from_millis(50));
                            None
                        }
                    };

                    if let Some(m) = chosen_mode {
                        let task = st.pending.remove(best_idx).expect("valid index");
                        let pred =
                            cost_model.predict_seconds(task.kind, task.width, task.height, m);
                        st.running.push(RunningEntry {
                            id: task.id,
                            kind: task.kind,
                            coalesce_key: task.coalesce_key.clone(),
                            width: task.width,
                            height: task.height,
                            mode: m,
                            started_at: Instant::now(),
                            predicted_secs: pred,
                            cancel: task.cancel.clone(),
                        });
                        break (task, m, budget.allowance_bytes, pred);
                    }
                }
            };

            let t0 = Instant::now();
            let outcome = if task.cancel.is_cancelled() {
                (task.notify_cancelled)();
                JobOutcome::Cancelled
            } else {
                match (task.work)(mode, &task.cancel) {
                    Ok(()) if !task.cancel.is_cancelled() => JobOutcome::Finished(()),
                    Ok(()) => JobOutcome::Cancelled,
                    Err(e) if e == "__cancelled__" || task.cancel.is_cancelled() => {
                        JobOutcome::Cancelled
                    }
                    Err(e) => JobOutcome::Failed(e),
                }
            };
            let elapsed = t0.elapsed();
            let was_cancelled = matches!(outcome, JobOutcome::Cancelled);
            if matches!(outcome, JobOutcome::Finished(())) {
                cost_model.observe(task.kind, task.width, task.height, mode, elapsed);
            }

            let mut st = shared.0.lock();
            st.running.retain(|r| r.id != task.id);
            if st.records.len() >= Self::MAX_RECORDS {
                st.records.pop_front();
            }
            st.records.push_back(JobRecord {
                id: task.id,
                kind: task.kind,
                mode,
                allowance_bytes: allowance,
                predicted_secs: predicted,
                measured_secs: elapsed.as_secs_f64(),
                cancelled: was_cancelled,
            });
            shared.1.notify_all();
        }
    }
}

impl Drop for RenderQueue {
    fn drop(&mut self) {
        let mut notifiers = Vec::new();
        {
            let mut st = self.shared.0.lock();
            st.shutting_down = true;
            while let Some(q) = st.pending.pop_front() {
                q.cancel.cancel();
                notifiers.push(q.notify_cancelled);
            }
            for r in &st.running {
                r.cancel.cancel();
            }
        }
        for notify in notifiers {
            notify();
        }
        self.shared.1.notify_all();
        for h in self.workers.lock().drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn render_queue_coalesces_burst_without_thread_leak_and_delivers_latest() {
        let queue = RenderQueue::new(1);
        let (gate_tx, gate_rx) = crossbeam_channel::bounded::<()>(1);
        let (started_tx, started_rx) = crossbeam_channel::bounded::<()>(1);

        // Hold worker 0 busy briefly while we enqueue 120 rapid Canvas slider edits.
        let _blocker = queue.submit(JobKind::Export, "bg-export", 1920, 1080, move |_, _| {
            let _ = started_tx.send(());
            let _ = gate_rx.recv_timeout(Duration::from_secs(2));
            Ok(())
        });
        started_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("blocker started");

        let executed = Arc::new(AtomicUsize::new(0));
        let mut receivers = Vec::with_capacity(120);
        let submit_start = Instant::now();
        for step in 0..120usize {
            let ex = Arc::clone(&executed);
            receivers.push(queue.submit(
                JobKind::Canvas,
                "active-photo",
                2560,
                1440,
                move |_, _| {
                    ex.fetch_add(1, Ordering::SeqCst);
                    Ok(step)
                },
            ));
        }
        let submit_elapsed = submit_start.elapsed();
        assert!(
            submit_elapsed < Duration::from_millis(50),
            "120 coalesced submits took {submit_elapsed:?} (expected < 50 ms with zero thread::spawn)"
        );

        // All 119 superseded Canvas jobs must already hold `JobOutcome::Cancelled` synchronously!
        for rx in &receivers[..119] {
            assert_eq!(rx.try_recv(), Ok(JobOutcome::Cancelled));
        }

        let _ = gate_tx.send(());
        let last = receivers[119]
            .recv_timeout(Duration::from_secs(2))
            .expect("latest job finished");
        assert_eq!(last, JobOutcome::Finished(119));
        assert_eq!(executed.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn cached_dxgi_memory_probe_reads_in_microseconds() {
        // Warm up OnceLock DXGI adapter discovery.
        let first = MemoryProbe::read();
        assert!(first.total_phys_bytes > 0);
        assert!(first.vram_budget_bytes > 0);

        let start = Instant::now();
        for _ in 0..100 {
            let r = MemoryProbe::read();
            assert!(r.vram_budget_bytes > 0);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < Duration::from_millis(100),
            "100 cached MemoryProbe::read() calls took {elapsed:?} (expected < 100 ms)"
        );
    }
}
