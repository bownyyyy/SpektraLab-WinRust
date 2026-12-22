#![cfg_attr(target_os = "windows", windows_subsystem = "windows")]

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use spk_app::{
    apply_studio_palette, capture_studio_screenshots, configure_windows_fonts, SpektraLabShell,
};
use spk_contracts::gpu_types::{default_instance_descriptor, preferred_backends, rank_adapter};
use spk_contracts::i18n::{
    default_user_locales_dir, detect_windows_system_locale, I18nStore, Language,
};
use spk_contracts::theme::StudioPalette;
use spk_contracts::AssetLocator;
use spk_storage::agent_pipe::{AgentCli, AgentPipeClient, McpServer};

/// Attaches to the parent terminal console ONLY when invoked in CLI / MCP / i18n / version / screenshot mode,
/// while preserving any pre-redirected stdin/stdout/stderr pipes (e.g. `SpektraLab-WinRust.exe mcp` JSON-RPC
/// stdio pipes or `Command::output()` captures). Normal GUI launch (`SpektraLab-WinRust.exe` double-clicked
/// in Explorer) never creates or attaches a console window.
#[cfg(target_os = "windows")]
fn attach_parent_console_preserving_pipes() {
    unsafe {
        use windows::core::PCWSTR;
        use windows::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE, HANDLE};
        use windows::Win32::Storage::FileSystem::{
            CreateFileW, GetFileType, FILE_ATTRIBUTE_NORMAL, FILE_SHARE_READ, FILE_SHARE_WRITE,
            FILE_TYPE_UNKNOWN, OPEN_EXISTING,
        };
        use windows::Win32::System::Console::{
            AttachConsole, GetStdHandle, SetStdHandle, ATTACH_PARENT_PROCESS, STD_ERROR_HANDLE,
            STD_INPUT_HANDLE, STD_OUTPUT_HANDLE, STD_HANDLE,
        };

        let saved_std_handle = |which: STD_HANDLE| -> Option<HANDLE> {
            let h = GetStdHandle(which).ok()?;
            if h.is_invalid() || h.0.is_null() {
                return None;
            }
            (GetFileType(h) != FILE_TYPE_UNKNOWN).then_some(h)
        };

        let orig_in = saved_std_handle(STD_INPUT_HANDLE);
        let orig_out = saved_std_handle(STD_OUTPUT_HANDLE);
        let orig_err = saved_std_handle(STD_ERROR_HANDLE);

        let attached = AttachConsole(ATTACH_PARENT_PROCESS).is_ok();

        if let Some(h) = orig_in {
            let _ = SetStdHandle(STD_INPUT_HANDLE, h);
        } else if attached {
            let conin: [u16; 7] = [
                b'C' as u16, b'O' as u16, b'N' as u16, b'I' as u16, b'N' as u16, b'$' as u16, 0,
            ];
            if let Ok(h) = CreateFileW(
                PCWSTR(conin.as_ptr()),
                (GENERIC_READ | GENERIC_WRITE).0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                None,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                None,
            ) {
                let _ = SetStdHandle(STD_INPUT_HANDLE, h);
            }
        }

        let conout_handle = if attached && (orig_out.is_none() || orig_err.is_none()) {
            let conout: [u16; 8] = [
                b'C' as u16, b'O' as u16, b'N' as u16, b'O' as u16, b'U' as u16, b'T' as u16,
                b'$' as u16, 0,
            ];
            CreateFileW(
                PCWSTR(conout.as_ptr()),
                (GENERIC_READ | GENERIC_WRITE).0,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                None,
                OPEN_EXISTING,
                FILE_ATTRIBUTE_NORMAL,
                None,
            )
            .ok()
        } else {
            None
        };

        if let Some(h) = orig_out {
            let _ = SetStdHandle(STD_OUTPUT_HANDLE, h);
        } else if let Some(h) = conout_handle {
            let _ = SetStdHandle(STD_OUTPUT_HANDLE, h);
        }

        if let Some(h) = orig_err {
            let _ = SetStdHandle(STD_ERROR_HANDLE, h);
        } else if let Some(h) = conout_handle {
            let _ = SetStdHandle(STD_ERROR_HANDLE, h);
        }
    }
}

#[cfg(not(target_os = "windows"))]
fn attach_parent_console_preserving_pipes() {}

fn is_cli_or_headless_subcommand(first_arg: Option<&str>) -> bool {
    matches!(
        first_arg,
        Some(
            "cli"
                | "mcp"
                | "i18n"
                | "--version"
                | "-V"
                | "--help"
                | "-h"
                | "--capture-screenshots"
        )
    )
}

fn i18n_usage() -> &'static str {
    "Usage:\n  \
     SpektraLab-WinRust i18n list [--json]\n  \
     SpektraLab-WinRust i18n audit [locale] [--json] [--strict]\n  \
     SpektraLab-WinRust i18n export-template <code> <out.json> [native_name] [english_name]\n"
}

fn run_i18n_cli(store: &I18nStore, sub_args: &[String]) -> Result<String, (i32, String)> {
    let Some(cmd) = sub_args.first().map(String::as_str) else {
        return Err((2, i18n_usage().to_owned()));
    };

    match cmd {
        "--help" | "-h" | "help" => Ok(i18n_usage().to_owned()),
        "list" => {
            let as_json = sub_args[1..].iter().any(|a| a == "--json");
            let locales = store.available_locales();
            let sys_locale = detect_windows_system_locale();
            let user_dir = default_user_locales_dir();

            if as_json {
                let entries: Vec<serde_json::Value> = locales
                    .iter()
                    .map(|desc| {
                        let rep = store.audit_locale(&desc.code);
                        serde_json::json!({
                            "code": desc.code,
                            "native_name": desc.native_name,
                            "english_name": desc.english_name,
                            "is_builtin": desc.is_builtin,
                            "rtl": desc.rtl,
                            "fallback_chain": desc.fallback_chain,
                            "font_families": desc.font_families,
                            "source_path": desc.source_path,
                            "coverage_pct": rep.coverage_pct,
                            "translated_keys": rep.translated_keys,
                            "total_reference_keys": rep.total_reference_keys,
                        })
                    })
                    .collect();
                let payload = serde_json::json!({
                    "system_locale": sys_locale,
                    "external_locales_dir": user_dir,
                    "locales": entries,
                });
                let mut text = serde_json::to_string_pretty(&payload)
                    .map_err(|e| (1, format!("JSON serialization error: {e}\n")))?;
                text.push('\n');
                return Ok(text);
            }

            let mut out = String::new();
            out.push_str(&format!("Detected Windows System Locale: {sys_locale}\n"));
            if let Some(dir) = user_dir {
                out.push_str(&format!("External Locales Directory:     {}\n", dir.display()));
            }
            out.push_str(&format!("Available Locales ({}):\n", locales.len()));
            for desc in locales {
                let rep = store.audit_locale(&desc.code);
                let kind = if desc.is_builtin { "built-in" } else { "external" };
                let fb = if desc.fallback_chain.is_empty() {
                    "-".to_owned()
                } else {
                    desc.fallback_chain.join(" -> ")
                };
                out.push_str(&format!(
                    "  {:<10} {:<16} ({:<22}) [{:<8}] {:>6.1}% ({}/{}) fallback: {}\n",
                    desc.code,
                    desc.native_name,
                    desc.english_name,
                    kind,
                    rep.coverage_pct,
                    rep.translated_keys,
                    rep.total_reference_keys,
                    fb
                ));
            }
            Ok(out)
        }
        "audit" => {
            let mut as_json = false;
            let mut strict = false;
            let mut target_locale: Option<&str> = None;
            for arg in &sub_args[1..] {
                match arg.as_str() {
                    "--json" => as_json = true,
                    "--strict" => strict = true,
                    "-h" | "--help" => return Ok(i18n_usage().to_owned()),
                    other if !other.starts_with('-') && target_locale.is_none() => {
                        target_locale = Some(other);
                    }
                    other => {
                        return Err((2, format!("Unknown option '{other}'.\n{}", i18n_usage())));
                    }
                }
            }

            let reports = match target_locale {
                None | Some("all") => store
                    .available_locales()
                    .into_iter()
                    .map(|d| store.audit_locale(&d.code))
                    .collect::<Vec<_>>(),
                Some(code) => vec![store.audit_locale(code)],
            };

            let any_missing = reports.iter().any(|r| !r.missing_keys.is_empty());

            let rendered = if as_json {
                let val = if reports.len() == 1 && target_locale.is_some_and(|t| t != "all") {
                    serde_json::to_value(&reports[0])
                } else {
                    serde_json::to_value(&reports)
                }
                .map_err(|e| (1, format!("JSON serialization error: {e}\n")))?;
                let mut text = serde_json::to_string_pretty(&val)
                    .map_err(|e| (1, format!("JSON serialization error: {e}\n")))?;
                text.push('\n');
                text
            } else {
                let mut out = String::new();
                for rep in &reports {
                    out.push_str(&format!(
                        "Locale '{}': {:.2}% ({}/{} translated, {} missing, {} extra)\n",
                        rep.code,
                        rep.coverage_pct,
                        rep.translated_keys,
                        rep.total_reference_keys,
                        rep.missing_keys.len(),
                        rep.extra_keys.len()
                    ));
                    for miss in rep.missing_keys.iter().take(15) {
                        out.push_str(&format!("  MISSING: {miss}\n"));
                    }
                    if rep.missing_keys.len() > 15 {
                        out.push_str(&format!(
                            "  ... and {} more missing keys\n",
                            rep.missing_keys.len() - 15
                        ));
                    }
                    for extra in rep.extra_keys.iter().take(10) {
                        out.push_str(&format!("  EXTRA:   {extra}\n"));
                    }
                }
                out
            };

            if strict && any_missing {
                Err((1, rendered))
            } else {
                Ok(rendered)
            }
        }
        "export-template" => {
            let positional: Vec<&str> = sub_args[1..]
                .iter()
                .map(String::as_str)
                .filter(|a| !a.starts_with('-'))
                .collect();
            if sub_args[1..].iter().any(|a| a == "--help" || a == "-h") {
                return Ok(i18n_usage().to_owned());
            }
            if positional.len() < 2 {
                return Err((
                    2,
                    format!(
                        "Error: 'export-template' requires <code> and <out.json>.\n{}",
                        i18n_usage()
                    ),
                ));
            }
            let code = positional[0];
            let out_path = PathBuf::from(positional[1]);
            let native_name = positional.get(2).copied().unwrap_or("");
            let english_name = positional.get(3).copied().unwrap_or("");

            let json = store.export_locale_template_json(code, native_name, english_name);
            if let Some(parent) = out_path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent).map_err(|e| {
                        (
                            1,
                            format!("Failed creating parent directory {}: {e}\n", parent.display()),
                        )
                    })?;
                }
            }
            std::fs::write(&out_path, json.as_bytes()).map_err(|e| {
                (
                    1,
                    format!("Failed writing template to {}: {e}\n", out_path.display()),
                )
            })?;
            Ok(format!(
                "Exported locale template '{}' ({} reference keys) to {}\n",
                code,
                store.key_count(Language::English),
                out_path.display()
            ))
        }
        other => Err((
            2,
            format!("Unknown i18n subcommand '{other}'.\n{}", i18n_usage()),
        )),
    }
}

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if is_cli_or_headless_subcommand(args.get(1).map(String::as_str)) {
        attach_parent_console_preserving_pipes();
    }
    env_logger::init();

    if matches!(args.get(1).map(String::as_str), Some("--version" | "-V")) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(out, "SpektraLab-WinRust {}", env!("CARGO_PKG_VERSION"));
        let _ = out.flush();
        return Ok(());
    }

    if matches!(args.get(1).map(String::as_str), Some("--help" | "-h")) {
        let mut out = std::io::stdout().lock();
        let _ = writeln!(
            out,
            "SpektraLab-WinRust {}\nUsage:\n  \
             SpektraLab-WinRust                                              Launch Windows 11 Darkroom Studio GUI\n  \
             SpektraLab-WinRust --version                                    Print version\n  \
             SpektraLab-WinRust cli tools                                    List 16 agent automation tools\n  \
             SpektraLab-WinRust cli <tool> [json]                            Invoke agent tool over Named Pipe\n  \
             SpektraLab-WinRust mcp                                          Run stdio MCP JSON-RPC 2.0 server\n  \
             SpektraLab-WinRust i18n list [--json]                           List built-in & external locale packs\n  \
             SpektraLab-WinRust i18n audit [locale] [--json] [--strict]      Audit translation key coverage\n  \
             SpektraLab-WinRust i18n export-template <code> <out.json> [...] Export UTF-8 JSON locale template\n  \
             SpektraLab-WinRust --capture-screenshots <dir> [--lang <code>]  Capture 1440x900 DX12 studio screenshots",
            env!("CARGO_PKG_VERSION")
        );
        let _ = out.flush();
        return Ok(());
    }

    // Localization developer CLI (`SpektraLab-WinRust i18n list | audit | export-template`)
    if args.get(1).map(String::as_str) == Some("i18n") {
        let locator = AssetLocator::discover()?;
        let store =
            I18nStore::load_from_dir(&locator.spektralab_assets_dir().join("i18n"), Language::English)?;
        match run_i18n_cli(&store, &args[2..]) {
            Ok(output) => {
                let mut out = std::io::stdout().lock();
                let _ = out.write_all(output.as_bytes());
                let _ = out.flush();
                return Ok(());
            }
            Err((code, message)) => {
                let mut err = std::io::stderr().lock();
                let _ = err.write_all(message.as_bytes());
                let _ = err.flush();
                std::process::exit(code);
            }
        }
    }

    // Automated full-window `1440x900` DX12 Dark Studio screenshot capture mode
    // (runs through the real 81-band `SpkDarkroomEngine` + `SpkRawIoService` + `SpkGradingPipeline`)
    if let Some(pos) = args.iter().position(|a| a == "--capture-screenshots") {
        let out_dir = args
            .get(pos + 1)
            .map(PathBuf::from)
            .ok_or_else(|| {
                anyhow::anyhow!("Usage: SpektraLab-WinRust --capture-screenshots <output_dir> [--lang <locale_code>]")
            })?;
        let paths = capture_studio_screenshots(&out_dir)?;
        let mut out = std::io::stdout().lock();
        for p in paths {
            let _ = writeln!(out, "Captured {}", p.display());
        }
        let _ = out.flush();
        return Ok(());
    }

    // CLI mode (`SpektraLab-WinRust cli tools` or `SpektraLab-WinRust cli <tool> ['{...}']`)
    if args.get(1).map(String::as_str) == Some("cli") {
        let (exit_code, output) = AgentCli::run_with_client(&args[2..], &AgentPipeClient::default());
        if exit_code == 0 {
            let mut out = std::io::stdout().lock();
            let _ = out.write_all(output.as_bytes());
            let _ = out.flush();
            return Ok(());
        } else {
            let mut err = std::io::stderr().lock();
            let _ = err.write_all(output.as_bytes());
            let _ = err.flush();
            std::process::exit(exit_code);
        }
    }

    // MCP stdio JSON-RPC 2.0 server mode (`SpektraLab-WinRust mcp`)
    if args.get(1).map(String::as_str) == Some("mcp") {
        let stdin = std::io::stdin();
        let stdout = std::io::stdout();
        let code = McpServer::default().serve_stdio(stdin.lock(), stdout.lock());
        if code != 0 {
            std::process::exit(code);
        }
        return Ok(());
    }

    // Configure SPIR-V Vulkan primary + Direct3D 12 fallback & discrete GPU lock (`rank_adapter`)
    let backends = preferred_backends();
    let mut wgpu_config = egui_wgpu::WgpuConfiguration::default();
    wgpu_config.wgpu_setup = egui_wgpu::WgpuSetup::CreateNew(egui_wgpu::WgpuSetupCreateNew {
        instance_descriptor: default_instance_descriptor(backends),
        native_adapter_selector: Some(Arc::new(|adapters, _surface| {
            adapters
                .iter()
                .max_by_key(|a| rank_adapter(&a.get_info()))
                .cloned()
                .ok_or_else(|| "No Vulkan or Direct3D 12 GPU adapter available".to_owned())
        })),
        device_descriptor: Arc::new(|adapter| wgpu::DeviceDescriptor {
            label: Some("spektralab-winrust-studio-device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }),
        ..egui_wgpu::WgpuSetupCreateNew::without_display_handle()
    });

    let icon = image::load_from_memory(include_bytes!(
        "../../../assets/spektralab/icons/winrust.png"
    ))?
    .into_rgba8();
    let native_options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("SpektraLab-WinRust · Unofficial Windows port")
            .with_icon(egui::IconData {
                width: icon.width(),
                height: icon.height(),
                rgba: icon.into_raw(),
            })
            .with_inner_size([1440.0, 900.0])
            .with_min_inner_size([1180.0, 720.0]),
        wgpu_options: wgpu_config,
        ..Default::default()
    };

    eframe::run_native(
        "SpektraLab-WinRust",
        native_options,
        Box::new(move |cc| {
            configure_windows_fonts(&cc.egui_ctx);
            apply_studio_palette(&cc.egui_ctx, &StudioPalette::DARK);
            let shell = SpektraLabShell::bootstrap_production()?;
            apply_studio_palette(&cc.egui_ctx, &shell.palette);
            Ok(Box::new(shell))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_i18n_cli_list_audit_and_export_template() {
        assert!(is_cli_or_headless_subcommand(Some("i18n")));

        let loc = AssetLocator::discover().expect("discover assets");
        let tmp = std::env::temp_dir().join(format!(
            "spk_i18n_cli_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&tmp).expect("create temp dir");
        let store = I18nStore::load_with_external_dirs(
            &loc.spektralab_assets_dir().join("i18n"),
            &[tmp.as_path()],
            "en",
        )
        .expect("load store");

        let list_out = run_i18n_cli(&store, &["list".to_owned()]).expect("i18n list");
        assert!(list_out.contains("zh-Hans"));
        assert!(list_out.contains("zh-Hant"));
        assert!(list_out.contains("100.0%"));

        let list_json =
            run_i18n_cli(&store, &["list".to_owned(), "--json".to_owned()]).expect("i18n list --json");
        let parsed_list: serde_json::Value =
            serde_json::from_str(&list_json).expect("valid list json");
        assert!(parsed_list["locales"].as_array().unwrap().len() >= 4);

        let audit_zh = run_i18n_cli(
            &store,
            &["audit".to_owned(), "zh-Hans".to_owned(), "--strict".to_owned()],
        )
        .expect("audit zh-Hans --strict");
        assert!(audit_zh.contains("100.00%"));

        let audit_hant = run_i18n_cli(
            &store,
            &["audit".to_owned(), "zh-Hant".to_owned(), "--strict".to_owned()],
        )
        .expect("audit zh-Hant --strict");
        assert!(audit_hant.contains("100.00%"));

        let out_file = tmp.join("ko.json");
        let export_msg = run_i18n_cli(
            &store,
            &[
                "export-template".to_owned(),
                "ko".to_owned(),
                out_file.to_string_lossy().into_owned(),
                "한국어".to_owned(),
                "Korean".to_owned(),
            ],
        )
        .expect("export-template ko");
        assert!(export_msg.contains("Exported locale template 'ko'"));
        assert!(out_file.is_file());

        // Hot-reload external dir and verify `ko` appears in `i18n list` and fails `--strict` until translated
        assert_eq!(store.reload_external_packs().expect("reload"), 1);
        let list_after = run_i18n_cli(&store, &["list".to_owned()]).expect("list after reload");
        assert!(list_after.contains("ko"));
        assert!(list_after.contains("external"));

        let strict_ko = run_i18n_cli(
            &store,
            &["audit".to_owned(), "ko".to_owned(), "--strict".to_owned()],
        );
        assert!(strict_ko.is_err());
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
