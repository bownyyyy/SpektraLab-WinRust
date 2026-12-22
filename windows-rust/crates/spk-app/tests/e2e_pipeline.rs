//! End-to-End Production Integration Test on Direct3D 12 (`Phase 3` verification):
//! Exercises all 6 workspace crates together on real GPU hardware:
//! 1. Synthetic 16-bit PNG photograph on disk -> `SpkStorageService` `.spkcatalog` + import
//! 2. `SpkRawIoService::decode_to_gpu` -> `SpkGradingPipeline::render_pre_film_passes` (Poisson repair + crop quad)
//! 3. `SpkDarkroomEngine` (`kodak_portra_400` -> `kodak_portra_endura` + 135 Film Edge + LCD Date Back + cached `reprint`)
//! 4. `SpkRawIoService::apply_output_transform` + `GamutProof` -> `SpkGradingPipeline::render_layer2_viewport` (local radial mask + S-curve)
//! 5. `SpkRawIoService::export_frame` (`RenderTier::Full`) producing:
//!    - 16-bit `TIFF · ProPhoto` (`.tif` with embedded ICC)
//!    - UltraHDR `JPEG · Display P3` (ISO 21496-1 `flags = 0x40` + Adobe `hdrgm` + Apple MPF gain map)
//!    - 13-paper `Print Layout` (`A4` 300 PPI fine-art sheet with `5 mm` white inner border)
//! 6. Live Windows Named-Pipe `AgentServer` <-> `AgentCli` & `McpServer` JSON-RPC 2.0 roundtrip + SQLite history!

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use image::{ImageBuffer, Rgba};
use serde_json::{json, Value};
use uuid::Uuid;

use spk_app::SpektraLabShell;
use spk_contracts::gpu_types::GpuContext;
use spk_contracts::model::{
    CurvePoint, ExportFormat, ExportRecipe, FrameEdit, MaskCombineOp, MaskGeometry, MaskLayer,
    MaskMadeOn, MaskPart, MaskStage, PrintLayout, PrintPaper, PrintPlacement, RadialGradientMask,
    RepairItem, RepairKind,
};
use spk_contracts::traits::{ColorSpaceTarget, StorageService};
use spk_io::read_ultrahdr_jpeg;
use spk_storage::agent_pipe::{AgentCli, AgentDispatcher, AgentPipeClient, AgentServer, McpServer};
use spk_storage::catalog_db::ImportMode;

struct E2ETempDir(PathBuf);

impl E2ETempDir {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!("spklab_e2e_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&p).expect("create e2e temp dir");
        Self(p)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for E2ETempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn full_production_dx12_darkroom_export_and_named_pipe_mcp_roundtrip() {
    let tmp = E2ETempDir::new();
    let storage_dir = tmp.path().join("appdata");
    let photos_dir = tmp.path().join("photos");
    let export_dir = tmp.path().join("exports");
    std::fs::create_dir_all(&photos_dir).expect("create photos_dir");
    std::fs::create_dir_all(&export_dir).expect("create export_dir");

    // 1. Write a synthetic 16-bit RGBA PNG photograph (`320x240`) with smooth sky gradient + warm highlights
    let src_path = photos_dir.join("_DSC9001.png");
    let mut img16: ImageBuffer<Rgba<u16>, Vec<u16>> = ImageBuffer::new(320, 240);
    for y in 0..240u32 {
        let vf = (y as f32) / 239.0;
        for x in 0..320u32 {
            let uf = (x as f32) / 319.0;
            let sun = (((uf - 0.72).powi(2) + (vf - 0.28).powi(2)) * -35.0).exp();
            let r = ((0.18 + 0.55 * vf + 0.65 * sun).clamp(0.0, 1.0) * 65535.0) as u16;
            let g = ((0.24 + 0.42 * (1.0 - 0.3 * vf) + 0.52 * sun).clamp(0.0, 1.0) * 65535.0) as u16;
            let b = ((0.48 * (1.0 - vf) + 0.16 + 0.30 * sun).clamp(0.0, 1.0) * 65535.0) as u16;
            img16.put_pixel(x, y, Rgba([r, g, b, 65535]));
        }
    }
    img16.save(&src_path).expect("save 16-bit source PNG");

    // 2. Bootstrap full production `SpektraLabShell` (all 5 `Spk*` crates!)
    let mut shell = SpektraLabShell::bootstrap_production_in(&storage_dir, false)
        .expect("bootstrap_production_in succeeds");
    let stor = shell.concrete_storage.clone().expect("concrete SpkStorageService");

    // Create a `.spkcatalog` and import `_DSC9001.png`
    let cat_summary = stor
        .create_catalog("E2EStudio", tmp.path())
        .expect("create .spkcatalog");
    let (imp_report, _) = stor
        .import_into_source(
            &cat_summary.id,
            std::slice::from_ref(&src_path),
            Some(ImportMode::Reference),
            true,
        )
        .expect("import 16-bit PNG into catalog");
    assert_eq!(imp_report.added, 1);

    let imgs = stor
        .query_images(Some(&cat_summary.id), None, &Default::default(), 0, 50)
        .expect("query_images");
    assert_eq!(imgs.len(), 1);
    let img_rec = &imgs[0];

    // 3. Configure rich Darkroom + Pre-Film Repair + Film Edge + Date Back + HDR + Layer 2 Local Mask
    let mut edit = FrameEdit::default();
    edit.film_stock = "kodak_portra_400".to_owned();
    edit.print_stock = "kodak_portra_endura".to_owned();
    edit.exposure_compensation_ev = 0.25;
    edit.film_edge.active = true;
    edit.film_edge.format = "135".to_owned();
    edit.film_edge.mode = "strip".to_owned();
    edit.date_back.active = true;
    edit.date_back.style = "lcd".to_owned();
    edit.date_back.text = "26 12  6".to_owned();
    edit.hdr.enable_hdr = true;
    edit.hdr.peak_stops = 2.0;
    edit.adjustments.exposure = 0.15;
    edit.adjustments.contrast = 10.0;
    edit.adjustments.vibrance = 14.0;
    edit.adjustments.curve.point[0].points = vec![
        CurvePoint { x: 0.0, y: 0.0 },
        CurvePoint { x: 0.25, y: 0.21 },
        CurvePoint { x: 0.75, y: 0.81 },
        CurvePoint { x: 1.0, y: 1.0 },
    ];
    edit.repairs.push(RepairItem {
        id: Uuid::new_v4(),
        enabled: true,
        sensitivity: 50.0,
        kind: RepairKind::Dust {
            center: [0.35, 0.35],
            radius: 0.012,
            source_offset: [0.04, 0.0],
        },
    });
    let mut mask_deltas = spk_contracts::model::Layer2Params::default();
    mask_deltas.exposure = 0.35;
    edit.masks.push(MaskLayer {
        id: Uuid::new_v4(),
        name: "Sun Glow".to_owned(),
        stage: MaskStage::Finished,
        enabled: true,
        inverted: false,
        opacity: 0.85,
        feather: 0.05,
        made_on: MaskMadeOn::default(),
        parts: vec![MaskPart {
            id: Uuid::new_v4(),
            op: MaskCombineOp::Add,
            inverted: false,
            enabled: true,
            geometry: MaskGeometry::Radial(RadialGradientMask {
                center: [0.72, 0.28],
                radius_x: 0.25,
                radius_y: 0.25,
                angle_deg: 0.0,
                feather: 0.5,
                invert: false,
            }),
        }],
        scene_exposure_ev: 0.0,
        scene_temperature: 0.0,
        scene_tint: 0.0,
        finished_adjustments: mask_deltas,
    });

    stor.save_frame_edit(&img_rec.id, &edit, "Initial Portra Grade", "user")
        .expect("save_frame_edit");

    // 4. Execute Direct3D 12 Viewport Pipeline (`SHOOT+PRINT` cold render -> `PRINT` reprint -> `Layer 2` scrub)
    let gpu = GpuContext::new_headless().expect("Direct3D 12 GPU context");
    assert!(
        gpu.adapter_info.name.contains("RTX") || gpu.adapter_info.backend == wgpu::Backend::Dx12,
        "Expected DX12 discrete adapter, got {:?}",
        gpu.adapter_info
    );

    let (after_cold, before_cold, ev_cold) = shell
        .gpu_session
        .evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            Some(gpu.adapter_info.clone()),
            &img_rec.id,
            &img_rec.path,
            &[],
            320,
            240,
            &edit,
            Some(0),
            None,
            ColorSpaceTarget::DisplayP3,
            1600,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("DX12 cold viewport evaluation");

    assert!(after_cold.width >= 320 && after_cold.height >= 240);
    assert_eq!(before_cold.width, 320);
    let luma_total: u64 = ev_cold.histogram_256x4[768..1024]
        .iter()
        .map(|&v| v as u64)
        .sum();
    assert!(luma_total > 0, "GPU histogram must contain samples");
    assert_eq!(ev_cold.latitude.bins_256.len(), 256);

    // 4b. `PRINT`-only delta (`enlarger.y_filter_shift`) -> reuses cached negative via `reprint`!
    edit.enlarger.y_filter_shift = 0.18;
    let t_reprint = Instant::now();
    let (_, _, _) = shell
        .gpu_session
        .evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            None,
            &img_rec.id,
            &img_rec.path,
            &[],
            320,
            240,
            &edit,
            None,
            None,
            ColorSpaceTarget::DisplayP3,
            1600,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("DX12 cached reprint");
    let reprint_ms = t_reprint.elapsed().as_secs_f64() * 1000.0;
    assert!(reprint_ms < 250.0, "reprint unexpectedly slow: {reprint_ms:.2} ms");

    // 4c. Layer 2 (`Edit`)-only delta (`adjustments.saturation`) -> skips Layer 1 completely!
    edit.adjustments.saturation = 22.0;
    let t_l2 = Instant::now();
    let (_, _, _) = shell
        .gpu_session
        .evaluate_viewport_on_gpu(
            &gpu.device,
            &gpu.queue,
            None,
            &img_rec.id,
            &img_rec.path,
            &[],
            320,
            240,
            &edit,
            None,
            None,
            ColorSpaceTarget::SRgb, // Also exercise `GamutProof` soft-proofing!
            1600,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.detector.as_ref(),
            shell.concrete_io.as_deref(),
            shell.concrete_grading.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("DX12 Layer 2 + GamutProof scrub");
    let l2_ms = t_l2.elapsed().as_secs_f64() * 1000.0;
    assert!(l2_ms < 100.0, "Layer 2 scrub unexpectedly slow: {l2_ms:.2} ms");

    // 5. Full-Resolution Atomic Exports (`TIFF 16-bit · ProPhoto`, UltraHDR `JPEG · Display P3`, and `Print Layout` A4)
    let built_in = ExportRecipe::built_in();

    // 5a. 16-bit TIFF · ProPhoto (`5B1D0003-...`)
    let tiff_out = shell
        .gpu_session
        .export_full_on_gpu(
            &img_rec.path,
            "_DSC9001",
            &[],
            320,
            240,
            &edit,
            &built_in[3],
            None,
            &export_dir,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.concrete_io.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("16-bit TIFF ProPhoto export");
    assert!(tiff_out.written_path.is_file());
    assert_eq!(tiff_out.written_path.extension().unwrap(), "tif");
    assert!(tiff_out.bytes > 100_000);

    // 5b. UltraHDR JPEG · Display P3 (`5B1D0001-...` with `hdr.enable_hdr = true`)
    let jpg_out = shell
        .gpu_session
        .export_full_on_gpu(
            &img_rec.path,
            "_DSC9001",
            &[],
            320,
            240,
            &edit,
            &built_in[1],
            None,
            &export_dir,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.concrete_io.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("UltraHDR JPEG Display P3 export");
    assert!(jpg_out.written_path.is_file());
    let jpg_bytes = std::fs::read(&jpg_out.written_path).expect("read UltraHDR JPEG");
    let uhdr = read_ultrahdr_jpeg(&jpg_bytes).expect("parse UltraHDR MPF + hdrgm + ISO 21496-1");
    assert!(uhdr.is_consistent());
    assert_eq!(uhdr.iso_21496_flags, Some(0x40));

    // 5c. 13-Paper `Print Layout` (`A4`, `border_mm = 5.0`, `Fit`, 150 PPI for fast test)
    let mut sheet_recipe = built_in[0].clone();
    sheet_recipe.format = ExportFormat::JPEG;
    let layout = PrintLayout {
        paper: PrintPaper::A4,
        border_mm: 5.0,
        placement: PrintPlacement::Fit,
        ppi: 150,
        ..PrintLayout::default()
    };
    let print_dir = export_dir.join("sheets");
    let sheet_out = shell
        .gpu_session
        .export_full_on_gpu(
            &img_rec.path,
            "_DSC9001",
            &[],
            320,
            240,
            &edit,
            &sheet_recipe,
            Some(layout),
            &print_dir,
            false,
            shell.engine.as_ref(),
            shell.io.as_ref(),
            shell.grading.as_ref(),
            shell.concrete_io.as_deref(),
            Some(&shell.overscan_catalog),
        )
        .expect("Print Layout A4 sheet export");
    assert!(sheet_out.written_path.is_file());
    assert!(sheet_out.width > sheet_out.height, "Auto orientation turns A4 landscape");

    // 6. Live Windows Named-Pipe `AgentServer` <-> `AgentCli` & `McpServer` Roundtrip
    let pipe_name = format!(r"\\.\pipe\SpektraLab-WinRust-E2E-{}", Uuid::new_v4());
    let dispatcher = Arc::new(AgentDispatcher::new(stor.clone(), false));
    let server =
        AgentServer::start_with_dispatcher(&pipe_name, dispatcher.clone()).expect("start AgentServer");
    let client = AgentPipeClient::new(&pipe_name);

    // Refused with exit code 2 while `allow_agent_access == false`
    let (code_off, _) = AgentCli::run_with_client(&["list_sources".to_owned()], &client);
    assert_eq!(code_off, 2);

    // Enable gate and run CLI + MCP JSON-RPC 2.0 end-to-end
    dispatcher.set_allow_agent_access(true);
    let (code_on, list_out) = AgentCli::run_with_client(&["list_sources".to_owned()], &client);
    assert_eq!(code_on, 0);
    let parsed_sources: Value = serde_json::from_str(&list_out).expect("CLI JSON");
    assert_eq!(parsed_sources["ok"], json!(true));

    let composite_id = format!("{}/{}", cat_summary.id, img_rec.id);
    let mcp = McpServer::new(client.clone());
    let mcp_input = format!(
        "{}\n{}\n{}\n{}\n",
        json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": { "protocolVersion": "2025-06-18" } }),
        json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
        json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {} }),
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "set_develop",
                "arguments": {
                    "image": composite_id,
                    "film": "cinestill_800t",
                    "film_exposure_ev": 0.75
                }
            }
        }),
    );
    let mut mcp_output = Vec::new();
    assert_eq!(
        mcp.serve_stdio(Cursor::new(mcp_input.into_bytes()), &mut mcp_output),
        0
    );
    let reply_lines: Vec<Value> = String::from_utf8(mcp_output)
        .unwrap()
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(reply_lines.len(), 3, "notifications/initialized emits no reply");
    assert_eq!(
        reply_lines[1]["result"]["tools"].as_array().unwrap().len(),
        16
    );
    assert_eq!(reply_lines[2]["result"]["isError"], json!(false));

    // Confirm history recorded both user and agent edits in SQLite, and snapshot diff resolves parameter delta
    let hist = stor.list_history(&img_rec.id).expect("list_history");
    assert!(hist.len() >= 2);
    assert_eq!(hist.last().unwrap().origin, "agent");
    let step_diff = spk_app::views::history::summarize_history_step_diff(
        Some(&hist[0].edit_json),
        &hist.last().unwrap().edit_json,
    );
    assert!(
        step_diff
            .iter()
            .any(|(k, _, after)| k.contains("Film Stock") && after.contains("cinestill_800t")),
        "History snapshot diff must detect agent film_stock update: {step_diff:?}"
    );

    server.stop();
    shell.gpu_session.release(shell.engine.as_ref());
}
