//! Automated Offscreen Direct3D 12 `1440x900` Full-Window Studio Screenshot Engine
//! (`SpektraLab-WinRust.exe --capture-screenshots <output_dir>`):
//!
//! Renders crisp `1440x900` Dark Studio PNGs (`develop.png`, `edit.png`, `library.png`,
//! `light_table.png`, `export.png`) on the discrete Direct3D 12 GPU via `egui_wgpu::Renderer`
//! and `register_native_texture`, with our realistic photograph active on the GPU canvas!

use std::path::{Path, PathBuf};
use spk_contracts::gpu_types::GpuContext;
use spk_contracts::i18n::Language;
use spk_contracts::model::AdjustTool;

use crate::shell::{ActiveCover, SpektraLabShell};
use crate::toolbar::StudioMode;
use crate::{apply_studio_palette, configure_windows_fonts_for_locale_spec, to_color32};

pub const SCREENSHOT_WIDTH: u32 = 1440;
pub const SCREENSHOT_HEIGHT: u32 = 900;

fn parse_cli_screenshot_lang() -> Option<String> {
    if let Ok(env_lang) = std::env::var("SPEKTRALAB_WINRUST_SCREENSHOT_LANG").or_else(|_| std::env::var("SPEKTRALAB_SCREENSHOT_LANG")) {
        let t = env_lang.trim();
        if !t.is_empty() {
            return Some(t.to_owned());
        }
    }
    let args: Vec<String> = std::env::args().collect();
    if !args.iter().any(|a| a == "--capture-screenshots") {
        return None;
    }
    for (i, arg) in args.iter().enumerate() {
        if arg == "--lang" || arg == "--locale" {
            if let Some(val) = args.get(i + 1) {
                let t = val.trim();
                if !t.is_empty() && !t.starts_with("--") {
                    return Some(t.to_owned());
                }
            }
        } else if let Some(val) = arg.strip_prefix("--lang=").or_else(|| arg.strip_prefix("--locale=")) {
            let t = val.trim();
            if !t.is_empty() {
                return Some(t.to_owned());
            }
        }
    }
    None
}

fn apply_requested_locale(shell: &mut SpektraLabShell, ctx: &egui::Context, code: &str) {
    if !shell.i18n.set_locale_code(code) {
        shell.i18n.set_language(Language::English);
    }
    shell.settings_ui.locale_preference = code.to_owned();
    let desc = shell.i18n.active_locale_descriptor();
    crate::configure_windows_fonts_for_locale(ctx, &desc);
}

/// Captures `develop.png`, `edit.png`, `library.png`, `light_table.png`, and `export.png`
/// into `output_dir` at `1440x900` using offscreen Direct3D 12 `wgpu` + `egui_wgpu::Renderer`.
/// Also honors `--lang <locale_code>` when invoked via `SpektraLab-WinRust --capture-screenshots <dir> [--lang <code>]`.
pub fn capture_studio_screenshots(output_dir: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let cli_lang = parse_cli_screenshot_lang();
    capture_studio_screenshots_for_locale(output_dir, cli_lang.as_deref())
}

/// Captures the full `1440x900` Direct3D 12 Dark Studio screenshot suite in `locale_code`
/// (or default English + Chinese companions when `locale_code` is `None`).
/// When `locale_code` is `Some(code)`, renders the complete 12-view studio showcase in `code`!
pub fn capture_studio_screenshots_for_locale(
    output_dir: &Path,
    locale_code: Option<&str>,
) -> anyhow::Result<Vec<PathBuf>> {
    std::fs::create_dir_all(output_dir)?;

    let gpu = GpuContext::new_headless()
        .map_err(|e| anyhow::anyhow!("GPU context init for screenshots failed: {e}"))?;
    let device = &gpu.device;
    let queue = &gpu.queue;

    let mut renderer = egui_wgpu::Renderer::new(
        device,
        wgpu::TextureFormat::Rgba8Unorm,
        egui_wgpu::RendererOptions::PREDICTABLE,
    );

    // Offscreen 1440x900 render target (`Rgba8Unorm` gamma-space matching `egui_wgpu`)
    let target_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spektralab_screenshot_target"),
        size: wgpu::Extent3d {
            width: SCREENSHOT_WIDTH,
            height: SCREENSHOT_HEIGHT,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let target_view = target_tex.create_view(&wgpu::TextureViewDescriptor::default());

    let bytes_per_row = (SCREENSHOT_WIDTH * 4).div_ceil(256) * 256;
    let readback_buf = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spektralab_screenshot_readback"),
        size: (bytes_per_row * SCREENSHOT_HEIGHT) as u64,
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let ctx = egui::Context::default();
    configure_windows_fonts_for_locale_spec(&ctx, locale_code.unwrap_or("zh-Hans"), &[]);

    let mut shell = SpektraLabShell::bootstrap_production_temp()?;
    shell.set_adapter_info(gpu.adapter_info.clone());
    apply_studio_palette(&ctx, &shell.palette);

    let specs: Vec<(usize, &'static str, Option<&str>, bool)> = if let Some(code) = locale_code {
        vec![
            (0, "develop.png", Some(code), true),
            (7, "develop_format.png", Some(code), true),
            (1, "edit.png", Some(code), true),
            (2, "library.png", Some(code), true),
            (8, "library_facets.png", Some(code), true),
            (3, "light_table.png", Some(code), true),
            (9, "import.png", Some(code), true),
            (10, "export_file.png", Some(code), true),
            (4, "export_print.png", Some(code), true),
            (11, "history.png", Some(code), true),
            (12, "presets.png", Some(code), true),
            (13, "settings_general_i18n.png", Some(code), true),
        ]
    } else {
        vec![
            (0, "develop.png", Some("en"), true),
            (1, "edit.png", Some("en"), true),
            (2, "library.png", Some("en"), true),
            (3, "light_table.png", Some("en"), true),
            (4, "export.png", Some("en"), true),
            (5, "develop_zh.png", Some("zh-Hans"), false),
            (6, "export_zh.png", Some("zh-Hans"), false),
        ]
    };

    let mut written_paths = Vec::with_capacity(specs.len());

    for (idx, filename, shot_locale, push_canonical) in specs {
        if let Some(code) = shot_locale {
            apply_requested_locale(&mut shell, &ctx, code);
        }
        // Configure each view state cleanly so every signature panel is showcased crisply
        match idx {
            0 | 5 => {
                // `develop.png` & `develop_zh.png`: Develop mode (`Film & Paper` + Histogram + Layers + 2D Film Grid + Decode)
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.crop_active = false;
                shell.full_grid = false;
                shell.left_sidebar_open = true;
                shell.right_browser_open = false;
                shell.layers_open = true;
                shell.develop_ui.step = crate::views::develop::DevelopStep::FilmAndPaper;
                shell.develop_ui.film_open = true;
                shell.develop_ui.paper_open = false;
                shell.develop_ui.decode_open = true;
                shell.develop_ui.enlarger_open = true;
                if idx == 5 {
                    let id = shell.active_image_id();
                    if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                        ed.adjustments = Default::default();
                    }
                    shell.mark_dirty();
                }
            }
            7 => {
                // `develop_format.png`: Develop › Format (`Film Edge` + `Date Back` + `Effects` + `Light Leak`)
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Develop;
                shell.crop_active = false;
                shell.full_grid = false;
                shell.left_sidebar_open = true;
                shell.right_browser_open = false;
                shell.layers_open = false;
                shell.develop_ui.step = crate::views::develop::DevelopStep::Format;
                shell.develop_ui.effects_advanced_open = true;
                let id = shell.active_image_id();
                if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                    ed.film_edge.active = true;
                    ed.date_back.active = true;
                    ed.date_back.style = "lcd".into();
                    ed.date_back.text = "26 12  7".into();
                    ed.leak.kind = "band".into();
                }
                shell.mark_dirty();
            }
            1 => {
                // `edit.png`: Edit mode showcasing Colour Wheels (`136px` 3-tile + warped wheel) + HSL + full Curve!
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Edit;
                shell.full_grid = false;
                shell.left_sidebar_open = true;
                shell.layers_open = false;
                shell.edit_ui.layout.presets_open = true;
                shell.edit_ui.layout.open.clear();
                shell.edit_ui.layout.open.insert(AdjustTool::Wheels);
                shell.edit_ui.layout.open.insert(AdjustTool::Hsl);
                shell.edit_ui.layout.open.insert(AdjustTool::Curve);
                shell.edit_ui.layout.order = AdjustTool::order_from(&[
                    AdjustTool::Brightness,
                    AdjustTool::Wheels,
                    AdjustTool::Hsl,
                    AdjustTool::Curve,
                ]);
                let id = shell.active_image_id();
                if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                    ed.adjustments.wheels.highlights.hue_deg = 38.0;
                    ed.adjustments.wheels.highlights.saturation = 32.0;
                    ed.adjustments.wheels.shadows.hue_deg = 215.0;
                    ed.adjustments.wheels.shadows.saturation = 24.0;
                    ed.adjustments.curve.point[0].points = vec![
                        spk_contracts::model::CurvePoint { x: 0.0, y: 0.0 },
                        spk_contracts::model::CurvePoint { x: 0.25, y: 0.20 },
                        spk_contracts::model::CurvePoint { x: 0.75, y: 0.83 },
                        spk_contracts::model::CurvePoint { x: 1.0, y: 1.0 },
                    ];
                }
                shell.mark_dirty();
            }
            2 => {
                // `library.png`: Library mode with 3-tab Navigator (`.spkcatalog`, `Capture One` source) + Square-Cell Grid
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Library;
                shell.lib_tab = crate::views::library::LibraryNavTab::Library;
                shell.full_grid = false;
                shell.left_sidebar_open = true;
                shell.browser_cell_size = 168.0;
            }
            8 => {
                // `library_facets.png`: Library › Filters (`MacFacets` leave-one-out count badges)
                shell.active_cover = ActiveCover::None;
                shell.mode = StudioMode::Library;
                shell.lib_tab = crate::views::library::LibraryNavTab::Filters;
                shell.full_grid = false;
                shell.left_sidebar_open = true;
                shell.browser_cell_size = 168.0;
            }
            3 => {
                // `light_table.png`: Physical mm A4 Light Table with 6 sprocketed strips/slides + 3x Optical Loupe + Right Rail
                shell.light_table_ui.ensure_populated(&shell.records);
                shell.light_table_ui.loupe_active = true;
                shell.light_table_ui.rail_open = true;
                shell.active_cover = ActiveCover::LightTable;
            }
            9 => {
                // `import.png`: Full-window Import workflow
                shell.active_cover = ActiveCover::Import;
            }
            10 => {
                // `export_file.png`: Full-window File Export workflow
                shell.export_ui.mode = crate::views::export::ExportModeTab::File;
                shell.active_cover = ActiveCover::Export;
            }
            4 | 6 => {
                // `export.png` / `export_print.png`: Export screen showcasing Print Layout fine-art white sheet + guides & margins!
                if idx == 6 {
                    shell.export_ui.mode = crate::views::export::ExportModeTab::File;
                } else {
                    shell.export_ui.mode = crate::views::export::ExportModeTab::PrintLayout;
                    shell.export_ui.print_layout.border_mm = 6.0;
                    shell.export_ui.show_print_guides = true;
                }
                shell.active_cover = ActiveCover::Export;
            }
            11 => {
                // `history.png`: Edit History modal with localized steps & parameter diffs
                let id = shell.active_image_id();
                if shell.timelines.get(&id).map(|t| t.entries.len()).unwrap_or(0) < 3 {
                    if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                        ed.exposure_compensation_ev = 0.65;
                        ed.film_edge.active = true;
                    }
                    shell.record_history_step("Film Exposure +0.65 EV", "Develop");
                    if let Some(ed) = shell.edits_by_id.get_mut(&id) {
                        ed.adjustments.contrast = 18.0;
                        ed.adjustments.vibrance = 14.0;
                    }
                    shell.record_history_step("Contrast & Vibrance Grade", "Edit");
                }
                shell.active_cover = ActiveCover::History;
            }
            12 => {
                // `presets.png`: Copy Settings & Presets modal (all 19 groups)
                shell.clipboard_ui.tab = crate::views::presets::PresetSheetTab::CopySettings;
                shell.active_cover = ActiveCover::PresetsAndLuts;
            }
            _ => {
                // `settings_general_i18n.png`: 8-tab Settings › General showcasing Multi-Language Studio card
                shell.settings_ui.tab = crate::views::settings::SettingsTab::General;
                shell.active_cover = ActiveCover::Settings;
            }
        }

        // Upload native `wgpu::Texture` into `egui_wgpu::Renderer` via `register_native_texture`!
        shell.ensure_thumbnails(&ctx);
        shell.ensure_canvas_evaluated(&ctx, Some((device, queue, &mut renderer)));

        let screen_desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [SCREENSHOT_WIDTH, SCREENSHOT_HEIGHT],
            pixels_per_point: 1.0,
        };

        // Run 2 UI passes per screen so `egui` panel sizing & multi-pass layout settle completely!
        let mut final_prims = Vec::new();
        let mut deferred_free = Vec::new();
        for pass in 0..2 {
            shell.ensure_canvas_evaluated(&ctx, Some((device, queue, &mut renderer)));
            let raw_input = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(SCREENSHOT_WIDTH as f32, SCREENSHOT_HEIGHT as f32),
                )),
                ..Default::default()
            };
            let mut full_output = ctx.run_ui(raw_input, |ui| {
                shell.render_studio_ui(ui, None);
            });

            for (tid, deltas) in &full_output.textures_delta.set {
                for delta in deltas {
                    renderer.update_texture(device, queue, *tid, delta);
                }
            }
            if pass == 1 {
                final_prims = ctx.tessellate(full_output.shapes, full_output.pixels_per_point);
                deferred_free.extend(full_output.textures_delta.free.iter().copied());
            } else {
                for tid in &full_output.textures_delta.free {
                    renderer.free_texture(tid);
                }
            }
            full_output.textures_delta.clear();
        }

        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spektralab_screenshot_enc"),
        });
        let user_cmds = renderer.update_buffers(
            device,
            queue,
            &mut encoder,
            &final_prims,
            &screen_desc,
        );

        let bg_c = to_color32(shell.palette.background);
        {
            let rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spektralab_screenshot_rpass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &target_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: (bg_c.r() as f64) / 255.0,
                            g: (bg_c.g() as f64) / 255.0,
                            b: (bg_c.b() as f64) / 255.0,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            let mut static_pass = rpass.forget_lifetime();
            renderer.render(&mut static_pass, &final_prims, &screen_desc);
        }
        for tid in deferred_free {
            renderer.free_texture(&tid);
        }

        encoder.copy_texture_to_buffer(
            wgpu::TexelCopyTextureInfo {
                texture: &target_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyBufferInfo {
                buffer: &readback_buf,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: Some(SCREENSHOT_HEIGHT),
                },
            },
            wgpu::Extent3d {
                width: SCREENSHOT_WIDTH,
                height: SCREENSHOT_HEIGHT,
                depth_or_array_layers: 1,
            },
        );

        let mut all_cmds = user_cmds;
        all_cmds.push(encoder.finish());
        queue.submit(all_cmds);

        let slice = readback_buf.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        let _ = device.poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        });
        rx.recv()??;

        let mapped = slice.get_mapped_range()?;
        let mut rgba = Vec::with_capacity((SCREENSHOT_WIDTH * SCREENSHOT_HEIGHT * 4) as usize);
        for row in 0..SCREENSHOT_HEIGHT {
            let start = (row * bytes_per_row) as usize;
            let end = start + (SCREENSHOT_WIDTH * 4) as usize;
            rgba.extend_from_slice(&mapped[start..end]);
        }
        drop(mapped);
        readback_buf.unmap();

        let out_file = output_dir.join(filename);
        image::save_buffer(
            &out_file,
            &rgba,
            SCREENSHOT_WIDTH,
            SCREENSHOT_HEIGHT,
            image::ColorType::Rgba8,
        )?;
        if push_canonical {
            written_paths.push(out_file);
        }
    }

    shell.i18n.set_language(Language::English);
    shell.gpu_session.release(shell.engine.as_ref());
    Ok(written_paths)
}
