//! `ZeroCopyGpuCanvas` (`DevelopCanvas.swift`, `CanvasZoom.swift`):
//! - Registers `wgpu::Texture` directly via `egui_wgpu::Renderer::register_native_texture`
//!   (`update_egui_texture_from_wgpu_texture` on updates) for zero-copy `Rgba16Float` GPU presentation,
//!   with automatic `egui::TextureHandle` fallback for pure-CPU headless unit tests.
//! - Cursor-anchored wheel zoom (`exp(dy * 0.006)`), soft pan boundary clamping & Fit-mode damping,
//!   true `1:1` (`100%`) native pixel zoom toggle, Middle-Mouse / `Space`+Drag pan, Drag-and-Drop banner.
//! - Live `edit.print_crop` (Finished Picture crop, aspect, flip, quarter-turns & rotation) UV mapping
//!   directly on the zero-copy GPU quad when `crop_active == false`.
//! - **`Y` Split-Wipe Compare**: UV-clipped Before (`Original`) left mesh + After (`Developed`)
//!   right mesh with sculpted opposing-arrow grip handle, plus full-frame `Original` quick-view.
//! - **`M` / `Alt+M`** Rubylith & Mask-Alone overlays + live Brush/Eraser stroke trail & dual-circle
//!   dashed feather cursor.
//! - Full 8-handle (`4` sculpted L-corners + `4` edge bars, aspect-lock aware) + outside-arc rotation
//!   Capture One Crop overlay, transparent `3×` UV-magnified Keystone guide loupe, full Radial
//!   gradient perimeter/feather handles, Dust clone-source drag handles, and live WB Eyedropper loupe.

use std::path::PathBuf;
use std::sync::Arc;
use egui::{
    epaint::Vertex, Align2, Color32, Context, CornerRadius, CursorIcon, FontFamily, FontId, Mesh,
    Pos2, Rect, Sense, Shape, Stroke, TextureHandle, TextureId, TextureOptions, Ui, Vec2,
};
use uuid::Uuid;

use spk_contracts::gpu_types::GpuImageHandle;
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{
    BrushStroke, CropState, FrameEdit, MaskCombineOp, MaskGeometry, MaskPart, PerspectiveKeystone,
    RepairItem, RepairKind, WatermarkAnchor, WatermarkFill,
};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::views::crop::{
    solve_keystone_from_guides, CropTargetStage, CropUiState, KeystoneGuideMode,
};
use crate::widgets::layers_panel::{ActiveCanvasTool, MaskToolSettings, SelectedLayerRow};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum MaskOverlayMode {
    #[default]
    Off,
    Rubylith,
    MaskAlone,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CropDragMode {
    Move,
    TopLeft,
    TopRight,
    BottomRight,
    BottomLeft,
    Top,
    Bottom,
    Left,
    Right,
    Rotate,
}

/// Manages native `wgpu::Texture` + `egui_wgpu::Renderer::register_native_texture` bindings
/// (and headless CPU fallback handles when no `wgpu` `RenderState` is attached).
pub struct GpuCanvasTextures {
    wgpu_after_handle: Option<(GpuImageHandle, TextureId)>,
    wgpu_before_handle: Option<(GpuImageHandle, TextureId)>,
    wgpu_after_tex: Option<(wgpu::Texture, u32, u32, TextureId)>,
    wgpu_before_tex: Option<(wgpu::Texture, u32, u32, TextureId)>,
    cpu_after: Option<TextureHandle>,
    cpu_before: Option<TextureHandle>,
    overlay_tex: Option<TextureHandle>,
    pub last_size: [u32; 2],
}

impl Default for GpuCanvasTextures {
    fn default() -> Self {
        Self {
            wgpu_after_handle: None,
            wgpu_before_handle: None,
            wgpu_after_tex: None,
            wgpu_before_tex: None,
            cpu_after: None,
            cpu_before: None,
            overlay_tex: None,
            last_size: [0, 0],
        }
    }
}

impl GpuCanvasTextures {
    /// Returns `true` when zero-copy `Rgba16Float` `GpuImageHandle` planes are actively bound.
    #[inline]
    pub fn is_zero_copy_gpu(&self) -> bool {
        self.wgpu_after_handle.is_some()
    }

    /// Registers GPU-resident `Rgba16Float` `GpuImageHandle` planes zero-copy into `egui_wgpu::Renderer`
    /// via `register_native_texture` / `update_egui_texture_from_wgpu_texture` with zero CPU readback!
    pub fn bind_native_gpu_handles(
        &mut self,
        device: &wgpu::Device,
        renderer: &mut egui_wgpu::Renderer,
        after: &GpuImageHandle,
        before: &GpuImageHandle,
    ) {
        self.last_size = [after.width, after.height];
        Self::bind_single_gpu_handle(&mut self.wgpu_after_handle, device, renderer, after);
        Self::bind_single_gpu_handle(&mut self.wgpu_before_handle, device, renderer, before);
    }

    fn bind_single_gpu_handle(
        slot: &mut Option<(GpuImageHandle, TextureId)>,
        device: &wgpu::Device,
        renderer: &mut egui_wgpu::Renderer,
        handle: &GpuImageHandle,
    ) {
        let tid = if let Some((prev, existing_tid)) = slot.take() {
            if Arc::ptr_eq(&prev.view, &handle.view) {
                existing_tid
            } else {
                renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &handle.view,
                    wgpu::FilterMode::Linear,
                    existing_tid,
                );
                existing_tid
            }
        } else {
            renderer.register_native_texture(device, &handle.view, wgpu::FilterMode::Linear)
        };
        *slot = Some((handle.clone(), tid));
    }

    /// Uploads/updates `after_rgba8` & `before_rgba8` into native `wgpu::Texture`s registered via
    /// `egui_wgpu::Renderer::register_native_texture` whenever a `wgpu` device+renderer is active!
    pub fn upload_frame(
        &mut self,
        ctx: &Context,
        wgpu_target: Option<(&wgpu::Device, &wgpu::Queue, &mut egui_wgpu::Renderer)>,
        width: u32,
        height: u32,
        after_rgba8: &[u8],
        before_rgba8: &[u8],
    ) {
        self.wgpu_after_handle = None;
        self.wgpu_before_handle = None;
        self.last_size = [width, height];

        if let Some((device, queue, renderer)) = wgpu_target {
            Self::upload_single_wgpu(
                &mut self.wgpu_after_tex,
                device,
                queue,
                renderer,
                "spk_canvas_after",
                width,
                height,
                after_rgba8,
            );
            Self::upload_single_wgpu(
                &mut self.wgpu_before_tex,
                device,
                queue,
                renderer,
                "spk_canvas_before",
                width,
                height,
                before_rgba8,
            );
        } else {
            let img_after = egui::ColorImage::from_rgba_unmultiplied(
                [width as usize, height as usize],
                after_rgba8,
            );
            match &mut self.cpu_after {
                Some(h) => h.set(img_after, TextureOptions::LINEAR),
                None => {
                    self.cpu_after = Some(ctx.load_texture(
                        "spk_cpu_after",
                        img_after,
                        TextureOptions::LINEAR,
                    ));
                }
            }

            let img_before = egui::ColorImage::from_rgba_unmultiplied(
                [width as usize, height as usize],
                before_rgba8,
            );
            match &mut self.cpu_before {
                Some(h) => h.set(img_before, TextureOptions::LINEAR),
                None => {
                    self.cpu_before = Some(ctx.load_texture(
                        "spk_cpu_before",
                        img_before,
                        TextureOptions::LINEAR,
                    ));
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload_single_wgpu(
        slot: &mut Option<(wgpu::Texture, u32, u32, TextureId)>,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        renderer: &mut egui_wgpu::Renderer,
        label: &str,
        width: u32,
        height: u32,
        rgba8: &[u8],
    ) {
        let extent = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        let recreate = slot
            .as_ref()
            .is_none_or(|(_, w, h, _)| *w != width || *h != height);

        if recreate {
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: extent,
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba8Unorm,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            let tid = if let Some((_, _, _, existing_id)) = slot.take() {
                renderer.update_egui_texture_from_wgpu_texture(
                    device,
                    &view,
                    wgpu::FilterMode::Linear,
                    existing_id,
                );
                existing_id
            } else {
                renderer.register_native_texture(device, &view, wgpu::FilterMode::Linear)
            };
            *slot = Some((tex, width, height, tid));
        }

        if let Some((tex, _, _, _)) = slot.as_ref() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                rgba8,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * width),
                    rows_per_image: Some(height),
                },
                extent,
            );
        }
    }

    pub fn update_mask_overlay(
        &mut self,
        ctx: &Context,
        width: u32,
        height: u32,
        mask_u8: &[u8],
        mode: MaskOverlayMode,
    ) {
        if mode == MaskOverlayMode::Off || mask_u8.len() < (width * height) as usize {
            return;
        }
        let mut rgba = vec![0u8; (width * height * 4) as usize];
        for (i, &m) in mask_u8.iter().take((width * height) as usize).enumerate() {
            match mode {
                MaskOverlayMode::Rubylith => {
                    rgba[i * 4] = 225;
                    rgba[i * 4 + 1] = 36;
                    rgba[i * 4 + 2] = 42;
                    rgba[i * 4 + 3] = (m as u16 * 145 / 255) as u8;
                }
                MaskOverlayMode::MaskAlone => {
                    rgba[i * 4] = m;
                    rgba[i * 4 + 1] = m;
                    rgba[i * 4 + 2] = m;
                    rgba[i * 4 + 3] = 255;
                }
                MaskOverlayMode::Off => {}
            }
        }
        let cimg =
            egui::ColorImage::from_rgba_unmultiplied([width as usize, height as usize], &rgba);
        match &mut self.overlay_tex {
            Some(h) => h.set(cimg, TextureOptions::LINEAR),
            None => {
                self.overlay_tex =
                    Some(ctx.load_texture("spk_mask_overlay", cimg, TextureOptions::LINEAR));
            }
        }
    }

    pub fn after_texture(&self) -> Option<(TextureId, Vec2)> {
        if let Some((h, tid)) = &self.wgpu_after_handle {
            Some((*tid, Vec2::new(h.width as f32, h.height as f32)))
        } else if let Some((_, w, h, tid)) = &self.wgpu_after_tex {
            Some((*tid, Vec2::new(*w as f32, *h as f32)))
        } else {
            self.cpu_after
                .as_ref()
                .map(|h| (h.id(), Vec2::new(self.last_size[0] as f32, self.last_size[1] as f32)))
        }
    }

    pub fn before_texture(&self) -> Option<(TextureId, Vec2)> {
        if let Some((h, tid)) = &self.wgpu_before_handle {
            Some((*tid, Vec2::new(h.width as f32, h.height as f32)))
        } else if let Some((_, w, h, tid)) = &self.wgpu_before_tex {
            Some((*tid, Vec2::new(*w as f32, *h as f32)))
        } else {
            self.cpu_before
                .as_ref()
                .map(|h| (h.id(), Vec2::new(self.last_size[0] as f32, self.last_size[1] as f32)))
        }
    }
}

#[derive(Clone, Debug)]
pub struct CanvasViewportState {
    /// `1.0` = Fit to viewport; `> 1.0` = zoomed in.
    pub zoom: f32,
    pub pan_px: Vec2,
    /// `Y` split-wipe normalized position `0.05..0.95` (default `0.5`).
    pub compare_split_x: f32,
    pub dragging_split: bool,
    pub ctrl_level_start: Option<Pos2>,
    pub active_stroke_pts: Vec<[f32; 2]>,
    pub crop_drag_mode: Option<CropDragMode>,
    pub crop_rot_start_deg: f32,
    pub crop_rot_start_ang: f32,
    /// Cached `Fit -> 100%` zoom multiplier computed from actual stage & native photo pixels.
    pub fit_to_100_zoom: f32,
    /// Live displayed zoom percentage (`screen_px / native_px * 100`) for `BottomInfoStrip`.
    pub display_zoom_pct: f32,
    /// Normalized `[u, v]` (`0..1`) cursor position when hovering inside the photograph.
    pub hovered_uv: Option<[f32; 2]>,
}

impl Default for CanvasViewportState {
    fn default() -> Self {
        Self {
            zoom: 1.0,
            pan_px: Vec2::ZERO,
            compare_split_x: 0.5,
            dragging_split: false,
            ctrl_level_start: None,
            active_stroke_pts: Vec::new(),
            crop_drag_mode: None,
            crop_rot_start_deg: 0.0,
            crop_rot_start_ang: 0.0,
            fit_to_100_zoom: 2.5,
            display_zoom_pct: 100.0,
            hovered_uv: None,
        }
    }
}

pub struct CanvasProps<'a> {
    pub viewport: &'a mut CanvasViewportState,
    pub textures: &'a GpuCanvasTextures,
    pub edit: &'a mut FrameEdit,
    pub native_size: [u32; 2],
    pub crop_active: bool,
    pub crop_ui: &'a mut CropUiState,
    pub compare_split: bool,
    pub show_full_original: bool,
    pub wb_eyedropper_active: bool,
    pub mask_overlay: MaskOverlayMode,
    pub selected_layer: SelectedLayerRow,
    pub active_tool: ActiveCanvasTool,
    pub tool_cfg: &'a MaskToolSettings,
}

pub struct CanvasOutcome {
    pub edit_changed: bool,
    pub dropped_paths: Vec<PathBuf>,
    pub picked_wb_uv: Option<[f32; 2]>,
}

pub fn show_zero_copy_gpu_canvas(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    props: CanvasProps<'_>,
) -> CanvasOutcome {
    let mut edit_changed = false;
    let mut dropped_paths = Vec::new();
    let mut picked_wb_uv = None;

    let stage_rect = ui.available_rect_before_wrap();
    let (canvas_rect, resp) =
        ui.allocate_exact_size(stage_rect.size(), Sense::click_and_drag());
    let painter = ui.painter_at(canvas_rect);

    // `#1A1D22` studio dark blue-grey surround
    painter.rect_filled(
        canvas_rect,
        CornerRadius::ZERO,
        to_color32(palette.background),
    );

    // 1. OLE / OS Drag-and-Drop file capture
    let hovering_drop = ui.input(|i| !i.raw.hovered_files.is_empty());
    ui.input(|i| {
        for df in &i.raw.dropped_files {
            dropped_paths.push(df.path().to_path_buf());
        }
    });

    let Some((after_tid, tex_sz)) = props.textures.after_texture() else {
        props.viewport.hovered_uv = None;
        painter.text(
            canvas_rect.center(),
            Align2::CENTER_CENTER,
            i18n.tr("Drop a RAW or raster photograph to begin developing."),
            FontId::new(13.0, FontFamily::Proportional),
            to_color32(palette.dim),
        );
        return CanvasOutcome {
            edit_changed,
            dropped_paths,
            picked_wb_uv,
        };
    };
    let before_tid = props
        .textures
        .before_texture()
        .map(|(t, _)| t)
        .unwrap_or(after_tid);

    // Active `FinishedPicture` (`edit.print_crop`) UV sub-rect when NOT in Crop mode & NOT showing Original
    let pc = &props.edit.print_crop;
    let apply_print_crop = !props.crop_active
        && !props.show_full_original
        && ((pc.crop_x).abs() > 1e-4
            || (pc.crop_y).abs() > 1e-4
            || (pc.crop_w - 1.0).abs() > 1e-4
            || (pc.crop_h - 1.0).abs() > 1e-4
            || pc.rotation_deg.abs() > 0.02
            || pc.quarter_turns % 4 != 0
            || pc.flip_h
            || pc.flip_v);

    let (eff_w, eff_h) = if apply_print_crop {
        let cw = (pc.crop_w.clamp(0.05, 1.0)) * tex_sz.x;
        let ch = (pc.crop_h.clamp(0.05, 1.0)) * tex_sz.y;
        if pc.quarter_turns % 2 == 1 {
            (ch, cw)
        } else {
            (cw, ch)
        }
    } else {
        (tex_sz.x, tex_sz.y)
    };

    // 2. Cursor-Anchored Scroll-Wheel Zoom, Pan Clamping/Damping, & True `1:1` 100% Toggle
    let margin = 22.0;
    let fit_area = canvas_rect.shrink(margin);
    let aspect = (eff_w / eff_h.max(1.0)).max(0.1);
    let (base_w, base_h) = if fit_area.width() / fit_area.height().max(1.0) > aspect {
        (fit_area.height() * aspect, fit_area.height())
    } else {
        (fit_area.width(), fit_area.width() / aspect)
    };

    let persp = &props.edit.crop.perspective;
    let apply_perspective = !props.show_full_original
        && (persp.vertical.abs() > 0.02
            || persp.horizontal.abs() > 0.02
            || persp.aspect.abs() > 0.02);

    let ppp = ui.ctx().pixels_per_point().max(0.5);
    let native_wh = if props.native_size.iter().all(|&n| n > 0) {
        [props.native_size[0] as f32, props.native_size[1] as f32]
    } else {
        [tex_sz.x, tex_sz.y]
    };
    let crop = if apply_print_crop {
        [pc.crop_w.clamp(0.05, 1.0), pc.crop_h.clamp(0.05, 1.0)]
    } else {
        [1.0, 1.0]
    };
    let native_long = (native_wh[0] * crop[0]).max(native_wh[1] * crop[1]).max(1.0);
    let base_long_px = base_w.max(base_h).max(1.0) * ppp;
    // Fit can already enlarge a small photograph. 100% must map one source
    // pixel to one physical display pixel, including at fractional Windows DPI.
    let zoom_for_100 = native_long / base_long_px;
    props.viewport.fit_to_100_zoom = zoom_for_100;

    if resp.hovered() {
        let scroll_dy = ui.input(|i| i.smooth_scroll_delta.y);
        if scroll_dy.abs() > 0.05 {
            let old_z = props.viewport.zoom;
            let new_z = (old_z * (scroll_dy * 0.006).exp()).clamp(zoom_for_100.min(0.5), zoom_for_100.max(12.0));
            if let Some(ptr) = ui.input(|i| i.pointer.hover_pos()) {
                let rel = ptr - (canvas_rect.center() + props.viewport.pan_px);
                props.viewport.pan_px -= rel * (new_z / old_z - 1.0);
            }
            props.viewport.zoom = new_z;
        }
    }

    if resp.double_clicked()
        && props.native_size.iter().all(|&n| n > 0)
        && !props.crop_active
        && !props.wb_eyedropper_active
        && props.active_tool == ActiveCanvasTool::None
    {
        if (props.viewport.zoom - 1.0).abs() < 0.04 {
            if let Some(ptr) = resp.interact_pointer_pos() {
                let rel = ptr - (canvas_rect.center() + props.viewport.pan_px);
                props.viewport.pan_px -= rel * (zoom_for_100 - 1.0);
            }
            props.viewport.zoom = zoom_for_100;
        } else {
            props.viewport.zoom = 1.0;
            props.viewport.pan_px = Vec2::ZERO;
        }
    }

    let middle_down = ui.input(|i| i.pointer.middle_down());
    let space_down =
        !ui.ctx().egui_wants_keyboard_input() && ui.input(|i| i.key_down(egui::Key::Space));
    let can_left_pan = props.viewport.zoom > 1.02
        && !props.crop_active
        && !props.wb_eyedropper_active
        && props.active_tool == ActiveCanvasTool::None
        && !props.viewport.dragging_split;

    if resp.dragged() && (middle_down || space_down || can_left_pan) {
        ui.ctx().set_cursor_icon(CursorIcon::Grabbing);
        props.viewport.pan_px += resp.drag_delta();
    } else if can_left_pan && resp.hovered() {
        ui.ctx().set_cursor_icon(CursorIcon::Grab);
    }

    // Soft pan clamping & Fit-mode spring damping so photograph never flies off into infinity!
    let zoomed_w = base_w * props.viewport.zoom;
    let zoomed_h = base_h * props.viewport.zoom;
    if props.viewport.zoom <= 1.005 && !resp.dragged() {
        if props.viewport.pan_px.length_sq() > 0.25 {
            props.viewport.pan_px *= 0.72;
            ui.ctx().request_repaint();
        } else {
            props.viewport.pan_px = Vec2::ZERO;
        }
    } else {
        let max_pan_x = (0.5 * zoomed_w + 0.25 * canvas_rect.width() - 48.0).max(24.0);
        let max_pan_y = (0.5 * zoomed_h + 0.25 * canvas_rect.height() - 48.0).max(24.0);
        props.viewport.pan_px.x = props.viewport.pan_px.x.clamp(-max_pan_x, max_pan_x);
        props.viewport.pan_px.y = props.viewport.pan_px.y.clamp(-max_pan_y, max_pan_y);
    }

    props.viewport.display_zoom_pct =
        (zoomed_w.max(zoomed_h) * ppp / native_long) * 100.0;

    let img_rect = Rect::from_center_size(
        canvas_rect.center() + props.viewport.pan_px,
        Vec2::new(zoomed_w, zoomed_h),
    );

    // Track live normalized cursor UV (`0..1`) for `BottomInfoStrip` RGB/Density & WB Eyedropper
    props.viewport.hovered_uv = ui
        .input(|i| i.pointer.hover_pos())
        .filter(|p| img_rect.contains(*p) && canvas_rect.contains(*p))
        .map(|p| {
            [
                ((p.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
                ((p.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
            ]
        });

    // 3. Draw GPU Texture(s) (`Original` peek, `Y` Split-Wipe Compare, or Full `Developed`)
    if props.show_full_original {
        draw_textured_quad(
            &painter,
            before_tid,
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
        );
        draw_canvas_pill(
            &painter,
            palette,
            Pos2::new(img_rect.left() + 10.0, img_rect.top() + 10.0),
            &i18n.tr("ORIGINAL"),
        );
    } else if props.compare_split {
        let split_u = props.viewport.compare_split_x.clamp(0.05, 0.95);
        let split_x = img_rect.left() + split_u * img_rect.width();

        // Left half: Original (`0..split_u`)
        draw_textured_quad(
            &painter,
            before_tid,
            Rect::from_min_max(img_rect.min, Pos2::new(split_x, img_rect.max.y)),
            Rect::from_min_max(Pos2::ZERO, Pos2::new(split_u, 1.0)),
        );
        // Right half: Developed (`split_u..1.0`, honoring print_crop & perspective homography)
        draw_developed_homography_quad(
            &painter,
            after_tid,
            Rect::from_min_max(Pos2::new(split_x, img_rect.min.y), img_rect.max),
            Rect::from_min_max(Pos2::new(split_u, 0.0), Pos2::new(1.0, 1.0)),
            if apply_print_crop { Some(pc) } else { None },
            if apply_perspective { Some(persp) } else { None },
        );

        // Draggable vertical wipe handle with opposing arrows
        let wipe_hit = Rect::from_min_max(
            Pos2::new(split_x - 12.0, img_rect.top()),
            Pos2::new(split_x + 12.0, img_rect.bottom()),
        );
        let wipe_resp = ui.interact(
            wipe_hit,
            ui.make_persistent_id("cmp_wipe_drag"),
            Sense::drag(),
        );
        let wipe_hot = wipe_resp.hovered() || wipe_resp.dragged();
        if wipe_hot {
            ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
        }
        if wipe_resp.dragged() {
            props.viewport.dragging_split = true;
            props.viewport.compare_split_x =
                ((split_x + wipe_resp.drag_delta().x - img_rect.left()) / img_rect.width().max(1.0))
                    .clamp(0.05, 0.95);
        } else if ui.input(|i| i.pointer.any_released()) {
            props.viewport.dragging_split = false;
        }

        // Soft contrast shadow + crisp split hairline + sculpted studio disc handle
        painter.line_segment(
            [
                Pos2::new(split_x, img_rect.top()),
                Pos2::new(split_x, img_rect.bottom()),
            ],
            Stroke::new(3.4, Color32::from_black_alpha(120)),
        );
        painter.line_segment(
            [
                Pos2::new(split_x, img_rect.top()),
                Pos2::new(split_x, img_rect.bottom()),
            ],
            Stroke::new(1.6, to_color32(palette.selection)),
        );
        let hc = Pos2::new(split_x, img_rect.center().y);
        painter.circle_filled(
            hc + Vec2::new(0.0, 1.5),
            12.5,
            Color32::from_black_alpha(140),
        );
        painter.circle_filled(hc, 11.5, to_color32(palette.selection));
        if wipe_hot {
            painter.circle_stroke(hc, 12.5, Stroke::new(1.8, to_color32(palette.accent)));
        }
        // Opposing `< >` chevrons inside handle
        let arr_s = Stroke::new(1.4, to_color32(palette.on_selection));
        painter.line_segment(
            [Pos2::new(hc.x - 2.0, hc.y - 3.2), Pos2::new(hc.x - 5.0, hc.y)],
            arr_s,
        );
        painter.line_segment(
            [Pos2::new(hc.x - 5.0, hc.y), Pos2::new(hc.x - 2.0, hc.y + 3.2)],
            arr_s,
        );
        painter.line_segment(
            [Pos2::new(hc.x + 2.0, hc.y - 3.2), Pos2::new(hc.x + 5.0, hc.y)],
            arr_s,
        );
        painter.line_segment(
            [Pos2::new(hc.x + 5.0, hc.y), Pos2::new(hc.x + 2.0, hc.y + 3.2)],
            arr_s,
        );

        if split_x - img_rect.left() >= 76.0 {
            draw_canvas_pill(
                &painter,
                palette,
                Pos2::new(img_rect.left() + 10.0, img_rect.top() + 10.0),
                &i18n.tr("BEFORE"),
            );
        }
        if img_rect.right() - split_x >= 76.0 {
            let after_lbl = i18n.tr("AFTER");
            let aw = (after_lbl.chars().count() as f32 * 7.0 + 20.0).max(56.0);
            draw_canvas_pill(
                &painter,
                palette,
                Pos2::new(img_rect.right() - aw - 10.0, img_rect.top() + 10.0),
                &after_lbl,
            );
        }
    } else {
        draw_developed_homography_quad(
            &painter,
            after_tid,
            img_rect,
            Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            if apply_print_crop { Some(pc) } else { None },
            if apply_perspective { Some(persp) } else { None },
        );
    }

    // 4. `M` Rubylith / `Alt+M` Mask-Alone Overlay
    if props.mask_overlay != MaskOverlayMode::Off {
        if let Some(ov_tex) = &props.textures.overlay_tex {
            draw_textured_quad(
                &painter,
                ov_tex.id(),
                img_rect,
                Rect::from_min_max(Pos2::ZERO, Pos2::new(1.0, 1.0)),
            );
        }
    }

    // 5. White Balance Eyedropper Loupe & Click Picker
    if props.wb_eyedropper_active {
        ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        if let Some(ptr) = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| img_rect.contains(*p))
        {
            let uv = [
                ((ptr.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
                ((ptr.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
            ];
            let loupe_pos = Pos2::new(ptr.x, (ptr.y - 48.0).max(canvas_rect.top() + 36.0));
            draw_circular_uv_magnifier(
                &painter,
                palette,
                after_tid,
                loupe_pos,
                28.0,
                uv,
                0.04,
            );
            if resp.clicked() {
                picked_wb_uv = Some(uv);
            }
        }
    } else if props.crop_active {
        // 6. Interactive 8-Handle + Outside-Rotation Capture One Crop / Keystone Overlay
        edit_changed |= draw_and_interact_crop_overlay(
            ui,
            &painter,
            palette,
            i18n,
            after_tid,
            img_rect,
            &resp,
            props.edit,
            props.crop_ui,
            props.viewport,
        );
    } else {
        // 7. Mask Tools (Brush/Eraser/Linear/Radial), Pre-Film Repair & Watermarks
        edit_changed |= draw_and_interact_canvas_tools(
            ui,
            &painter,
            palette,
            img_rect,
            &resp,
            props.edit,
            props.selected_layer,
            props.active_tool,
            props.tool_cfg,
            props.viewport,
        );
    }

    if hovering_drop {
        painter.rect_filled(
            canvas_rect.shrink(12.0),
            CornerRadius::same(12),
            Color32::from_rgba_unmultiplied(26, 29, 34, 215),
        );
        painter.rect_stroke(
            canvas_rect.shrink(12.0),
            CornerRadius::same(12),
            Stroke::new(2.0, to_color32(palette.accent)),
            egui::StrokeKind::Inside,
        );
        painter.text(
            canvas_rect.center(),
            Align2::CENTER_CENTER,
            i18n.tr("Drop RAW / Raster / .spkcatalog / .cube / .lcp to Open"),
            FontId::new(15.0, FontFamily::Proportional),
            to_color32(palette.text),
        );
    }

    CanvasOutcome {
        edit_changed,
        dropped_paths,
        picked_wb_uv,
    }
}

fn draw_textured_quad(painter: &egui::Painter, tid: TextureId, rect: Rect, uv: Rect) {
    let mut mesh = Mesh::with_texture(tid);
    mesh.vertices.push(Vertex {
        pos: rect.left_top(),
        uv: uv.left_top(),
        color: Color32::WHITE,
    });
    mesh.vertices.push(Vertex {
        pos: rect.right_top(),
        uv: uv.right_top(),
        color: Color32::WHITE,
    });
    mesh.vertices.push(Vertex {
        pos: rect.right_bottom(),
        uv: uv.right_bottom(),
        color: Color32::WHITE,
    });
    mesh.vertices.push(Vertex {
        pos: rect.left_bottom(),
        uv: uv.left_bottom(),
        color: Color32::WHITE,
    });
    mesh.add_triangle(0, 1, 2);
    mesh.add_triangle(0, 2, 3);
    painter.add(Shape::mesh(mesh));
}

/// Renders `tid` honoring optional `FinishedPicture` (`edit.print_crop`) sub-UVs, flips, quarter-turns,
/// straighten, AND `16×16` projective homography `PerspectiveKeystone` (`vertical`, `horizontal`, `aspect`)
/// seamlessly composed with `Y` split-wipe (`slice_uv`)!
fn draw_developed_homography_quad(
    painter: &egui::Painter,
    tid: TextureId,
    rect: Rect,
    slice_uv: Rect,
    print_crop: Option<&CropState>,
    perspective: Option<&PerspectiveKeystone>,
) {
    if print_crop.is_none() && perspective.is_none() {
        draw_textured_quad(painter, tid, rect, slice_uv);
        return;
    }

    // Precompute projective homography constants & auto-inscribed scale so corners never clamp outside [0, 1]
    let (kv, kh, sx, sy, persp_inscribe) = if let Some(p) = perspective {
        let kv = (p.vertical.clamp(-100.0, 100.0) / 100.0) * 0.55;
        let kh = (p.horizontal.clamp(-100.0, 100.0) / 100.0) * 0.55;
        let asp = (p.aspect.clamp(-100.0, 100.0) / 100.0) * 0.35;
        let sx = 1.0 - asp * 0.5;
        let sy = 1.0 + asp * 0.5;
        let mut max_ext = 0.5f32;
        for (cx, cy) in [(-0.5f32, -0.5f32), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)] {
            let d = (1.0 + kh * cx + kv * cy).max(0.22);
            max_ext = max_ext
                .max(((cx * sx) / d).abs())
                .max(((cy * sy) / d).abs());
        }
        (kv, kh, sx, sy, 0.5 / max_ext)
    } else {
        (0.0, 0.0, 1.0, 1.0, 1.0)
    };

    let map_uv = |u_in: f32, v_in: f32| -> Pos2 {
        let (mut u, mut v) = (u_in, v_in);
        if let Some(pc) = print_crop {
            let cx0 = pc.crop_x.clamp(0.0, 0.98);
            let cy0 = pc.crop_y.clamp(0.0, 0.98);
            let cw = pc.crop_w.clamp(0.02, 1.0 - cx0);
            let ch = pc.crop_h.clamp(0.02, 1.0 - cy0);
            let rad = pc.rotation_deg.to_radians();
            let (sin_r, cos_r) = rad.sin_cos();
            let shrink = 1.0 / (cos_r.abs() + sin_r.abs()).max(1.0);

            if pc.flip_h {
                u = 1.0 - u;
            }
            if pc.flip_v {
                v = 1.0 - v;
            }
            let (qx, qy) = match pc.quarter_turns % 4 {
                1 => (1.0 - v, u),
                2 => (1.0 - u, 1.0 - v),
                3 => (v, 1.0 - u),
                _ => (u, v),
            };
            let dx = (qx - 0.5) * shrink;
            let dy = (qy - 0.5) * shrink;
            let rx = 0.5 + dx * cos_r - dy * sin_r;
            let ry = 0.5 + dx * sin_r + dy * cos_r;
            u = (cx0 + rx * cw).clamp(0.0, 1.0);
            v = (cy0 + ry * ch).clamp(0.0, 1.0);
        }

        if perspective.is_some() {
            let nx = u - 0.5;
            let ny = v - 0.5;
            let denom = (1.0 + kh * nx + kv * ny).max(0.22);
            let wx = ((nx * sx) / denom) * persp_inscribe;
            let wy = ((ny * sy) / denom) * persp_inscribe;
            u = (0.5 + wx).clamp(0.0, 1.0);
            v = (0.5 + wy).clamp(0.0, 1.0);
        }

        Pos2::new(u, v)
    };

    let n = if perspective.is_some() { 16usize } else { 1usize };
    let stride = (n + 1) as u32;
    let mut mesh = Mesh::with_texture(tid);
    mesh.vertices.reserve((n + 1) * (n + 1));
    mesh.indices.reserve(n * n * 6);

    for r in 0..=n {
        let ty = r as f32 / n as f32;
        let py = rect.top() + ty * rect.height();
        let sv = slice_uv.top() + ty * slice_uv.height();
        for c in 0..=n {
            let tx = c as f32 / n as f32;
            let px = rect.left() + tx * rect.width();
            let su = slice_uv.left() + tx * slice_uv.width();
            mesh.vertices.push(Vertex {
                pos: Pos2::new(px, py),
                uv: map_uv(su, sv),
                color: Color32::WHITE,
            });
        }
    }
    for r in 0..n as u32 {
        for c in 0..n as u32 {
            let i00 = r * stride + c;
            let i10 = i00 + 1;
            let i01 = (r + 1) * stride + c;
            let i11 = i01 + 1;
            mesh.add_triangle(i00, i10, i11);
            mesh.add_triangle(i00, i11, i01);
        }
    }
    painter.add(Shape::mesh(mesh));
}

/// Circular `3×` UV-magnified precision loupe over `tid` (used by Keystone Guides & WB Eyedropper).
fn draw_circular_uv_magnifier(
    painter: &egui::Painter,
    palette: &StudioPalette,
    tid: TextureId,
    center: Pos2,
    radius: f32,
    uv_center: [f32; 2],
    uv_half_span: f32,
) {
    painter.circle_filled(
        center + Vec2::new(0.0, 3.0),
        radius + 2.0,
        Color32::from_black_alpha(135),
    );
    let mut mesh = Mesh::with_texture(tid);
    mesh.vertices.push(Vertex {
        pos: center,
        uv: Pos2::new(uv_center[0], uv_center[1]),
        color: Color32::WHITE,
    });
    let segs = 32u32;
    for i in 0..=segs {
        let ang = (i as f32 / segs as f32) * std::f32::consts::TAU;
        let (s, c) = ang.sin_cos();
        mesh.vertices.push(Vertex {
            pos: center + Vec2::new(c * radius, s * radius),
            uv: Pos2::new(
                (uv_center[0] + c * uv_half_span).clamp(0.0, 1.0),
                (uv_center[1] + s * uv_half_span).clamp(0.0, 1.0),
            ),
            color: Color32::WHITE,
        });
    }
    for i in 1..=segs {
        mesh.indices.extend_from_slice(&[0, i, i + 1]);
    }
    painter.add(Shape::mesh(mesh));
    // Crisp crosshair + dual metallic ring
    let ch_s = Stroke::new(1.0, Color32::from_white_alpha(190));
    painter.line_segment(
        [
            center - Vec2::new(radius * 0.45, 0.0),
            center + Vec2::new(radius * 0.45, 0.0),
        ],
        ch_s,
    );
    painter.line_segment(
        [
            center - Vec2::new(0.0, radius * 0.45),
            center + Vec2::new(0.0, radius * 0.45),
        ],
        ch_s,
    );
    painter.circle_stroke(center, radius, Stroke::new(2.2, to_color32(palette.accent)));
    painter.circle_stroke(
        center,
        radius + 1.5,
        Stroke::new(1.0, Color32::from_black_alpha(150)),
    );
}

fn draw_canvas_pill(painter: &egui::Painter, palette: &StudioPalette, min: Pos2, text: &str) {
    let g = painter.layout_no_wrap(
        text.to_owned(),
        ui_font(10.0, Weight::Semibold),
        to_color32(palette.text),
    );
    let r = Rect::from_min_size(min, Vec2::new((g.size().x + 16.0).max(56.0), 19.0));
    painter.rect_filled(r, CornerRadius::same(5), Color32::from_black_alpha(175));
    painter.rect_stroke(
        r,
        CornerRadius::same(5),
        Stroke::new(1.0, Color32::from_white_alpha(42)),
        egui::StrokeKind::Inside,
    );
    painter.galley(
        Pos2::new(
            r.center().x - g.size().x * 0.5,
            r.center().y - g.size().y * 0.5,
        ),
        g,
        to_color32(palette.text),
    );
}

#[allow(clippy::too_many_arguments)]
fn draw_and_interact_crop_overlay(
    ui: &mut Ui,
    painter: &egui::Painter,
    palette: &StudioPalette,
    i18n: &I18nStore,
    after_tid: TextureId,
    img_rect: Rect,
    canvas_resp: &egui::Response,
    edit: &mut FrameEdit,
    crop_ui: &mut CropUiState,
    vp: &mut CanvasViewportState,
) -> bool {
    let mut changed = false;
    let crop: &mut CropState = match crop_ui.stage {
        CropTargetStage::BeforeFilm => &mut edit.crop,
        CropTargetStage::FinishedPicture => &mut edit.print_crop,
    };

    let c_rect = Rect::from_min_size(
        Pos2::new(
            img_rect.left() + crop.crop_x * img_rect.width(),
            img_rect.top() + crop.crop_y * img_rect.height(),
        ),
        Vec2::new(
            (crop.crop_w * img_rect.width()).max(24.0),
            (crop.crop_h * img_rect.height()).max(24.0),
        ),
    );

    // Dim surround outside crop rectangle (`0.62` rest, `0.42` while dragging)
    let is_dragging_crop = canvas_resp.dragged() || vp.crop_drag_mode.is_some();
    let dim_alpha = if is_dragging_crop { 108 } else { 158 };
    let mask_col = Color32::from_black_alpha(dim_alpha);
    painter.rect_filled(
        Rect::from_min_max(img_rect.min, Pos2::new(img_rect.max.x, c_rect.min.y)),
        CornerRadius::ZERO,
        mask_col,
    );
    painter.rect_filled(
        Rect::from_min_max(Pos2::new(img_rect.min.x, c_rect.max.y), img_rect.max),
        CornerRadius::ZERO,
        mask_col,
    );
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(img_rect.min.x, c_rect.min.y),
            Pos2::new(c_rect.min.x, c_rect.max.y),
        ),
        CornerRadius::ZERO,
        mask_col,
    );
    painter.rect_filled(
        Rect::from_min_max(
            Pos2::new(c_rect.max.x, c_rect.min.y),
            Pos2::new(img_rect.max.x, c_rect.max.y),
        ),
        CornerRadius::ZERO,
        mask_col,
    );

    // Rule-of-thirds `3x3` grid (+ finer `9x9` straighten grid while rotating!)
    let rotating_now = vp.crop_drag_mode == Some(CropDragMode::Rotate) || vp.ctrl_level_start.is_some();
    if rotating_now {
        let fine_s = Stroke::new(0.8, Color32::from_white_alpha(42));
        for k in 1..9 {
            let f = k as f32 / 9.0;
            let gx = c_rect.left() + c_rect.width() * f;
            let gy = c_rect.top() + c_rect.height() * f;
            painter.line_segment([Pos2::new(gx, c_rect.top()), Pos2::new(gx, c_rect.bottom())], fine_s);
            painter.line_segment([Pos2::new(c_rect.left(), gy), Pos2::new(c_rect.right(), gy)], fine_s);
        }
    }
    for t in 1..3 {
        let f = t as f32 / 3.0;
        let gx = c_rect.left() + c_rect.width() * f;
        let gy = c_rect.top() + c_rect.height() * f;
        let gs = Stroke::new(1.0, Color32::from_white_alpha(105));
        painter.line_segment([Pos2::new(gx, c_rect.top()), Pos2::new(gx, c_rect.bottom())], gs);
        painter.line_segment([Pos2::new(c_rect.left(), gy), Pos2::new(c_rect.right(), gy)], gs);
    }

    // Crisp outer shadow + `1.5 px` white crop frame
    painter.rect_stroke(
        c_rect.expand(1.0),
        CornerRadius::ZERO,
        Stroke::new(1.0, Color32::from_black_alpha(120)),
        egui::StrokeKind::Outside,
    );
    painter.rect_stroke(
        c_rect,
        CornerRadius::ZERO,
        Stroke::new(1.5, to_color32(palette.selection)),
        egui::StrokeKind::Inside,
    );

    // 4 Sculpted Thick `3.2 px` L-Corner Brackets + 4 Edge Midpoint Pill Handles
    let arm = 14.0f32.min(c_rect.width() * 0.25).min(c_rect.height() * 0.25);
    let corner_s = Stroke::new(3.2, to_color32(palette.selection));
    for (corner, sx, sy) in [
        (c_rect.left_top(), 1.0f32, 1.0f32),
        (c_rect.right_top(), -1.0, 1.0),
        (c_rect.right_bottom(), -1.0, -1.0),
        (c_rect.left_bottom(), 1.0, -1.0),
    ] {
        painter.line_segment([corner, Pos2::new(corner.x + sx * arm, corner.y)], corner_s);
        painter.line_segment([corner, Pos2::new(corner.x, corner.y + sy * arm)], corner_s);
    }
    for edge_mid in [
        (Pos2::new(c_rect.center().x, c_rect.top()), Vec2::new(16.0, 3.2)),
        (Pos2::new(c_rect.center().x, c_rect.bottom()), Vec2::new(16.0, 3.2)),
        (Pos2::new(c_rect.left(), c_rect.center().y), Vec2::new(3.2, 16.0)),
        (Pos2::new(c_rect.right(), c_rect.center().y), Vec2::new(3.2, 16.0)),
    ] {
        painter.rect_filled(
            Rect::from_center_size(edge_mid.0, edge_mid.1),
            CornerRadius::same(1),
            to_color32(palette.selection),
        );
    }

    // Dedicated Curved Rotation Handle above top-center of crop box (`⟳`)
    let rot_handle_pos = Pos2::new(c_rect.center().x, (c_rect.top() - 18.0).max(img_rect.top() + 8.0));
    painter.line_segment(
        [Pos2::new(c_rect.center().x, c_rect.top()), rot_handle_pos],
        Stroke::new(1.0, Color32::from_white_alpha(120)),
    );
    painter.circle_filled(rot_handle_pos, 9.0, Color32::from_black_alpha(165));
    painter.circle_stroke(
        rot_handle_pos,
        9.0,
        Stroke::new(1.4, to_color32(palette.selection)),
    );
    // Curved arc inside rotation handle
    let arc_pts: Vec<Pos2> = (0..=8)
        .map(|k| {
            let a = (-140.0 + (k as f32 / 8.0) * 100.0).to_radians();
            Pos2::new(rot_handle_pos.x + 4.5 * a.cos(), rot_handle_pos.y + 4.5 * a.sin())
        })
        .collect();
    painter.add(Shape::line(
        arc_pts,
        Stroke::new(1.3, to_color32(palette.selection)),
    ));

    if rotating_now || crop.rotation_deg.abs() > 0.05 {
        draw_canvas_pill(
            painter,
            palette,
            Pos2::new(c_rect.center().x - 28.0, c_rect.top() + 8.0),
            &format!("{:+.1}°", crop.rotation_deg),
        );
    }

    // Hit-testing helper for 8 resize handles + move + outside/handle rotation
    let classify_crop_hit = |ptr: Pos2| -> Option<CropDragMode> {
        let hit_r = 14.0;
        if ptr.distance(rot_handle_pos) <= 13.0 {
            return Some(CropDragMode::Rotate);
        }
        if ptr.distance(c_rect.left_top()) <= hit_r {
            return Some(CropDragMode::TopLeft);
        }
        if ptr.distance(c_rect.right_top()) <= hit_r {
            return Some(CropDragMode::TopRight);
        }
        if ptr.distance(c_rect.right_bottom()) <= hit_r {
            return Some(CropDragMode::BottomRight);
        }
        if ptr.distance(c_rect.left_bottom()) <= hit_r {
            return Some(CropDragMode::BottomLeft);
        }
        if (ptr.y - c_rect.top()).abs() <= 9.0 && ptr.x >= c_rect.left() && ptr.x <= c_rect.right() {
            return Some(CropDragMode::Top);
        }
        if (ptr.y - c_rect.bottom()).abs() <= 9.0
            && ptr.x >= c_rect.left()
            && ptr.x <= c_rect.right()
        {
            return Some(CropDragMode::Bottom);
        }
        if (ptr.x - c_rect.left()).abs() <= 9.0
            && ptr.y >= c_rect.top()
            && ptr.y <= c_rect.bottom()
        {
            return Some(CropDragMode::Left);
        }
        if (ptr.x - c_rect.right()).abs() <= 9.0
            && ptr.y >= c_rect.top()
            && ptr.y <= c_rect.bottom()
        {
            return Some(CropDragMode::Right);
        }
        if c_rect.contains(ptr) {
            return Some(CropDragMode::Move);
        }
        // Outside crop box -> Capture One style outside rotation drag!
        if c_rect.expand(42.0).contains(ptr) {
            return Some(CropDragMode::Rotate);
        }
        None
    };

    // Set directional resize / rotate cursor on hover
    if crop_ui.guide_mode == KeystoneGuideMode::Off {
        if let Some(mode) = vp.crop_drag_mode.or_else(|| {
            ui.input(|i| i.pointer.hover_pos())
                .and_then(classify_crop_hit)
        }) {
            let icon = match mode {
                CropDragMode::TopLeft | CropDragMode::BottomRight => CursorIcon::ResizeNwSe,
                CropDragMode::TopRight | CropDragMode::BottomLeft => CursorIcon::ResizeNeSw,
                CropDragMode::Top | CropDragMode::Bottom => CursorIcon::ResizeVertical,
                CropDragMode::Left | CropDragMode::Right => CursorIcon::ResizeHorizontal,
                CropDragMode::Move => CursorIcon::Move,
                CropDragMode::Rotate => CursorIcon::Crosshair,
            };
            ui.ctx().set_cursor_icon(icon);
        }
    }

    // `Ctrl`-drag horizon leveling line (`spektralab_spec.md` §2.7)
    let ctrl = ui.input(|i| i.modifiers.ctrl || i.modifiers.command);
    if ctrl && canvas_resp.drag_started() {
        vp.ctrl_level_start = canvas_resp.interact_pointer_pos();
    }
    if let (Some(p0), Some(p1)) = (vp.ctrl_level_start, canvas_resp.interact_pointer_pos()) {
        painter.line_segment([p0, p1], Stroke::new(2.0, to_color32(palette.accent)));
        painter.circle_filled(p0, 3.5, to_color32(palette.accent));
        painter.circle_filled(p1, 3.5, to_color32(palette.accent));
        if ui.input(|i| i.pointer.any_released()) {
            if p0.distance(p1) > 8.0 {
                let deg = -(p1.y - p0.y).atan2(p1.x - p0.x).to_degrees();
                crop.rotation_deg = deg.clamp(-45.0, 45.0);
                changed = true;
            }
            vp.ctrl_level_start = None;
        }
    } else if !ctrl && crop_ui.guide_mode == KeystoneGuideMode::Off {
        if canvas_resp.drag_started() {
            if let Some(ptr) = canvas_resp.interact_pointer_pos() {
                let mode = classify_crop_hit(ptr);
                vp.crop_drag_mode = mode;
                if mode == Some(CropDragMode::Rotate) {
                    vp.crop_rot_start_deg = crop.rotation_deg;
                    vp.crop_rot_start_ang =
                        (ptr.y - c_rect.center().y).atan2(ptr.x - c_rect.center().x).to_degrees();
                }
            }
        }
        if canvas_resp.dragged() {
            if let (Some(mode), Some(ptr)) = (vp.crop_drag_mode, canvas_resp.interact_pointer_pos())
            {
                let d = canvas_resp.drag_delta();
                let dx = d.x / img_rect.width().max(1.0);
                let dy = d.y / img_rect.height().max(1.0);
                let locked_ratio = if crop.aspect_locked && crop.crop_h > 1e-4 {
                    Some(crop.crop_w / crop.crop_h)
                } else {
                    None
                };
                let min_s = 0.08f32;

                match mode {
                    CropDragMode::Move => {
                        crop.crop_x = (crop.crop_x + dx).clamp(0.0, 1.0 - crop.crop_w);
                        crop.crop_y = (crop.crop_y + dy).clamp(0.0, 1.0 - crop.crop_h);
                        changed = true;
                    }
                    CropDragMode::Rotate => {
                        let cur_ang = (ptr.y - c_rect.center().y)
                            .atan2(ptr.x - c_rect.center().x)
                            .to_degrees();
                        let mut delta_deg = cur_ang - vp.crop_rot_start_ang;
                        if delta_deg > 180.0 {
                            delta_deg -= 360.0;
                        } else if delta_deg < -180.0 {
                            delta_deg += 360.0;
                        }
                        crop.rotation_deg =
                            (vp.crop_rot_start_deg + delta_deg * 0.65).clamp(-45.0, 45.0);
                        changed = true;
                    }
                    CropDragMode::BottomRight => {
                        let mut nw = (crop.crop_w + dx).clamp(min_s, 1.0 - crop.crop_x);
                        let mut nh = (crop.crop_h + dy).clamp(min_s, 1.0 - crop.crop_y);
                        if let Some(r) = locked_ratio {
                            nh = (nw / r).clamp(min_s, 1.0 - crop.crop_y);
                            nw = (nh * r).clamp(min_s, 1.0 - crop.crop_x);
                        }
                        crop.crop_w = nw;
                        crop.crop_h = nh;
                        changed = true;
                    }
                    CropDragMode::TopLeft => {
                        let right = crop.crop_x + crop.crop_w;
                        let bottom = crop.crop_y + crop.crop_h;
                        let mut nw = (crop.crop_w - dx).clamp(min_s, right);
                        let mut nh = (crop.crop_h - dy).clamp(min_s, bottom);
                        if let Some(r) = locked_ratio {
                            nh = (nw / r).clamp(min_s, bottom);
                            nw = (nh * r).clamp(min_s, right);
                        }
                        crop.crop_x = (right - nw).max(0.0);
                        crop.crop_y = (bottom - nh).max(0.0);
                        crop.crop_w = nw;
                        crop.crop_h = nh;
                        changed = true;
                    }
                    CropDragMode::TopRight => {
                        let bottom = crop.crop_y + crop.crop_h;
                        let mut nw = (crop.crop_w + dx).clamp(min_s, 1.0 - crop.crop_x);
                        let mut nh = (crop.crop_h - dy).clamp(min_s, bottom);
                        if let Some(r) = locked_ratio {
                            nh = (nw / r).clamp(min_s, bottom);
                            nw = (nh * r).clamp(min_s, 1.0 - crop.crop_x);
                        }
                        crop.crop_y = (bottom - nh).max(0.0);
                        crop.crop_w = nw;
                        crop.crop_h = nh;
                        changed = true;
                    }
                    CropDragMode::BottomLeft => {
                        let right = crop.crop_x + crop.crop_w;
                        let mut nw = (crop.crop_w - dx).clamp(min_s, right);
                        let mut nh = (crop.crop_h + dy).clamp(min_s, 1.0 - crop.crop_y);
                        if let Some(r) = locked_ratio {
                            nh = (nw / r).clamp(min_s, 1.0 - crop.crop_y);
                            nw = (nh * r).clamp(min_s, right);
                        }
                        crop.crop_x = (right - nw).max(0.0);
                        crop.crop_w = nw;
                        crop.crop_h = nh;
                        changed = true;
                    }
                    CropDragMode::Right => {
                        let mut nw = (crop.crop_w + dx).clamp(min_s, 1.0 - crop.crop_x);
                        if let Some(r) = locked_ratio {
                            let nh = (nw / r).clamp(min_s, 1.0 - crop.crop_y);
                            nw = (nh * r).clamp(min_s, 1.0 - crop.crop_x);
                            crop.crop_h = nh;
                        }
                        crop.crop_w = nw;
                        changed = true;
                    }
                    CropDragMode::Left => {
                        let right = crop.crop_x + crop.crop_w;
                        let mut nw = (crop.crop_w - dx).clamp(min_s, right);
                        if let Some(r) = locked_ratio {
                            let nh = (nw / r).clamp(min_s, 1.0 - crop.crop_y);
                            nw = (nh * r).clamp(min_s, right);
                            crop.crop_h = nh;
                        }
                        crop.crop_x = (right - nw).max(0.0);
                        crop.crop_w = nw;
                        changed = true;
                    }
                    CropDragMode::Bottom => {
                        let mut nh = (crop.crop_h + dy).clamp(min_s, 1.0 - crop.crop_y);
                        if let Some(r) = locked_ratio {
                            let nw = (nh * r).clamp(min_s, 1.0 - crop.crop_x);
                            nh = (nw / r).clamp(min_s, 1.0 - crop.crop_y);
                            crop.crop_w = nw;
                        }
                        crop.crop_h = nh;
                        changed = true;
                    }
                    CropDragMode::Top => {
                        let bottom = crop.crop_y + crop.crop_h;
                        let mut nh = (crop.crop_h - dy).clamp(min_s, bottom);
                        if let Some(r) = locked_ratio {
                            let nw = (nh * r).clamp(min_s, 1.0 - crop.crop_x);
                            nh = (nw / r).clamp(min_s, bottom);
                            crop.crop_w = nw;
                        }
                        crop.crop_y = (bottom - nh).max(0.0);
                        crop.crop_h = nh;
                        changed = true;
                    }
                }
            }
        }
        if ui.input(|i| i.pointer.any_released()) {
            vp.crop_drag_mode = None;
        }
    }

    // Keystone Homography `Guides` + live `3x` UV-Magnified Loupe + floating `Apply` pill!
    if crop_ui.guide_mode != KeystoneGuideMode::Off {
        let to_scr = |uv: [f32; 2]| -> Pos2 {
            Pos2::new(
                img_rect.left() + uv[0] * img_rect.width(),
                img_rect.top() + uv[1] * img_rect.height(),
            )
        };
        let pts_scr: [Pos2; 4] = [
            to_scr(crop_ui.guide_points[0]),
            to_scr(crop_ui.guide_points[1]),
            to_scr(crop_ui.guide_points[2]),
            to_scr(crop_ui.guide_points[3]),
        ];
        let g_stroke = Stroke::new(1.6, to_color32(palette.accent));
        match crop_ui.guide_mode {
            KeystoneGuideMode::Horizontals => {
                painter.line_segment([pts_scr[0], pts_scr[1]], g_stroke);
                painter.line_segment([pts_scr[3], pts_scr[2]], g_stroke);
            }
            KeystoneGuideMode::Verticals => {
                painter.line_segment([pts_scr[0], pts_scr[3]], g_stroke);
                painter.line_segment([pts_scr[1], pts_scr[2]], g_stroke);
            }
            KeystoneGuideMode::Rectangle => {
                for i in 0..4 {
                    painter.line_segment([pts_scr[i], pts_scr[(i + 1) % 4]], g_stroke);
                }
            }
            KeystoneGuideMode::Off => {}
        }

        for i in 0..4 {
            let hr = Rect::from_center_size(pts_scr[i], Vec2::splat(16.0));
            let h_resp = ui.interact(hr, ui.make_persistent_id(("ks_pt", i)), Sense::drag());
            painter.circle_filled(pts_scr[i], 5.5, to_color32(palette.accent));
            painter.circle_stroke(
                pts_scr[i],
                6.0,
                Stroke::new(1.2, to_color32(palette.selection)),
            );
            if h_resp.hovered() || h_resp.dragged() {
                ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
            }
            if h_resp.dragged() {
                crop_ui.active_guide_pt = Some(i);
                crop_ui.guide_points[i][0] =
                    (crop_ui.guide_points[i][0] + h_resp.drag_delta().x / img_rect.width().max(1.0))
                        .clamp(0.02, 0.98);
                crop_ui.guide_points[i][1] = (crop_ui.guide_points[i][1]
                    + h_resp.drag_delta().y / img_rect.height().max(1.0))
                .clamp(0.02, 0.98);

                // Real 3.0x optical UV-magnified precision loupe above dragged guide point!
                let lp = pts_scr[i] - Vec2::new(0.0, 54.0);
                draw_circular_uv_magnifier(
                    painter,
                    palette,
                    after_tid,
                    lp,
                    30.0,
                    crop_ui.guide_points[i],
                    0.045,
                );
            }
        }

        // Floating `Apply` pill on canvas
        let apply_r = Rect::from_center_size(
            Pos2::new(c_rect.center().x, c_rect.bottom() - 22.0),
            Vec2::new(92.0, 26.0),
        );
        let apply_resp =
            ui.interact(apply_r, ui.make_persistent_id("ks_apply_pill"), Sense::click());
        if apply_resp.hovered() {
            ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
        }
        painter.rect_filled(apply_r, CornerRadius::same(13), to_color32(palette.accent));
        painter.text(
            apply_r.center(),
            Align2::CENTER_CENTER,
            i18n.tr("Apply"),
            FontId::new(12.0, FontFamily::Proportional),
            to_color32(palette.on_selection),
        );
        if apply_resp.clicked() {
            solve_keystone_from_guides(crop, crop_ui);
            crop_ui.guide_mode = KeystoneGuideMode::Off;
            changed = true;
        }
    }

    changed
}

#[allow(clippy::too_many_arguments)]
fn draw_and_interact_canvas_tools(
    ui: &mut Ui,
    painter: &egui::Painter,
    palette: &StudioPalette,
    img_rect: Rect,
    canvas_resp: &egui::Response,
    edit: &mut FrameEdit,
    selected_layer: SelectedLayerRow,
    active_tool: ActiveCanvasTool,
    tool_cfg: &MaskToolSettings,
    vp: &mut CanvasViewportState,
) -> bool {
    let mut changed = false;

    let to_scr = |uv: [f32; 2]| -> Pos2 {
        Pos2::new(
            img_rect.left() + uv[0] * img_rect.width(),
            img_rect.top() + uv[1] * img_rect.height(),
        )
    };
    let to_uv = |p: Pos2| -> [f32; 2] {
        [
            ((p.x - img_rect.left()) / img_rect.width().max(1.0)).clamp(0.0, 1.0),
            ((p.y - img_rect.top()) / img_rect.height().max(1.0)).clamp(0.0, 1.0),
        ]
    };

    // A. Brush / Eraser live dual-circle feather cursor & real-time Rubylith stroke trail!
    if matches!(active_tool, ActiveCanvasTool::Brush | ActiveCanvasTool::Eraser) {
        let alt_swap = ui.input(|i| i.modifiers.alt);
        let is_erase = (active_tool == ActiveCanvasTool::Eraser) ^ alt_swap;
        let r_px = (tool_cfg.brush_radius * img_rect.width().max(img_rect.height())).max(4.0);
        let inner_r_px = (r_px * (tool_cfg.brush_hardness / 100.0).clamp(0.12, 0.96)).max(2.0);

        if canvas_resp.drag_started() {
            vp.active_stroke_pts.clear();
            if let Some(p) = canvas_resp.interact_pointer_pos() {
                vp.active_stroke_pts.push(to_uv(p));
            }
        } else if canvas_resp.dragged() {
            if let Some(p) = canvas_resp.interact_pointer_pos() {
                let next_uv = to_uv(p);
                if vp.active_stroke_pts.last().is_none_or(|last| {
                    let dx = next_uv[0] - last[0];
                    let dy = next_uv[1] - last[1];
                    dx * dx + dy * dy > 4e-6
                }) {
                    vp.active_stroke_pts.push(next_uv);
                }
            }
        } else if !vp.active_stroke_pts.is_empty() && ui.input(|i| i.pointer.any_released()) {
            if let SelectedLayerRow::Mask(m_i) = selected_layer {
                if let Some(layer) = edit.masks.get_mut(m_i) {
                    let stroke = BrushStroke {
                        radius: tool_cfg.brush_radius,
                        feather: 1.0 - (tool_cfg.brush_hardness / 100.0),
                        flow: tool_cfg.brush_flow / 100.0,
                        erase: is_erase,
                        points: std::mem::take(&mut vp.active_stroke_pts),
                    };
                    layer.parts.push(MaskPart {
                        id: Uuid::new_v4(),
                        op: if is_erase {
                            MaskCombineOp::Subtract
                        } else {
                            MaskCombineOp::Add
                        },
                        inverted: false,
                        enabled: true,
                        geometry: MaskGeometry::Brush(vec![stroke]),
                    });
                    changed = true;
                }
            }
            vp.active_stroke_pts.clear();
        }

        // Real-time live stroke preview while dragging!
        if !vp.active_stroke_pts.is_empty() {
            let trail_c = if is_erase {
                Color32::from_rgba_unmultiplied(255, 255, 255, 58)
            } else {
                Color32::from_rgba_unmultiplied(225, 36, 42, 96)
            };
            let scr_pts: Vec<Pos2> = vp.active_stroke_pts.iter().copied().map(to_scr).collect();
            for &pt in &scr_pts {
                painter.circle_filled(pt, inner_r_px, trail_c);
            }
            if scr_pts.len() >= 2 {
                painter.add(Shape::line(scr_pts, Stroke::new(inner_r_px * 2.0, trail_c)));
            }
        }

        // Dual-circle feather cursor (dashed outer feather limit + solid inner core + center +/- reticle)
        if let Some(ptr) = ui
            .input(|i| i.pointer.hover_pos())
            .filter(|p| img_rect.contains(*p))
        {
            ui.ctx().set_cursor_icon(CursorIcon::None);
            let ring_col = if is_erase {
                to_color32(palette.danger)
            } else {
                to_color32(palette.selection)
            };
            // Dark contrast halo + dashed outer feather ring
            draw_dashed_circle(painter, ptr, r_px, 24, Stroke::new(2.2, Color32::from_black_alpha(120)));
            draw_dashed_circle(painter, ptr, r_px, 24, Stroke::new(1.3, ring_col));

            // Solid inner 100% hardness core ring
            painter.circle_stroke(
                ptr,
                inner_r_px,
                Stroke::new(1.8, Color32::from_black_alpha(105)),
            );
            painter.circle_stroke(ptr, inner_r_px, Stroke::new(1.0, Color32::from_white_alpha(200)));

            // Center `+` (Brush) or `−` (Eraser) reticle
            let ret_s = Stroke::new(1.3, ring_col);
            painter.line_segment([ptr - Vec2::new(3.0, 0.0), ptr + Vec2::new(3.0, 0.0)], ret_s);
            if !is_erase {
                painter.line_segment([ptr - Vec2::new(0.0, 3.0), ptr + Vec2::new(0.0, 3.0)], ret_s);
            }
        }
    }

    // B. Linear & Radial Gradient interactive handles on selected Mask Layer
    if let SelectedLayerRow::Mask(m_i) = selected_layer {
        if let Some(layer) = edit.masks.get_mut(m_i) {
            for (p_idx, part) in layer.parts.iter_mut().enumerate() {
                if !part.enabled {
                    continue;
                }
                match &mut part.geometry {
                    MaskGeometry::Linear(lin) => {
                        let p0 = to_scr(lin.start);
                        let p1 = to_scr(lin.end);
                        let mid = Pos2::new(0.5 * (p0.x + p1.x), 0.5 * (p0.y + p1.y));
                        let axis = p1 - p0;
                        let len = axis.length().max(1.0);
                        let perp = Vec2::new(-axis.y / len, axis.x / len) * 90.0;

                        // Perpendicular start/mid/end gradient guide lines
                        painter.line_segment(
                            [p0 - perp, p0 + perp],
                            Stroke::new(1.2, Color32::from_white_alpha(150)),
                        );
                        painter.line_segment(
                            [mid - perp * 0.65, mid + perp * 0.65],
                            Stroke::new(1.0, to_color32(palette.accent).gamma_multiply(0.75)),
                        );
                        painter.line_segment(
                            [p1 - perp, p1 + perp],
                            Stroke::new(1.0, Color32::from_white_alpha(95)),
                        );
                        painter.line_segment([p0, p1], Stroke::new(1.5, to_color32(palette.accent)));

                        for (end_i, pt_uv) in [&mut lin.start, &mut lin.end].into_iter().enumerate()
                        {
                            let sp = to_scr(*pt_uv);
                            let hr = Rect::from_center_size(sp, Vec2::splat(16.0));
                            let h_resp = ui.interact(
                                hr,
                                ui.make_persistent_id(("lin_grad_h", m_i, p_idx, end_i)),
                                Sense::drag(),
                            );
                            if h_resp.hovered() || h_resp.dragged() {
                                ui.ctx().set_cursor_icon(CursorIcon::Grab);
                            }
                            painter.circle_filled(sp, 6.0, Color32::from_black_alpha(130));
                            painter.circle_filled(sp, 5.0, to_color32(palette.selection));
                            if h_resp.dragged() {
                                pt_uv[0] = (pt_uv[0]
                                    + h_resp.drag_delta().x / img_rect.width().max(1.0))
                                .clamp(0.0, 1.0);
                                pt_uv[1] = (pt_uv[1]
                                    + h_resp.drag_delta().y / img_rect.height().max(1.0))
                                .clamp(0.0, 1.0);
                                changed = true;
                            }
                        }
                    }
                    MaskGeometry::Radial(rad) => {
                        let c_scr = to_scr(rad.center);
                        let rx_px = (rad.radius_x * img_rect.width()).max(8.0);
                        let ry_px = (rad.radius_y * img_rect.height()).max(8.0);
                        let f_scale = (1.0 - rad.feather.clamp(0.0, 0.95)).clamp(0.1, 0.98);

                        // Outer perimeter ellipse
                        let ell_pts: Vec<Pos2> = (0..=48)
                            .map(|k| {
                                let a = (k as f32 / 48.0) * std::f32::consts::TAU;
                                Pos2::new(c_scr.x + rx_px * a.cos(), c_scr.y + ry_px * a.sin())
                            })
                            .collect();
                        painter.add(Shape::line(
                            ell_pts,
                            Stroke::new(1.4, to_color32(palette.accent)),
                        ));

                        // Inner feather ellipse
                        let inner_pts: Vec<Pos2> = (0..=36)
                            .map(|k| {
                                let a = (k as f32 / 36.0) * std::f32::consts::TAU;
                                Pos2::new(
                                    c_scr.x + rx_px * f_scale * a.cos(),
                                    c_scr.y + ry_px * f_scale * a.sin(),
                                )
                            })
                            .collect();
                        painter.add(Shape::line(
                            inner_pts,
                            Stroke::new(1.0, Color32::from_white_alpha(95)),
                        ));

                        // Center move handle
                        let cr = Rect::from_center_size(c_scr, Vec2::splat(16.0));
                        let c_resp = ui.interact(
                            cr,
                            ui.make_persistent_id(("rad_grad_c", m_i, p_idx)),
                            Sense::drag(),
                        );
                        painter.circle_filled(c_scr, 5.2, to_color32(palette.selection));
                        if c_resp.dragged() {
                            rad.center[0] = (rad.center[0]
                                + c_resp.drag_delta().x / img_rect.width().max(1.0))
                            .clamp(0.0, 1.0);
                            rad.center[1] = (rad.center[1]
                                + c_resp.drag_delta().y / img_rect.height().max(1.0))
                            .clamp(0.0, 1.0);
                            changed = true;
                        }

                        // Right & Left `radius_x` handles
                        for (h_i, sign) in [(0usize, 1.0f32), (1, -1.0)] {
                            let hp = Pos2::new(c_scr.x + sign * rx_px, c_scr.y);
                            let hr = Rect::from_center_size(hp, Vec2::splat(14.0));
                            let resp = ui.interact(
                                hr,
                                ui.make_persistent_id(("rad_rx_h", m_i, p_idx, h_i)),
                                Sense::drag(),
                            );
                            if resp.hovered() || resp.dragged() {
                                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                            }
                            painter.circle_filled(hp, 4.2, to_color32(palette.selection));
                            if resp.dragged() {
                                rad.radius_x = (rad.radius_x
                                    + sign * resp.drag_delta().x / img_rect.width().max(1.0))
                                .clamp(0.02, 0.95);
                                changed = true;
                            }
                        }

                        // Top & Bottom `radius_y` handles
                        for (h_i, sign) in [(0usize, -1.0f32), (1, 1.0)] {
                            let hp = Pos2::new(c_scr.x, c_scr.y + sign * ry_px);
                            let hr = Rect::from_center_size(hp, Vec2::splat(14.0));
                            let resp = ui.interact(
                                hr,
                                ui.make_persistent_id(("rad_ry_h", m_i, p_idx, h_i)),
                                Sense::drag(),
                            );
                            if resp.hovered() || resp.dragged() {
                                ui.ctx().set_cursor_icon(CursorIcon::ResizeVertical);
                            }
                            painter.circle_filled(hp, 4.2, to_color32(palette.selection));
                            if resp.dragged() {
                                rad.radius_y = (rad.radius_y
                                    + sign * resp.drag_delta().y / img_rect.height().max(1.0))
                                .clamp(0.02, 0.95);
                                changed = true;
                            }
                        }

                        // Inner feather handle along +X axis
                        let fp = Pos2::new(c_scr.x + rx_px * f_scale, c_scr.y);
                        let fr = Rect::from_center_size(fp, Vec2::splat(13.0));
                        let f_resp = ui.interact(
                            fr,
                            ui.make_persistent_id(("rad_fth_h", m_i, p_idx)),
                            Sense::drag(),
                        );
                        painter.circle_filled(fp, 3.6, to_color32(palette.accent));
                        if f_resp.dragged() {
                            rad.feather =
                                (rad.feather - f_resp.drag_delta().x / rx_px.max(8.0)).clamp(0.02, 0.95);
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    // C. Pre-Film Repair Spot / Scratch Placement, Target Drag & Clone Source Handle (`<= 64` vertices)
    if active_tool == ActiveCanvasTool::RepairDust && canvas_resp.clicked() {
        if let Some(p) = canvas_resp
            .interact_pointer_pos()
            .filter(|p| img_rect.contains(*p))
        {
            let uv = to_uv(p);
            edit.repairs.push(RepairItem {
                id: Uuid::new_v4(),
                enabled: true,
                sensitivity: tool_cfg.repair_sensitivity,
                kind: RepairKind::Dust {
                    center: uv,
                    radius: tool_cfg.repair_dust_radius,
                    source_offset: [0.025, 0.0],
                },
            });
            changed = true;
        }
    } else if active_tool == ActiveCanvasTool::RepairScratch {
        if canvas_resp.drag_started() {
            if let Some(p) = canvas_resp
                .interact_pointer_pos()
                .filter(|p| img_rect.contains(*p))
            {
                let uv = to_uv(p);
                edit.repairs.push(RepairItem {
                    id: Uuid::new_v4(),
                    enabled: true,
                    sensitivity: tool_cfg.repair_sensitivity,
                    kind: RepairKind::Scratch {
                        points: vec![uv],
                        width: tool_cfg.repair_scratch_width,
                        source_offset: [0.025, 0.0],
                    },
                });
                changed = true;
            }
        } else if canvas_resp.dragged() {
            if let Some(p) = canvas_resp
                .interact_pointer_pos()
                .filter(|p| img_rect.contains(*p))
            {
                let uv = to_uv(p);
                if let Some(RepairItem {
                    kind: RepairKind::Scratch { points, .. },
                    ..
                }) = edit.repairs.last_mut()
                {
                    if append_scratch_point(points, uv) {
                        changed = true;
                    }
                }
            }
        } else if canvas_resp.clicked() {
            if let Some(p) = canvas_resp
                .interact_pointer_pos()
                .filter(|p| img_rect.contains(*p))
            {
                let uv = to_uv(p);
                let uv2 = [(uv[0] + 0.03).clamp(0.0, 1.0), uv[1]];
                edit.repairs.push(RepairItem {
                    id: Uuid::new_v4(),
                    enabled: true,
                    sensitivity: tool_cfg.repair_sensitivity,
                    kind: RepairKind::Scratch {
                        points: vec![uv, uv2],
                        width: tool_cfg.repair_scratch_width,
                        source_offset: [0.025, 0.0],
                    },
                });
                changed = true;
            }
        }
    }

    if tool_cfg.repair_show_outlines {
        for (r_i, rep) in edit.repairs.iter_mut().enumerate() {
            if !rep.enabled {
                continue;
            }
            let picked = selected_layer == SelectedLayerRow::Repair(r_i);
            let col = if picked {
                to_color32(palette.accent)
            } else {
                Color32::from_white_alpha(180)
            };
            match &mut rep.kind {
                RepairKind::Dust {
                    center,
                    radius,
                    source_offset,
                } => {
                    let cp = to_scr(*center);
                    let src_uv = [
                        (center[0] + source_offset[0]).clamp(0.0, 1.0),
                        (center[1] + source_offset[1]).clamp(0.0, 1.0),
                    ];
                    let sp = to_scr(src_uv);
                    let rp = (*radius * img_rect.width().max(img_rect.height())).max(5.5);
                    painter.circle_stroke(cp, rp, Stroke::new(1.5, col));

                    if picked {
                        painter.line_segment([cp, sp], Stroke::new(1.1, col));
                        draw_dashed_circle(
                            painter,
                            sp,
                            rp,
                            12,
                            Stroke::new(1.2, Color32::from_white_alpha(190)),
                        );
                        painter.circle_filled(sp, 3.2, to_color32(palette.selection));

                        // Interactive drag on dust target center
                        let dst_hit = Rect::from_center_size(cp, Vec2::splat((rp * 2.0).max(14.0)));
                        let dst_resp = ui.interact(
                            dst_hit,
                            ui.make_persistent_id(("rep_dust_dst", r_i)),
                            Sense::drag(),
                        );
                        if dst_resp.dragged() {
                            center[0] = (center[0]
                                + dst_resp.drag_delta().x / img_rect.width().max(1.0))
                            .clamp(0.01, 0.99);
                            center[1] = (center[1]
                                + dst_resp.drag_delta().y / img_rect.height().max(1.0))
                            .clamp(0.01, 0.99);
                            changed = true;
                        }

                        // Interactive drag on clone source circle (`source_offset`)
                        let src_hit = Rect::from_center_size(sp, Vec2::splat((rp * 2.0).max(16.0)));
                        let src_resp = ui.interact(
                            src_hit,
                            ui.make_persistent_id(("rep_dust_src", r_i)),
                            Sense::drag(),
                        );
                        if src_resp.hovered() || src_resp.dragged() {
                            ui.ctx().set_cursor_icon(CursorIcon::Grab);
                        }
                        if src_resp.dragged() {
                            source_offset[0] = (source_offset[0]
                                + src_resp.drag_delta().x / img_rect.width().max(1.0))
                            .clamp(-0.5, 0.5);
                            source_offset[1] = (source_offset[1]
                                + src_resp.drag_delta().y / img_rect.height().max(1.0))
                            .clamp(-0.5, 0.5);
                            changed = true;
                        }
                    }
                }
                RepairKind::Scratch {
                    points,
                    source_offset,
                    ..
                } => {
                    let pts: Vec<Pos2> = points.iter().copied().map(to_scr).collect();
                    if pts.len() >= 2 {
                        painter.add(Shape::line(pts.clone(), Stroke::new(2.2, col)));
                        if picked {
                            let mid_uv = points[points.len() / 2];
                            let src_p = to_scr([
                                (mid_uv[0] + source_offset[0]).clamp(0.0, 1.0),
                                (mid_uv[1] + source_offset[1]).clamp(0.0, 1.0),
                            ]);
                            let mid_p = to_scr(mid_uv);
                            painter.line_segment([mid_p, src_p], Stroke::new(1.0, col));
                            painter.circle_filled(src_p, 4.0, to_color32(palette.selection));
                            let sh_r = Rect::from_center_size(src_p, Vec2::splat(16.0));
                            let sh_resp = ui.interact(
                                sh_r,
                                ui.make_persistent_id(("rep_scr_src", r_i)),
                                Sense::drag(),
                            );
                            if sh_resp.dragged() {
                                source_offset[0] = (source_offset[0]
                                    + sh_resp.drag_delta().x / img_rect.width().max(1.0))
                                .clamp(-0.5, 0.5);
                                source_offset[1] = (source_offset[1]
                                    + sh_resp.drag_delta().y / img_rect.height().max(1.0))
                                .clamp(-0.5, 0.5);
                                changed = true;
                            }
                        }
                    }
                }
            }
        }
    }

    // D. Watermark Rendering + Interactive Drag & Safe-Margin Guides
    for (w_i, wm) in edit.watermarks.iter_mut().enumerate() {
        if !wm.enabled {
            continue;
        }
        let base_anchor = match wm.anchor {
            WatermarkAnchor::TopLeft => Pos2::new(img_rect.left() + 48.0, img_rect.top() + 28.0),
            WatermarkAnchor::TopCenter => Pos2::new(img_rect.center().x, img_rect.top() + 28.0),
            WatermarkAnchor::TopRight => Pos2::new(img_rect.right() - 64.0, img_rect.top() + 28.0),
            WatermarkAnchor::MiddleLeft => Pos2::new(img_rect.left() + 48.0, img_rect.center().y),
            WatermarkAnchor::Center => img_rect.center(),
            WatermarkAnchor::MiddleRight => Pos2::new(img_rect.right() - 64.0, img_rect.center().y),
            WatermarkAnchor::BottomLeft => {
                Pos2::new(img_rect.left() + 48.0, img_rect.bottom() - 28.0)
            }
            WatermarkAnchor::BottomCenter => {
                Pos2::new(img_rect.center().x, img_rect.bottom() - 28.0)
            }
            WatermarkAnchor::BottomRight => {
                Pos2::new(img_rect.right() - 64.0, img_rect.bottom() - 28.0)
            }
        };
        let pos = base_anchor + Vec2::new(wm.offset_x, wm.offset_y);
        let font_sz = (img_rect.height().min(img_rect.width()) * wm.scale * 0.35).clamp(11.0, 48.0);
        let label_txt = match &wm.fill {
            WatermarkFill::Text { content, .. } => content.as_str(),
            WatermarkFill::Picture { asset_id } => std::path::Path::new(asset_id)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(asset_id.as_str()),
        };
        let alpha_u8 = (wm.opacity.clamp(0.0, 1.0) * 255.0) as u8;
        let galley = painter.layout_no_wrap(
            label_txt.to_owned(),
            FontId::new(font_sz, FontFamily::Proportional),
            Color32::from_white_alpha(alpha_u8),
        );
        let wm_rect = Rect::from_center_size(pos, galley.size() + Vec2::new(12.0, 6.0));
        painter.galley(
            pos - galley.size() * 0.5,
            galley,
            Color32::from_white_alpha(alpha_u8),
        );

        if selected_layer == SelectedLayerRow::Watermark(w_i) {
            painter.rect_stroke(
                wm_rect,
                CornerRadius::same(3),
                Stroke::new(1.3, to_color32(palette.selection_frame)),
                egui::StrokeKind::Outside,
            );
            let wm_resp = ui.interact(
                wm_rect,
                ui.make_persistent_id(("wm_canvas_drag", w_i)),
                Sense::drag(),
            );
            if wm_resp.hovered() || wm_resp.dragged() {
                ui.ctx().set_cursor_icon(CursorIcon::Move);
            }
            if wm_resp.dragged() {
                wm.offset_x += wm_resp.drag_delta().x;
                wm.offset_y += wm_resp.drag_delta().y;
                changed = true;
            }
        }
    }

    changed
}

fn draw_dashed_circle(
    painter: &egui::Painter,
    center: Pos2,
    radius: f32,
    dash_count: usize,
    stroke: Stroke,
) {
    let n = dash_count.max(6);
    for k in 0..n {
        let a0 = (k as f32 / n as f32) * std::f32::consts::TAU;
        let a1 = ((k as f32 + 0.52) / n as f32) * std::f32::consts::TAU;
        painter.line_segment(
            [
                Pos2::new(center.x + radius * a0.cos(), center.y + radius * a0.sin()),
                Pos2::new(center.x + radius * a1.cos(), center.y + radius * a1.sin()),
            ],
            stroke,
        );
    }
}

/// Appends `uv` onto a scratch polyline while enforcing minimum spacing and `RepairItem::MAX_SCRATCH_POINTS` (`<= 64`).
pub fn append_scratch_point(points: &mut Vec<[f32; 2]>, uv: [f32; 2]) -> bool {
    if points.len() >= RepairItem::MAX_SCRATCH_POINTS {
        return false;
    }
    let clamped = [uv[0].clamp(0.0, 1.0), uv[1].clamp(0.0, 1.0)];
    if let Some(&last) = points.last() {
        let dx = clamped[0] - last[0];
        let dy = clamped[1] - last[1];
        if (dx * dx + dy * dy) < 1.6e-5 {
            return false;
        }
    }
    points.push(clamped);
    true
}
