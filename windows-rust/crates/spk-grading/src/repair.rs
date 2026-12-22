//! Pre-film Chebyshev SOR log-exposure Poisson `RepairPass` (`RepairPass.swift`), morphological
//! auto dust/scratch `RepairDetect` (`RepairDetect.swift`), and `SceneLayerHost`
//! (`SceneLayerHost.swift` + `SceneLayerWire.swift`) strictly enforcing `ConvexQuad` (`Ask.inside`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use half::f16;
use parking_lot::Mutex;
use uuid::Uuid;
use wgpu::util::DeviceExt;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{ConvexQuad, RepairItem, RepairKind};
use spk_contracts::traits::SceneMaskPlane;
use spk_contracts::SpkError;

const REPAIR_POISSON_WGSL: &str = include_str!("shaders/repair_poisson.wgsl");
const SCENE_LAYERS_HOST_WGSL: &str = include_str!("shaders/spk_scene_layers_host.wgsl");

/// Downloads any `Rgba16Float`, `Rgba32Float`, or `Rgba8Unorm` `GpuImageHandle` to tight `[f32; 4]` pixels.
pub fn read_gpu_image_rgba_f32(
    gpu: &GpuContext,
    img: &GpuImageHandle,
) -> Result<Vec<[f32; 4]>, SpkError> {
    let w = img.width;
    let h = img.height;
    let bpp: u32 = match img.format {
        wgpu::TextureFormat::Rgba16Float => 8,
        wgpu::TextureFormat::Rgba32Float => 16,
        wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => 4,
        other => {
            return Err(SpkError::Gpu(format!(
                "unsupported texture format for f32 readback: {other:?}"
            )));
        }
    };
    let unpadded_bpr = w * bpp;
    let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
    let buf_size = (padded_bpr as u64) * (h as u64);

    let staging = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("spk-img-readback-staging"),
        size: buf_size.max(4),
        usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let mut enc = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("spk-img-readback-enc"),
        });
    enc.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: &img.texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &staging,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bpr),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
    );
    gpu.queue.submit(std::iter::once(enc.finish()));

    let slice = staging.slice(..);
    slice.map_async(wgpu::MapMode::Read, |_| {});
    gpu.device
        .poll(wgpu::PollType::Wait {
            submission_index: None,
            timeout: None,
        })
        .map_err(|e| SpkError::Gpu(format!("readback poll failed: {e}")))?;

    let mapped = slice
        .get_mapped_range()
        .map_err(|e| SpkError::Gpu(format!("readback map failed: {e}")))?;

    let mut out = Vec::with_capacity((w as usize) * (h as usize));
    for y in 0..h as usize {
        let row = &mapped[y * (padded_bpr as usize)..y * (padded_bpr as usize) + (unpadded_bpr as usize)];
        match img.format {
            wgpu::TextureFormat::Rgba16Float => {
                let words: &[u16] = bytemuck::cast_slice(row);
                for px in words.chunks_exact(4) {
                    out.push([
                        f16::from_bits(px[0]).to_f32(),
                        f16::from_bits(px[1]).to_f32(),
                        f16::from_bits(px[2]).to_f32(),
                        f16::from_bits(px[3]).to_f32(),
                    ]);
                }
            }
            wgpu::TextureFormat::Rgba32Float => {
                let floats: &[f32] = bytemuck::cast_slice(row);
                for px in floats.chunks_exact(4) {
                    out.push([px[0], px[1], px[2], px[3]]);
                }
            }
            wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba8UnormSrgb => {
                for px in row.chunks_exact(4) {
                    out.push([
                        (px[0] as f32) / 255.0,
                        (px[1] as f32) / 255.0,
                        (px[2] as f32) / 255.0,
                        (px[3] as f32) / 255.0,
                    ]);
                }
            }
            _ => unreachable!(),
        }
    }
    drop(mapped);
    staging.unmap();
    Ok(out)
}

/// Uploads tight `[f32; 4]` pixels into a `Rgba16Float` `GpuImageHandle` with full compute/storage usage.
pub fn upload_rgba16f_gpu_image(
    gpu: &GpuContext,
    width: u32,
    height: u32,
    pixels: &[[f32; 4]],
    stamp: impl Into<String>,
) -> GpuImageHandle {
    let unpadded_bpr = width * 8;
    let padded_bpr = unpadded_bpr.div_ceil(256) * 256;
    let mut bytes = vec![0u8; (padded_bpr * height) as usize];

    for y in 0..height as usize {
        let dst_row = &mut bytes[y * (padded_bpr as usize)..y * (padded_bpr as usize) + (unpadded_bpr as usize)];
        let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst_row);
        let row_px = &pixels[y * (width as usize)..(y + 1) * (width as usize)];
        for (i, px) in row_px.iter().enumerate() {
            dst_u16[i * 4] = f16::from_f32(px[0]).to_bits();
            dst_u16[i * 4 + 1] = f16::from_f32(px[1]).to_bits();
            dst_u16[i * 4 + 2] = f16::from_f32(px[2]).to_bits();
            dst_u16[i * 4 + 3] = f16::from_f32(px[3]).to_bits();
        }
    }

    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spk-rgba16f-tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba16Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST
            | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &bytes,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(padded_bpr),
            rows_per_image: Some(height),
        },
        wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );
    GpuImageHandle::from_texture(
        tex,
        width,
        height,
        wgpu::TextureFormat::Rgba16Float,
        stamp,
    )
}

#[inline]
fn to_log_exp(rgb: [f32; 3]) -> [f32; 3] {
    [
        (rgb[0].max(0.0) + 1e-4).ln(),
        (rgb[1].max(0.0) + 1e-4).ln(),
        (rgb[2].max(0.0) + 1e-4).ln(),
    ]
}

#[inline]
fn dist_point_to_segment_px(px: f32, py: f32, a: [f32; 2], b: [f32; 2]) -> f32 {
    let vx = b[0] - a[0];
    let vy = b[1] - a[1];
    let l2 = vx * vx + vy * vy;
    if l2 <= 1e-8 {
        return ((px - a[0]).powi(2) + (py - a[1]).powi(2)).sqrt();
    }
    let t = (((px - a[0]) * vx + (py - a[1]) * vy) / l2).clamp(0.0, 1.0);
    let qx = a[0] + t * vx;
    let qy = a[1] + t * vy;
    ((px - qx).powi(2) + (py - qy).powi(2)).sqrt()
}

/// Chebyshev SOR optimal relaxation factor `omega = 2 / (1 + sin(pi / (2R + 3)))` (`RepairPass.swift`).
#[inline]
pub fn chebyshev_sor_omega(radius_px: f32) -> f32 {
    let r = radius_px.max(1.0) as f64;
    let s = (std::f64::consts::PI / (2.0 * r + 3.0)).sin();
    (2.0 / (1.0 + s)).clamp(1.0, 1.97) as f32
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct RepairBoxUniformsGpu {
    img_w: u32,
    img_h: u32,
    box_x0: u32,
    box_y0: u32,
    box_w: u32,
    box_h: u32,
    parity: u32,
    _pad0: u32,
    omega: f32,
    _p1: f32,
    _p2: f32,
    _p3: f32,
    q01: [f32; 4],
    q23: [f32; 4],
}

struct RepairPipelines {
    p_sor: wgpu::ComputePipeline,
    p_commit: wgpu::ComputePipeline,
}

/// Pre-film log-exposure Chebyshev SOR Poisson `RepairPass` with strict `ConvexQuad` cut-edge isolation.
pub struct RepairPass {
    pipes: Mutex<Option<RepairPipelines>>,
}

impl std::fmt::Debug for RepairPass {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RepairPass").finish()
    }
}

impl Default for RepairPass {
    fn default() -> Self {
        Self::new()
    }
}

impl RepairPass {
    pub const RESIDUAL_TOL: f32 = 5e-4;

    pub fn new() -> Self {
        Self {
            pipes: Mutex::new(None),
        }
    }

    fn ensure_pipelines(&self, device: &wgpu::Device) {
        let mut guard = self.pipes.lock();
        if guard.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-repair-poisson-wgsl"),
            source: wgpu::ShaderSource::Wgsl(REPAIR_POISSON_WGSL.into()),
        });
        let p_sor = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("repair_sor_rb"),
            layout: None,
            module: &shader,
            entry_point: Some("repair_sor_rb"),
            compilation_options: Default::default(),
            cache: None,
        });
        let p_commit = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("repair_commit_box"),
            layout: None,
            module: &shader,
            entry_point: Some("repair_commit_box"),
            compilation_options: Default::default(),
            cache: None,
        });
        *guard = Some(RepairPipelines { p_sor, p_commit });
    }

    /// Evaluates distance `d_px` and pixel bounding box `(x0, y0, x1_incl, y1_incl, r_px)` for one `RepairItem`.
    fn item_geometry(
        item: &RepairItem,
        w: u32,
        h: u32,
    ) -> Option<(u32, u32, u32, u32, f32, [f32; 2], Vec<[f32; 2]>)> {
        if !item.enabled || w == 0 || h == 0 {
            return None;
        }
        let wf = w as f32;
        let hf = h as f32;
        let long = w.max(h) as f32;
        match &item.kind {
            RepairKind::Dust {
                center,
                radius,
                source_offset,
            } => {
                let r_px = (radius.max(0.0) * long).clamp(1.0, 256.0);
                let cx = center[0] * wf;
                let cy = center[1] * hf;
                let pad = r_px + 2.5;
                let x0 = ((cx - pad).floor().max(0.0) as u32).min(w - 1);
                let y0 = ((cy - pad).floor().max(0.0) as u32).min(h - 1);
                let x1 = ((cx + pad).ceil().max(0.0) as u32).min(w - 1);
                let y1 = ((cy + pad).ceil().max(0.0) as u32).min(h - 1);
                Some((x0, y0, x1, y1, r_px, *source_offset, vec![[cx, cy]]))
            }
            RepairKind::Scratch {
                points,
                width,
                source_offset,
            } => {
                if points.is_empty() {
                    return None;
                }
                let r_px = (width.max(0.0) * 0.5 * long).clamp(1.25, 192.0);
                let pts_px: Vec<[f32; 2]> = points
                    .iter()
                    .take(RepairItem::MAX_SCRATCH_POINTS)
                    .map(|p| [p[0] * wf, p[1] * hf])
                    .collect();
                let mut min_x = f32::INFINITY;
                let mut min_y = f32::INFINITY;
                let mut max_x = f32::NEG_INFINITY;
                let mut max_y = f32::NEG_INFINITY;
                for p in &pts_px {
                    min_x = min_x.min(p[0]);
                    min_y = min_y.min(p[1]);
                    max_x = max_x.max(p[0]);
                    max_y = max_y.max(p[1]);
                }
                let pad = r_px + 2.5;
                let x0 = ((min_x - pad).floor().max(0.0) as u32).min(w - 1);
                let y0 = ((min_y - pad).floor().max(0.0) as u32).min(h - 1);
                let x1 = ((max_x + pad).ceil().max(0.0) as u32).min(w - 1);
                let y1 = ((max_y + pad).ceil().max(0.0) as u32).min(h - 1);
                Some((x0, y0, x1, y1, r_px, *source_offset, pts_px))
            }
        }
    }

    #[inline]
    fn dist_to_pts(px: f32, py: f32, pts_px: &[[f32; 2]]) -> f32 {
        if pts_px.len() == 1 {
            return ((px - pts_px[0][0]).powi(2) + (py - pts_px[0][1]).powi(2)).sqrt();
        }
        let mut best = f32::INFINITY;
        for seg in pts_px.windows(2) {
            let d = dist_point_to_segment_px(px, py, seg[0], seg[1]);
            if d < best {
                best = d;
            }
        }
        best
    }

    /// Searches the `8R` annular neighborhood for the lowest-SSD clean donor offset `(dx, dy)`
    /// strictly inside `crop_quad` and outside all active repair holes (`RepairPass.swift`).
    fn choose_shift_px(
        w: usize,
        h: usize,
        x0: usize,
        y0: usize,
        bw: usize,
        bh: usize,
        r_px: f32,
        manual_offset_norm: [f32; 2],
        pts_px: &[[f32; 2]],
        inside_img: &[bool],
        any_hole_img: &[bool],
        img_log: &[[f32; 3]],
    ) -> Option<(i32, i32)> {
        // Collect hole + 3-px annular collar sample coordinates
        let mut hole_coords = Vec::new();
        let mut collar_coords = Vec::new();
        for by in 0..bh {
            let py = y0 + by;
            for bx in 0..bw {
                let px = x0 + bx;
                if !inside_img[py * w + px] {
                    continue;
                }
                let d = Self::dist_to_pts(px as f32 + 0.5, py as f32 + 0.5, pts_px);
                if d < r_px + 0.5 {
                    hole_coords.push((px as i32, py as i32));
                } else if d <= r_px + 3.5 && !any_hole_img[py * w + px] {
                    collar_coords.push((px as i32, py as i32));
                }
            }
        }
        if hole_coords.is_empty() {
            return None;
        }

        let shift_is_clean = |dx: i32, dy: i32| -> bool {
            if dx == 0 && dy == 0 {
                return false;
            }
            for &(hx, hy) in &hole_coords {
                let sx = hx + dx;
                let sy = hy + dy;
                if sx < 0 || sy < 0 || (sx as usize) >= w || (sy as usize) >= h {
                    return false;
                }
                let idx = (sy as usize) * w + (sx as usize);
                if !inside_img[idx] || any_hole_img[idx] {
                    return false;
                }
            }
            true
        };

        // 1. Honor explicit user `source_offset` if valid inside `crop_quad` and clean.
        if manual_offset_norm[0].abs() > 1e-6 || manual_offset_norm[1].abs() > 1e-6 {
            let mdx = (manual_offset_norm[0] * (w as f32)).round() as i32;
            let mdy = (manual_offset_norm[1] * (h as f32)).round() as i32;
            if shift_is_clean(mdx, mdy) {
                return Some((mdx, mdy));
            }
        }

        // 2. Annular `1.8R .. 8.0R` golden-spiral multi-ring SSD search in log-exposure space.
        let r_min = (1.8 * r_px).max(2.0);
        let r_max = (8.0 * r_px).max(r_min + 4.0);
        let mut best_shift: Option<(i32, i32)> = None;
        let mut best_cost = f32::INFINITY;

        let rings = 6usize;
        let angles_per_ring = 16usize;
        for ri in 0..rings {
            let frac = (ri as f32) / ((rings - 1).max(1) as f32);
            let rad = r_min + frac * (r_max - r_min);
            for ai in 0..angles_per_ring {
                let ang = ((ai as f32) + 0.5 * (ri as f32))
                    * (2.0 * std::f32::consts::PI / (angles_per_ring as f32));
                let dx = (rad * ang.cos()).round() as i32;
                let dy = (rad * ang.sin()).round() as i32;
                if !shift_is_clean(dx, dy) {
                    continue;
                }
                let mut ssd = 0.0f32;
                let mut valid_collar = 0u32;
                for &(cx, cy) in &collar_coords {
                    let sx = cx + dx;
                    let sy = cy + dy;
                    if sx < 0 || sy < 0 || (sx as usize) >= w || (sy as usize) >= h {
                        continue;
                    }
                    let sidx = (sy as usize) * w + (sx as usize);
                    if !inside_img[sidx] || any_hole_img[sidx] {
                        continue;
                    }
                    let c_val = img_log[(cy as usize) * w + (cx as usize)];
                    let s_val = img_log[sidx];
                    let dr = c_val[0] - s_val[0];
                    let dg = c_val[1] - s_val[1];
                    let db = c_val[2] - s_val[2];
                    ssd += dr * dr + dg * dg + db * db;
                    valid_collar += 1;
                }
                let mean_ssd = if valid_collar > 0 {
                    ssd / (valid_collar as f32)
                } else {
                    0.05
                };
                // Mild distance regularization prefers closer clean patches when texture matches equally
                let dist_pen = 1e-4 * ((dx * dx + dy * dy) as f32).sqrt() / r_px.max(1.0);
                let cost = mean_ssd + dist_pen;
                if cost < best_cost {
                    best_cost = cost;
                    best_shift = Some((dx, dy));
                }
            }
        }
        best_shift
    }

    /// Executes log-exposure `8R` patch search + GPU Chebyshev Red-Black SOR Poisson healing
    /// over `raw_linear`, strictly enforcing `crop_quad` (`ConvexQuad::contains`) so zero pixels
    /// outside the cut edge are ever read or modified.
    pub fn apply(
        &self,
        gpu: &GpuContext,
        raw_linear: &GpuImageHandle,
        repairs: &[RepairItem],
        crop_quad: Option<ConvexQuad>,
    ) -> Result<GpuImageHandle, SpkError> {
        let active: Vec<&RepairItem> = repairs.iter().filter(|r| r.enabled).collect();
        if active.is_empty() {
            return Ok(raw_linear.clone());
        }

        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let w = raw_linear.width as usize;
        let h = raw_linear.height as usize;
        let quad = crop_quad.unwrap_or_default();

        let base_rgba = read_gpu_image_rgba_f32(gpu, raw_linear)?;

        // Precompute `ConvexQuad::contains` (`Ask.inside`) and global hole occupancy mask
        let mut inside_img = vec![false; w * h];
        for y in 0..h {
            let ny = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let nx = (x as f32 + 0.5) / (w as f32);
                inside_img[y * w + x] = quad.contains(nx, ny);
            }
        }

        let geoms: Vec<_> = active
            .iter()
            .filter_map(|it| Self::item_geometry(it, raw_linear.width, raw_linear.height))
            .collect();
        if geoms.is_empty() {
            return Ok(raw_linear.clone());
        }

        let mut any_hole_img = vec![false; w * h];
        for &(x0, y0, x1, y1, r_px, _, ref pts_px) in &geoms {
            for py in y0..=y1 {
                for px in x0..=x1 {
                    let idx = (py as usize) * w + (px as usize);
                    if !inside_img[idx] {
                        continue;
                    }
                    let d = Self::dist_to_pts(px as f32 + 0.5, py as f32 + 0.5, pts_px);
                    if d < r_px + 0.5 {
                        any_hole_img[idx] = true;
                    }
                }
            }
        }

        // Log-exposure plane ONLY populated for `inside_img[idx] == true` (sentinel 0 outside so
        // out-of-quad data cannot even exist in `img_log`).
        let mut img_log = vec![[0.0f32; 3]; w * h];
        for i in 0..w * h {
            if inside_img[i] {
                let px = base_rgba[i];
                img_log[i] = to_log_exp([px[0], px[1], px[2]]);
            }
        }

        // Allocate ONE working output `Rgba16Float` texture for all repair items (copied once from `raw_linear`)
        // instead of allocating a full-frame texture and running a full-frame commit shader per dust spot.
        let src_f16 = if raw_linear.format == wgpu::TextureFormat::Rgba16Float {
            raw_linear.clone()
        } else {
            upload_rgba16f_gpu_image(
                gpu,
                raw_linear.width,
                raw_linear.height,
                &base_rgba,
                format!("{}-f16", raw_linear.stamp),
            )
        };
        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-repair-out-tex"),
            size: wgpu::Extent3d {
                width: raw_linear.width,
                height: raw_linear.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut init_enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk-repair-init-copy"),
                });
            init_enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &src_f16.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &out_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: raw_linear.width,
                    height: raw_linear.height,
                    depth_or_array_layers: 1,
                },
            );
            gpu.queue.submit(std::iter::once(init_enc.finish()));
        }
        let mut healed_count = 0usize;

        for (item_idx, &(bx0_raw, by0_raw, bx1_raw, by1_raw, r_px, src_off, ref pts_px)) in
            geoms.iter().enumerate()
        {
            // Expand box by 1 pixel on each side for known Dirichlet boundary around `Omega`
            let bx0 = bx0_raw.saturating_sub(1) as usize;
            let by0 = by0_raw.saturating_sub(1) as usize;
            let bx1 = ((bx1_raw + 1) as usize).min(w - 1);
            let by1 = ((by1_raw + 1) as usize).min(h - 1);
            let bw = bx1 - bx0 + 1;
            let bh = by1 - by0 + 1;
            let box_len = bw * bh;

            let mut hole_alpha = vec![0.0f32; box_len];
            let mut quad_inside = vec![0u32; box_len];
            let mut boundary_log = vec![[0.0f32; 4]; box_len];
            let mut has_interior = false;
            let mut clean_in_quad_sum = [0.0f64; 3];
            let mut clean_in_quad_cnt = 0u32;

            for ly in 0..bh {
                let py = by0 + ly;
                for lx in 0..bw {
                    let px = bx0 + lx;
                    let g_idx = py * w + px;
                    let l_idx = ly * bw + lx;
                    if !inside_img[g_idx] {
                        continue;
                    }
                    quad_inside[l_idx] = 1;
                    let e = img_log[g_idx];
                    boundary_log[l_idx] = [e[0], e[1], e[2], 1.0];

                    let d = Self::dist_to_pts(px as f32 + 0.5, py as f32 + 0.5, pts_px);
                    let a = (r_px + 0.5 - d).clamp(0.0, 1.0);
                    hole_alpha[l_idx] = a;
                    if a > 0.0 {
                        has_interior = true;
                    } else if !any_hole_img[g_idx] {
                        clean_in_quad_sum[0] += e[0] as f64;
                        clean_in_quad_sum[1] += e[1] as f64;
                        clean_in_quad_sum[2] += e[2] as f64;
                        clean_in_quad_cnt += 1;
                    }
                }
            }
            if !has_interior {
                continue;
            }

            let shift = Self::choose_shift_px(
                w,
                h,
                bx0,
                by0,
                bw,
                bh,
                r_px,
                src_off,
                pts_px,
                &inside_img,
                &any_hole_img,
                &img_log,
            );

            // Fallback constant zero-Laplacian (harmonic inpaint) when crop quad is too tight for a donor patch
            let fallback_e = if clean_in_quad_cnt > 0 {
                let inv = 1.0 / (clean_in_quad_cnt as f64);
                [
                    (clean_in_quad_sum[0] * inv) as f32,
                    (clean_in_quad_sum[1] * inv) as f32,
                    (clean_in_quad_sum[2] * inv) as f32,
                ]
            } else {
                to_log_exp([0.18, 0.18, 0.18])
            };

            let mut donor_log = vec![[fallback_e[0], fallback_e[1], fallback_e[2], 1.0]; box_len];
            let mut sol_init = boundary_log.clone();

            for ly in 0..bh {
                let py = by0 + ly;
                for lx in 0..bw {
                    let px = bx0 + lx;
                    let l_idx = ly * bw + lx;
                    if quad_inside[l_idx] == 0 {
                        continue;
                    }
                    let donor_e = if let Some((dx, dy)) = shift {
                        let sx = (px as i32 + dx).clamp(0, w as i32 - 1) as usize;
                        let sy = (py as i32 + dy).clamp(0, h as i32 - 1) as usize;
                        let s_idx = sy * w + sx;
                        if inside_img[s_idx] && !any_hole_img[s_idx] {
                            img_log[s_idx]
                        } else {
                            fallback_e
                        }
                    } else {
                        // Pure Laplace solver (`g = const` => `g_p - g_q = 0`)
                        fallback_e
                    };
                    donor_log[l_idx] = [donor_e[0], donor_e[1], donor_e[2], 1.0];
                    if hole_alpha[l_idx] > 0.0 {
                        sol_init[l_idx] = [donor_e[0], donor_e[1], donor_e[2], 1.0];
                    }
                }
            }

            let omega = chebyshev_sor_omega(r_px);
            let max_iters = ((6.0 * r_px + 28.0).ceil() as usize).clamp(36, 360);

            let alpha_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-alpha"),
                    contents: bytemuck::cast_slice(&hole_alpha),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let quad_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-quad"),
                    contents: bytemuck::cast_slice(&quad_inside),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let bound_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-bound"),
                    contents: bytemuck::cast_slice(&boundary_log),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let donor_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-donor"),
                    contents: bytemuck::cast_slice(&donor_log),
                    usage: wgpu::BufferUsages::STORAGE,
                });
            let sol_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-sol"),
                    contents: bytemuck::cast_slice(&sol_init),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                });
            let res_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-repair-res"),
                size: 4,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let res_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-repair-res-rb"),
                size: 4,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let make_u = |parity: u32| RepairBoxUniformsGpu {
                img_w: raw_linear.width,
                img_h: raw_linear.height,
                box_x0: bx0 as u32,
                box_y0: by0 as u32,
                box_w: bw as u32,
                box_h: bh as u32,
                parity,
                _pad0: 0,
                omega,
                _p1: 0.0,
                _p2: 0.0,
                _p3: 0.0,
                q01: [
                    quad.corners[0][0],
                    quad.corners[0][1],
                    quad.corners[1][0],
                    quad.corners[1][1],
                ],
                q23: [
                    quad.corners[2][0],
                    quad.corners[2][1],
                    quad.corners[3][0],
                    quad.corners[3][1],
                ],
            };
            let u_red_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-u-red"),
                    contents: bytemuck::bytes_of(&make_u(0)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let u_blk_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-repair-u-blk"),
                    contents: bytemuck::bytes_of(&make_u(1)),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            let mk_sor_bg = |u_buf: &wgpu::Buffer| {
                gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("spk-repair-sor-bg"),
                    layout: &pipes.p_sor.get_bind_group_layout(0),
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: u_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: alpha_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 2,
                            resource: quad_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 3,
                            resource: bound_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 4,
                            resource: donor_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 5,
                            resource: sol_buf.as_entire_binding(),
                        },
                        wgpu::BindGroupEntry {
                            binding: 6,
                            resource: res_buf.as_entire_binding(),
                        },
                    ],
                })
            };
            let bg_red = mk_sor_bg(&u_red_buf);
            let bg_blk = mk_sor_bg(&u_blk_buf);

            let wg_bx = (bw as u32).div_ceil(16);
            let wg_by = (bh as u32).div_ceil(16);

            // Run Chebyshev Red-Black SOR in batches of 24 sweeps, checking `max_res < 5e-4`.
            let batch_sweeps = 24usize;
            let mut done_sweeps = 0usize;
            while done_sweeps < max_iters {
                let run_now = (max_iters - done_sweeps).min(batch_sweeps);
                let mut enc = gpu
                    .device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("spk-repair-sor-batch"),
                    });
                if run_now > 1 {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("repair_sor_rb_batch"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.p_sor);
                    for _ in 0..(run_now - 1) {
                        pass.set_bind_group(0, &bg_red, &[]);
                        pass.dispatch_workgroups(wg_bx, wg_by, 1);
                        pass.set_bind_group(0, &bg_blk, &[]);
                        pass.dispatch_workgroups(wg_bx, wg_by, 1);
                    }
                }
                enc.clear_buffer(&res_buf, 0, None);
                {
                    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("repair_sor_rb_final"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&pipes.p_sor);
                    pass.set_bind_group(0, &bg_red, &[]);
                    pass.dispatch_workgroups(wg_bx, wg_by, 1);
                    pass.set_bind_group(0, &bg_blk, &[]);
                    pass.dispatch_workgroups(wg_bx, wg_by, 1);
                }
                enc.copy_buffer_to_buffer(&res_buf, 0, &res_rb, 0, 4);
                gpu.queue.submit(std::iter::once(enc.finish()));

                done_sweeps += run_now;
                let slice = res_rb.slice(..);
                slice.map_async(wgpu::MapMode::Read, |_| {});
                gpu.device
                    .poll(wgpu::PollType::Wait {
                        submission_index: None,
                        timeout: None,
                    })
                    .map_err(|e| SpkError::Gpu(format!("repair SOR poll failed: {e}")))?;
                let max_res = {
                    let mapped = slice
                        .get_mapped_range()
                        .map_err(|e| SpkError::Gpu(format!("repair SOR map failed: {e}")))?;
                    let bits = u32::from_ne_bytes([mapped[0], mapped[1], mapped[2], mapped[3]]);
                    f32::from_bits(bits)
                };
                res_rb.unmap();
                if max_res <= Self::RESIDUAL_TOL {
                    break;
                }
            }

            // Copy ONLY the `(bw, bh)` sub-box out of `out_tex` as the read-only base for `repair_commit_box`,
            // then dispatch `repair_commit_box` strictly over `(bw, bh)`!
            let sub_base_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spk-repair-sub-base"),
                size: wgpu::Extent3d {
                    width: bw as u32,
                    height: bh as u32,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let sub_base_view = sub_base_tex.create_view(&wgpu::TextureViewDescriptor::default());

            let commit_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-repair-commit-bg0"),
                layout: &pipes.p_commit.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: u_red_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: alpha_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: quad_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: sol_buf.as_entire_binding(),
                    },
                ],
            });
            let commit_bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-repair-commit-bg1"),
                layout: &pipes.p_commit.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&sub_base_view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&out_view),
                    },
                ],
            });

            let sol_rb_bytes = (box_len * 16) as u64;
            let sol_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-repair-sol-rb"),
                size: sol_rb_bytes,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let mut commit_enc =
                gpu.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("spk-repair-commit-enc"),
                    });
            commit_enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &out_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: bx0 as u32,
                        y: by0 as u32,
                        z: 0,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &sub_base_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: bw as u32,
                    height: bh as u32,
                    depth_or_array_layers: 1,
                },
            );
            {
                let mut pass = commit_enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("repair_commit_box"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_commit);
                pass.set_bind_group(0, &commit_bg0, &[]);
                pass.set_bind_group(1, &commit_bg1, &[]);
                pass.dispatch_workgroups(wg_bx, wg_by, 1);
            }
            commit_enc.copy_buffer_to_buffer(&sol_buf, 0, &sol_rb, 0, sol_rb_bytes);
            gpu.queue.submit(std::iter::once(commit_enc.finish()));

            // Update `img_log` & clear `any_hole_img` for this healed item so subsequent overlapping
            // or adjacent repairs see the newly healed surface inside `crop_quad`.
            let slice = sol_rb.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            let _ = gpu.device.poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            });
            if let Ok(mapped) = slice.get_mapped_range() {
                let solved: &[[f32; 4]] = bytemuck::cast_slice(&mapped);
                for ly in 0..bh {
                    let py = by0 + ly;
                    for lx in 0..bw {
                        let px = bx0 + lx;
                        let l_idx = ly * bw + lx;
                        let g_idx = py * w + px;
                        if quad_inside[l_idx] != 0 && hole_alpha[l_idx] > 0.0 {
                            let a = hole_alpha[l_idx];
                            let s = solved[l_idx];
                            let orig_e = img_log[g_idx];
                            img_log[g_idx] = [
                                orig_e[0] + (s[0] - orig_e[0]) * a,
                                orig_e[1] + (s[1] - orig_e[1]) * a,
                                orig_e[2] + (s[2] - orig_e[2]) * a,
                            ];
                            any_hole_img[g_idx] = false;
                        }
                    }
                }
            }
            sol_rb.unmap();
            let _ = item_idx;
            healed_count += 1;
        }

        if healed_count == 0 {
            return Ok(raw_linear.clone());
        }

        Ok(GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: raw_linear.width,
            height: raw_linear.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}-rep{healed_count}", raw_linear.stamp),
        })
    }
}

// ============================================================================
// Auto Dust & Scratch Detector (`RepairDetect.swift`)
// ============================================================================

/// Automatic morphological top-hat + robust local MAD dust & scratch finder (`RepairDetect.swift`).
pub struct RepairDetect;

impl RepairDetect {
    /// Detects compact dust spots and elongated scratches inside `crop_quad` at `sensitivity` (`0..=100`).
    pub fn find_dust_and_scratches(
        width: u32,
        height: u32,
        linear_rgba: &[[f32; 4]],
        sensitivity: f32,
        crop_quad: Option<ConvexQuad>,
    ) -> Vec<RepairItem> {
        let w = width as usize;
        let h = height as usize;
        if w < 8 || h < 8 || linear_rgba.len() < w * h {
            return Vec::new();
        }
        let quad = crop_quad.unwrap_or_default();
        let sens = sensitivity.clamp(0.0, 100.0) / 100.0;
        // Higher sensitivity lowers sigma threshold from 8.5 MAD down to 3.5 MAD
        let z_thresh = 8.5 - 5.0 * sens;

        let mut log_lum = vec![0.0f32; w * h];
        let mut inside = vec![false; w * h];
        for y in 0..h {
            let ny = (y as f32 + 0.5) / (h as f32);
            for x in 0..w {
                let nx = (x as f32 + 0.5) / (w as f32);
                let idx = y * w + x;
                inside[idx] = quad.contains(nx, ny);
                let p = linear_rgba[idx];
                let y_lin = (0.2880 * p[0] + 0.7119 * p[1] + 0.0001 * p[2]).max(0.0);
                log_lum[idx] = (y_lin + 1e-4).ln();
            }
        }

        // Local 9x9 box background residual (fast separable mean)
        let r = 4usize;
        let mut h_mean = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let x0 = x.saturating_sub(r);
                let x1 = (x + r).min(w - 1);
                let mut s = 0.0f32;
                let mut c = 0u32;
                for xx in x0..=x1 {
                    if inside[y * w + xx] {
                        s += log_lum[y * w + xx];
                        c += 1;
                    }
                }
                h_mean[y * w + x] = if c > 0 { s / (c as f32) } else { log_lum[y * w + x] };
            }
        }
        let mut residual = vec![0.0f32; w * h];
        let mut abs_res_in = Vec::with_capacity(w * h);
        for y in 0..h {
            let y0 = y.saturating_sub(r);
            let y1 = (y + r).min(h - 1);
            for x in 0..w {
                let idx = y * w + x;
                if !inside[idx] {
                    continue;
                }
                let mut s = 0.0f32;
                let mut c = 0u32;
                for yy in y0..=y1 {
                    if inside[yy * w + x] {
                        s += h_mean[yy * w + x];
                        c += 1;
                    }
                }
                let bg = if c > 0 { s / (c as f32) } else { log_lum[idx] };
                let res = (log_lum[idx] - bg).abs();
                residual[idx] = res;
                abs_res_in.push(res);
            }
        }
        if abs_res_in.is_empty() {
            return Vec::new();
        }
        abs_res_in.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let med = abs_res_in[abs_res_in.len() / 2];
        let mut devs: Vec<f32> = abs_res_in.iter().map(|&v| (v - med).abs()).collect();
        devs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let mad_sigma = (devs[devs.len() / 2] * 1.4826).max(0.025);
        let cutoff = med + z_thresh * mad_sigma;

        // Extract 8-connected outlier blobs inside `crop_quad`
        let mut visited = vec![false; w * h];
        let mut items = Vec::new();
        let long = w.max(h) as f32;
        let max_blob_px = (w * h / 50).max(64);

        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let root = y * w + x;
                if !inside[root] || visited[root] || residual[root] < cutoff {
                    continue;
                }
                visited[root] = true;
                let mut stack = vec![(x, y)];
                let mut pts = Vec::new();
                let (mut x0, mut y0, mut x1, mut y1) = (x, y, x, y);
                while let Some((cx, cy)) = stack.pop() {
                    pts.push((cx, cy));
                    x0 = x0.min(cx);
                    y0 = y0.min(cy);
                    x1 = x1.max(cx);
                    y1 = y1.max(cy);
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            let nx = (cx as i32 + dx) as usize;
                            let ny = (cy as i32 + dy) as usize;
                            if nx < w && ny < h {
                                let nidx = ny * w + nx;
                                if inside[nidx] && !visited[nidx] && residual[nidx] >= cutoff * 0.8 {
                                    visited[nidx] = true;
                                    stack.push((nx, ny));
                                }
                            }
                        }
                    }
                }
                if pts.is_empty() || pts.len() > max_blob_px {
                    continue;
                }
                let bw = (x1 - x0 + 1) as f32;
                let bh = (y1 - y0 + 1) as f32;
                let aspect = bw.max(bh) / bw.min(bh).max(1.0);
                if aspect >= 3.2 && pts.len() >= 5 {
                    // Elongated scratch: project onto major axis endpoints
                    let p_start = if bw >= bh {
                        let min_pt = pts.iter().min_by_key(|p| p.0).copied().unwrap();
                        let max_pt = pts.iter().max_by_key(|p| p.0).copied().unwrap();
                        (min_pt, max_pt)
                    } else {
                        let min_pt = pts.iter().min_by_key(|p| p.1).copied().unwrap();
                        let max_pt = pts.iter().max_by_key(|p| p.1).copied().unwrap();
                        (min_pt, max_pt)
                    };
                    let width_px = ((pts.len() as f32) / bw.hypot(bh).max(1.0) * 2.2).max(2.5);
                    items.push(RepairItem {
                        id: Uuid::new_v4(),
                        enabled: true,
                        sensitivity,
                        kind: RepairKind::Scratch {
                            points: vec![
                                [
                                    (p_start.0 .0 as f32 + 0.5) / (w as f32),
                                    (p_start.0 .1 as f32 + 0.5) / (h as f32),
                                ],
                                [
                                    (p_start.1 .0 as f32 + 0.5) / (w as f32),
                                    (p_start.1 .1 as f32 + 0.5) / (h as f32),
                                ],
                            ],
                            width: width_px / long,
                            source_offset: [0.0, 0.0],
                        },
                    });
                } else {
                    // Circular dust spot
                    let mut sx = 0.0f32;
                    let mut sy = 0.0f32;
                    for &(px, py) in &pts {
                        sx += px as f32 + 0.5;
                        sy += py as f32 + 0.5;
                    }
                    let inv = 1.0 / (pts.len() as f32);
                    let r_px = (0.5 * bw.hypot(bh) + 1.25).max(2.0);
                    items.push(RepairItem {
                        id: Uuid::new_v4(),
                        enabled: true,
                        sensitivity,
                        kind: RepairKind::Dust {
                            center: [(sx * inv) / (w as f32), (sy * inv) / (h as f32)],
                            radius: r_px / long,
                            source_offset: [0.0, 0.0],
                        },
                    });
                }
                if items.len() >= 128 {
                    break;
                }
            }
        }
        items
    }
}

// ============================================================================
// SceneLayerHost (`SceneLayerHost.swift` + `SceneLayerWire.swift`)
// ============================================================================

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
struct SceneLayerEntryGpu {
    cone_log_gain_op: [f32; 4],
    plane_meta: [u32; 4],
    ev_scalar: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct SceneHostUniformsGpu {
    width: u32,
    height: u32,
    count: u32,
    wb_identity: u32,
    f2s_r0: [f32; 4],
    f2s_r1: [f32; 4],
    f2s_r2: [f32; 4],
    c_r0: [f32; 4],
    c_r1: [f32; 4],
    c_r2: [f32; 4],
    ci_r0: [f32; 4],
    ci_r1: [f32; 4],
    ci_r2: [f32; 4],
    layers: [SceneLayerEntryGpu; 8],
}

/// `SceneLayerWire.miredPerUnit` (`SceneLayerWire.swift:55`).
pub const SCENE_MIRED_PER_UNIT: f64 = 1.06;
/// `SceneLayerWire.duvPerUnit` (`SceneLayerWire.swift:56`).
pub const SCENE_DUV_PER_UNIT: f64 = 0.000_34;

/// Exact `C = M_CAT16 * M_(ProPhoto -> XYZ)` row-major copy from `SceneLayerWire.swift:61-63`.
pub const SCENE_RGB_TO_CONE_F64: [[f64; 3]; 3] = [
    [0.50735726159999994, 0.5171122963, -0.029824847200000001],
    [0.14723244840000002, 0.82358609300000007, 0.030112017599999995],
    [0.0124397577, 0.034567847999999998, 0.78617428479999996],
];

/// Exact CAT16 matrix (Li et al. 2017) from `SceneLayerWire.swift:65`.
pub const SCENE_CAT16_F64: [[f64; 3]; 3] = [
    [0.401288, 0.650173, -0.051461],
    [-0.250268, 1.204414, 0.045854],
    [-0.002079, 0.048952, 0.953127],
];

#[inline]
pub fn inv3x3_f64(m: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];

    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);

    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];

    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

#[inline]
fn mul3x3_f64(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut out = [[0.0f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
        }
    }
    out
}

#[inline]
fn mul3x3_vec_f64(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Narrowed `f32` `coneToRGB = inv(rgbToCone)` (`SceneLayerWire.swift:71`).
pub fn scene_cone_to_rgb_f32() -> [[f32; 3]; 3] {
    let inv = inv3x3_f64(SCENE_RGB_TO_CONE_F64);
    [
        [inv[0][0] as f32, inv[0][1] as f32, inv[0][2] as f32],
        [inv[1][0] as f32, inv[1][1] as f32, inv[1][2] as f32],
        [inv[2][0] as f32, inv[2][1] as f32, inv[2][2] as f32],
    ]
}

/// Narrowed `f32` `rgbToCone` (`SceneLayerWire.swift:61-63`).
pub fn scene_rgb_to_cone_f32() -> [[f32; 3]; 3] {
    [
        [
            SCENE_RGB_TO_CONE_F64[0][0] as f32,
            SCENE_RGB_TO_CONE_F64[0][1] as f32,
            SCENE_RGB_TO_CONE_F64[0][2] as f32,
        ],
        [
            SCENE_RGB_TO_CONE_F64[1][0] as f32,
            SCENE_RGB_TO_CONE_F64[1][1] as f32,
            SCENE_RGB_TO_CONE_F64[1][2] as f32,
        ],
        [
            SCENE_RGB_TO_CONE_F64[2][0] as f32,
            SCENE_RGB_TO_CONE_F64[2][1] as f32,
            SCENE_RGB_TO_CONE_F64[2][2] as f32,
        ],
    ]
}

/// Krystek (1985) CIE 1960 `(u, v)` Planckian locus approximation (`SceneLayerWire.swift:79-83`).
#[inline]
pub fn scene_planck_uv(t: f64) -> [f64; 2] {
    let u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t)
        / (1.0 + 8.42420235e-4 * t + 7.08145163e-7 * t * t);
    let v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t)
        / (1.0 - 2.89741816e-5 * t + 1.61456053e-7 * t * t);
    [u, v]
}

/// Unit normal to the Planckian locus at `t` K pointing toward positive Duv (`SceneLayerWire.swift:86-91`).
#[inline]
pub fn scene_planck_normal(t: f64) -> [f64; 2] {
    let p_hi = scene_planck_uv(t * 1.0001);
    let p_lo = scene_planck_uv(t * 0.9999);
    let dx = p_hi[0] - p_lo[0];
    let dy = p_hi[1] - p_lo[1];
    let len = (dx * dx + dy * dy).sqrt();
    let nx = -dy / len;
    let ny = dx / len;
    if ny > 0.0 {
        [nx, ny]
    } else {
        [-nx, -ny]
    }
}

#[inline]
fn cie1960_uv_from_xyz(xyz: [f64; 3]) -> [f64; 2] {
    let d = xyz[0] + 15.0 * xyz[1] + 3.0 * xyz[2];
    [4.0 * xyz[0] / d, 6.0 * xyz[1] / d]
}

#[inline]
fn xyz_from_cie1960_uv(uv: [f64; 2], y: f64) -> [f64; 3] {
    let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    let x = 3.0 * uv[0] / d;
    let yy = 2.0 * uv[1] / d;
    [x / yy * y, y, (1.0 - x - yy) / yy * y]
}

/// 100-iteration golden-section search in mired (`1000..=25000 K`) for `(CCT, Duv)` (`SceneLayerWire.swift:105-116`).
pub fn scene_cct_duv(p: [f64; 2]) -> (f64, f64) {
    let dist = |mired: f64| -> f64 {
        let q = scene_planck_uv(1e6 / mired);
        let du = q[0] - p[0];
        let dv = q[1] - p[1];
        du * du + dv * dv
    };
    let mut lo = 1e6 / 25000.0;
    let mut hi = 1e6 / 1000.0;
    let g = (5.0f64.sqrt() - 1.0) / 2.0;
    let mut a = hi - g * (hi - lo);
    let mut b = lo + g * (hi - lo);
    for _ in 0..100 {
        if dist(a) < dist(b) {
            hi = b;
        } else {
            lo = a;
        }
        a = hi - g * (hi - lo);
        b = lo + g * (hi - lo);
    }
    let t = 1e6 / ((lo + hi) * 0.5);
    let pl = scene_planck_uv(t);
    let nm = scene_planck_normal(t);
    let duv = (p[0] - pl[0]) * nm[0] + (p[1] - pl[1]) * nm[1];
    (t, duv)
}

/// Working white (`M_CAT16^-1 * C * (1, 1, 1)`) and its `(CCT, Duv)` (`SceneLayerWire.swift:119-123`).
pub fn scene_working_white() -> ([f64; 3], f64, f64) {
    let rgb_to_xyz = mul3x3_f64(inv3x3_f64(SCENE_CAT16_F64), SCENE_RGB_TO_CONE_F64);
    let w = mul3x3_vec_f64(rgb_to_xyz, [1.0, 1.0, 1.0]);
    let (t, duv) = scene_cct_duv(cie1960_uv_from_xyz(w));
    (w, t, duv)
}

/// Exact `SceneLayerWire.whiteGain(temperature: tau, tint: nu)` in `f64` (`SceneLayerWire.swift:126-139`),
/// where `tau` and `nu` are slider units (`-100..=+100`), `a = 1.06` mired/unit, `b = 0.00034` Duv/unit.
pub fn scene_white_gain_f64(temperature: f64, tint: f64) -> [f64; 3] {
    if temperature == 0.0 && tint == 0.0 {
        return [1.0, 1.0, 1.0];
    }
    let (white_xyz, white_kelvin, white_duv) = scene_working_white();
    let mired = (1e6 / white_kelvin - SCENE_MIRED_PER_UNIT * temperature)
        .clamp(1e6 / 25000.0, 1e6 / 1000.0);
    let t1 = 1e6 / mired;
    let p1 = scene_planck_uv(t1);
    let n1 = scene_planck_normal(t1);
    let duv_shift = white_duv + SCENE_DUV_PER_UNIT * tint;
    let uv1 = [p1[0] + duv_shift * n1[0], p1[1] + duv_shift * n1[1]];

    let cone0 = mul3x3_vec_f64(SCENE_CAT16_F64, white_xyz);
    let cone1 = mul3x3_vec_f64(SCENE_CAT16_F64, xyz_from_cie1960_uv(uv1, white_xyz[1]));
    let mut w = [
        cone0[0] / cone1[0],
        cone0[1] / cone1[1],
        cone0[2] / cone1[2],
    ];
    let inv_cat16 = inv3x3_f64(SCENE_CAT16_F64);
    let adapted_xyz = mul3x3_vec_f64(
        inv_cat16,
        [w[0] * cone0[0], w[1] * cone0[1], w[2] * cone0[2]],
    );
    let lum_scale = white_xyz[1] / adapted_xyz[1];
    w[0] *= lum_scale;
    w[1] *= lum_scale;
    w[2] *= lum_scale;
    w
}

/// Computes `SceneLayerWire.logGain` narrowed to `f32` (`[ln(w_L), ln(w_M), ln(w_S)]` when `exposure = 0`)
/// (`SceneLayerWire.swift:126-147`).
pub fn scene_cone_log_wb_gains(temperature: f32, tint: f32) -> [f32; 3] {
    let w = scene_white_gain_f64(temperature as f64, tint as f64);
    [w[0].ln() as f32, w[1].ln() as f32, w[2].ln() as f32]
}

/// Computes `SceneLayerWire.logGain` narrowed to `f32` for `(exposure_ev, temperature, tint)` (`SceneLayerWire.swift:142-147`).
pub fn scene_layer_log_gain_f32(exposure_ev: f32, temperature: f32, tint: f32) -> [f32; 3] {
    let e = (exposure_ev as f64) * std::f64::consts::LN_2;
    if temperature == 0.0 && tint == 0.0 {
        let ef = e as f32;
        return [ef, ef, ef];
    }
    let w = scene_white_gain_f64(temperature as f64, tint as f64);
    [
        (e + w[0].ln()) as f32,
        (e + w[1].ln()) as f32,
        (e + w[2].ln()) as f32,
    ]
}

/// Applies up to 8 `SceneMaskPlane`s directly on linear ProPhoto `Rgba16Float` when
/// *Apply Film Emulation* is off (`SceneLayerHost.swift`).
pub struct SceneLayerHost {
    pipe: Mutex<Option<wgpu::ComputePipeline>>,
}

impl std::fmt::Debug for SceneLayerHost {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SceneLayerHost").finish()
    }
}

impl Default for SceneLayerHost {
    fn default() -> Self {
        Self::new()
    }
}

impl SceneLayerHost {
    pub fn new() -> Self {
        Self {
            pipe: Mutex::new(None),
        }
    }

    fn ensure_pipeline(&self, device: &wgpu::Device) {
        let mut guard = self.pipe.lock();
        if guard.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-scene-layers-host-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SCENE_LAYERS_HOST_WGSL.into()),
        });
        let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("spk_scene_layers_host"),
            layout: None,
            module: &shader,
            entry_point: Some("spk_scene_layers_host"),
            compilation_options: Default::default(),
            cache: None,
        });
        *guard = Some(p);
    }

    pub fn apply(
        &self,
        gpu: &GpuContext,
        linear_prophoto: &GpuImageHandle,
        layers: &[SceneMaskPlane],
    ) -> Result<GpuImageHandle, SpkError> {
        self.apply_with_transform(gpu, linear_prophoto, layers, None)
    }

    /// Applies up to 8 `SceneMaskPlane`s with an optional `frame_to_source` `3x3` homography
    /// (`SceneLayerHost.swift:46-76`, identity by default).
    pub fn apply_with_transform(
        &self,
        gpu: &GpuContext,
        linear_prophoto: &GpuImageHandle,
        layers: &[SceneMaskPlane],
        frame_to_source_3x3: Option<[[f32; 3]; 3]>,
    ) -> Result<GpuImageHandle, SpkError> {
        let active: Vec<&SceneMaskPlane> = layers
            .iter()
            .filter(|l| {
                l.opacity > 0.0
                    && l.width > 0
                    && l.height > 0
                    && (l.exposure_ev != 0.0 || l.temperature != 0.0 || l.tint != 0.0)
            })
            .take(8)
            .collect();
        if active.is_empty() {
            return Ok(linear_prophoto.clone());
        }

        self.ensure_pipeline(&gpu.device);
        let pipe_guard = self.pipe.lock();
        let pipe = pipe_guard.as_ref().expect("initialized");

        let mut atlas_words: Vec<u32> = Vec::new();
        let mut entries = [SceneLayerEntryGpu::default(); 8];
        let mut colour_active = false;

        for (slot, layer) in active.iter().enumerate() {
            let n_px = (layer.width as usize) * (layer.height as usize);
            if layer.mask_u16.len() < n_px {
                return Err(SpkError::InvalidParam(format!(
                    "SceneMaskPlane mask_u16 length {} < {}",
                    layer.mask_u16.len(),
                    n_px
                )));
            }
            let word_off = atlas_words.len() as u32;
            let words_needed = (n_px + 1) / 2;
            for wi in 0..words_needed {
                let q0 = layer.mask_u16[wi * 2] as u32;
                let q1 = if wi * 2 + 1 < n_px {
                    layer.mask_u16[wi * 2 + 1] as u32
                } else {
                    0
                };
                atlas_words.push(q0 | (q1 << 16));
            }
            let log_g =
                scene_layer_log_gain_f32(layer.exposure_ev, layer.temperature, layer.tint);
            if !(log_g[0] == log_g[1] && log_g[1] == log_g[2]) {
                colour_active = true;
            }
            // Exact scalar exponent (`SceneLayerHost.swift:59`: `Float(Double(l.logGain.x) / M_LN2)`).
            let scalar_e = ((log_g[0] as f64) / std::f64::consts::LN_2) as f32;
            entries[slot] = SceneLayerEntryGpu {
                cone_log_gain_op: [
                    log_g[0],
                    log_g[1],
                    log_g[2],
                    layer.opacity.clamp(0.0, 1.0),
                ],
                plane_meta: [layer.width, layer.height, word_off, 0],
                ev_scalar: [scalar_e, 0.0, 0.0, 0.0],
            };
        }
        if atlas_words.is_empty() {
            atlas_words.push(0);
        }

        let f2s = frame_to_source_3x3
            .unwrap_or([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let c = scene_rgb_to_cone_f32();
        let ci = scene_cone_to_rgb_f32();

        let u = SceneHostUniformsGpu {
            width: linear_prophoto.width,
            height: linear_prophoto.height,
            count: active.len() as u32,
            wb_identity: u32::from(!colour_active),
            f2s_r0: [f2s[0][0], f2s[0][1], f2s[0][2], 0.0],
            f2s_r1: [f2s[1][0], f2s[1][1], f2s[1][2], 0.0],
            f2s_r2: [f2s[2][0], f2s[2][1], f2s[2][2], 0.0],
            c_r0: [c[0][0], c[0][1], c[0][2], 0.0],
            c_r1: [c[1][0], c[1][1], c[1][2], 0.0],
            c_r2: [c[2][0], c[2][1], c[2][2], 0.0],
            ci_r0: [ci[0][0], ci[0][1], ci[0][2], 0.0],
            ci_r1: [ci[1][0], ci[1][1], ci[1][2], 0.0],
            ci_r2: [ci[2][0], ci[2][1], ci[2][2], 0.0],
            layers: entries,
        };

        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-scene-host-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let atlas_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-scene-host-atlas"),
                contents: bytemuck::cast_slice(&atlas_words),
                usage: wgpu::BufferUsages::STORAGE,
            });

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-scene-host-out"),
            size: wgpu::Extent3d {
                width: linear_prophoto.width,
                height: linear_prophoto.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let out_view = out_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-scene-host-bg"),
            layout: &pipe.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&linear_prophoto.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&out_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: atlas_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-scene-host-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("spk_scene_layers_host"),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipe);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(
                linear_prophoto.width.div_ceil(16),
                linear_prophoto.height.div_ceil(16),
                1,
            );
        }
        gpu.queue.submit(std::iter::once(enc.finish()));

        Ok(GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: linear_prophoto.width,
            height: linear_prophoto.height,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}-scenehost", linear_prophoto.stamp),
        })
    }
}
