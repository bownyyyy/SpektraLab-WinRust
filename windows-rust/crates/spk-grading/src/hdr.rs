//! Grain-aware `HdrRenditionEngine` (`HDRRendition.swift` + `HDRGrainGain.swift`):
//! separable `sigma = 2 * grain_sigma_px` `log2 Y` blur, clamped base `L'`, `Ks(L') + kappa * rho(L') * (own - L')`
//! gain, `(1 - alpha)` attenuation under `Full` watermarks, striped 48 MP evaluation, and
//! `hg_rows`, `hg_plane`, `hg_codes`, `hg_apply`, `hg_apply_pq`, `hg_show_pq`.

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use wgpu::util::DeviceExt;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::traits::{HdrDisplayConfig, HdrSessionCurve};
use spk_contracts::SpkError;

const HDR_RENDITION_WGSL: &str = include_str!("shaders/hdr_rendition.wgsl");

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct PackStripInfoGpu {
    width: u32,
    src_height: u32,
    row_start: i32,
    total_rows: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HGStripGpu {
    width: u32,
    rows: u32,
    halo: u32,
    valid_lo: u32,
    valid_hi: u32,
    radius: i32,
    lo: f32,
    hi: f32,
    top: f32,
    kappa: f32,
    rho_max: f32,
    weight: f32,
    out_row0: u32,
    tau: f32,
    has_hold: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct HGShowGpu {
    width: u32,
    height: u32,
    weight: f32,
    _pad: u32,
}

struct HdrPipelines {
    p_pack: wgpu::ComputePipeline,
    p_rows: wgpu::ComputePipeline,
    p_plane: wgpu::ComputePipeline,
    p_codes: wgpu::ComputePipeline,
    p_apply: wgpu::ComputePipeline,
    p_apply_pq: wgpu::ComputePipeline,
    p_show_pq: wgpu::ComputePipeline,
}

/// Computes ISO 21496-1 display headroom share `w = clamp(display_headroom_stops / peak_stops, 0, 1)`
/// (`HDRRendition.swift:20-21`).
#[inline]
pub fn hdr_headroom_weight(display_headroom_stops: f32, peak_stops: f32) -> f32 {
    if display_headroom_stops <= 0.0 || peak_stops <= 1e-6 {
        0.0
    } else {
        (display_headroom_stops / peak_stops).clamp(0.0, 1.0)
    }
}

/// Computes Gaussian `sigma = clamp(2 * grain_sigma_px, 1.5, 16.0)` and normalized half-kernel
/// `wts[0..=radius]` where `radius = ceil(3 * sigma)` (`HDRGrainGain.swift`).
pub fn build_grain_gaussian_half_kernel(grain_sigma_px: f32) -> (f32, i32, Vec<f32>) {
    let sigma = (2.0 * grain_sigma_px.max(0.75)).clamp(1.5, 16.0);
    let radius = (3.0 * sigma).ceil() as i32;
    let mut wts = Vec::with_capacity((radius + 1) as usize);
    let k = -0.5 / (sigma * sigma);
    let mut full_sum = 0.0f64;
    for j in 0..=radius {
        let w = (k * ((j * j) as f32)).exp();
        wts.push(w);
        full_sum += if j == 0 { w as f64 } else { 2.0 * (w as f64) };
    }
    let inv = (1.0 / full_sum.max(1e-12)) as f32;
    for w in &mut wts {
        *w *= inv;
    }
    (sigma, radius, wts)
}

/// Estimates empirical grain correlation width `grain_sigma_px` from horizontal first-difference vs
/// lag-2 autocorrelation of `log2 Y` in midtone patches (`HDRGrainGain.swift`).
pub fn estimate_grain_sigma_px(p3_u16_rgba: &[u16], width: u32, height: u32) -> f32 {
    let w = width as usize;
    let h = height as usize;
    if w < 16 || h < 16 || p3_u16_rgba.len() < w * h * 4 {
        return 1.2;
    }
    let srgb_lin = |u: u16| -> f32 {
        let v = (u as f32) / 65535.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut r1_num = 0.0f64;
    let mut r0_den = 0.0f64;
    let step_y = (h / 32).max(1);
    for y in (2..h - 2).step_by(step_y) {
        let row = y * w * 4;
        for x in 2..w - 2 {
            let y_at = |xx: usize| -> f32 {
                let off = row + xx * 4;
                let l = 0.2289746 * srgb_lin(p3_u16_rgba[off])
                    + 0.6917385 * srgb_lin(p3_u16_rgba[off + 1])
                    + 0.0792869 * srgb_lin(p3_u16_rgba[off + 2]);
                l.max(1e-12).log2()
            };
            let ym1 = y_at(x - 1);
            let y0 = y_at(x);
            let yp1 = y_at(x + 1);
            let yp2 = y_at(x + 2);
            // High-pass grain fluctuations
            let d0 = (y0 - 0.5 * (ym1 + yp1)) as f64;
            let d1 = (yp1 - 0.5 * (y0 + yp2)) as f64;
            r0_den += d0 * d0;
            r1_num += d0 * d1;
        }
    }
    if r0_den <= 1e-12 {
        return 1.2;
    }
    // Under Gaussian blur of width `sigma_g`, lag-1 high-pass correlation increases monotonically with `sigma_g`
    let corr = (r1_num / r0_den).clamp(-0.49, 0.85);
    if corr <= 0.0 {
        1.0
    } else {
        (1.0 + 2.5 * (corr as f32)).clamp(1.0, 4.0)
    }
}

fn sanitize_curve_tables(curve: &HdrSessionCurve) -> ([f32; 256], [f32; 256]) {
    let mut ks = [0.0f32; 256];
    let mut sl = [0.0f32; 256];
    for i in 0..256 {
        ks[i] = curve.ks_256.get(i).copied().unwrap_or(0.0);
        sl[i] = curve.slope_256.get(i).copied().unwrap_or(0.0);
    }
    (ks, sl)
}

/// Production `HdrRenditionEngine` executing all 6 `HDRRendition.swift` kernels on the GPU.
pub struct HdrRenditionEngine {
    pipes: Mutex<Option<HdrPipelines>>,
    /// Strip row height (`HDRRendition.stripRows = 256`).
    pub strip_rows: u32,
    /// Whole-image pixel threshold before switching to striped halo streaming (`6_000_000`).
    pub whole_limit: usize,
}

impl std::fmt::Debug for HdrRenditionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HdrRenditionEngine")
            .field("strip_rows", &self.strip_rows)
            .field("whole_limit", &self.whole_limit)
            .finish()
    }
}

impl Default for HdrRenditionEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl HdrRenditionEngine {
    pub fn new() -> Self {
        Self {
            pipes: Mutex::new(None),
            strip_rows: 256,
            whole_limit: 6_000_000,
        }
    }

    fn ensure_pipelines(&self, device: &wgpu::Device) {
        let mut guard = self.pipes.lock();
        if guard.is_some() {
            return;
        }
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-hdr-rendition-wgsl"),
            source: wgpu::ShaderSource::Wgsl(HDR_RENDITION_WGSL.into()),
        });
        let mk = |entry: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(entry),
                layout: None,
                module: &shader,
                entry_point: Some(entry),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        *guard = Some(HdrPipelines {
            p_pack: mk("hg_pack_p3_tex_to_u16x4"),
            p_rows: mk("hg_rows"),
            p_plane: mk("hg_plane"),
            p_codes: mk("hg_codes"),
            p_apply: mk("hg_apply"),
            p_apply_pq: mk("hg_apply_pq"),
            p_show_pq: mk("hg_show_pq"),
        });
    }

    fn pack_u16_rgba_slice(rgba_u16: &[u16], pixel_count: usize) -> Vec<[u32; 2]> {
        let mut out = Vec::with_capacity(pixel_count);
        for i in 0..pixel_count {
            let off = i * 4;
            let r = rgba_u16[off] as u32;
            let g = rgba_u16[off + 1] as u32;
            let b = rgba_u16[off + 2] as u32;
            let a = rgba_u16[off + 3] as u32;
            out.push([r | (g << 16), b | (a << 16)]);
        }
        out
    }

    fn unpack_u16_rgba_slice(packed: &[[u32; 2]]) -> Vec<u16> {
        let mut out = Vec::with_capacity(packed.len() * 4);
        for &[w0, w1] in packed {
            out.push((w0 & 0xFFFF) as u16);
            out.push(((w0 >> 16) & 0xFFFF) as u16);
            out.push((w1 & 0xFFFF) as u16);
            out.push(((w1 >> 16) & 0xFFFF) as u16);
        }
        out
    }

    /// Viewport HDR pass (`hg_rows` -> `hg_apply`) recording directly onto `enc` to lift an
    /// encoded Display P3 `Rgba16Float` viewport into linear extended Display P3 (`1.0 = SDR white`).
    pub fn apply_viewport_hdr(
        &self,
        gpu: &GpuContext,
        enc: &mut wgpu::CommandEncoder,
        sdr_p3: &GpuImageHandle,
        cfg: &HdrDisplayConfig,
        hold_one_minus_alpha: Option<&[f32]>,
    ) -> Result<GpuImageHandle, SpkError> {
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let w = sdr_p3.width;
        let h = sdr_p3.height;
        let weight = hdr_headroom_weight(
            cfg.display_headroom_stops,
            cfg.peak_stops.max(cfg.curve.top_log2),
        );
        let (_, radius, wts) = build_grain_gaussian_half_kernel(cfg.curve.grain_sigma_px);
        let halo = radius.max(1) as u32;
        let (ks, sl) = sanitize_curve_tables(&cfg.curve);

        let wts_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-wts"),
                contents: bytemuck::cast_slice(&wts),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ks_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-ks"),
                contents: bytemuck::cast_slice(&ks),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sl_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-sl"),
                contents: bytemuck::cast_slice(&sl),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let has_hold = hold_one_minus_alpha
            .is_some_and(|hp| hp.len() >= (w as usize) * (h as usize));
        let hold_buf = if let Some(hp) = hold_one_minus_alpha.filter(|_| has_hold) {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-hold"),
                    contents: bytemuck::cast_slice(hp),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        } else {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-hold-dummy"),
                    contents: bytemuck::bytes_of(&1.0f32),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };

        let out_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-hdr-extended-p3"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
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

        let chunk_rows = if (w as usize) * (h as usize) <= self.whole_limit {
            h
        } else {
            self.strip_rows.max(16)
        };

        let mut row0 = 0u32;
        while row0 < h {
            let rows = (h - row0).min(chunk_rows);
            let total_strip_rows = rows + 2 * halo;
            let row_start = (row0 as i32) - (halo as i32);
            let valid_lo = if row_start < 0 {
                (-row_start) as u32
            } else {
                0
            };
            let valid_hi = ((h as i32 - 1) - row_start).clamp(0, total_strip_rows as i32 - 1) as u32;

            let strip_px = (w as u64) * (total_strip_rows as u64);
            let src_strip_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-src-strip"),
                size: (strip_px * 8).max(8),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let tmp_strip_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-tmp-strip"),
                size: (strip_px * 4).max(4),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let pack_u = PackStripInfoGpu {
                width: w,
                src_height: h,
                row_start,
                total_rows: total_strip_rows,
            };
            let pack_ubuf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-pack-u"),
                        contents: bytemuck::bytes_of(&pack_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });
            let pack_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-pack-bg"),
                layout: &pipes.p_pack.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&sdr_p3.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: pack_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                ],
            });

            let strip_u = HGStripGpu {
                width: w,
                rows,
                halo,
                valid_lo,
                valid_hi,
                radius,
                lo: cfg.curve.lo_log2,
                hi: cfg.curve.hi_log2.max(cfg.curve.lo_log2 + 1e-3),
                top: cfg.curve.top_log2.max(0.0),
                kappa: cfg.curve.kappa,
                rho_max: cfg.curve.rho_max,
                weight,
                out_row0: row0,
                tau: cfg.curve.tau.max(0.0),
                has_hold: u32::from(has_hold),
                _pad: 0,
            };
            let strip_ubuf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-strip-u"),
                        contents: bytemuck::bytes_of(&strip_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });

            let rows_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-rows-bg"),
                layout: &pipes.p_rows.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                ],
            });

            let apply_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-apply-bg"),
                layout: &pipes.p_apply.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: sl_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: hold_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 13,
                        resource: wgpu::BindingResource::TextureView(&out_view),
                    },
                ],
            });

            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hdr_rendition_strip"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_pack);
            pass.set_bind_group(0, &pack_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), total_strip_rows.div_ceil(16), 1);

            pass.set_pipeline(&pipes.p_rows);
            pass.set_bind_group(0, &rows_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), total_strip_rows.div_ceil(16), 1);

            pass.set_pipeline(&pipes.p_apply);
            pass.set_bind_group(0, &apply_bg, &[]);
            pass.dispatch_workgroups(w.div_ceil(16), rows.div_ceil(16), 1);

            row0 += rows;
        }

        Ok(GpuImageHandle {
            texture: Arc::new(out_tex),
            view: Arc::new(out_view),
            width: w,
            height: h,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: format!("{}-hdr-w{:.3}", sdr_p3.stamp, weight),
        })
    }

    /// Evaluates `hg_rows` -> `hg_plane` + `hg_codes` on 16-bit Display P3 `rgba_u16` (`0..=65535`),
    /// returning `(log2_gain_plane, iso21496_codes_u8)` with optional `(1 - alpha)` watermark hold.
    pub fn compute_gain_plane_and_codes(
        &self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        p3_rgba_u16: &[u16],
        curve: &HdrSessionCurve,
        hold_one_minus_alpha: Option<&[f32]>,
    ) -> Result<(Vec<f32>, Vec<u8>), SpkError> {
        let n_px = (width as usize) * (height as usize);
        if width == 0 || height == 0 || p3_rgba_u16.len() < n_px * 4 {
            return Err(SpkError::InvalidParam("invalid HDR source dimensions".into()));
        }
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let (_, radius, wts) = build_grain_gaussian_half_kernel(curve.grain_sigma_px);
        let halo = radius.max(1) as u32;
        let (ks, sl) = sanitize_curve_tables(curve);

        let wts_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-wts"),
                contents: bytemuck::cast_slice(&wts),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ks_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-ks"),
                contents: bytemuck::cast_slice(&ks),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sl_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-sl"),
                contents: bytemuck::cast_slice(&sl),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let has_hold = hold_one_minus_alpha.is_some_and(|hp| hp.len() >= n_px);
        let hold_buf = if let Some(hp) = hold_one_minus_alpha.filter(|_| has_hold) {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-hold"),
                    contents: bytemuck::cast_slice(hp),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        } else {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-hold-dummy"),
                    contents: bytemuck::bytes_of(&1.0f32),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };

        let plane_out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-hdr-plane-out"),
            size: (n_px * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let mut all_codes = vec![0u8; n_px];
        let chunk_rows = if n_px <= self.whole_limit {
            height
        } else {
            self.strip_rows.max(16)
        };

        let mut row0 = 0u32;
        while row0 < height {
            let rows = (height - row0).min(chunk_rows);
            let total_strip_rows = rows + 2 * halo;
            let row_start = (row0 as i32) - (halo as i32);
            let valid_lo = if row_start < 0 {
                (-row_start) as u32
            } else {
                0
            };
            let valid_hi =
                ((height as i32 - 1) - row_start).clamp(0, total_strip_rows as i32 - 1) as u32;

            // Assemble clamped halo + strip rows in packed `ushort4`
            let mut strip_packed = Vec::with_capacity((width * total_strip_rows) as usize);
            for sy_rel in 0..total_strip_rows as i32 {
                let sy = (row_start + sy_rel).clamp(0, height as i32 - 1) as usize;
                let row_slice =
                    &p3_rgba_u16[sy * (width as usize) * 4..(sy + 1) * (width as usize) * 4];
                strip_packed.extend(Self::pack_u16_rgba_slice(row_slice, width as usize));
            }
            let src_strip_buf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-src-strip-u16"),
                        contents: bytemuck::cast_slice(&strip_packed),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
            let tmp_strip_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-tmp-strip"),
                size: ((width as u64) * (total_strip_rows as u64) * 4).max(4),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });

            let strip_px = (width as usize) * (rows as usize);
            let code_words = strip_px.div_ceil(4) as u32;
            let codes_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-codes-strip"),
                size: (code_words as u64 * 4).max(4),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            let codes_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-codes-rb"),
                size: (code_words as u64 * 4).max(4),
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });

            let strip_u = HGStripGpu {
                width,
                rows,
                halo,
                valid_lo,
                valid_hi,
                radius,
                lo: curve.lo_log2,
                hi: curve.hi_log2.max(curve.lo_log2 + 1e-3),
                top: curve.top_log2.max(1e-6),
                kappa: curve.kappa,
                rho_max: curve.rho_max,
                weight: 1.0,
                out_row0: row0,
                tau: curve.tau.max(0.0),
                has_hold: u32::from(has_hold),
                _pad: 0,
            };
            let strip_ubuf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-strip-u"),
                        contents: bytemuck::bytes_of(&strip_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });

            let rows_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-rows-bg"),
                layout: &pipes.p_rows.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                ],
            });
            let plane_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-plane-bg"),
                layout: &pipes.p_plane.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: sl_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: hold_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 11,
                        resource: plane_out_buf.as_entire_binding(),
                    },
                ],
            });
            let codes_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-codes-bg"),
                layout: &pipes.p_codes.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: sl_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: hold_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 12,
                        resource: codes_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk-hdr-codes-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hg_rows_plane_codes"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_rows);
                pass.set_bind_group(0, &rows_bg, &[]);
                pass.dispatch_workgroups(width.div_ceil(16), total_strip_rows.div_ceil(16), 1);

                pass.set_pipeline(&pipes.p_plane);
                pass.set_bind_group(0, &plane_bg, &[]);
                pass.dispatch_workgroups(width.div_ceil(16), rows.div_ceil(16), 1);

                pass.set_pipeline(&pipes.p_codes);
                pass.set_bind_group(0, &codes_bg, &[]);
                pass.dispatch_workgroups(code_words.div_ceil(64), 1, 1);
            }
            enc.copy_buffer_to_buffer(&codes_buf, 0, &codes_rb, 0, (code_words as u64 * 4).max(4));
            gpu.queue.submit(std::iter::once(enc.finish()));

            let slice = codes_rb.slice(..);
            slice.map_async(wgpu::MapMode::Read, |_| {});
            gpu.device
                .poll(wgpu::PollType::Wait {
                    submission_index: None,
                    timeout: None,
                })
                .map_err(|e| SpkError::Gpu(format!("hg_codes poll failed: {e}")))?;
            {
                let mapped = slice
                    .get_mapped_range()
                    .map_err(|e| SpkError::Gpu(format!("hg_codes map failed: {e}")))?;
                let dst_start = (row0 as usize) * (width as usize);
                all_codes[dst_start..dst_start + strip_px].copy_from_slice(&mapped[..strip_px]);
            }
            codes_rb.unmap();

            row0 += rows;
        }

        let plane_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-hdr-plane-rb"),
            size: (n_px * 4) as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-hdr-plane-rb-enc"),
            });
        enc.copy_buffer_to_buffer(&plane_out_buf, 0, &plane_rb, 0, (n_px * 4) as u64);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let slice = plane_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("hg_plane poll failed: {e}")))?;
        let gain_plane: Vec<f32> = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| SpkError::Gpu(format!("hg_plane map failed: {e}")))?;
            bytemuck::cast_slice(&mapped).to_vec()
        };
        plane_rb.unmap();

        Ok((gain_plane, all_codes))
    }

    /// Evaluates `hg_rows` -> `hg_apply_pq` directly on GPU strips to 16-bit Rec.2020 SMPTE ST 2084 PQ (`203 nits` = SDR white).
    pub fn render_pq_u16(
        &self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        p3_rgba_u16: &[u16],
        cfg: &HdrDisplayConfig,
        hold_one_minus_alpha: Option<&[f32]>,
    ) -> Result<Vec<u16>, SpkError> {
        let n_px = (width as usize) * (height as usize);
        if width == 0 || height == 0 || p3_rgba_u16.len() < n_px * 4 {
            return Err(SpkError::InvalidParam("invalid HDR PQ source dimensions".into()));
        }
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let weight = hdr_headroom_weight(
            cfg.display_headroom_stops,
            cfg.peak_stops.max(cfg.curve.top_log2),
        );
        let (_, radius, wts) = build_grain_gaussian_half_kernel(cfg.curve.grain_sigma_px);
        let halo = radius.max(1) as u32;
        let (ks, sl) = sanitize_curve_tables(&cfg.curve);

        let wts_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-pq-wts"),
                contents: bytemuck::cast_slice(&wts),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let ks_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-pq-ks"),
                contents: bytemuck::cast_slice(&ks),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let sl_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-hdr-pq-sl"),
                contents: bytemuck::cast_slice(&sl),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let has_hold = hold_one_minus_alpha.is_some_and(|hp| hp.len() >= n_px);
        let hold_buf = if let Some(hp) = hold_one_minus_alpha.filter(|_| has_hold) {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-pq-hold"),
                    contents: bytemuck::cast_slice(hp),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        } else {
            gpu.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-hdr-pq-hold-dummy"),
                    contents: bytemuck::bytes_of(&1.0f32),
                    usage: wgpu::BufferUsages::STORAGE,
                })
        };

        let out_bytes = (n_px * 8) as u64;
        let out_pq_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-hdr-apply-pq-out"),
            size: out_bytes.max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });

        let chunk_rows = if n_px <= self.whole_limit {
            height
        } else {
            self.strip_rows.max(16)
        };
        let mut row0 = 0u32;
        while row0 < height {
            let rows = (height - row0).min(chunk_rows);
            let total_strip_rows = rows + 2 * halo;
            let row_start = (row0 as i32) - (halo as i32);
            let valid_lo = if row_start < 0 {
                (-row_start) as u32
            } else {
                0
            };
            let valid_hi =
                ((height as i32 - 1) - row_start).clamp(0, total_strip_rows as i32 - 1) as u32;

            let mut strip_packed = Vec::with_capacity((width * total_strip_rows) as usize);
            for sy_rel in 0..total_strip_rows as i32 {
                let sy = (row_start + sy_rel).clamp(0, height as i32 - 1) as usize;
                let row_slice =
                    &p3_rgba_u16[sy * (width as usize) * 4..(sy + 1) * (width as usize) * 4];
                strip_packed.extend(Self::pack_u16_rgba_slice(row_slice, width as usize));
            }
            let src_strip_buf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-pq-src-strip"),
                        contents: bytemuck::cast_slice(&strip_packed),
                        usage: wgpu::BufferUsages::STORAGE,
                    });
            let tmp_strip_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-hdr-pq-tmp-strip"),
                size: ((width as u64) * (total_strip_rows as u64) * 4).max(4),
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
            let strip_u = HGStripGpu {
                width,
                rows,
                halo,
                valid_lo,
                valid_hi,
                radius,
                lo: cfg.curve.lo_log2,
                hi: cfg.curve.hi_log2.max(cfg.curve.lo_log2 + 1e-3),
                top: cfg.curve.top_log2.max(0.0),
                kappa: cfg.curve.kappa,
                rho_max: cfg.curve.rho_max,
                weight,
                out_row0: row0,
                tau: cfg.curve.tau.max(0.0),
                has_hold: u32::from(has_hold),
                _pad: 0,
            };
            let strip_ubuf =
                gpu.device
                    .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                        label: Some("spk-hdr-pq-strip-u"),
                        contents: bytemuck::bytes_of(&strip_u),
                        usage: wgpu::BufferUsages::UNIFORM,
                    });

            let rows_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-pq-rows-bg"),
                layout: &pipes.p_rows.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 6,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                ],
            });
            let pq_bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-hdr-apply-pq-bg"),
                layout: &pipes.p_apply_pq.get_bind_group_layout(0),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 3,
                        resource: src_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wts_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 5,
                        resource: strip_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 7,
                        resource: tmp_strip_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 8,
                        resource: ks_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 9,
                        resource: sl_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 10,
                        resource: hold_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 14,
                        resource: out_pq_buf.as_entire_binding(),
                    },
                ],
            });

            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("spk-hdr-apply-pq-enc"),
                });
            {
                let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("hg_rows_apply_pq"),
                    timestamp_writes: None,
                });
                pass.set_pipeline(&pipes.p_rows);
                pass.set_bind_group(0, &rows_bg, &[]);
                pass.dispatch_workgroups(width.div_ceil(16), total_strip_rows.div_ceil(16), 1);

                pass.set_pipeline(&pipes.p_apply_pq);
                pass.set_bind_group(0, &pq_bg, &[]);
                pass.dispatch_workgroups(width.div_ceil(16), rows.div_ceil(16), 1);
            }
            gpu.queue.submit(std::iter::once(enc.finish()));
            row0 += rows;
        }

        let pq_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-hdr-apply-pq-rb"),
            size: out_bytes.max(8),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-hdr-apply-pq-rb-enc"),
            });
        enc.copy_buffer_to_buffer(&out_pq_buf, 0, &pq_rb, 0, out_bytes);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let slice = pq_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("hg_apply_pq poll failed: {e}")))?;
        let out_u16 = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| SpkError::Gpu(format!("hg_apply_pq map failed: {e}")))?;
            let packed: &[[u32; 2]] = bytemuck::cast_slice(&mapped);
            Self::unpack_u16_rgba_slice(packed)
        };
        pq_rb.unmap();
        Ok(out_u16)
    }

    /// Fast `hg_show_pq` display pass (`HDRRendition.swift:133-144`): re-evaluates 16-bit Rec.2020 PQ
    /// at a new headroom `weight` from an already-computed `gain_plane` with zero blur/curve cost.
    pub fn show_pq_from_plane(
        &self,
        gpu: &GpuContext,
        width: u32,
        height: u32,
        p3_rgba_u16: &[u16],
        gain_plane: &[f32],
        weight: f32,
    ) -> Result<Vec<u16>, SpkError> {
        let n_px = (width as usize) * (height as usize);
        if p3_rgba_u16.len() < n_px * 4 || gain_plane.len() < n_px {
            return Err(SpkError::InvalidParam("invalid hg_show_pq input lengths".into()));
        }
        self.ensure_pipelines(&gpu.device);
        let pipes_guard = self.pipes.lock();
        let pipes = pipes_guard.as_ref().expect("initialized");

        let packed_src = Self::pack_u16_rgba_slice(p3_rgba_u16, n_px);
        let src_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-show-pq-src"),
                contents: bytemuck::cast_slice(&packed_src),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let plane_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-show-pq-plane"),
                contents: bytemuck::cast_slice(&gain_plane[..n_px]),
                usage: wgpu::BufferUsages::STORAGE,
            });
        let u = HGShowGpu {
            width,
            height,
            weight: weight.clamp(0.0, 1.0),
            _pad: 0,
        };
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-show-pq-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let out_bytes = (n_px * 8) as u64;
        let out_buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-show-pq-out"),
            size: out_bytes.max(8),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let out_rb = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-show-pq-rb"),
            size: out_bytes.max(8),
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let empty_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-show-pq-bg0"),
            layout: &pipes.p_show_pq.get_bind_group_layout(0),
            entries: &[],
        });
        let bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-show-pq-bg1"),
            layout: &pipes.p_show_pq.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: src_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: plane_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: out_buf.as_entire_binding(),
                },
            ],
        });

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-show-pq-enc"),
            });
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("hg_show_pq"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_show_pq);
            pass.set_bind_group(0, &empty_bg0, &[]);
            pass.set_bind_group(1, &bg1, &[]);
            pass.dispatch_workgroups(width.div_ceil(16), height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&out_buf, 0, &out_rb, 0, out_bytes);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let slice = out_rb.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("hg_show_pq poll failed: {e}")))?;
        let out_u16 = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| SpkError::Gpu(format!("hg_show_pq map failed: {e}")))?;
            let packed: &[[u32; 2]] = bytemuck::cast_slice(&mapped);
            Self::unpack_u16_rgba_slice(packed)
        };
        out_rb.unmap();
        Ok(out_u16)
    }
}
