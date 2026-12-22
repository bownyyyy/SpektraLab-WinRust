//! Atomic 256-bin SDR+HDR scopes (`histogram_256_sdr_hdr`) and `LightTableRenderer`
//! (`lt_pad`, `lt_strip`, `lt_shadow`, `lt_loupe` `3x` optical refraction + radial CA,
//! `LightTableShaders.swift`).

use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use parking_lot::Mutex;
use wgpu::util::DeviceExt;

use spk_contracts::gpu_types::{GpuContext, GpuImageHandle};
use spk_contracts::model::{LightTableSize, LightTableState};
use spk_contracts::SpkError;

const SCOPES_LT_WGSL: &str = include_str!("shaders/scopes_lighttable.wgsl");

/// Combined SDR (`R, G, B, Luma` x 256) + HDR headroom (`256` bins above SDR white) scope readback.
#[derive(Clone, Debug)]
pub struct ScopeHistogramResult {
    /// `256 * 4 = 1024` bins `[R[0..256], G[0..256], B[0..256], Luma[0..256]]`.
    pub sdr_rgb_luma_256x4: Vec<u32>,
    /// `256` bins spanning `(0 .. max_headroom_stops]` EV above `1.0` SDR diffuse white.
    pub hdr_headroom_256: Vec<u32>,
    pub shadow_clipped_px: u32,
    pub sdr_highlight_clipped_px: u32,
    pub hdr_above_white_px: u32,
    pub hdr_peak_clipped_px: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct ScopeUniformsGpu {
    width: u32,
    height: u32,
    stride: u32,
    hdr_linear_input: u32,
    max_headroom_stops: f32,
    shadow_clip_thresh: f32,
    highlight_clip_thresh: f32,
    show_clipping: u32,
}

/// Physical light-table surface dimensions in millimetres (`A4`, `A5`, `A6`).
pub fn light_table_size_mm(size: LightTableSize) -> (f32, f32) {
    match size {
        LightTableSize::A4 => (297.0, 210.0),
        LightTableSize::A5 => (210.0, 148.0),
        LightTableSize::A6 => (148.0, 105.0),
    }
}

/// One film frame placed on the Light Table with its GPU texture and physical mm dimensions.
#[derive(Clone, Debug)]
pub struct LightTableFilmDraw {
    pub texture: GpuImageHandle,
    pub center_mm: [f32; 2],
    pub size_mm: [f32; 2],
    pub rotation_deg: f32,
    pub z_order: u32,
    pub opacity: f32,
}

/// Optional `3x` optical loupe overlay configuration (`LightTableShaders.swift:246-297`).
#[derive(Clone, Copy, Debug)]
pub struct LightTableLoupeConfig {
    /// Loupe centre in viewport points/pixels `(cx, cy)` (top-left origin).
    pub center_px: [f32; 2],
    /// Optical glass radius in pixels (`default = 96.0`).
    pub radius_px: f32,
    /// Brushed chrome rim thickness in pixels (`default = 10.0`).
    pub rim_px: f32,
    /// Magnification factor (`3.0` for `3x` loupe; maps to `pad_scale = 2 * R * magnification / patch_size`).
    pub magnification: f32,
    /// Presence fade `0.0..=1.0`.
    pub alpha: f32,
}

impl Default for LightTableLoupeConfig {
    fn default() -> Self {
        Self {
            center_px: [256.0, 256.0],
            radius_px: 84.0,
            rim_px: 10.0,
            magnification: 3.0,
            alpha: 1.0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtQuadGpu {
    place: [f32; 4],
    scale: [f32; 4],
    camera: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtPadUniformsGpu {
    half_size: [f32; 4],
    frame: [f32; 4],
    box_arr: [[f32; 4]; 99],
    turn_arr: [[f32; 4]; 99],
    count: [f32; 4],
    look: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtStripUniformsGpu {
    size_quad: [f32; 4],
    sheen: [f32; 4],
    misc: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtShadowUniformsGpu {
    size_quad: [f32; 4],
    shadow: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtLoupeQuadGpu {
    at: [f32; 4],
    view: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
struct LtLoupeUniformsGpu {
    lens: [f32; 4],
}

struct LightTablePipelines {
    p_hist: wgpu::ComputePipeline,
    p_pad: wgpu::RenderPipeline,
    p_strip: wgpu::RenderPipeline,
    p_shadow: wgpu::RenderPipeline,
    p_loupe: wgpu::RenderPipeline,
    sampler: wgpu::Sampler,
    figures_tex_view: wgpu::TextureView,
    _figures_tex: wgpu::Texture,
    scope_bins_buf: wgpu::Buffer,
    scope_rb_buf: wgpu::Buffer,
}

/// Builds a crisp procedural `6x5` atlas (`1..=30` cm labels) for `lt_pad` ruler figures.
fn create_ruler_figures_atlas(device: &wgpu::Device, queue: &wgpu::Queue) -> (wgpu::Texture, wgpu::TextureView) {
    let cell_w = 24u32;
    let cell_h = 16u32;
    let cols = 6u32;
    let rows = 5u32;
    let tex_w = cols * cell_w;
    let tex_h = rows * cell_h;
    let mut pixels = vec![0u8; (tex_w * tex_h * 4) as usize];

    let digits: [[u8; 5]; 10] = [
        [0b111, 0b101, 0b101, 0b101, 0b111],
        [0b010, 0b110, 0b010, 0b010, 0b111],
        [0b111, 0b001, 0b111, 0b100, 0b111],
        [0b111, 0b001, 0b111, 0b001, 0b111],
        [0b101, 0b101, 0b111, 0b001, 0b001],
        [0b111, 0b100, 0b111, 0b001, 0b111],
        [0b111, 0b100, 0b111, 0b101, 0b111],
        [0b111, 0b001, 0b001, 0b010, 0b010],
        [0b111, 0b101, 0b111, 0b101, 0b111],
        [0b111, 0b101, 0b111, 0b001, 0b111],
    ];

    for n in 1u32..=30 {
        let idx = n - 1;
        let cx = (idx % cols) * cell_w;
        let cy = (idx / cols) * cell_h;
        let text = n.to_string();
        let start_x = cx + (cell_w.saturating_sub(text.len() as u32 * 8)) / 2;
        for (di, ch) in text.chars().enumerate() {
            let d = (ch as usize).saturating_sub('0' as usize).min(9);
            let pat = digits[d];
            for (ry, &bits) in pat.iter().enumerate() {
                for rx in 0..3u32 {
                    if ((bits >> (2 - rx)) & 1) != 0 {
                        for sy in 0..2u32 {
                            for sx in 0..2u32 {
                                let px = start_x + (di as u32) * 8 + rx * 2 + sx;
                                let py = cy + 3 + (ry as u32) * 2 + sy;
                                if px < tex_w && py < tex_h {
                                    let off = ((py * tex_w + px) as usize) * 4;
                                    pixels[off] = 255;
                                    pixels[off + 1] = 255;
                                    pixels[off + 2] = 255;
                                    pixels[off + 3] = 255;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("spk-lt-figures-atlas"),
        size: wgpu::Extent3d {
            width: tex_w,
            height: tex_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &pixels,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(tex_w * 4),
            rows_per_image: Some(tex_h),
        },
        wgpu::Extent3d {
            width: tex_w,
            height: tex_h,
            depth_or_array_layers: 1,
        },
    );
    let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
    (tex, view)
}

/// GPU `LightTableRenderer` (`lt_pad`, `lt_strip`, `lt_shadow`, `lt_loupe`) and `histogram_256_sdr_hdr`.
pub struct LightTableRenderer {
    pipes: Mutex<Option<LightTablePipelines>>,
}

impl std::fmt::Debug for LightTableRenderer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LightTableRenderer").finish()
    }
}

impl Default for LightTableRenderer {
    fn default() -> Self {
        Self::new()
    }
}

impl LightTableRenderer {
    pub fn new() -> Self {
        Self {
            pipes: Mutex::new(None),
        }
    }

    fn ensure_pipelines(&self, gpu: &GpuContext) {
        let mut guard = self.pipes.lock();
        if guard.is_some() {
            return;
        }
        let device = &gpu.device;
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("spk-scopes-lighttable-wgsl"),
            source: wgpu::ShaderSource::Wgsl(SCOPES_LT_WGSL.into()),
        });

        let p_hist = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("histogram_256_sdr_hdr"),
            layout: None,
            module: &shader,
            entry_point: Some("histogram_256_sdr_hdr"),
            compilation_options: Default::default(),
            cache: None,
        });

        let premul_blend = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::OneMinusSrcAlpha,
                operation: wgpu::BlendOperation::Add,
            },
        };

        let mk_render = |label: &str, vs: &str, fs: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(label),
                layout: None,
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some(vs),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(fs),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba16Float,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState {
                    topology: wgpu::PrimitiveTopology::TriangleStrip,
                    strip_index_format: None,
                    front_face: wgpu::FrontFace::Ccw,
                    cull_mode: None,
                    unclipped_depth: false,
                    polygon_mode: wgpu::PolygonMode::Fill,
                    conservative: false,
                },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview_mask: None,
                cache: None,
            })
        };

        let p_pad = mk_render("lt_pad", "lt_vertex", "lt_pad", None);
        let p_strip = mk_render("lt_strip", "lt_vertex", "lt_strip", Some(premul_blend));
        let p_shadow = mk_render("lt_shadow", "lt_vertex", "lt_shadow", Some(premul_blend));
        let p_loupe = mk_render("lt_loupe", "lt_loupe_vertex", "lt_loupe", Some(premul_blend));

        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("spk-lt-linear-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            ..Default::default()
        });

        let (figures_tex, figures_tex_view) = create_ruler_figures_atlas(device, &gpu.queue);
        let bins_bytes = (1284 * 4) as u64;
        let scope_bins_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-scope-bins"),
            size: bins_bytes,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let scope_rb_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("spk-scope-rb"),
            size: bins_bytes,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        *guard = Some(LightTablePipelines {
            p_hist,
            p_pad,
            p_strip,
            p_shadow,
            p_loupe,
            sampler,
            figures_tex_view,
            _figures_tex: figures_tex,
            scope_bins_buf,
            scope_rb_buf,
        });
    }

    /// Evaluates `histogram_256_sdr_hdr` on the GPU over an SDR (`hdr_linear = false`) or
    /// extended linear Display P3 HDR (`hdr_linear = true`) viewport texture.
    pub fn compute_histogram_256_sdr_hdr(
        &self,
        gpu: &GpuContext,
        image: &GpuImageHandle,
        hdr_linear_input: bool,
        max_headroom_stops: f32,
        subsample_stride: u32,
    ) -> Result<ScopeHistogramResult, SpkError> {
        self.ensure_pipelines(gpu);
        let guard = self.pipes.lock();
        let pipes = guard.as_ref().expect("initialized");

        let stride = subsample_stride.max(1);
        let u = ScopeUniformsGpu {
            width: image.width,
            height: image.height,
            stride,
            hdr_linear_input: u32::from(hdr_linear_input),
            max_headroom_stops: max_headroom_stops.max(0.5),
            shadow_clip_thresh: 1.0 / 255.0,
            highlight_clip_thresh: 254.0 / 255.0,
            show_clipping: 0,
        };
        let u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-scope-u"),
                contents: bytemuck::bytes_of(&u),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let bg = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-scope-bg"),
            layout: &pipes.p_hist.get_bind_group_layout(0),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&image.view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: pipes.scope_bins_buf.as_entire_binding(),
                },
            ],
        });

        let bins_bytes = (1284 * 4) as u64;
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-scope-enc"),
            });
        enc.clear_buffer(&pipes.scope_bins_buf, 0, None);
        {
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("histogram_256_sdr_hdr"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&pipes.p_hist);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups(image.width.div_ceil(16), image.height.div_ceil(16), 1);
        }
        enc.copy_buffer_to_buffer(&pipes.scope_bins_buf, 0, &pipes.scope_rb_buf, 0, bins_bytes);
        gpu.queue.submit(std::iter::once(enc.finish()));

        let slice = pipes.scope_rb_buf.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        gpu.device
            .poll(wgpu::PollType::Wait {
                submission_index: None,
                timeout: None,
            })
            .map_err(|e| SpkError::Gpu(format!("scope poll failed: {e}")))?;

        let raw_bins: Vec<u32> = {
            let mapped = slice
                .get_mapped_range()
                .map_err(|e| SpkError::Gpu(format!("scope map failed: {e}")))?;
            bytemuck::cast_slice(&mapped).to_vec()
        };
        pipes.scope_rb_buf.unmap();

        Ok(ScopeHistogramResult {
            sdr_rgb_luma_256x4: raw_bins[..1024].to_vec(),
            hdr_headroom_256: raw_bins[1024..1280].to_vec(),
            shadow_clipped_px: raw_bins[1280],
            sdr_highlight_clipped_px: raw_bins[1281],
            hdr_above_white_px: raw_bins[1282],
            hdr_peak_clipped_px: raw_bins[1283],
        })
    }

    /// Renders the complete Light Table scene (`lt_pad` -> sorted `lt_shadow` + `lt_strip` ->
    /// optional `3x` optical `lt_loupe` with `1 + 0.09*r^2` refraction & `0.014*r^3` radial CA)
    /// into a Display P3 `Rgba16Float` viewport texture.
    #[allow(clippy::too_many_arguments)]
    pub fn render_light_table(
        &self,
        gpu: &GpuContext,
        state: &LightTableState,
        films: &[LightTableFilmDraw],
        viewport_w: u32,
        viewport_h: u32,
        camera_center_mm: [f32; 2],
        camera_zoom: f32,
        dark_desk: bool,
        loupe: Option<LightTableLoupeConfig>,
    ) -> Result<GpuImageHandle, SpkError> {
        let vw = viewport_w.max(1);
        let vh = viewport_h.max(1);
        self.ensure_pipelines(gpu);
        let guard = self.pipes.lock();
        let pipes = guard.as_ref().expect("initialized");

        let (surf_w_mm, surf_h_mm) = light_table_size_mm(state.surface_size);
        let half_w = 0.5 * surf_w_mm;
        let half_h = 0.5 * surf_h_mm;
        let rim_mm = 14.0f32;

        // Fit full pad + desk margin at `camera_zoom = 1.0`
        let zoom = camera_zoom.max(0.1);
        let aspect = (vw as f32) / (vh as f32);
        let fit_h_mm = (surf_h_mm + 64.0) / zoom;
        let fit_w_mm = fit_h_mm * aspect;
        let mm_to_ndc_x = 2.0 / fit_w_mm.max(1.0);
        let mm_to_ndc_y = 2.0 / fit_h_mm.max(1.0);
        let cam = [camera_center_mm[0], camera_center_mm[1], mm_to_ndc_x, mm_to_ndc_y];

        let mut sorted_films: Vec<&LightTableFilmDraw> = films
            .iter()
            .take(LightTableState::MAX_ITEMS)
            .collect();
        sorted_films.sort_by_key(|f| f.z_order);

        let mut box_arr = [[0.0f32; 4]; 99];
        let mut turn_arr = [[0.0f32; 4]; 99];
        for (i, f) in sorted_films.iter().enumerate() {
            let rad = f.rotation_deg * std::f32::consts::PI / 180.0;
            box_arr[i] = [
                f.center_mm[0],
                f.center_mm[1],
                0.5 * f.size_mm[0],
                0.5 * f.size_mm[1],
            ];
            turn_arr[i] = [rad.cos(), rad.sin(), f.opacity.clamp(0.0, 1.0), 0.0];
        }

        let table_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("spk-lt-scene-tex"),
            size: wgpu::Extent3d {
                width: vw,
                height: vh,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let table_view = table_tex.create_view(&wgpu::TextureViewDescriptor::default());

        let pad_quad = LtQuadGpu {
            place: [0.0, 0.0, 1.0, 0.0],
            scale: [fit_w_mm * 1.5 + surf_w_mm, fit_h_mm * 1.5 + surf_h_mm, 0.0, 0.0],
            camera: cam,
        };
        let pad_quad_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-lt-pad-q"),
                contents: bytemuck::bytes_of(&pad_quad),
                usage: wgpu::BufferUsages::UNIFORM,
            });
        let pad_u = LtPadUniformsGpu {
            half_size: [
                half_w,
                half_h,
                if dark_desk { 1.0 } else { 0.0 },
                if state.lamp_on { 1.0 } else { 0.0 },
            ],
            frame: [rim_mm, 3.5, 6.5, 0.0],
            box_arr,
            turn_arr,
            count: [sorted_films.len() as f32, 0.0, 0.0, 0.0],
            look: [0.0, 4.0, 2.0, 0.25],
        };
        let pad_u_buf = gpu
            .device
            .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("spk-lt-pad-u"),
                contents: bytemuck::bytes_of(&pad_u),
                usage: wgpu::BufferUsages::UNIFORM,
            });

        let pad_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-lt-pad-bg0"),
            layout: &pipes.p_pad.get_bind_group_layout(0),
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: pad_quad_buf.as_entire_binding(),
            }],
        });
        let pad_bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("spk-lt-pad-bg1"),
            layout: &pipes.p_pad.get_bind_group_layout(1),
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: pad_u_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&pipes.figures_tex_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&pipes.sampler),
                },
            ],
        });

        let mut film_binds = Vec::with_capacity(sorted_films.len());
        for f in &sorted_films {
            let rad = f.rotation_deg * std::f32::consts::PI / 180.0;
            let qw = f.size_mm[0] + 12.0;
            let qh = f.size_mm[1] + 12.0;
            let fq = LtQuadGpu {
                place: [f.center_mm[0], f.center_mm[1], rad.cos(), rad.sin()],
                scale: [qw, qh, 0.0, 0.0],
                camera: cam,
            };
            let fq_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-lt-film-q"),
                    contents: bytemuck::bytes_of(&fq),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let sh_u = LtShadowUniformsGpu {
                size_quad: [f.size_mm[0], f.size_mm[1], qw, qh],
                shadow: [0.6, -1.1, 2.2, 0.22 * f.opacity.clamp(0.0, 1.0)],
            };
            let sh_ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-lt-sh-u"),
                    contents: bytemuck::bytes_of(&sh_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let st_u = LtStripUniformsGpu {
                size_quad: [f.size_mm[0], f.size_mm[1], qw, qh],
                sheen: [-18.0, 24.0, if state.lamp_on { 0.035 } else { 0.06 }, 0.0],
                misc: [f.opacity.clamp(0.0, 1.0), 0.0, 0.0, 0.0],
            };
            let st_ubuf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-lt-st-u"),
                    contents: bytemuck::bytes_of(&st_u),
                    usage: wgpu::BufferUsages::UNIFORM,
                });

            let sh_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-sh-bg0"),
                layout: &pipes.p_shadow.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: fq_buf.as_entire_binding(),
                }],
            });
            let sh_bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-sh-bg1"),
                layout: &pipes.p_shadow.get_bind_group_layout(1),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: sh_ubuf.as_entire_binding(),
                }],
            });
            let st_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-st-bg0"),
                layout: &pipes.p_strip.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: fq_buf.as_entire_binding(),
                }],
            });
            let st_bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-st-bg1"),
                layout: &pipes.p_strip.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: st_ubuf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&f.texture.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&pipes.sampler),
                    },
                ],
            });
            film_binds.push((sh_bg0, sh_bg1, st_bg0, st_bg1));
        }

        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("spk-lt-render-enc"),
            });
        {
            let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("spk-lt-base-pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &table_view,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                    depth_slice: None,
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            rpass.set_pipeline(&pipes.p_pad);
            rpass.set_bind_group(0, &pad_bg0, &[]);
            rpass.set_bind_group(1, &pad_bg1, &[]);
            rpass.draw(0..4, 0..1);

            for (sh_bg0, sh_bg1, st_bg0, st_bg1) in &film_binds {
                rpass.set_pipeline(&pipes.p_shadow);
                rpass.set_bind_group(0, sh_bg0, &[]);
                rpass.set_bind_group(1, sh_bg1, &[]);
                rpass.draw(0..4, 0..1);

                rpass.set_pipeline(&pipes.p_strip);
                rpass.set_bind_group(0, st_bg0, &[]);
                rpass.set_bind_group(1, st_bg1, &[]);
                rpass.draw(0..4, 0..1);
            }
        }

        // Optional `lt_loupe` (`3x` optical magnification + barrel refraction + radial CA)
        if let Some(lp) = loupe.filter(|l| l.alpha > 0.0) {
            // Render a zoomed patch around `lp.center_px` into a dedicated loupe source texture,
            // then composite the optical loupe onto a fresh output texture (avoiding read/write hazard).
            // Match world-mm per loupe screen pixel (`(fit_h_mm / vh) / mag`) across the `2 * radius_px * pad_ratio`
            // world span sampled by `lt_loupe` (`scopes_lighttable.wgsl`: `offset / (radius * pad_ratio) * 0.5`).
            let mag = lp.magnification.max(1.0);
            let pad_ratio = 1.6f32;
            let eff_radius = lp.radius_px.max(1.0);
            let patch_world_zoom = zoom * mag * (vh as f32) / (2.0 * eff_radius * pad_ratio);
            let loupe_cam_mm = [
                camera_center_mm[0]
                    + ((lp.center_px[0] / (vw as f32)) - 0.5) * fit_w_mm,
                camera_center_mm[1]
                    - ((lp.center_px[1] / (vh as f32)) - 0.5) * fit_h_mm,
            ];
            let patch_side = ((2.0 * (lp.radius_px + lp.rim_px) * pad_ratio).ceil() as u32)
                .clamp(64, 1024);

            // Render high-res magnified patch at `zoom * mag` (`3x`) for the loupe glass to refract
            let zoomed_patch = {
                drop(guard);
                self.render_light_table(
                    gpu,
                    state,
                    films,
                    patch_side,
                    patch_side,
                    loupe_cam_mm,
                    patch_world_zoom,
                    dark_desk,
                    None,
                )?
            };
            let guard2 = self.pipes.lock();
            let pipes2 = guard2.as_ref().expect("initialized");

            let final_tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("spk-lt-final-with-loupe"),
                size: wgpu::Extent3d {
                    width: vw,
                    height: vh,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            });
            let final_view = final_tex.create_view(&wgpu::TextureViewDescriptor::default());
            enc.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &table_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &final_tex,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: vw,
                    height: vh,
                    depth_or_array_layers: 1,
                },
            );

            let quad_side = 2.0 * (lp.radius_px + lp.rim_px + 28.0);
            let lq = LtLoupeQuadGpu {
                at: [lp.center_px[0], lp.center_px[1], quad_side, 0.0],
                view: [vw as f32, vh as f32, 0.0, 0.0],
            };
            let lq_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-lt-loupe-q"),
                    contents: bytemuck::bytes_of(&lq),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let lu = LtLoupeUniformsGpu {
                lens: [lp.radius_px, lp.rim_px, pad_ratio, lp.alpha.clamp(0.0, 1.0)],
            };
            let lu_buf = gpu
                .device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("spk-lt-loupe-u"),
                    contents: bytemuck::bytes_of(&lu),
                    usage: wgpu::BufferUsages::UNIFORM,
                });
            let l_bg0 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-loupe-bg0"),
                layout: &pipes2.p_loupe.get_bind_group_layout(0),
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: lq_buf.as_entire_binding(),
                }],
            });
            let l_bg1 = gpu.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("spk-lt-loupe-bg1"),
                layout: &pipes2.p_loupe.get_bind_group_layout(1),
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: lu_buf.as_entire_binding(),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&zoomed_patch.view),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::Sampler(&pipes2.sampler),
                    },
                ],
            });
            {
                let mut rpass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("spk-lt-loupe-pass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &final_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                    multiview_mask: None,
                });
                rpass.set_pipeline(&pipes2.p_loupe);
                rpass.set_bind_group(0, &l_bg0, &[]);
                rpass.set_bind_group(1, &l_bg1, &[]);
                rpass.draw(0..4, 0..1);
            }
            gpu.queue.submit(std::iter::once(enc.finish()));
            return Ok(GpuImageHandle {
                texture: Arc::new(final_tex),
                view: Arc::new(final_view),
                width: vw,
                height: vh,
                format: wgpu::TextureFormat::Rgba16Float,
                stamp: "light-table-loupe".to_owned(),
            });
        }

        gpu.queue.submit(std::iter::once(enc.finish()));
        Ok(GpuImageHandle {
            texture: Arc::new(table_tex),
            view: Arc::new(table_view),
            width: vw,
            height: vh,
            format: wgpu::TextureFormat::Rgba16Float,
            stamp: "light-table".to_owned(),
        })
    }
}
