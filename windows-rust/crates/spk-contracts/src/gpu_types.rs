//! GPU context, discrete DX12 adapter selection, and zero-copy texture handles.

use std::sync::Arc;
use serde::{Deserialize, Serialize};
use wgpu::{Adapter, AdapterInfo, Backend, Backends, Device, DeviceType, Queue, Texture, TextureFormat, TextureView};

use crate::SpkError;

/// Engine render resolution tier (`CONTRACT-frontend-backend.md` §1.2.3).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum RenderTier {
    /// Interactive editing tier (`preview_long_edge`, default 1920 px in app, 1600 px in engine).
    Live,
    /// Intermediate high-res preview (`3400 px` long edge).
    Preview,
    /// Native source pixel resolution (`0` = unreduced).
    Full,
}

impl RenderTier {
    pub fn wire_name(self) -> &'static str {
        match self {
            Self::Live => "live",
            Self::Preview => "preview",
            Self::Full => "full",
        }
    }
}

/// Session cache invalidation level returned after applying a `params_delta`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum InvalidationKind {
    /// Only `LIVE_MUTABLE` fields changed: reuse setup constants and cached negative (`spk_reprint`).
    LiveMutableReprint,
    /// `PRINT`-layer fields changed (except `preview_long_edge`): rebuild print constants, keep negative.
    ReprintOnly,
    /// `preview_long_edge` changed: drop `live` tier negative only, keep `full`/`preview` negatives.
    DropLiveTierOnly,
    /// Any `SHOOT`-layer field changed: drop cached negative and run full film + print (`spk_render`).
    ShootFullRebuild,
}

/// Shared `wgpu` device & queue context across all SpektraLab crates (single address-space, zero-copy).
#[derive(Clone, Debug)]
pub struct GpuContext {
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    pub adapter_info: AdapterInfo,
}

/// Returns the preferred `wgpu::Backends` mask (`VULKAN | DX12` by default, honoring
/// `SPEKTRALAB_BACKEND=vulkan|dx12`).
pub fn preferred_backends() -> Backends {
    match std::env::var("SPEKTRALAB_WINRUST_BACKEND").or_else(|_| std::env::var("SPEKTRALAB_BACKEND")).ok().as_deref() {
        Some("vulkan") => Backends::VULKAN,
        Some("dx12") => Backends::DX12,
        _ => Backends::VULKAN | Backends::DX12,
    }
}

fn discover_dx12_compiler() -> wgpu::Dx12Compiler {
    static CACHED_DXC_PATH: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let cached = CACHED_DXC_PATH.get_or_init(|| {
        let windir = std::env::var_os("WINDIR")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let sys32_dxc = windir.join("System32").join("dxcompiler.dll");
        let sys32_dxil = windir.join("System32").join("dxil.dll");
        if sys32_dxc.is_file() && sys32_dxil.is_file() {
            Some(sys32_dxc.to_string_lossy().into_owned())
        } else {
            None
        }
    });
    match cached {
        Some(path) => wgpu::Dx12Compiler::DynamicDxc {
            dxc_path: path.clone(),
        },
        None => wgpu::Dx12Compiler::Auto,
    }
}

/// Builds a fast, zero-validation-overhead `wgpu::InstanceDescriptor` shared by GUI and headless modes.
pub fn default_instance_descriptor(backends: Backends) -> wgpu::InstanceDescriptor {
    wgpu::InstanceDescriptor {
        backends,
        flags: wgpu::InstanceFlags::empty(),
        backend_options: wgpu::BackendOptions {
            dx12: wgpu::Dx12BackendOptions {
                shader_compiler: discover_dx12_compiler(),
                ..Default::default()
            },
            ..Default::default()
        },
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    }
}

impl GpuContext {
    /// Initializes a discrete GPU device using [`preferred_backends`] and [`rank_adapter`]
    /// (SPIR-V Vulkan primary with driver shader caching, Direct3D 12 fallback).
    pub fn new_headless() -> Result<Self, SpkError> {
        let backends = preferred_backends();
        let instance = wgpu::Instance::new(default_instance_descriptor(backends));
        let adapters = pollster::block_on(instance.enumerate_adapters(backends));
        let adapter = select_best_adapter(&adapters)
            .ok_or_else(|| SpkError::Gpu("No compatible Vulkan or Direct3D 12 adapter found".into()))?;
        let adapter_info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("spektralab-gpu-device"),
            required_features: wgpu::Features::empty(),
            required_limits: adapter.limits(),
            ..Default::default()
        }))
        .map_err(|e| SpkError::Gpu(format!("request_device failed on {}: {e}", adapter_info.name)))?;

        Ok(Self {
            device: Arc::new(device),
            queue: Arc::new(queue),
            adapter_info,
        })
    }
}

/// Ranks GPU adapters so discrete GPUs win over virtual IDD mirrors (`OrayIddDriver`, `Todesk`,
/// `Microsoft Basic Render Driver`), and Vulkan SPIR-V (microsecond `naga` bytecode + driver disk
/// shader cache) beats legacy DX12 FXC runtime compilation unless overridden.
pub fn rank_adapter(info: &AdapterInfo) -> i32 {
    let type_score = match info.device_type {
        DeviceType::DiscreteGpu => 1000,
        DeviceType::IntegratedGpu => 500,
        DeviceType::VirtualGpu => 100,
        DeviceType::Other => 50,
        DeviceType::Cpu => 10,
    };
    let backend_score = match info.backend {
        Backend::Vulkan => 60,
        Backend::Dx12 => 40,
        _ => 0,
    };
    let lower = info.name.to_ascii_lowercase();
    let virtual_penalty = if lower.contains("oray")
        || lower.contains("todesk")
        || lower.contains("basic render")
        || lower.contains("idd")
    {
        -800
    } else {
        0
    };
    type_score + backend_score + virtual_penalty
}

/// Picks the highest-ranked adapter from an enumerated slice.
pub fn select_best_adapter(adapters: &[Adapter]) -> Option<&Adapter> {
    adapters
        .iter()
        .max_by_key(|a| rank_adapter(&a.get_info()))
}

/// Zero-copy GPU-resident image plane (`Rgba16Float` or `Rgba32Float`) shared across crates.
#[derive(Clone, Debug)]
pub struct GpuImageHandle {
    pub texture: Arc<Texture>,
    pub view: Arc<TextureView>,
    pub width: u32,
    pub height: u32,
    pub format: TextureFormat,
    pub stamp: String,
}

impl GpuImageHandle {
    pub fn from_texture(texture: Texture, width: u32, height: u32, format: TextureFormat, stamp: impl Into<String>) -> Self {
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        Self {
            texture: Arc::new(texture),
            view: Arc::new(view),
            width,
            height,
            format,
            stamp: stamp.into(),
        }
    }
}
