//! Thread-safe `wgpu` storage-buffer & immutable bucket pool (`GpuBufferPool`) for Layer 1 planes.
//!
//! Intermediate `f32x3` planes (`H * W * 3 * sizeof(f32)`) are leased from a best-fit free list
//! with monotonic LRU timestamps and a soft VRAM ceiling, while constant dispatch uniforms
//! (`create_uniform`) and transient parameter tables (`create_temp_storage`) are served from a
//! content-addressed bucket cache so repeated `render` and live `< 15 ms` `reprint` passes
//! execute with minimal Direct3D 12 / Vulkan heap churn.

use std::collections::HashMap;
use std::sync::{Arc, Weak};
use parking_lot::Mutex;
use wgpu::util::DeviceExt;

/// Default soft cap (`1 GiB`) on idle free plane buffers retained by [`GpuBufferPool`].
pub const DEFAULT_MAX_FREE_BYTES: u64 = 1024 * 1024 * 1024;
/// Soft cap (`32 MiB`) on cached immutable uniform / temp-storage buffers.
const MAX_IMMUTABLE_CACHE_BYTES: u64 = 32 * 1024 * 1024;
/// Maximum number of cached immutable uniform / temp-storage buffers.
const MAX_IMMUTABLE_ENTRIES: usize = 1024;

#[derive(Clone, Copy, Debug, Default)]
pub struct PoolAudit {
    pub allocations: u64,
    pub reuses: u64,
    pub persistent_allocations: u64,
    pub reuse_bytes_requested: u64,
    pub reuse_bytes_taken: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct PoolStats {
    pub total_bytes: u64,
    pub live_bytes: u64,
    pub free_bytes: u64,
    pub persistent_bytes: u64,
    pub buffers: usize,
    pub live_buffers: usize,
    pub free_buffers: usize,
    pub persistent_buffers: usize,
    pub frame_high_water_bytes: u64,
    pub audit: PoolAudit,
}

struct FreeEntry {
    size: u64,
    last_used: u64,
    buffer: wgpu::Buffer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ImmutableKind {
    Uniform,
    TempStorage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct ImmutableBucketKey {
    kind: ImmutableKind,
    padded_size: u64,
    hash128: u128,
}

struct ImmutableEntry {
    raw_bytes: Box<[u8]>,
    padded_size: u64,
    last_used: u64,
    buffer: wgpu::Buffer,
}

struct PoolInner {
    free: Vec<FreeEntry>,
    immutable_buckets: HashMap<ImmutableBucketKey, Vec<ImmutableEntry>>,
    immutable_bytes: u64,
    immutable_count: usize,
    live_bytes: u64,
    free_bytes: u64,
    persistent_bytes: u64,
    live_buffers: usize,
    persistent_buffers: usize,
    frame_high_water_bytes: u64,
    max_free_bytes: u64,
    clock: u64,
    audit: PoolAudit,
}

impl Default for PoolInner {
    fn default() -> Self {
        Self {
            free: Vec::new(),
            immutable_buckets: HashMap::new(),
            immutable_bytes: 0,
            immutable_count: 0,
            live_bytes: 0,
            free_bytes: 0,
            persistent_bytes: 0,
            live_buffers: 0,
            persistent_buffers: 0,
            frame_high_water_bytes: 0,
            max_free_bytes: DEFAULT_MAX_FREE_BYTES,
            clock: 0,
            audit: PoolAudit::default(),
        }
    }
}

impl PoolInner {
    #[inline]
    fn next_tick(&mut self) -> u64 {
        self.clock = self.clock.wrapping_add(1);
        self.clock
    }

    fn enforce_free_plane_cap(&mut self, cap_bytes: u64) {
        if self.free_bytes <= cap_bytes {
            return;
        }
        // Sort most-recently-used first so `.pop()` evicts least-recently-used stale planes first.
        self.free.sort_by(|a, b| b.last_used.cmp(&a.last_used));
        while self.free_bytes > cap_bytes {
            let Some(entry) = self.free.pop() else {
                break;
            };
            self.free_bytes = self.free_bytes.saturating_sub(entry.size);
            entry.buffer.destroy();
        }
    }

    fn evict_immutable_to(&mut self, max_bytes: u64, max_entries: usize, destroy_buffers: bool) {
        if self.immutable_bytes <= max_bytes && self.immutable_count <= max_entries {
            return;
        }
        if max_bytes == 0 || max_entries == 0 {
            for (_, entries) in self.immutable_buckets.drain() {
                if destroy_buffers {
                    for e in entries {
                        e.buffer.destroy();
                    }
                }
            }
            self.immutable_bytes = 0;
            self.immutable_count = 0;
            return;
        }

        // Flatten, sort MRU-first, retain up to `(max_bytes, max_entries)`, and drop/destroy LRU excess.
        let mut all: Vec<(ImmutableBucketKey, ImmutableEntry)> =
            Vec::with_capacity(self.immutable_count);
        for (key, entries) in self.immutable_buckets.drain() {
            for e in entries {
                all.push((key, e));
            }
        }
        all.sort_by(|a, b| b.1.last_used.cmp(&a.1.last_used));

        self.immutable_bytes = 0;
        self.immutable_count = 0;
        for (key, entry) in all {
            if self.immutable_count < max_entries
                && self.immutable_bytes.saturating_add(entry.padded_size) <= max_bytes
            {
                self.immutable_bytes += entry.padded_size;
                self.immutable_count += 1;
                self.immutable_buckets.entry(key).or_default().push(entry);
            } else if destroy_buffers {
                entry.buffer.destroy();
            }
        }
    }
}

impl Drop for PoolInner {
    fn drop(&mut self) {
        for entry in self.free.drain(..) {
            entry.buffer.destroy();
        }
        self.free_bytes = 0;
        // Immutable cache entries hold cloned `wgpu::Buffer` handles; dropping them releases
        // our refcount safely without racing in-flight submissions.
        self.immutable_buckets.clear();
        self.immutable_bytes = 0;
        self.immutable_count = 0;
    }
}

#[inline]
fn hash128_bytes(bytes: &[u8]) -> u128 {
    // Dual independent 64-bit FNV-1a / rapid-mix lanes -> 128-bit bucket key (paired with exact byte check).
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x8422_2325_cbf2_9ce4 ^ (bytes.len() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let mut i = 0usize;
    while i + 8 <= bytes.len() {
        let w = u64::from_le_bytes(bytes[i..i + 8].try_into().unwrap());
        h1 = (h1 ^ w).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2 ^ w.rotate_left(29)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        i += 8;
    }
    while i < bytes.len() {
        let b = bytes[i] as u64;
        h1 = (h1 ^ b).wrapping_mul(0x0000_0100_0000_01b3);
        h2 = (h2 ^ b.wrapping_add(0x55)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        i += 1;
    }
    h1 ^= h1 >> 33;
    h2 ^= h2 >> 30;
    ((h1 as u128) << 64) | (h2 as u128)
}

pub struct GpuBufferPool {
    device: Arc<wgpu::Device>,
    inner: Arc<Mutex<PoolInner>>,
}

impl GpuBufferPool {
    pub fn new(device: Arc<wgpu::Device>) -> Self {
        Self::with_max_free_bytes(device, DEFAULT_MAX_FREE_BYTES)
    }

    pub fn with_max_free_bytes(device: Arc<wgpu::Device>, max_free_bytes: u64) -> Self {
        let mut inner = PoolInner::default();
        inner.max_free_bytes = max_free_bytes;
        Self {
            device,
            inner: Arc::new(Mutex::new(inner)),
        }
    }

    pub fn set_max_free_bytes(&self, max_free_bytes: u64) {
        let mut guard = self.inner.lock();
        guard.max_free_bytes = max_free_bytes;
        guard.enforce_free_plane_cap(max_free_bytes);
    }

    pub fn device(&self) -> &Arc<wgpu::Device> {
        &self.device
    }

    /// Allocate or reuse a pooled compute storage buffer of at least `min_bytes` (rounded to 256 B).
    /// Only used for GPU-computed planes (never mutated via `queue.write_buffer` mid-submission).
    pub fn alloc(&self, min_bytes: u64) -> PooledBuffer {
        let wanted = align_up(min_bytes.max(16), 256);
        let mut guard = self.inner.lock();
        // Best-fit free buffer in `[wanted, wanted * 2]`, breaking ties in favor of MRU (warmest VRAM page).
        let mut best_idx: Option<usize> = None;
        let max_accept = wanted.saturating_mul(2);
        for (idx, entry) in guard.free.iter().enumerate() {
            if entry.size >= wanted && entry.size <= max_accept {
                match best_idx {
                    None => best_idx = Some(idx),
                    Some(prev) => {
                        let prev_e = &guard.free[prev];
                        if entry.size < prev_e.size
                            || (entry.size == prev_e.size && entry.last_used > prev_e.last_used)
                        {
                            best_idx = Some(idx);
                        }
                    }
                }
            }
        }
        let (buffer, actual_size) = if let Some(idx) = best_idx {
            let entry = guard.free.swap_remove(idx);
            guard.free_bytes = guard.free_bytes.saturating_sub(entry.size);
            guard.audit.reuses += 1;
            guard.audit.reuse_bytes_requested += min_bytes;
            guard.audit.reuse_bytes_taken += entry.size;
            (entry.buffer, entry.size)
        } else {
            guard.audit.allocations += 1;
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("spk-pool-plane"),
                size: wanted,
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_SRC
                    | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            (buf, wanted)
        };
        guard.live_bytes += actual_size;
        guard.live_buffers += 1;
        if guard.live_bytes > guard.frame_high_water_bytes {
            guard.frame_high_water_bytes = guard.live_bytes;
        }
        drop(guard);

        PooledBuffer {
            raw: Arc::new(RawManagedBuffer {
                buffer: Some(buffer),
                size: actual_size,
                kind: BufferKind::Pooled,
                pool: Arc::downgrade(&self.inner),
            }),
        }
    }

    /// Allocate a persistent storage buffer (e.g. session source, cached negative, LUTs).
    pub fn alloc_persistent(&self, bytes: u64, label: &str) -> PooledBuffer {
        let size = align_up(bytes.max(16), 16);
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some(label),
            size,
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_SRC
                | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        {
            let mut guard = self.inner.lock();
            guard.persistent_bytes += size;
            guard.persistent_buffers += 1;
            guard.audit.persistent_allocations += 1;
        }
        PooledBuffer {
            raw: Arc::new(RawManagedBuffer {
                buffer: Some(buf),
                size,
                kind: BufferKind::Persistent,
                pool: Arc::downgrade(&self.inner),
            }),
        }
    }

    /// Upload constant `f32` slice into a persistent read-only storage buffer.
    pub fn upload_f32(&self, data: &[f32], label: &str) -> PooledBuffer {
        let bytes: &[u8] = if data.is_empty() {
            &[0u8; 16]
        } else {
            bytemuck::cast_slice(data)
        };
        self.upload_bytes_persistent(bytes, label)
    }

    /// Upload constant `f64` slice narrowed to `f32` into a persistent read-only storage buffer.
    pub fn upload_f64_as_f32(&self, data: &[f64], label: &str) -> PooledBuffer {
        if data.is_empty() {
            return self.upload_f32(&[0.0], label);
        }
        let narrowed: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        self.upload_f32(&narrowed, label)
    }

    /// Upload constant `u32` slice into a persistent read-only storage buffer.
    pub fn upload_u32(&self, data: &[u32], label: &str) -> PooledBuffer {
        let bytes: &[u8] = if data.is_empty() {
            &[0u8; 16]
        } else {
            bytemuck::cast_slice(data)
        };
        self.upload_bytes_persistent(bytes, label)
    }

    pub fn upload_bytes_persistent(&self, bytes: &[u8], label: &str) -> PooledBuffer {
        let padded_len = align_up(bytes.len().max(16) as u64, 16) as usize;
        let buf = if bytes.len() == padded_len {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: bytes,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                })
        } else {
            let mut padded = vec![0u8; padded_len];
            padded[..bytes.len()].copy_from_slice(bytes);
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: &padded,
                    usage: wgpu::BufferUsages::STORAGE
                        | wgpu::BufferUsages::COPY_SRC
                        | wgpu::BufferUsages::COPY_DST,
                })
        };
        let size = padded_len as u64;
        {
            let mut guard = self.inner.lock();
            guard.persistent_bytes += size;
            guard.persistent_buffers += 1;
            guard.audit.persistent_allocations += 1;
        }
        PooledBuffer {
            raw: Arc::new(RawManagedBuffer {
                buffer: Some(buf),
                size,
                kind: BufferKind::Persistent,
                pool: Arc::downgrade(&self.inner),
            }),
        }
    }

    fn get_or_create_immutable(
        &self,
        kind: ImmutableKind,
        raw: &[u8],
        usage: wgpu::BufferUsages,
        label: &str,
    ) -> wgpu::Buffer {
        let padded_len = align_up(raw.len().max(16) as u64, 16) as usize;
        let padded_size = padded_len as u64;
        let key = ImmutableBucketKey {
            kind,
            padded_size,
            hash128: hash128_bytes(raw),
        };

        {
            let mut guard = self.inner.lock();
            let tick = guard.next_tick();
            if let Some(bucket) = guard.immutable_buckets.get_mut(&key) {
                if let Some(hit) = bucket.iter_mut().find(|e| e.raw_bytes.as_ref() == raw) {
                    hit.last_used = tick;
                    let cloned = hit.buffer.clone();
                    guard.audit.reuses += 1;
                    guard.audit.reuse_bytes_requested += raw.len() as u64;
                    guard.audit.reuse_bytes_taken += padded_size;
                    return cloned;
                }
            }
        }

        let buf = if raw.len() == padded_len {
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: raw,
                    usage,
                })
        } else {
            let mut padded = vec![0u8; padded_len];
            padded[..raw.len()].copy_from_slice(raw);
            self.device
                .create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some(label),
                    contents: &padded,
                    usage,
                })
        };

        // Only cache buffers up to 4 MiB so anomalous huge tables don't evict the whole bucket cache.
        if padded_size <= 4 * 1024 * 1024 {
            let mut guard = self.inner.lock();
            guard.audit.allocations += 1;
            let tick = guard.next_tick();
            let cap = guard.max_free_bytes.min(MAX_IMMUTABLE_CACHE_BYTES);
            if padded_size <= cap {
                guard.immutable_bytes += padded_size;
                guard.immutable_count += 1;
                guard
                    .immutable_buckets
                    .entry(key)
                    .or_default()
                    .push(ImmutableEntry {
                        raw_bytes: raw.into(),
                        padded_size,
                        last_used: tick,
                        buffer: buf.clone(),
                    });
                // Mid-frame eviction drops our cache reference without `.destroy()` so any in-flight
                // `ExecBatch` holding a clone stays valid until GPU submission completes.
                guard.evict_immutable_to(cap, MAX_IMMUTABLE_ENTRIES, false);
            }
        } else {
            self.inner.lock().audit.allocations += 1;
        }

        buf
    }

    /// Lease or create a content-addressed immutable uniform buffer for a dispatch's parameters.
    pub fn create_uniform<T: bytemuck::Pod>(&self, val: &T, label: &str) -> wgpu::Buffer {
        let raw = bytemuck::bytes_of(val);
        self.get_or_create_immutable(
            ImmutableKind::Uniform,
            raw,
            wgpu::BufferUsages::UNIFORM,
            label,
        )
    }

    /// Lease or create a content-addressed immutable storage buffer for transient parameter tables.
    pub fn create_temp_storage(&self, data: &[f32], label: &str) -> wgpu::Buffer {
        let raw: &[u8] = if data.is_empty() {
            &[0u8; 16]
        } else {
            bytemuck::cast_slice(data)
        };
        self.get_or_create_immutable(
            ImmutableKind::TempStorage,
            raw,
            wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            label,
        )
    }

    /// Trim free pooled buffers and cached immutable parameter buffers down to at most `keep_bytes`,
    /// preserving most-recently-used (`Live` interactive) planes and evicting stale LRU buffers first.
    pub fn trim_pool(&self, keep_bytes: u64) {
        let mut guard = self.inner.lock();
        let imm_cap = (keep_bytes / 8).min(MAX_IMMUTABLE_CACHE_BYTES);
        // Drop excess immutable entries (letting wgpu release them once GPU queues retire; destroy when 0).
        guard.evict_immutable_to(
            imm_cap,
            if keep_bytes == 0 {
                0
            } else {
                MAX_IMMUTABLE_ENTRIES
            },
            false,
        );
        let plane_cap = keep_bytes.saturating_sub(guard.immutable_bytes);
        guard.enforce_free_plane_cap(plane_cap);
    }

    pub fn stats(&self) -> PoolStats {
        let guard = self.inner.lock();
        let pooled_free_bytes = guard.free_bytes + guard.immutable_bytes;
        let pooled_free_buffers = guard.free.len() + guard.immutable_count;
        PoolStats {
            total_bytes: guard.live_bytes + pooled_free_bytes,
            live_bytes: guard.live_bytes,
            free_bytes: pooled_free_bytes,
            persistent_bytes: guard.persistent_bytes,
            buffers: guard.live_buffers + pooled_free_buffers,
            live_buffers: guard.live_buffers,
            free_buffers: pooled_free_buffers,
            persistent_buffers: guard.persistent_buffers,
            frame_high_water_bytes: guard.frame_high_water_bytes,
            audit: guard.audit,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BufferKind {
    Pooled,
    Persistent,
}

struct RawManagedBuffer {
    buffer: Option<wgpu::Buffer>,
    size: u64,
    kind: BufferKind,
    pool: Weak<Mutex<PoolInner>>,
}

impl Drop for RawManagedBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buffer.take() {
            if let Some(pool_arc) = self.pool.upgrade() {
                let mut guard = pool_arc.lock();
                match self.kind {
                    BufferKind::Pooled => {
                        guard.live_bytes = guard.live_bytes.saturating_sub(self.size);
                        guard.live_buffers = guard.live_buffers.saturating_sub(1);
                        let tick = guard.next_tick();
                        let cap = guard.max_free_bytes;
                        if self.size <= cap {
                            guard.free_bytes += self.size;
                            guard.free.push(FreeEntry {
                                size: self.size,
                                last_used: tick,
                                buffer: buf,
                            });
                            guard.enforce_free_plane_cap(cap);
                        } else {
                            buf.destroy();
                        }
                    }
                    BufferKind::Persistent => {
                        guard.persistent_bytes = guard.persistent_bytes.saturating_sub(self.size);
                        guard.persistent_buffers = guard.persistent_buffers.saturating_sub(1);
                        buf.destroy();
                    }
                }
                return;
            }
            buf.destroy();
        }
    }
}

#[derive(Clone)]
pub struct PooledBuffer {
    raw: Arc<RawManagedBuffer>,
}

impl std::fmt::Debug for PooledBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PooledBuffer")
            .field("size", &self.raw.size)
            .finish()
    }
}

impl PooledBuffer {
    pub fn buffer(&self) -> &wgpu::Buffer {
        self.raw.buffer.as_ref().expect("buffer alive")
    }

    pub fn size(&self) -> u64 {
        self.raw.size
    }

    pub fn ptr_eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.raw, &other.raw)
    }
}

/// An `(H, W, C)` `f32` plane residing in a `PooledBuffer` on the GPU.
#[derive(Clone, Debug)]
pub struct ImagePlane {
    pub h: u32,
    pub w: u32,
    pub c: u32,
    pub buf: PooledBuffer,
}

impl ImagePlane {
    pub fn pixels(&self) -> u32 {
        self.h * self.w
    }

    pub fn elements(&self) -> usize {
        (self.h as usize) * (self.w as usize) * (self.c as usize)
    }

    pub fn byte_len(&self) -> u64 {
        (self.elements() * std::mem::size_of::<f32>()) as u64
    }
}

#[inline]
pub const fn align_up(v: u64, align: u64) -> u64 {
    let mask = align - 1;
    (v + mask) & !mask
}

#[cfg(test)]
mod tests {
    use super::*;
    use spk_contracts::gpu_types::GpuContext;

    #[test]
    fn pool_lru_trim_preserves_hot_live_planes_and_reuses_immutable_buckets() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let pool = GpuBufferPool::with_max_free_bytes(Arc::clone(&gpu.device), 64 * 1024 * 1024);

        // 1. Allocate an older large `Full`-tier plane (8 MiB), then drop it first (older `last_used`).
        let full_plane = pool.alloc(8 * 1024 * 1024);
        assert_eq!(full_plane.size(), 8 * 1024 * 1024);
        drop(full_plane);

        // 2. Allocate a newer smaller `Live`-tier plane (1 MiB), then drop it second (more recent `last_used`).
        let live_plane = pool.alloc(1024 * 1024);
        assert_eq!(live_plane.size(), 1024 * 1024);
        drop(live_plane);

        assert_eq!(pool.stats().free_bytes, 9 * 1024 * 1024);

        // 3. Trim down to 2 MiB: must evict the stale 8 MiB `Full` plane and KEEP the hot 1 MiB `Live` plane!
        pool.trim_pool(2 * 1024 * 1024);
        assert_eq!(pool.stats().free_bytes, 1024 * 1024);

        let before_reuses = pool.stats().audit.reuses;
        let reused_live = pool.alloc(1024 * 1024);
        assert_eq!(reused_live.size(), 1024 * 1024);
        assert_eq!(pool.stats().audit.reuses, before_reuses + 1);
        drop(reused_live);

        // 4. Verify `create_uniform` & `create_temp_storage` bucket reuse across repeated dispatches.
        let u_val: [u32; 8] = [1, 2, 3, 4, 5, 6, 7, 8];
        let allocs_before = pool.stats().audit.allocations;
        let reuses_before = pool.stats().audit.reuses;
        let _u1 = pool.create_uniform(&u_val, "test-u");
        let _u2 = pool.create_uniform(&u_val, "test-u");
        let table = [0.25f32, 0.5, 0.25, 0.0];
        let _t1 = pool.create_temp_storage(&table, "test-t");
        let _t2 = pool.create_temp_storage(&table, "test-t");

        let st = pool.stats();
        assert_eq!(st.audit.allocations, allocs_before + 2);
        assert_eq!(st.audit.reuses, reuses_before + 2);

        // 5. `trim_pool(0)` reclaims 100% of free planes and cached immutable buffers.
        pool.trim_pool(0);
        assert_eq!(pool.stats().free_bytes, 0);
        assert_eq!(pool.stats().free_buffers, 0);
    }

    #[test]
    fn pool_enforces_max_free_bytes_ceiling_on_drop() {
        let gpu = GpuContext::new_headless().expect("headless gpu");
        let pool = GpuBufferPool::with_max_free_bytes(Arc::clone(&gpu.device), 2 * 1024 * 1024);

        let b1 = pool.alloc(1024 * 1024);
        let b2 = pool.alloc(1024 * 1024);
        let b3 = pool.alloc(1024 * 1024);
        drop(b1);
        drop(b2);
        drop(b3);

        assert!(
            pool.stats().free_bytes <= 2 * 1024 * 1024,
            "free_bytes {} exceeded 2 MiB ceiling",
            pool.stats().free_bytes
        );
    }
}
