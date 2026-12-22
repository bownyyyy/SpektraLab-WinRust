//! Pre-grain disk checkpoint (`SPKPREG1`, `<= 1 GiB` budget).
//!
//! Exact Windows port of `pipeline/disk_checkpoint.cpp`: caches the developed pre-grain
//! `CMY` plane on disk when a session edits grain parameters on a heavy frame (`prefix_ms >= 20`),
//! admitting only when measured `2 * write_ms < prefix_ms` and `write_ms + read_ms < prefix_ms`.

use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::OnceLock;
use std::time::Instant;
use parking_lot::Mutex;

pub const CHECKPOINT_BUDGET_BYTES: usize = 1024 << 20; // 1 GiB
const MAGIC_SPKPREG1: u64 = 0x5350_4b50_5245_4731; // "SPKPREG1"
const HEADER_LEN: usize = 24;

#[derive(Clone, Debug, Default)]
pub struct CheckpointInfo {
    pub w: u32,
    pub h: u32,
    pub applied_ev: Option<f64>,
    pub prefix_ms: f64,
}

struct Slot {
    path: Option<PathBuf>,
    file: Option<File>,
    owner: String,
    key: String,
    info: CheckpointInfo,
    bytes: usize,
    write_ms: f64,
    counter: u64,
}

impl Default for Slot {
    fn default() -> Self {
        Self {
            path: None,
            file: None,
            owner: String::new(),
            key: String::new(),
            info: CheckpointInfo::default(),
            bytes: 0,
            write_ms: 0.0,
            counter: 0,
        }
    }
}

impl Slot {
    fn clear(&mut self) {
        self.file = None;
        if let Some(p) = self.path.take() {
            let _ = std::fs::remove_file(p);
        }
        self.owner.clear();
        self.key.clear();
        self.info = CheckpointInfo::default();
        self.bytes = 0;
        self.write_ms = 0.0;
    }
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.clear();
    }
}

pub struct DiskCheckpoint {
    slot: Mutex<Slot>,
}

impl DiskCheckpoint {
    pub fn shared() -> &'static Self {
        static SHARED: OnceLock<DiskCheckpoint> = OnceLock::new();
        SHARED.get_or_init(|| Self {
            slot: Mutex::new(Slot::default()),
        })
    }

    pub fn release(&self, owner: &str) {
        let mut guard = self.slot.lock();
        if guard.owner == owner {
            guard.clear();
        }
    }

    pub fn clear_all(&self) {
        self.slot.lock().clear();
    }

    pub(crate) fn fits_budget(payload_bytes: u64) -> bool {
        payload_bytes != 0 && payload_bytes <= (CHECKPOINT_BUDGET_BYTES - HEADER_LEN) as u64
    }

    pub(crate) fn worth_readback(prefix_ms: f64) -> bool {
        prefix_ms >= 20.0
            || std::env::var("SPK_CHECKPOINT_TEST_FORCE_ADMISSION").as_deref() == Ok("1")
    }

    pub fn save(&self, owner: &str, key: &str, f32_plane: &[f32], info: CheckpointInfo) -> bool {
        let bytes = std::mem::size_of_val(f32_plane);
        if !Self::fits_budget(bytes as u64) || !Self::worth_readback(info.prefix_ms) {
            return false;
        }
        let force = std::env::var("SPK_CHECKPOINT_TEST_FORCE_ADMISSION").as_deref() == Ok("1");
        let mut guard = self.slot.lock();
        guard.clear();
        guard.counter = guard.counter.wrapping_add(1);
        let seq = guard.counter;
        let path = std::env::temp_dir().join(format!(
            "spk_preg1_{}_{}.bin",
            std::process::id(),
            seq
        ));

        let start = Instant::now();
        let mut file = match OpenOptions::new()
            .create(true)
            .truncate(true)
            .read(true)
            .write(true)
            .open(&path)
        {
            Ok(f) => f,
            Err(_) => return false,
        };

        let mut hdr = [0u8; HEADER_LEN];
        hdr[0..8].copy_from_slice(&MAGIC_SPKPREG1.to_le_bytes());
        hdr[8..16].copy_from_slice(&(bytes as u64).to_le_bytes());
        hdr[16..20].copy_from_slice(&info.w.to_le_bytes());
        hdr[20..24].copy_from_slice(&info.h.to_le_bytes());

        // Ephemeral process-local pre-grain cache: flush to OS page cache without blocking
        // on physical SSD `FlushFileBuffers` (`sync_data`), which otherwise inflates `write_ms`
        // by 15-40 ms on Windows NTFS and causes valid pre-grain checkpoints to be rejected.
        let ok = file.write_all(&hdr).is_ok()
            && file.write_all(bytemuck::cast_slice(f32_plane)).is_ok()
            && file.flush().is_ok();
        let write_ms = start.elapsed().as_secs_f64() * 1000.0;
        if !ok || (!force && write_ms * 2.0 >= info.prefix_ms) {
            drop(file);
            let _ = std::fs::remove_file(&path);
            return false;
        }

        guard.path = Some(path);
        guard.file = Some(file);
        guard.owner = owner.to_owned();
        guard.key = key.to_owned();
        guard.info = info;
        guard.bytes = bytes;
        guard.write_ms = write_ms;
        true
    }

    pub fn restore(&self, owner: &str, key: &str) -> Option<(Vec<f32>, CheckpointInfo)> {
        let force = std::env::var("SPK_CHECKPOINT_TEST_FORCE_ADMISSION")
            .map(|v| v == "1")
            .unwrap_or(false);
        let mut guard = self.slot.lock();
        if guard.file.is_none() || guard.owner != owner {
            return None;
        }
        if guard.key != key {
            guard.clear();
            return None;
        }
        let expected_bytes = guard.bytes;
        let expected_w = guard.info.w;
        let expected_h = guard.info.h;
        let start = Instant::now();
        let file = guard.file.as_mut()?;
        if file.seek(SeekFrom::Start(0)).is_err() {
            guard.clear();
            return None;
        }
        let mut hdr = [0u8; HEADER_LEN];
        if file.read_exact(&mut hdr).is_err() {
            guard.clear();
            return None;
        }
        let magic = u64::from_le_bytes(hdr[0..8].try_into().unwrap());
        let len = u64::from_le_bytes(hdr[8..16].try_into().unwrap()) as usize;
        let w = u32::from_le_bytes(hdr[16..20].try_into().unwrap());
        let h = u32::from_le_bytes(hdr[20..24].try_into().unwrap());
        if magic != MAGIC_SPKPREG1
            || len != expected_bytes
            || w != expected_w
            || h != expected_h
            || expected_bytes % 4 != 0
        {
            guard.clear();
            return None;
        }
        let mut out = vec![0.0f32; expected_bytes / 4];
        if file.read_exact(bytemuck::cast_slice_mut(&mut out)).is_err() {
            guard.clear();
            return None;
        }
        let read_ms = start.elapsed().as_secs_f64() * 1000.0;
        let info = guard.info.clone();
        if !force && guard.write_ms + read_ms >= info.prefix_ms {
            guard.clear();
        }
        Some((out, info))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn incomplete_or_over_budget_payloads_never_require_gpu_readback() {
        let max = (CHECKPOINT_BUDGET_BYTES - HEADER_LEN) as u64;
        assert!(!DiskCheckpoint::fits_budget(0));
        assert!(DiskCheckpoint::fits_budget(max));
        assert!(!DiskCheckpoint::fits_budget(max + 1));
        assert!(!DiskCheckpoint::fits_budget(100_000_000 * 3 * 4));
    }
}
