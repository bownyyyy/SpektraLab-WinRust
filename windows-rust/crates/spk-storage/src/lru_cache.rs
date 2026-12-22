//! 3-tier byte-accurate LRU disk cache manager (`RawProxy`, `NegativeCheckpoint`, `SpkFullTiles`).
//!
//! Faithfully implements `WorkingCopies.swift` & `MacSettingsStorage.swift`:
//! - Oldest `last_used` evicted first (ties broken by largest `bytes` first, then lexicographical key).
//! - Active/pinned entries (`in_use`) are NEVER evicted during live renders, canvas viewing, or exports.
//! - Access order survives restarts via filesystem modification timestamps (`File::set_modified`).
//! - Atomic `.incoming-<uuid>` staging guarantees crash-safe writes with orphan sweep at startup.

use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use spk_contracts::SpkError;

pub const GIB: u64 = 1 << 30;

/// Settings › Storage budget choices in GiB (`MacSettingsStorage.swift:113-120`).
pub const RAW_PROXY_BUDGET_CHOICES_GB: [u64; 5] = [2, 5, 10, 20, 50];
pub const NEGATIVE_CHECKPOINT_BUDGET_CHOICES_GB: [u64; 4] = [5, 10, 20, 50];
pub const SPK_FULL_TILES_BUDGET_CHOICES_GB: [u64; 6] = [2, 4, 8, 16, 32, 64];

/// The 3 managed disk LRU cache tiers (`windows_architecture.md` §6 & `spektralab_spec.md` §4.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CacheTier {
    /// Uncut linear ProPhoto `Rgba16Float` RAW proxies & working copies (`default 5 GiB`).
    RawProxy,
    /// Post-DIR pre-grain negative `DiskCheckpoint` & preview copies (`default 10 GiB`).
    NegativeCheckpoint,
    /// `SPKFULL1` `.spkfull` `256×256` mip0/mip1 tiled full-resolution renders (`default 8 GiB`).
    SpkFullTiles,
}

impl CacheTier {
    pub const ALL: [Self; 3] = [
        Self::RawProxy,
        Self::NegativeCheckpoint,
        Self::SpkFullTiles,
    ];

    pub const fn folder_name(self) -> &'static str {
        match self {
            Self::RawProxy => "RawProxy",
            Self::NegativeCheckpoint => "NegativeCheckpoint",
            Self::SpkFullTiles => "SpkFullTiles",
        }
    }

    pub const fn default_budget_bytes(self) -> u64 {
        match self {
            Self::RawProxy => 5 * GIB,
            Self::NegativeCheckpoint => 10 * GIB,
            Self::SpkFullTiles => 8 * GIB,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct TierUsageStats {
    pub tier: CacheTier,
    pub bytes: u64,
    pub budget_bytes: u64,
    pub entry_count: usize,
    pub pinned_count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct StorageUsageReport {
    pub raw_proxy: TierUsageStats,
    pub negative_checkpoint: TierUsageStats,
    pub spk_full_tiles: TierUsageStats,
    pub total_bytes: u64,
}

#[derive(Clone, Debug)]
struct CacheEntry {
    key: String,
    path: PathBuf,
    bytes: u64,
    used_ms: u64,
    seq: u64,
}

#[derive(Debug)]
struct TierBook {
    folder: PathBuf,
    budget_bytes: u64,
    entries: HashMap<String, CacheEntry>,
    pinned: HashMap<String, usize>,
}

/// Thread-safe 3-tier LRU disk cache manager.
#[derive(Debug)]
pub struct LruDiskCache {
    root: PathBuf,
    seq_counter: AtomicU64,
    tiers: Mutex<HashMap<CacheTier, TierBook>>,
}

impl LruDiskCache {
    pub fn new(root: impl Into<PathBuf>) -> Result<Self, SpkError> {
        Self::with_budgets(
            root,
            CacheTier::RawProxy.default_budget_bytes(),
            CacheTier::NegativeCheckpoint.default_budget_bytes(),
            CacheTier::SpkFullTiles.default_budget_bytes(),
        )
    }

    pub fn with_budgets(
        root: impl Into<PathBuf>,
        raw_proxy_budget: u64,
        negative_checkpoint_budget: u64,
        spk_full_tiles_budget: u64,
    ) -> Result<Self, SpkError> {
        let root = root.into();
        std::fs::create_dir_all(&root)?;

        let seq_counter = AtomicU64::new(1);
        let mut map = HashMap::with_capacity(3);
        for (tier, budget) in [
            (CacheTier::RawProxy, raw_proxy_budget),
            (CacheTier::NegativeCheckpoint, negative_checkpoint_budget),
            (CacheTier::SpkFullTiles, spk_full_tiles_budget),
        ] {
            let folder = root.join(tier.folder_name());
            std::fs::create_dir_all(&folder)?;
            let entries = Self::scan_tier_folder(&folder, &seq_counter)?;
            map.insert(
                tier,
                TierBook {
                    folder,
                    budget_bytes: budget,
                    entries,
                    pinned: HashMap::new(),
                },
            );
        }

        let cache = Self {
            root,
            seq_counter,
            tiers: Mutex::new(map),
        };
        for tier in CacheTier::ALL {
            let _ = cache.trim_tier(tier);
        }
        Ok(cache)
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    fn scan_tier_folder(
        folder: &Path,
        seq_counter: &AtomicU64,
    ) -> Result<HashMap<String, CacheEntry>, SpkError> {
        let mut entries = HashMap::new();
        let Ok(rd) = std::fs::read_dir(folder) else {
            return Ok(entries);
        };
        let mut found = Vec::new();
        for item in rd.flatten() {
            let path = item.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            // Sweep interrupted staging files/dirs (`.incoming-*`) left by crashes.
            if fname.starts_with(".incoming-") {
                if path.is_dir() {
                    let _ = std::fs::remove_dir_all(&path);
                } else {
                    let _ = std::fs::remove_file(&path);
                }
                continue;
            }
            if let Ok(meta) = std::fs::metadata(&path) {
                if meta.is_file() {
                    let used_ms = meta
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_millis() as u64)
                        .unwrap_or(0);
                    found.push((fname.to_owned(), path, meta.len(), used_ms));
                }
            }
        }
        // Assign deterministic sequence numbers in mtime order on startup.
        found.sort_by(|a, b| a.3.cmp(&b.3).then_with(|| a.0.cmp(&b.0)));
        for (key, path, bytes, used_ms) in found {
            let seq = seq_counter.fetch_add(1, Ordering::Relaxed);
            entries.insert(
                key.clone(),
                CacheEntry {
                    key,
                    path,
                    bytes,
                    used_ms,
                    seq,
                },
            );
        }
        Ok(entries)
    }

    fn sanitize_key(key: &str) -> Result<String, SpkError> {
        let trimmed = key.trim();
        if trimmed.is_empty()
            || trimmed == "."
            || trimmed == ".."
            || trimmed.starts_with(".incoming-")
        {
            return Err(SpkError::InvalidParam(format!(
                "Invalid cache key '{key}'"
            )));
        }

        // Fast path: clean ASCII keys `<= 120` chars (such as `<uuid>-<16hex>.spkfull` and
        // `<hex>.spkraw`) stay verbatim so prefix sweeps like `sweep_orphaned_full_tiles` work.
        let is_clean_ascii = trimmed.len() <= 120
            && trimmed
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        if is_clean_ascii {
            return Ok(trimmed.to_owned());
        }

        // Collision-free & MAX_PATH-safe key encoding: hash the exact untrimmed/trimmed key so
        // `a/b` vs `a_b` or >200-char keys never collide or overflow Win32 260-char MAX_PATH.
        let digest = Sha256::digest(trimmed.as_bytes());
        let hash_hex = format!(
            "{:016x}",
            u64::from_le_bytes(digest[0..8].try_into().unwrap())
        );

        let (stem_raw, ext_clean) = match trimmed.rsplit_once('.') {
            Some((s, ext))
                if !s.is_empty()
                    && !ext.is_empty()
                    && ext.len() <= 12
                    && ext.bytes().all(|b| b.is_ascii_alphanumeric()) =>
            {
                (s, Some(ext))
            }
            _ => (trimmed, None),
        };

        let mut safe_prefix = String::with_capacity(64);
        for c in stem_raw.chars() {
            if safe_prefix.len() >= 64 {
                break;
            }
            let mapped = if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') {
                c
            } else {
                '_'
            };
            safe_prefix.push(mapped);
        }
        if safe_prefix.is_empty() || safe_prefix.starts_with('.') {
            safe_prefix.insert(0, 'k');
        }

        match ext_clean {
            Some(ext) => Ok(format!("{safe_prefix}-{hash_hex}.{ext}")),
            None => Ok(format!("{safe_prefix}-{hash_hex}")),
        }
    }

    fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    fn touch_mtime(path: &Path, used_ms: u64) {
        if let Ok(file) = File::options().write(true).open(path) {
            let st = UNIX_EPOCH + Duration::from_millis(used_ms);
            let _ = file.set_modified(st);
        }
    }

    /// Writes `bytes` atomically into `tier` under `key`, updates its MRU timestamp, and evicts
    /// oldest non-pinned entries in `tier` until total bytes fit within `tier`'s budget.
    pub fn put_bytes(&self, tier: CacheTier, key: &str, bytes: &[u8]) -> Result<PathBuf, SpkError> {
        let safe_key = Self::sanitize_key(key)?;
        let folder = {
            let guard = self.tiers.lock();
            guard[&tier].folder.clone()
        };
        std::fs::create_dir_all(&folder)?;
        let incoming = folder.join(format!(".incoming-{}", Uuid::new_v4()));
        std::fs::write(&incoming, bytes)?;
        let final_path = folder.join(&safe_key);
        if final_path.exists() {
            let _ = std::fs::remove_file(&final_path);
        }
        if let Err(e) = std::fs::rename(&incoming, &final_path) {
            let _ = std::fs::remove_file(&incoming);
            return Err(SpkError::Io(e.to_string()));
        }

        let used_ms = Self::now_ms();
        Self::touch_mtime(&final_path, used_ms);
        let seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);

        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier).expect("tier initialized");
        book.entries.insert(
            safe_key.clone(),
            CacheEntry {
                key: safe_key.clone(),
                path: final_path.clone(),
                bytes: bytes.len() as u64,
                used_ms,
                seq,
            },
        );
        Self::evict_to_budget_locked(book, Some(&safe_key));
        Ok(final_path)
    }

    /// Registers an already-written file inside `tier`'s folder (or moves `src_file` into `tier`).
    pub fn put_file(
        &self,
        tier: CacheTier,
        key: &str,
        src_file: &Path,
    ) -> Result<PathBuf, SpkError> {
        let safe_key = Self::sanitize_key(key)?;
        let folder = {
            let guard = self.tiers.lock();
            guard[&tier].folder.clone()
        };
        std::fs::create_dir_all(&folder)?;
        let final_path = folder.join(&safe_key);
        if src_file != final_path {
            if final_path.exists() {
                let _ = std::fs::remove_file(&final_path);
            }
            if std::fs::rename(src_file, &final_path).is_err() {
                std::fs::copy(src_file, &final_path)?;
                let _ = std::fs::remove_file(src_file);
            }
        }
        let size = std::fs::metadata(&final_path)?.len();
        let used_ms = Self::now_ms();
        Self::touch_mtime(&final_path, used_ms);
        let seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);

        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier).expect("tier initialized");
        book.entries.insert(
            safe_key.clone(),
            CacheEntry {
                key: safe_key.clone(),
                path: final_path.clone(),
                bytes: size,
                used_ms,
                seq,
            },
        );
        Self::evict_to_budget_locked(book, Some(&safe_key));
        Ok(final_path)
    }

    /// Looks up `key` in `tier`, touching its MRU timestamp if present on disk (`hasProxy` / `hasFull` + `touch`).
    pub fn get_and_touch(&self, tier: CacheTier, key: &str) -> Option<PathBuf> {
        let safe_key = Self::sanitize_key(key).ok()?;
        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier)?;
        let Some(entry) = book.entries.get_mut(&safe_key) else {
            return None;
        };
        if !entry.path.is_file() {
            book.entries.remove(&safe_key);
            return None;
        }
        let used_ms = Self::now_ms();
        let prev_used_ms = entry.used_ms;
        entry.used_ms = used_ms;
        entry.seq = self.seq_counter.fetch_add(1, Ordering::Relaxed);
        let path = entry.path.clone();
        drop(guard);
        // Throttle filesystem mtime syscalls to at most once per second per key on hot read hits.
        if used_ms.saturating_sub(prev_used_ms) >= 1_000 {
            Self::touch_mtime(&path, used_ms);
        }
        Some(path)
    }

    /// Reads `key` bytes from `tier` and updates its MRU timestamp.
    pub fn read_bytes(&self, tier: CacheTier, key: &str) -> Option<Vec<u8>> {
        let path = self.get_and_touch(tier, key)?;
        std::fs::read(path).ok()
    }

    /// Checks whether `key` currently exists on disk in `tier` without updating its MRU timestamp.
    pub fn contains(&self, tier: CacheTier, key: &str) -> bool {
        let Ok(safe_key) = Self::sanitize_key(key) else {
            return false;
        };
        let mut guard = self.tiers.lock();
        let Some(book) = guard.get_mut(&tier) else {
            return false;
        };
        match book.entries.get(&safe_key) {
            Some(e) if e.path.is_file() => true,
            Some(_) => {
                book.entries.remove(&safe_key);
                false
            }
            None => false,
        }
    }

    /// Pins `key` in `tier` so LRU eviction and `clear_tier` never remove it while in use (`inUse` / `fullInUse`).
    pub fn pin(&self, tier: CacheTier, key: &str) {
        if let Ok(safe_key) = Self::sanitize_key(key) {
            let mut guard = self.tiers.lock();
            if let Some(book) = guard.get_mut(&tier) {
                *book.pinned.entry(safe_key).or_insert(0) += 1;
            }
        }
    }

    /// Unpins `key` in `tier`; if total bytes exceed budget, immediately trims evicted items.
    pub fn unpin(&self, tier: CacheTier, key: &str) -> u64 {
        let Ok(safe_key) = Self::sanitize_key(key) else {
            return 0;
        };
        let mut guard = self.tiers.lock();
        let Some(book) = guard.get_mut(&tier) else {
            return 0;
        };
        if let Some(cnt) = book.pinned.get_mut(&safe_key) {
            if *cnt <= 1 {
                book.pinned.remove(&safe_key);
            } else {
                *cnt -= 1;
            }
        }
        Self::evict_to_budget_locked(book, None)
    }

    pub fn budget_bytes(&self, tier: CacheTier) -> u64 {
        self.tiers.lock()[&tier].budget_bytes
    }

    /// Updates the byte budget for `tier`, immediately evicting oldest non-pinned entries if lowered.
    /// Returns the number of bytes freed.
    pub fn set_budget_bytes(&self, tier: CacheTier, new_budget_bytes: u64) -> u64 {
        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier).expect("tier initialized");
        book.budget_bytes = new_budget_bytes;
        Self::evict_to_budget_locked(book, None)
    }

    /// Explicitly trims `tier` to its current budget, returning bytes freed.
    pub fn trim_tier(&self, tier: CacheTier) -> u64 {
        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier).expect("tier initialized");
        Self::evict_to_budget_locked(book, None)
    }

    /// Removes a specific entry from `tier` (regardless of pin state, e.g. when its parent photo is deleted).
    pub fn remove(&self, tier: CacheTier, key: &str) -> u64 {
        let Ok(safe_key) = Self::sanitize_key(key) else {
            return 0;
        };
        let mut guard = self.tiers.lock();
        let Some(book) = guard.get_mut(&tier) else {
            return 0;
        };
        book.pinned.remove(&safe_key);
        if let Some(entry) = book.entries.remove(&safe_key) {
            let _ = std::fs::remove_file(&entry.path);
            entry.bytes
        } else {
            0
        }
    }

    /// Clears all non-pinned entries in `tier` (*Clear Working Copies*), returning bytes freed.
    pub fn clear_tier(&self, tier: CacheTier) -> u64 {
        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&tier).expect("tier initialized");
        let removable: Vec<String> = book
            .entries
            .keys()
            .filter(|k| !book.pinned.contains_key(*k))
            .cloned()
            .collect();
        let mut freed = 0u64;
        for k in removable {
            if let Some(entry) = book.entries.remove(&k) {
                let _ = std::fs::remove_file(&entry.path);
                freed = freed.saturating_add(entry.bytes);
            }
        }
        freed
    }

    /// Clears all non-pinned entries across all 3 cache tiers, returning total bytes freed.
    pub fn clear_all(&self) -> u64 {
        CacheTier::ALL.into_iter().map(|t| self.clear_tier(t)).sum()
    }

    /// Sweeps entries in `SpkFullTiles` whose leading `<uuid>` prefix is not in `known_frame_ids` (`WorkingCopies.sweep`).
    pub fn sweep_orphaned_full_tiles(&self, known_frame_ids: &HashSet<Uuid>) -> usize {
        let mut guard = self.tiers.lock();
        let book = guard.get_mut(&CacheTier::SpkFullTiles).expect("tier");
        let to_drop: Vec<String> = book
            .entries
            .keys()
            .filter(|k| {
                !book.pinned.contains_key(*k)
                    && k.get(0..36)
                        .and_then(|s| Uuid::parse_str(s).ok())
                        .is_some_and(|id| !known_frame_ids.contains(&id))
            })
            .cloned()
            .collect();
        let count = to_drop.len();
        for k in to_drop {
            if let Some(entry) = book.entries.remove(&k) {
                let _ = std::fs::remove_file(&entry.path);
            }
        }
        count
    }

    pub fn usage_report(&self) -> StorageUsageReport {
        let guard = self.tiers.lock();
        let stats_for = |tier: CacheTier| -> TierUsageStats {
            let b = &guard[&tier];
            let bytes: u64 = b.entries.values().map(|e| e.bytes).sum();
            TierUsageStats {
                tier,
                bytes,
                budget_bytes: b.budget_bytes,
                entry_count: b.entries.len(),
                pinned_count: b.pinned.len(),
            }
        };
        let raw_proxy = stats_for(CacheTier::RawProxy);
        let negative_checkpoint = stats_for(CacheTier::NegativeCheckpoint);
        let spk_full_tiles = stats_for(CacheTier::SpkFullTiles);
        let total_bytes = raw_proxy
            .bytes
            .saturating_add(negative_checkpoint.bytes)
            .saturating_add(spk_full_tiles.bytes);
        StorageUsageReport {
            raw_proxy,
            negative_checkpoint,
            spk_full_tiles,
            total_bytes,
        }
    }

    fn evict_to_budget_locked(book: &mut TierBook, just_inserted: Option<&str>) -> u64 {
        let mut total_bytes: u64 = book.entries.values().map(|e| e.bytes).sum();
        if total_bytes <= book.budget_bytes {
            return 0;
        }

        // Order candidates: oldest `(seq, used_ms)` first; ties broken by LARGEST `bytes` first, then key (`WorkingCopies.swift:201-208`).
        let mut order: Vec<CacheEntry> = book
            .entries
            .values()
            .filter(|e| {
                !book.pinned.contains_key(&e.key) && Some(e.key.as_str()) != just_inserted
            })
            .cloned()
            .collect();
        order.sort_by(|a, b| {
            a.seq
                .cmp(&b.seq)
                .then_with(|| a.used_ms.cmp(&b.used_ms))
                .then_with(|| b.bytes.cmp(&a.bytes))
                .then_with(|| a.key.cmp(&b.key))
        });

        let mut freed = 0u64;
        for candidate in order {
            if total_bytes <= book.budget_bytes {
                break;
            }
            if let Some(removed) = book.entries.remove(&candidate.key) {
                let _ = std::fs::remove_file(&removed.path);
                total_bytes = total_bytes.saturating_sub(removed.bytes);
                freed = freed.saturating_add(removed.bytes);
            }
        }
        // If `just_inserted` alone exceeds `budget_bytes` and is not pinned, evict it as well
        // so oversized unpinned blobs cannot bypass the tier budget.
        if total_bytes > book.budget_bytes {
            if let Some(ins_key) = just_inserted {
                if !book.pinned.contains_key(ins_key) {
                    if let Some(removed) = book.entries.remove(ins_key) {
                        let _ = std::fs::remove_file(&removed.path);
                        freed = freed.saturating_add(removed.bytes);
                    }
                }
            }
        }
        freed
    }
}

#[cfg(test)]
mod lru_perf_tests {
    use super::*;

    #[test]
    fn sanitize_key_prevents_collisions_and_long_path_overflow_while_preserving_spkfull() {
        let k1 = LruDiskCache::sanitize_key("folder/photo_01.spkraw").expect("k1");
        let k2 = LruDiskCache::sanitize_key("folder_photo_01.spkraw").expect("k2");
        let k3 = LruDiskCache::sanitize_key("folder\\photo_01.spkraw").expect("k3");
        assert_ne!(k1, k2, "'a/b' and 'a_b' must never collide on disk");
        assert_ne!(k1, k3, "'a/b' and 'a\\b' must never collide on disk");

        let long_key = format!("{}.spkraw", "x".repeat(320));
        let safe_long = LruDiskCache::sanitize_key(&long_key).expect("long");
        assert!(
            safe_long.len() <= 100,
            "sanitized long key len {} must stay well below MAX_PATH",
            safe_long.len()
        );

        let frame_id = Uuid::new_v4();
        let spkfull_name = format!("{frame_id}-0123456789abcdef.spkfull");
        assert_eq!(
            LruDiskCache::sanitize_key(&spkfull_name).expect("spkfull"),
            spkfull_name,
            "standard .spkfull key must remain verbatim for orphan UUID sweeps"
        );
    }
}
