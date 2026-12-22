//! Catalog rows/ratings are not rendered pixels. Keep only the intersection of the
//! two resident pages and validate both the durable variant and the original.
use super::{BrowserRowKey, FrameEdit, ImageRecord, SpektraLabShell};
use spk_storage::catalog_db::{BrowserRow, CatalogError};
use spk_storage::SpkStorageService;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::SystemTime;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum FileRevision {
    OnDisk(u64, SystemTime),
    Missing,
}

impl FileRevision {
    // Same size + modification-time convention as the RAW proxy. If the version is
    // unreadable, still try decoding the file but don't reuse the result across pages.
    pub(super) fn inspect(path: &Path) -> (bool, Option<Self>) {
        match path.metadata() {
            Ok(m) if m.is_file() => (true, m.modified().ok().map(|t| Self::OnDisk(m.len(), t))),
            Ok(_) => (false, Some(Self::Missing)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => (false, Some(Self::Missing)),
            Err(_) => (false, None),
        }
    }
}

pub(super) struct CachedThumbnailSource {
    pub(super) size: (u32, u32),
    pub(super) linear: Vec<[f32; 3]>,
    pub(super) revision: Option<FileRevision>,
    pub(super) procedural: bool,
}

pub(super) struct PageEdit {
    edit: FrameEdit,
    source: Option<FileRevision>,
}

impl PageEdit {
    pub(super) fn load(
        store: &SpkStorageService,
        rows: &[BrowserRow],
        warm: &HashSet<String>,
    ) -> Result<Vec<Self>, CatalogError> {
        // No filesystem scan of cold catalog rows. The normal refresh does this on
        // the page worker, once per distinct, already-decoded original, not per UI frame.
        let mut checked = HashMap::new();
        rows.iter()
            .map(|r| {
                let source = if warm.contains(&r.record.id) {
                    *checked
                        .entry(r.record.path.as_str())
                        .or_insert_with(|| FileRevision::inspect(Path::new(&r.record.path)).1)
                } else {
                    None
                };
                Ok(Self {
                    source,
                    edit: store.load_frame_edit_in_source(&r.key.source_id, &r.record.id)?,
                })
            })
            .collect()
    }
}

pub(super) fn partner_index(records: &[ImageRecord], primary: usize, name: Option<&str>) -> usize {
    name.and_then(|n| records.iter().position(|r| r.id == n || r.file_name == n))
        .unwrap_or_else(|| (primary + 1) % records.len().max(1))
}

fn composite_partner(edit: &FrameEdit) -> Option<Option<&str>> {
    edit.half_frame
        .as_ref()
        .filter(|p| p.active)
        .map(|p| p.partner_image_id.as_deref())
        .or_else(|| {
            edit.double_exposure
                .as_ref()
                .filter(|d| d.active)
                .map(|d| d.second_image_id.as_deref())
        })
}

impl SpektraLabShell {
    pub(super) fn warm_catalog_ids(&self) -> HashSet<String> {
        self.thumbnail_linear_cache
            .keys()
            .filter(|id| self.catalog_source_by_frame.contains_key(*id))
            .cloned()
            .collect()
    }

    /// Called only on page installation. Selection has been reconciled against the
    /// new keys, but all pixel caches and `self.records` still describe the old page.
    pub(super) fn install_catalog_records(
        &mut self,
        old_keys: &[BrowserRowKey],
        records: Vec<ImageRecord>,
        edits: Vec<PageEdit>,
    ) {
        let keys = &self
            .page_state
            .as_ref()
            .expect("installed catalog page")
            .keys;
        debug_assert_eq!(keys.len(), records.len());
        debug_assert_eq!(edits.len(), records.len());
        let old: HashMap<_, _> = self
            .records
            .iter()
            .zip(old_keys)
            .enumerate()
            .map(|(i, (r, key))| (r.id.as_str(), (i, r, key)))
            .collect();
        let mut same_source = HashSet::new();
        let mut same_edit = HashSet::new();
        let mut same_history = HashSet::new();
        let mut cached_primary = None;
        for (i, ((r, key), loaded)) in records.iter().zip(keys).zip(&edits).enumerate() {
            let Some(&(j, prior, prior_key)) = old.get(r.id.as_str()) else {
                continue;
            };
            // Public singleton IDs can coincide across catalogs or change on promotion.
            if prior_key != key {
                continue;
            }
            if self.edits_by_id.get(&r.id) == Some(&loaded.edit) {
                same_edit.insert(r.id.as_str());
                same_history.insert(self.history_key(&r.id));
            }
            if prior.path == r.path
                && prior.offline == r.offline
                && self.thumbnail_linear_cache.get(&r.id).is_some_and(|c| {
                    c.revision.is_some()
                        && c.revision == loaded.source
                        && (!c.procedural || (j == i && prior.file_name == r.file_name))
                })
            {
                same_source.insert(r.id.as_str());
                if !same_edit.contains(r.id.as_str()) {
                    self.dirty_thumbnails.insert(r.id.clone());
                }
                if i == self.primary_photo_idx && self.cached_scene_idx == Some(j) {
                    cached_primary = Some(j);
                }
            }
        }

        if let Some(j) = cached_primary {
            let i = self.primary_photo_idx;
            let edit = &edits[i].edit;
            if let Some(name) = composite_partner(edit) {
                let old_partner = &self.records[partner_index(&self.records, j, name)];
                let partner = &records[partner_index(&records, i, name)];
                // A filter or reorder can change the implicit second exposure.
                if old_partner.id != partner.id || !same_source.contains(partner.id.as_str()) {
                    cached_primary = None;
                }
            }
            self.frame_dirty |= !same_edit.contains(records[i].id.as_str());
        }
        if cached_primary.is_some() {
            self.cached_scene_idx = Some(self.primary_photo_idx); // same photo, possibly a new row index
        } else {
            self.cached_scene_idx = None;
            self.evaluated = None;
            self.frame_dirty = true;
            self.catalog_scene_epoch = self.catalog_scene_epoch.wrapping_add(1);
        }
        self.thumbnail_linear_cache
            .retain(|id, _| same_source.contains(id.as_str()));
        self.thumbnail_handles
            .retain(|id, _| same_source.contains(id.as_str()));
        self.thumbnail_rgba_cache
            .retain(|id, _| same_source.contains(id.as_str()));
        self.dirty_thumbnails
            .retain(|id| same_source.contains(id.as_str()));
        self.timelines
            .retain(|id, _| same_edit.contains(id.as_str()));
        self.hydrated_histories
            .retain(|key| same_history.contains(key));
        self.edits_by_id = records
            .iter()
            .zip(edits)
            .map(|(r, e)| (r.id.clone(), e.edit))
            .collect();
        self.catalog_source_by_frame = records
            .iter()
            .zip(keys)
            .map(|(r, k)| (r.id.clone(), k.source_id.clone()))
            .collect();
        self.records = records;
    }
}
