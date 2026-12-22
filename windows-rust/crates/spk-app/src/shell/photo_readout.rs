//! Facts about a selected original, never a thumbnail or a display-row ordinal.
use super::{DemoPhotoSpec, ImageRecord, SpektraLabShell};
use spk_io::ExifMetadata;
use std::{
    path::{Path, PathBuf},
    sync::mpsc::{self, Receiver, TryRecvError},
    time::{Duration, Instant, SystemTime},
};

pub(crate) type FileStamp = (u64, SystemTime);
pub(crate) fn stamp(path: &Path) -> Option<FileStamp> {
    let m = path.metadata().ok()?;
    if !m.is_file() {
        return None;
    }
    Some((m.len(), m.modified().ok()?))
}
#[derive(Clone, Debug)]
pub(crate) struct DecodedGeometry {
    pub(crate) path: PathBuf,
    pub(crate) stamp: FileStamp,
    pub(crate) size: [u32; 2],
    pub(crate) raw: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SourceKey {
    owner: String,
    id: String,
    path: PathBuf,
    epoch: u64,
    wic: bool,
}
#[derive(Clone, Default)]
struct Original {
    stamp: Option<FileStamp>,
    exif: ExifMetadata,
    raster: Option<[u32; 2]>,
}
impl Original {
    fn read(path: &Path, previous: Option<Self>) -> Self {
        let Some(first) = stamp(path) else {
            return Self::default();
        };
        if let Some(prior) = previous.filter(|p| p.stamp == Some(first)) {
            return prior;
        }
        let exif = ExifMetadata::read_from_path(path);
        let ext = path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or_default();
        // Never mistake the RAW sensor/embedded JPEG header for its camera crop.
        let raster = (!spk_io::is_raw_extension(ext))
            .then(|| image::image_dimensions(path).ok())
            .flatten()
            .filter(|&(w, h)| w > 0 && h > 0)
            .map(|(w, h)| {
                if matches!(exif.orientation, 5..=8) {
                    [h, w]
                } else {
                    [w, h]
                }
            });
        if stamp(path) != Some(first) {
            return Self::default();
        }
        Self {
            stamp: Some(first),
            exif,
            raster,
        }
    }
}
#[derive(Default)]
pub(super) struct SourceInfoState {
    active: Option<SourceKey>,
    facts: Option<Original>,
    decoded: Option<(SourceKey, DecodedGeometry)>,
    running: Option<Receiver<(SourceKey, Original)>>,
    checked: Option<Instant>,
}
#[derive(Debug, Default)]
pub(super) struct PhotoReadout {
    pub(super) strip: String,
    pub(super) iso: Option<u32>,
    pub(super) shutter: String,
    pub(super) aperture: String,
    pub(super) size: Option<[u32; 2]>,
    pub(super) raw: bool,
}
impl PhotoReadout {
    fn demo(d: &DemoPhotoSpec) -> Self {
        Self {
            strip: format!(
                "{} mm · {} · {} · ISO {}",
                d.focal_mm, d.aperture, d.shutter, d.iso
            ),
            iso: Some(d.iso),
            shutter: d.shutter.into(),
            aperture: d.aperture.into(),
            size: Some([d.width, d.height]),
            raw: d.is_raw,
        }
    }
    fn from_meta(meta: &ExifMetadata, size: Option<[u32; 2]>, raw: bool) -> Self {
        let shutter = ExifMetadata {
            shutter_seconds: meta.shutter_seconds,
            shutter_display: meta.shutter_display.clone(),
            ..Default::default()
        }
        .format_info_strip();
        let aperture = ExifMetadata {
            aperture_f: meta.aperture_f,
            ..Default::default()
        }
        .format_info_strip();
        Self {
            strip: meta.format_info_strip(),
            iso: meta.iso,
            shutter,
            aperture,
            size,
            raw,
        }
    }
}
impl SpektraLabShell {
    fn matching_demo(&self, record: &ImageRecord) -> Option<&DemoPhotoSpec> {
        if self.page_state.is_some() || self.catalog_source_by_frame.contains_key(&record.id) {
            return None;
        }
        self.demo_specs.iter().find(|d| {
            d.record.id == record.id
                && d.record.source_id == record.source_id
                && d.record.path == record.path
        })
    }
    fn selected_source_key(&self) -> Option<SourceKey> {
        let r = self.records.get(self.primary_photo_idx)?;
        if r.offline || r.path.is_empty() || self.matching_demo(r).is_some() {
            return None;
        }
        Some(SourceKey {
            owner: self
                .catalog_source_by_frame
                .get(&r.id)
                .unwrap_or(&r.source_id)
                .clone(),
            id: r.id.clone(),
            path: r.path.clone().into(),
            epoch: self.catalog_scene_epoch,
            wic: self.settings_ui.prefer_system_wic_raw,
        })
    }
    pub(super) fn publish_source_geometry(&mut self, geometry: Option<DecodedGeometry>) {
        if let (Some(k), Some(geom)) = (self.selected_source_key(), geometry) {
            if k.path == geom.path {
                self.source_info.decoded = Some((k, geom));
            }
        }
    }
    pub(super) fn poll_source_info(&mut self, ctx: &egui::Context) {
        const RECHECK: Duration = Duration::from_secs(3);
        let k = self.selected_source_key();
        let s = &mut self.source_info;
        if s.active != k {
            s.facts = None;
            s.checked = None;
            s.active = k.clone();
            if s.decoded
                .as_ref()
                .is_some_and(|(prev, _)| Some(prev) != k.as_ref())
            {
                s.decoded = None;
            }
        }
        if let Some(rx) = &s.running {
            match rx.try_recv() {
                Ok((id, facts)) => {
                    s.running = None;
                    if Some(&id) == k.as_ref() {
                        s.checked = Some(Instant::now());
                        s.facts = Some(facts);
                    }
                }
                Err(TryRecvError::Disconnected) => s.running = None,
                Err(TryRecvError::Empty) => return,
            }
        }
        let Some(k) = k else { return };
        if s.checked.is_some_and(|t| t.elapsed() < RECHECK) {
            ctx.request_repaint_after(RECHECK);
            return;
        }
        // One running probe and no work queue: rapid wheel navigation never builds an IO backlog.
        let prior = s.facts.clone();
        let ctx = ctx.clone();
        let (tx, rx) = mpsc::channel();
        let started = std::thread::Builder::new()
            .name("spk-source-info".into())
            .spawn(move || {
                let result = Original::read(&k.path, prior);
                let _ = tx.send((k, result));
                ctx.request_repaint();
            });
        if started.is_ok() {
            s.running = Some(rx)
        } else {
            s.checked = Some(Instant::now())
        }
    }
    pub(super) fn selected_photo_readout(&self) -> PhotoReadout {
        let Some(r) = self.records.get(self.primary_photo_idx) else {
            return Default::default();
        };
        if let Some(d) = self.matching_demo(r) {
            return PhotoReadout::demo(d);
        }
        let Some(k) = self.selected_source_key() else {
            return Default::default();
        };
        let s = &self.source_info;
        if s.active.as_ref() != Some(&k) {
            return Default::default();
        }
        let Some(f) = s.facts.as_ref().filter(|f| f.stamp.is_some()) else {
            return Default::default();
        };
        let dec = s
            .decoded
            .as_ref()
            .filter(|(id, d)| id == &k && Some(d.stamp) == f.stamp)
            .map(|(_, d)| d);
        let raw = dec.is_some_and(|d| d.raw);
        PhotoReadout::from_meta(&f.exif, dec.map(|d| d.size).or(f.raster), raw)
    }
}

#[cfg(test)]
#[path = "photo_readout_tests.rs"]
mod tests;
