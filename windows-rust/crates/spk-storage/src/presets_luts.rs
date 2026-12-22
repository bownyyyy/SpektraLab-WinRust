//! Selective `SettingsClipboard` (`ClipboardGroup::OFFERED`), Saved `Combinations` (`look-presets.json`),
//! Layer 2 `EditPresetStore` (`edit-presets.json`), `.cube` 3D LUT parser + `"SPKLUT01"` `LutStore`,
//! and transparent PNG `WatermarkStore` (`Watermarks/index.json`).

use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use image::imageops::FilterType;
use image::{DynamicImage, GenericImageView, ImageFormat, RgbaImage};
use parking_lot::Mutex;
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use uuid::Uuid;

use spk_contracts::catalog::StockCatalog;
use spk_contracts::model::{
    ClipboardGroup, CubeLutData, FrameEdit, Layer2Params, LutEncoding, RepairItem, WatermarkFill,
    WatermarkPlacement, MASK_LAYERS_NOT_COPIED_NOTE,
};
use spk_contracts::SpkError;

// ============================================================================
// 1. Selective `SettingsClipboard` & `SettingsClip` (`SettingsClipboard.swift`)
// ============================================================================

/// Returns the 3 leaf groups that `ClipboardGroup::Decode` expands to (`SettingsClipboard.swift:82`).
pub fn decode_leaf_groups() -> BTreeSet<ClipboardGroup> {
    BTreeSet::from([
        ClipboardGroup::DecodeTemperature,
        ClipboardGroup::DecodeTint,
        ClipboardGroup::DecodeCurve,
    ])
}

/// Expands legacy `ClipboardGroup::Decode` into its 3 independent leaf groups.
pub fn expand_clipboard_groups(groups: &BTreeSet<ClipboardGroup>) -> BTreeSet<ClipboardGroup> {
    let mut out = groups.clone();
    if out.remove(&ClipboardGroup::Decode) {
        out.extend(decode_leaf_groups());
    }
    out
}

/// Collapses all 3 decode leaves back into `ClipboardGroup::Decode` when serializing (`SettingsClipboard.swift:90`).
pub fn stored_clipboard_groups(groups: &BTreeSet<ClipboardGroup>) -> BTreeSet<ClipboardGroup> {
    let leaves = decode_leaf_groups();
    if groups.is_superset(&leaves) {
        let mut out: BTreeSet<ClipboardGroup> = groups.difference(&leaves).copied().collect();
        out.insert(ClipboardGroup::Decode);
        out
    } else {
        groups.clone()
    }
}

/// Selective settings payload copied from a photograph or stored in a Combination (`SettingsClip`).
///
/// **Invariant (`MASK_LAYERS_NOT_COPIED_NOTE`)**: `"Mask layers are not copied."`
/// `settings.masks` is stripped on construction, serialization, and deserialization, and target
/// photographs always retain their own `crop`, `print_crop`, and `masks`.
#[derive(Clone, Debug, PartialEq)]
pub struct SettingsClip {
    pub groups: BTreeSet<ClipboardGroup>,
    pub settings: FrameEdit,
    pub source_name: String,
    pub source_aspect: Option<f64>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawSettingsClip {
    groups: BTreeSet<ClipboardGroup>,
    settings: FrameEdit,
    #[serde(default)]
    source_name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source_aspect: Option<f64>,
}

impl Serialize for SettingsClip {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut clean_settings = self.settings.clone();
        clean_settings.masks.clear();
        let raw = RawSettingsClip {
            groups: stored_clipboard_groups(&self.groups),
            settings: clean_settings,
            source_name: self.source_name.clone(),
            source_aspect: self.source_aspect,
        };
        raw.serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SettingsClip {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let mut raw = RawSettingsClip::deserialize(deserializer)?;
        raw.settings.masks.clear();
        Ok(Self {
            groups: expand_clipboard_groups(&raw.groups),
            settings: raw.settings,
            source_name: raw.source_name,
            source_aspect: raw.source_aspect,
        })
    }
}

impl SettingsClip {
    pub const MASK_NOTE: &'static str = MASK_LAYERS_NOT_COPIED_NOTE;

    pub fn new(
        groups: BTreeSet<ClipboardGroup>,
        mut settings: FrameEdit,
        source_name: impl Into<String>,
        source_aspect: Option<f64>,
    ) -> Self {
        settings.masks.clear();
        Self {
            groups: expand_clipboard_groups(&groups),
            settings,
            source_name: source_name.into(),
            source_aspect,
        }
    }

    /// Human-readable summary line (`"Clipboard: Film & Paper, Film Exposure · 2 of 19"`).
    pub fn summary_line(&self) -> String {
        let held: Vec<ClipboardGroup> = ClipboardGroup::OFFERED
            .into_iter()
            .filter(|g| self.groups.contains(g))
            .collect();
        let names: Vec<&'static str> = held.iter().copied().map(group_title).collect();
        format!(
            "Clipboard: {}  ·  {} of {}",
            names.join(", "),
            held.len(),
            ClipboardGroup::OFFERED.len()
        )
    }

    /// Applies only `self.groups` onto `target`, strictly preserving `target.crop`, `target.print_crop`,
    /// `target.masks`, `target.half_frame`, `target.double_exposure`, and camera-specific `As Shot` numbers!
    pub fn applied_to(&self, target: &FrameEdit) -> FrameEdit {
        self.apply_with_watermarks(target, None).0
    }

    /// Applies `self.groups` onto `target` while optionally filtering picture watermarks against `available_watermark_ids`.
    /// Returns `(updated_edit, dropped_watermark_count)`.
    pub fn apply_with_watermarks(
        &self,
        target: &FrameEdit,
        available_watermark_ids: Option<&HashSet<String>>,
    ) -> (FrameEdit, usize) {
        let mut out = target.clone();
        let s = &self.settings;
        let mut dropped_marks = 0usize;

        if self.groups.contains(&ClipboardGroup::FilmAndPaper) {
            out.film_simulation_enabled = s.film_simulation_enabled;
            out.film_off_saved = s.film_off_saved;
            out.film_stock = s.film_stock.clone();
            out.print_stock = s.print_stock.clone();
            out.scan_film = s.scan_film;
            out.digital_intermediate = s.digital_intermediate;
            out.digital_intermediate_blue_compensation = s.digital_intermediate_blue_compensation;
        }

        if self.groups.contains(&ClipboardGroup::Exposure) {
            out.auto_exposure = s.auto_exposure;
            out.auto_exposure_method = s.auto_exposure_method;
            out.exposure_compensation_ev = s.exposure_compensation_ev;
            out.enlarger.print_exposure = s.enlarger.print_exposure;
        }

        if self.groups.contains(&ClipboardGroup::WhiteBalance) {
            apply_decode_wb(&mut out, s, true, true);
            out.enlarger.y_filter_shift = s.enlarger.y_filter_shift;
            out.enlarger.m_filter_shift = s.enlarger.m_filter_shift;
        }

        if self.groups.contains(&ClipboardGroup::FilmEffects) {
            let kept_seed = out.effects.grain_seed;
            out.effects = s.effects.clone();
            out.effects.grain_seed = kept_seed;
            out.enlarger.glare_active = s.enlarger.glare_active;
            out.enlarger.glare_amount = s.enlarger.glare_amount;
        }

        if self.groups.contains(&ClipboardGroup::PrintEffects) {
            out.enlarger.preflash_exposure = s.enlarger.preflash_exposure;
            out.enlarger.contrast_mask_active = s.enlarger.contrast_mask_active;
            out.enlarger.contrast_mask_highlights = s.enlarger.contrast_mask_highlights;
            out.enlarger.contrast_mask_shadows = s.enlarger.contrast_mask_shadows;
        }

        if self.groups.contains(&ClipboardGroup::FilmEdgeAndDateBack) {
            let target_body_seed = out.film_edge.camera_seed;
            let target_frame_seed = out.film_edge.frame_seed;
            out.film_edge = s.film_edge.clone();
            if target_body_seed > 0 {
                out.film_edge.camera_seed = target_body_seed;
            }
            if target_frame_seed > 0 {
                out.film_edge.frame_seed = target_frame_seed;
            }
            out.date_back = s.date_back.clone();
            // If target currently has film simulation turned off, stash active flags in `film_off_saved`.
            if !out.film_simulation_enabled {
                if let Some(ref mut saved) = out.film_off_saved {
                    saved.film_edge_active = out.film_edge.active;
                    saved.date_back_active = out.date_back.active;
                    out.film_edge.active = false;
                    out.date_back.active = false;
                }
            }
        }

        if self.groups.contains(&ClipboardGroup::FilmExposure) {
            out.auto_exposure = s.auto_exposure;
            out.auto_exposure_method = s.auto_exposure_method;
            out.exposure_compensation_ev = s.exposure_compensation_ev;
        }

        if self.groups.contains(&ClipboardGroup::Format) {
            out.effects.film_frame = s.effects.film_frame.clone();
            out.effects.film_format_mm = s.effects.film_format_mm;
            out.effects.grain_active = s.effects.grain_active;
            out.effects.grain_sublayers_active = s.effects.grain_sublayers_active;
            out.effects.grain_amount = s.effects.grain_amount;
            out.effects.grain_softness_um = s.effects.grain_softness_um;
            out.effects.halation_active = s.effects.halation_active;
            out.effects.halation_amount = s.effects.halation_amount;
            out.effects.halation_scatter_amount = s.effects.halation_scatter_amount;
            out.effects.halation_boost_ev = s.effects.halation_boost_ev;
            out.effects.halation_headroom_ev = s.effects.halation_headroom_ev;
            out.effects.antihalation_removed = s.effects.antihalation_removed;
            out.leak = s.leak.clone();
        }

        if self.groups.contains(&ClipboardGroup::Lens) {
            out.negative_lens = s.negative_lens.clone();
        }

        if self.groups.contains(&ClipboardGroup::LensCorrection) {
            out.decode.lens_correction = s.decode.lens_correction;
            out.decode.lens_profile = s.decode.lens_profile.clone();
            out.decode.hide_distorted_areas = s.decode.hide_distorted_areas;
            out.decode.chromatic_aberration_enabled = s.decode.chromatic_aberration_enabled;
            out.decode.distortion_amount = s.decode.distortion_amount;
            out.decode.ca_amount = s.decode.ca_amount;
            out.decode.vignette_amount = s.decode.vignette_amount;
        }

        let decode_all = self.groups.contains(&ClipboardGroup::Decode);
        let take_temp = decode_all || self.groups.contains(&ClipboardGroup::DecodeTemperature);
        let take_tint = decode_all || self.groups.contains(&ClipboardGroup::DecodeTint);
        if take_temp || take_tint {
            apply_decode_wb(&mut out, s, take_temp, take_tint);
        }
        if decode_all || self.groups.contains(&ClipboardGroup::DecodeCurve) {
            out.decode.decode_curve = s.decode.decode_curve.clone();
        }

        if self.groups.contains(&ClipboardGroup::Enlarger) {
            out.enlarger.print_exposure = s.enlarger.print_exposure;
            out.enlarger.y_filter_shift = s.enlarger.y_filter_shift;
            out.enlarger.m_filter_shift = s.enlarger.m_filter_shift;
            out.enlarger.glare_active = s.enlarger.glare_active;
            out.enlarger.glare_amount = s.enlarger.glare_amount;
            out.enlarger.illuminant = s.enlarger.illuminant.clone();
        }

        if self.groups.contains(&ClipboardGroup::Couplers) {
            out.effects.dir_couplers_active = s.effects.dir_couplers_active;
            out.effects.dir_couplers_amount = s.effects.dir_couplers_amount;
            out.effects.density_curve_gamma = s.effects.density_curve_gamma;
        }

        if self.groups.contains(&ClipboardGroup::Preflash) {
            out.enlarger.preflash_exposure = s.enlarger.preflash_exposure;
        }

        if self.groups.contains(&ClipboardGroup::Hdr) {
            out.hdr = s.hdr.clone();
        }

        if self.groups.contains(&ClipboardGroup::Watermark) {
            let mut pasted_marks = Vec::new();
            for wm in &s.watermarks {
                if let WatermarkFill::Picture { ref asset_id } = wm.fill {
                    if let Some(avail) = available_watermark_ids {
                        if !avail.contains(asset_id) {
                            dropped_marks += 1;
                            continue;
                        }
                    }
                }
                if pasted_marks.len() < 4 {
                    let mut cloned: WatermarkPlacement = wm.clone();
                    cloned.id = Uuid::new_v4();
                    pasted_marks.push(cloned);
                }
            }
            out.watermarks = pasted_marks;
        }

        if self.groups.contains(&ClipboardGroup::Repair) {
            out.repairs = s
                .repairs
                .iter()
                .map(|r| {
                    let mut cloned: RepairItem = r.clone();
                    cloned.id = Uuid::new_v4();
                    cloned
                })
                .collect();
        }

        // Layer 2 groups (`Light`, `Curve`, `Colour`, `Lut`)
        if self.groups.contains(&ClipboardGroup::Light) {
            apply_layer2_group(
                &mut out.adjustments,
                &s.adjustments,
                EditPresetGroup::Light,
            );
        }
        if self.groups.contains(&ClipboardGroup::Curve) {
            apply_layer2_group(
                &mut out.adjustments,
                &s.adjustments,
                EditPresetGroup::Curve,
            );
        }
        if self.groups.contains(&ClipboardGroup::Colour) {
            apply_layer2_group(
                &mut out.adjustments,
                &s.adjustments,
                EditPresetGroup::Colour,
            );
        }
        if self.groups.contains(&ClipboardGroup::Lut) {
            apply_layer2_group(&mut out.adjustments, &s.adjustments, EditPresetGroup::Lut);
        }

        // Explicitly guarantee target geometry & masks never change during paste!
        out.crop = target.crop.clone();
        out.print_crop = target.print_crop.clone();
        out.masks = target.masks.clone();
        out.half_frame = target.half_frame.clone();
        out.double_exposure = target.double_exposure.clone();

        (out, dropped_marks)
    }

    /// Strips source-bound state (`LensCorrection`, `Lut`, `Repair`, camera WB numbers under `As Shot`,
    /// `crop`, `print_crop`, `masks`) for portable `Combinations` (`SettingsClip.transferable`).
    pub fn to_transferable(&self) -> Self {
        let mut clean = self.applied_to(&FrameEdit::default());
        clean.crop = Default::default();
        clean.print_crop = Default::default();
        clean.masks.clear();
        clean.repairs.clear();
        clean.decode.lens_correction = false;
        clean.decode.lens_profile = None;
        if clean.decode.temperature_as_shot {
            clean.decode.temperature_k = 5500.0;
        }
        if clean.decode.tint_as_shot {
            clean.decode.tint = 0.0;
        }
        clean.film_edge.camera_seed = 0;
        clean.adjustments.lut = None;

        let mut clean_groups = self.groups.clone();
        clean_groups.remove(&ClipboardGroup::LensCorrection);
        clean_groups.remove(&ClipboardGroup::Lut);
        clean_groups.remove(&ClipboardGroup::Repair);

        Self::new(clean_groups, clean, "", self.source_aspect)
    }

    /// Checks whether any film or paper carried by `FilmAndPaper` is missing or incompatible in `catalog`.
    pub fn missing_materials(&self, catalog: &StockCatalog) -> Vec<String> {
        if !self.groups.contains(&ClipboardGroup::FilmAndPaper) {
            return Vec::new();
        }
        let mut missing = Vec::new();
        let film_id = &self.settings.film_stock;
        let film_entry = catalog.get(film_id).filter(|s| s.is_filming());
        if film_entry.is_none() {
            missing.push(film_id.clone());
        }
        let is_slide = film_entry.is_some_and(|s| s.is_slide());
        let prints =
            !is_slide && !self.settings.scan_film && !self.settings.digital_intermediate;
        if prints {
            let paper_id = &self.settings.print_stock;
            let paper_ok = catalog
                .get(paper_id)
                .is_some_and(|s| s.is_printing())
                && catalog.why_not_printed(film_id, paper_id).is_none();
            if !paper_ok {
                missing.push(paper_id.clone());
            }
        }
        missing
    }
}

fn apply_decode_wb(out: &mut FrameEdit, src: &FrameEdit, take_temp: bool, take_tint: bool) {
    if take_temp && take_tint {
        out.decode.white_balance = src.decode.white_balance;
    }
    if take_temp {
        out.decode.temperature_as_shot = src.decode.temperature_as_shot;
        if !src.decode.temperature_as_shot {
            out.decode.temperature_k = src.decode.temperature_k;
        }
    }
    if take_tint {
        out.decode.tint_as_shot = src.decode.tint_as_shot;
        if !src.decode.tint_as_shot {
            out.decode.tint = src.decode.tint;
        }
    }
}

pub const fn group_title(g: ClipboardGroup) -> &'static str {
    match g {
        ClipboardGroup::FilmAndPaper => "Film & Paper",
        ClipboardGroup::FilmExposure => "Film Exposure",
        ClipboardGroup::Format => "Format",
        ClipboardGroup::FilmEdgeAndDateBack => "Film Edge & Date Back",
        ClipboardGroup::Hdr => "High Dynamic Range",
        ClipboardGroup::Watermark => "Watermarks",
        ClipboardGroup::Repair => "Repair",
        ClipboardGroup::Enlarger => "Enlarger",
        ClipboardGroup::DecodeTemperature => "Temperature",
        ClipboardGroup::DecodeTint => "Tint",
        ClipboardGroup::DecodeCurve => "Decode Curve",
        ClipboardGroup::Couplers => "Couplers",
        ClipboardGroup::Preflash => "Pre-flash",
        ClipboardGroup::LensCorrection => "Lens Correction",
        ClipboardGroup::Light => "Light",
        ClipboardGroup::Curve => "Curve",
        ClipboardGroup::Colour => "Colour",
        ClipboardGroup::Lut => "LUT",
        ClipboardGroup::Lens => "Lens",
        ClipboardGroup::Decode => "Decode",
        ClipboardGroup::Exposure => "Exposure",
        ClipboardGroup::WhiteBalance => "White Balance",
        ClipboardGroup::FilmEffects => "Film Effects",
        ClipboardGroup::PrintEffects => "Print Effects",
        ClipboardGroup::ScenePlacement => "Scene Placement",
    }
}

/// Thread-safe application clipboard storing the current `SettingsClip` and last-ticked `ClipboardGroup` set.
#[derive(Debug)]
pub struct SettingsClipboard {
    prefs_path: Option<PathBuf>,
    state: Mutex<ClipboardState>,
}

#[derive(Debug)]
struct ClipboardState {
    remembered_groups: BTreeSet<ClipboardGroup>,
    clip: Option<SettingsClip>,
}

impl Default for SettingsClipboard {
    fn default() -> Self {
        Self::new(None)
    }
}

impl SettingsClipboard {
    pub fn new(prefs_path: Option<PathBuf>) -> Self {
        let remembered = prefs_path
            .as_deref()
            .and_then(|p| std::fs::read_to_string(p).ok())
            .and_then(|txt| serde_json::from_str::<BTreeSet<ClipboardGroup>>(&txt).ok())
            .map(|set| {
                let exp = expand_clipboard_groups(&set);
                let offered: BTreeSet<ClipboardGroup> =
                    ClipboardGroup::OFFERED.into_iter().collect();
                let inter: BTreeSet<ClipboardGroup> = exp.intersection(&offered).copied().collect();
                if inter.is_empty() {
                    ClipboardGroup::default_selection()
                } else {
                    inter
                }
            })
            .unwrap_or_else(ClipboardGroup::default_selection);

        Self {
            prefs_path,
            state: Mutex::new(ClipboardState {
                remembered_groups: remembered,
                clip: None,
            }),
        }
    }

    pub fn remembered_groups(&self) -> BTreeSet<ClipboardGroup> {
        self.state.lock().remembered_groups.clone()
    }

    pub fn set_remembered_groups(&self, groups: BTreeSet<ClipboardGroup>) {
        if groups.is_empty() {
            return;
        }
        let expanded = expand_clipboard_groups(&groups);
        self.state.lock().remembered_groups = expanded.clone();
        if let Some(ref p) = self.prefs_path {
            if let Some(parent) = p.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            if let Ok(json) = serde_json::to_vec_pretty(&stored_clipboard_groups(&expanded)) {
                let _ = atomic_write_bytes(p, &json);
            }
        }
    }

    /// Copies `edit` using the currently remembered groups (`Ctrl+C`).
    pub fn copy_quick(
        &self,
        edit: FrameEdit,
        source_name: impl Into<String>,
        source_aspect: Option<f64>,
    ) -> SettingsClip {
        let groups = self.remembered_groups();
        self.copy_with_groups(groups, edit, source_name, source_aspect)
    }

    /// Copies `edit` using explicit `groups` from the Copy Settings sheet (`Ctrl+Shift+C`), remembering them.
    pub fn copy_with_groups(
        &self,
        groups: BTreeSet<ClipboardGroup>,
        edit: FrameEdit,
        source_name: impl Into<String>,
        source_aspect: Option<f64>,
    ) -> SettingsClip {
        self.set_remembered_groups(groups.clone());
        let clip = SettingsClip::new(groups, edit, source_name, source_aspect);
        self.state.lock().clip = Some(clip.clone());
        clip
    }

    pub fn current_clip(&self) -> Option<SettingsClip> {
        self.state.lock().clip.clone()
    }

    pub fn paste_onto(
        &self,
        target: &FrameEdit,
        available_watermarks: Option<&HashSet<String>>,
    ) -> Option<(FrameEdit, usize)> {
        let guard = self.state.lock();
        guard
            .clip
            .as_ref()
            .map(|c| c.apply_with_watermarks(target, available_watermarks))
    }
}

// ============================================================================
// 2. Saved `Combinations` (`PresetStore.swift` / `look-presets.json`)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct LookCombination {
    pub id: Uuid,
    pub name: String,
    pub clip: SettingsClip,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum HeldItemReason {
    NewerSchema(i64),
    Unreadable,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeldPresetInfo {
    pub index: usize,
    pub name: Option<String>,
    pub reason: HeldItemReason,
}

#[derive(Debug)]
enum CombinationEntry {
    Valid(LookCombination, Value),
    Held(Value),
}

/// Persistent store for multi-group Film+Paper+Settings `Combinations` (`look-presets.json`).
#[derive(Debug)]
pub struct CombinationStore {
    path: Option<PathBuf>,
    inner: Mutex<CombinationState>,
}

#[derive(Debug)]
struct CombinationState {
    entries: Vec<CombinationEntry>,
    held_info: Vec<HeldPresetInfo>,
    writable: bool,
    top_extra: Map<String, Value>,
    deleted: Option<(LookCombination, Value, usize)>,
}

impl CombinationStore {
    pub fn default_file_in(root: &Path) -> PathBuf {
        root.join("look-presets.json")
    }

    pub fn new(path: Option<PathBuf>) -> Self {
        let mut state = CombinationState {
            entries: Vec::new(),
            held_info: Vec::new(),
            writable: true,
            top_extra: Map::new(),
            deleted: None,
        };
        if let Some(ref p) = path {
            if p.exists() {
                Self::load_from_disk(p, &mut state);
            }
        }
        Self {
            path,
            inner: Mutex::new(state),
        }
    }

    fn load_from_disk(path: &Path, state: &mut CombinationState) {
        let Ok(bytes) = std::fs::read(path) else {
            state.writable = false;
            return;
        };
        let Ok(Value::Object(mut top)) = serde_json::from_slice::<Value>(&bytes) else {
            state.writable = false;
            return;
        };
        let ver = top.get("version").and_then(Value::as_i64).unwrap_or(0);
        let Some(Value::Array(list)) = top.remove("presets") else {
            state.writable = false;
            return;
        };
        if ver != 1 {
            state.writable = false;
            return;
        }
        state.top_extra = top;
        let mut seen = HashSet::new();
        for (idx, item) in list.into_iter().enumerate() {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let schema_ver = item
                .get("clip")
                .and_then(|c| c.get("settings"))
                .and_then(|s| s.get("schemaVersion"))
                .and_then(Value::as_i64);
            if let Some(sv) = schema_ver {
                if sv > 1 {
                    state.held_info.push(HeldPresetInfo {
                        index: idx,
                        name,
                        reason: HeldItemReason::NewerSchema(sv),
                    });
                    state.entries.push(CombinationEntry::Held(item));
                    continue;
                }
            }
            match serde_json::from_value::<LookCombination>(item.clone()) {
                Ok(comb) if seen.insert(comb.id) => {
                    state.entries.push(CombinationEntry::Valid(comb, item));
                }
                _ => {
                    state.held_info.push(HeldPresetInfo {
                        index: idx,
                        name,
                        reason: HeldItemReason::Unreadable,
                    });
                    state.entries.push(CombinationEntry::Held(item));
                }
            }
        }
    }

    pub fn can_write(&self) -> bool {
        self.inner.lock().writable
    }

    pub fn can_restore_deleted(&self) -> bool {
        self.inner.lock().deleted.is_some()
    }

    pub fn list(&self) -> Vec<LookCombination> {
        self.inner
            .lock()
            .entries
            .iter()
            .filter_map(|e| match e {
                CombinationEntry::Valid(c, _) => Some(c.clone()),
                CombinationEntry::Held(_) => None,
            })
            .collect()
    }

    pub fn held(&self) -> Vec<HeldPresetInfo> {
        self.inner.lock().held_info.clone()
    }

    pub fn save(&self, name: &str, clip: &SettingsClip) -> Result<LookCombination, SpkError> {
        let trimmed: String = name.trim().chars().take(80).collect();
        if trimmed.is_empty() {
            return Err(SpkError::InvalidParam(
                "Combination name must not be empty".to_owned(),
            ));
        }
        let transferable = clip.to_transferable();
        if transferable.groups.is_empty() {
            return Err(SpkError::InvalidParam(
                "Combination must contain at least one transferable group".to_owned(),
            ));
        }
        let mut guard = self.inner.lock();
        if !guard.writable {
            return Err(SpkError::Storage(
                "Combinations file is read-only".to_owned(),
            ));
        }
        if Self::name_taken(&guard, &trimmed, None) {
            return Err(SpkError::InvalidParam(
                "A combination with this name already exists".to_owned(),
            ));
        }
        let comb = LookCombination {
            id: Uuid::new_v4(),
            name: trimmed,
            clip: transferable,
        };
        let raw_val = serde_json::to_value(&comb)
            .map_err(|e| SpkError::Storage(format!("Serialize combination: {e}")))?;
        guard
            .entries
            .push(CombinationEntry::Valid(comb.clone(), raw_val));
        self.persist_locked(&guard)?;
        Ok(comb)
    }

    pub fn rename(&self, id: Uuid, new_name: &str) -> Result<(), SpkError> {
        let trimmed: String = new_name.trim().chars().take(80).collect();
        if trimmed.is_empty() {
            return Err(SpkError::InvalidParam(
                "Combination name must not be empty".to_owned(),
            ));
        }
        let mut guard = self.inner.lock();
        if !guard.writable {
            return Err(SpkError::Storage(
                "Combinations file is read-only".to_owned(),
            ));
        }
        if Self::name_taken(&guard, &trimmed, Some(id)) {
            return Err(SpkError::InvalidParam(
                "A combination with this name already exists".to_owned(),
            ));
        }
        let mut found = false;
        for entry in &mut guard.entries {
            if let CombinationEntry::Valid(ref mut comb, ref mut raw) = entry {
                if comb.id == id {
                    comb.name = trimmed.clone();
                    if let Value::Object(ref mut m) = raw {
                        m.insert("name".to_owned(), Value::String(trimmed.clone()));
                    }
                    found = true;
                    break;
                }
            }
        }
        if !found {
            return Err(SpkError::InvalidParam(format!(
                "Combination {id} not found"
            )));
        }
        self.persist_locked(&guard)
    }

    pub fn delete(&self, id: Uuid) -> Result<bool, SpkError> {
        let mut guard = self.inner.lock();
        if !guard.writable {
            return Err(SpkError::Storage(
                "Combinations file is read-only".to_owned(),
            ));
        }
        let pos = guard.entries.iter().position(|e| {
            matches!(e, CombinationEntry::Valid(c, _) if c.id == id)
        });
        let Some(idx) = pos else {
            return Ok(false);
        };
        if let CombinationEntry::Valid(comb, raw) = guard.entries.remove(idx) {
            guard.deleted = Some((comb, raw, idx));
        }
        self.persist_locked(&guard)?;
        Ok(true)
    }

    pub fn restore_deleted(&self) -> Result<Option<LookCombination>, SpkError> {
        let mut guard = self.inner.lock();
        let Some((comb, raw, idx)) = guard.deleted.clone() else {
            return Ok(None);
        };
        if Self::name_taken(&guard, &comb.name, None) {
            return Err(SpkError::InvalidParam(
                "A combination with this name already exists".to_owned(),
            ));
        }
        let insert_at = idx.min(guard.entries.len());
        guard
            .entries
            .insert(insert_at, CombinationEntry::Valid(comb.clone(), raw));
        self.persist_locked(&guard)?;
        guard.deleted = None;
        Ok(Some(comb))
    }

    fn name_taken(state: &CombinationState, candidate: &str, except: Option<Uuid>) -> bool {
        let in_valid = state.entries.iter().any(|e| match e {
            CombinationEntry::Valid(c, _) => {
                Some(c.id) != except && c.name.eq_ignore_ascii_case(candidate)
            }
            CombinationEntry::Held(_) => false,
        });
        let in_held = state.held_info.iter().any(|h| {
            h.name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(candidate))
        });
        in_valid || in_held
    }

    fn persist_locked(&self, state: &CombinationState) -> Result<(), SpkError> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let mut top = state.top_extra.clone();
        top.insert("version".to_owned(), json!(1));
        let arr: Vec<Value> = state
            .entries
            .iter()
            .map(|e| match e {
                CombinationEntry::Valid(comb, old_raw) => {
                    let mut fresh = serde_json::to_value(comb).unwrap_or_else(|_| json!({}));
                    merge_unknown_json_fields(old_raw, &mut fresh);
                    fresh
                }
                CombinationEntry::Held(raw) => raw.clone(),
            })
            .collect();
        top.insert("presets".to_owned(), Value::Array(arr));
        let bytes = serde_json::to_vec_pretty(&Value::Object(top))
            .map_err(|e| SpkError::Storage(format!("Encode combinations JSON: {e}")))?;
        atomic_write_bytes(path, &bytes)
    }
}

// ============================================================================
// 3. Layer 2 `EditPresets` (`EditPresetStore.swift` / `edit-presets.json`)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EditPresetGroup {
    Light,
    Curve,
    Colour,
    Lut,
}

impl EditPresetGroup {
    pub const MARKS_ORDER: [Self; 4] = [Self::Light, Self::Curve, Self::Colour, Self::Lut];

    pub const fn title(self) -> &'static str {
        match self {
            Self::Light => "Light",
            Self::Curve => "Curve",
            Self::Colour => "Colour",
            Self::Lut => "LUT",
        }
    }
}

pub fn apply_layer2_group(target: &mut Layer2Params, src: &Layer2Params, group: EditPresetGroup) {
    match group {
        EditPresetGroup::Light => {
            target.exposure = src.exposure;
            target.contrast = src.contrast;
            target.brightness = src.brightness;
            target.highlights = src.highlights;
            target.shadows = src.shadows;
            target.whites = src.whites;
            target.blacks = src.blacks;
            target.vignette_amount = src.vignette_amount;
            target.vignette_midpoint = src.vignette_midpoint;
        }
        EditPresetGroup::Curve => {
            target.curve = src.curve.clone();
        }
        EditPresetGroup::Colour => {
            target.temperature = src.temperature;
            target.tint = src.tint;
            target.vibrance = src.vibrance;
            target.saturation = src.saturation;
            target.hsl = src.hsl;
            target.channel_mixer = src.channel_mixer;
            target.wheels = src.wheels;
        }
        EditPresetGroup::Lut => {
            target.lut = src.lut.clone();
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct EditPreset {
    pub id: Uuid,
    pub version: u32,
    pub name: String,
    pub groups: BTreeSet<EditPresetGroup>,
    pub adjustments: Layer2Params,
    pub created_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub favourite_ms: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_used_ms: Option<i64>,
}

impl EditPreset {
    pub const CURRENT_VERSION: u32 = 1;

    pub fn new(
        name: impl Into<String>,
        groups: BTreeSet<EditPresetGroup>,
        from: &Layer2Params,
    ) -> Self {
        Self {
            id: Uuid::new_v4(),
            version: Self::CURRENT_VERSION,
            name: name.into(),
            adjustments: Self::held_adjustments(&groups, from),
            groups,
            created_ms: now_ms(),
            favourite_ms: None,
            last_used_ms: None,
        }
    }

    pub fn held_adjustments(
        groups: &BTreeSet<EditPresetGroup>,
        from: &Layer2Params,
    ) -> Layer2Params {
        let mut out = Layer2Params::default();
        for &g in groups {
            apply_layer2_group(&mut out, from, g);
        }
        out
    }

    pub fn applied_to(&self, target: &Layer2Params) -> Layer2Params {
        let mut out = target.clone();
        for &g in &EditPresetGroup::MARKS_ORDER {
            if self.groups.contains(&g) {
                apply_layer2_group(&mut out, &self.adjustments, g);
            }
        }
        out
    }

    /// Exact ordering (`DESIGN §6`): starred favourites first (oldest star first), then most-recently
    /// used descending, then newest `created_ms` first.
    pub fn ordered(list: &[Self]) -> Vec<Self> {
        let mut stars: Vec<Self> = list.iter().filter(|p| p.favourite_ms.is_some()).cloned().collect();
        stars.sort_by(|a, b| {
            a.favourite_ms
                .cmp(&b.favourite_ms)
                .then_with(|| a.name.cmp(&b.name))
        });
        let mut rest: Vec<Self> = list.iter().filter(|p| p.favourite_ms.is_none()).cloned().collect();
        rest.sort_by(|a, b| match (a.last_used_ms, b.last_used_ms) {
            (Some(x), Some(y)) => y.cmp(&x).then_with(|| b.created_ms.cmp(&a.created_ms)),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            (None, None) => b.created_ms.cmp(&a.created_ms).then_with(|| a.name.cmp(&b.name)),
        });
        stars.extend(rest);
        stars
    }
}

#[derive(Debug)]
enum EditPresetEntry {
    Valid(EditPreset, Value),
    Held(Value),
}

#[derive(Debug)]
pub struct EditPresetStore {
    path: Option<PathBuf>,
    inner: Mutex<EditPresetState>,
}

#[derive(Debug)]
struct EditPresetState {
    entries: Vec<EditPresetEntry>,
    held_info: Vec<HeldPresetInfo>,
    writable: bool,
    deleted: Option<(EditPreset, Value, usize)>,
}

impl EditPresetStore {
    pub fn default_file_in(root: &Path) -> PathBuf {
        root.join("edit-presets.json")
    }

    pub fn new(path: Option<PathBuf>) -> Self {
        let mut state = EditPresetState {
            entries: Vec::new(),
            held_info: Vec::new(),
            writable: true,
            deleted: None,
        };
        if let Some(ref p) = path {
            if p.exists() {
                Self::load_from_disk(p, &mut state);
            }
        }
        Self {
            path,
            inner: Mutex::new(state),
        }
    }

    fn load_from_disk(path: &Path, state: &mut EditPresetState) {
        let Ok(bytes) = std::fs::read(path) else {
            state.writable = false;
            return;
        };
        let Ok(Value::Object(mut top)) = serde_json::from_slice::<Value>(&bytes) else {
            // Damaged non-JSON file: set aside without deleting (`edit-presets.damaged-<ms>.json`)!
            let aside = path.with_file_name(format!("edit-presets.damaged-{}.json", now_ms()));
            if std::fs::rename(path, aside).is_err() {
                state.writable = false;
            }
            return;
        };
        let ver = top.get("version").and_then(Value::as_i64).unwrap_or(0);
        if ver > 1 {
            state.writable = false;
            return;
        }
        let Some(Value::Array(list)) = top.remove("presets") else {
            let aside = path.with_file_name(format!("edit-presets.damaged-{}.json", now_ms()));
            if std::fs::rename(path, aside).is_err() {
                state.writable = false;
            }
            return;
        };
        let mut seen = HashSet::new();
        for (idx, item) in list.into_iter().enumerate() {
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let item_ver = item.get("version").and_then(Value::as_i64).unwrap_or(1);
            let unknown_group = item
                .get("groups")
                .and_then(Value::as_array)
                .is_some_and(|arr| {
                    arr.iter().any(|g| {
                        g.as_str().is_none_or(|s| {
                            !matches!(s, "light" | "curve" | "colour" | "lut")
                        })
                    })
                });
            if item_ver > i64::from(EditPreset::CURRENT_VERSION) || unknown_group {
                state.held_info.push(HeldPresetInfo {
                    index: idx,
                    name,
                    reason: HeldItemReason::NewerSchema(item_ver),
                });
                state.entries.push(EditPresetEntry::Held(item));
                continue;
            }
            match serde_json::from_value::<EditPreset>(item.clone()) {
                Ok(p) if !p.name.is_empty() && !p.groups.is_empty() && seen.insert(p.id) => {
                    state.entries.push(EditPresetEntry::Valid(p, item));
                }
                _ => {
                    state.held_info.push(HeldPresetInfo {
                        index: idx,
                        name,
                        reason: HeldItemReason::Unreadable,
                    });
                    state.entries.push(EditPresetEntry::Held(item));
                }
            }
        }
    }

    pub fn list_ordered(&self) -> Vec<EditPreset> {
        let raw: Vec<EditPreset> = self
            .inner
            .lock()
            .entries
            .iter()
            .filter_map(|e| match e {
                EditPresetEntry::Valid(p, _) => Some(p.clone()),
                EditPresetEntry::Held(_) => None,
            })
            .collect();
        EditPreset::ordered(&raw)
    }

    pub fn held(&self) -> Vec<HeldPresetInfo> {
        self.inner.lock().held_info.clone()
    }

    pub fn save(
        &self,
        name: &str,
        groups: BTreeSet<EditPresetGroup>,
        from: &Layer2Params,
        replacing: Option<Uuid>,
    ) -> Result<EditPreset, SpkError> {
        let trimmed: String = name.trim().chars().take(80).collect();
        if trimmed.is_empty() || groups.is_empty() {
            return Err(SpkError::InvalidParam(
                "Edit preset requires a non-empty name and at least one group".to_owned(),
            ));
        }
        let mut guard = self.inner.lock();
        if !guard.writable {
            return Err(SpkError::Storage(
                "Edit presets file is read-only".to_owned(),
            ));
        }
        if Self::name_taken(&guard, &trimmed, replacing) {
            return Err(SpkError::InvalidParam(
                "A preset with this name already exists".to_owned(),
            ));
        }
        if let Some(rep_id) = replacing {
            for entry in &mut guard.entries {
                if let EditPresetEntry::Valid(ref mut p, ref mut raw) = entry {
                    if p.id == rep_id {
                        p.name = trimmed;
                        p.groups = groups.clone();
                        p.adjustments = EditPreset::held_adjustments(&groups, from);
                        let mut fresh = serde_json::to_value(&*p).unwrap_or_else(|_| json!({}));
                        merge_unknown_json_fields(raw, &mut fresh);
                        *raw = fresh;
                        let out = p.clone();
                        self.persist_locked(&guard)?;
                        return Ok(out);
                    }
                }
            }
        }
        let preset = EditPreset::new(trimmed, groups, from);
        let raw = serde_json::to_value(&preset)
            .map_err(|e| SpkError::Storage(format!("Encode EditPreset: {e}")))?;
        guard
            .entries
            .push(EditPresetEntry::Valid(preset.clone(), raw));
        self.persist_locked(&guard)?;
        Ok(preset)
    }

    pub fn update(&self, id: Uuid, from: &Layer2Params) -> Result<(), SpkError> {
        let mut guard = self.inner.lock();
        for entry in &mut guard.entries {
            if let EditPresetEntry::Valid(ref mut p, ref mut raw) = entry {
                if p.id == id {
                    p.adjustments = EditPreset::held_adjustments(&p.groups, from);
                    let mut fresh = serde_json::to_value(&*p).unwrap_or_else(|_| json!({}));
                    merge_unknown_json_fields(raw, &mut fresh);
                    *raw = fresh;
                    return self.persist_locked(&guard);
                }
            }
        }
        Err(SpkError::InvalidParam(format!("Preset {id} not found")))
    }

    pub fn toggle_favourite(&self, id: Uuid) -> Result<bool, SpkError> {
        let mut guard = self.inner.lock();
        for entry in &mut guard.entries {
            if let EditPresetEntry::Valid(ref mut p, ref mut raw) = entry {
                if p.id == id {
                    p.favourite_ms = if p.favourite_ms.is_some() {
                        None
                    } else {
                        Some(now_ms())
                    };
                    let mut fresh = serde_json::to_value(&*p).unwrap_or_else(|_| json!({}));
                    merge_unknown_json_fields(raw, &mut fresh);
                    if p.favourite_ms.is_none() {
                        if let Value::Object(ref mut m) = fresh {
                            m.remove("favouriteMs");
                        }
                    }
                    *raw = fresh;
                    let starred = p.favourite_ms.is_some();
                    self.persist_locked(&guard)?;
                    return Ok(starred);
                }
            }
        }
        Err(SpkError::InvalidParam(format!("Preset {id} not found")))
    }

    pub fn mark_used(&self, id: Uuid) -> Result<(), SpkError> {
        let mut guard = self.inner.lock();
        for entry in &mut guard.entries {
            if let EditPresetEntry::Valid(ref mut p, ref mut raw) = entry {
                if p.id == id {
                    p.last_used_ms = Some(now_ms());
                    let mut fresh = serde_json::to_value(&*p).unwrap_or_else(|_| json!({}));
                    merge_unknown_json_fields(raw, &mut fresh);
                    *raw = fresh;
                    return self.persist_locked(&guard);
                }
            }
        }
        Err(SpkError::InvalidParam(format!("Preset {id} not found")))
    }

    pub fn delete(&self, id: Uuid) -> Result<bool, SpkError> {
        let mut guard = self.inner.lock();
        let pos = guard
            .entries
            .iter()
            .position(|e| matches!(e, EditPresetEntry::Valid(p, _) if p.id == id));
        let Some(idx) = pos else {
            return Ok(false);
        };
        if let EditPresetEntry::Valid(p, raw) = guard.entries.remove(idx) {
            guard.deleted = Some((p, raw, idx));
        }
        self.persist_locked(&guard)?;
        Ok(true)
    }

    pub fn restore_deleted(&self) -> Result<Option<EditPreset>, SpkError> {
        let mut guard = self.inner.lock();
        let Some((p, raw, idx)) = guard.deleted.take() else {
            return Ok(None);
        };
        let insert_at = idx.min(guard.entries.len());
        guard
            .entries
            .insert(insert_at, EditPresetEntry::Valid(p.clone(), raw));
        self.persist_locked(&guard)?;
        Ok(Some(p))
    }

    fn name_taken(state: &EditPresetState, candidate: &str, except: Option<Uuid>) -> bool {
        let in_valid = state.entries.iter().any(|e| match e {
            EditPresetEntry::Valid(p, _) => {
                Some(p.id) != except && p.name.eq_ignore_ascii_case(candidate)
            }
            EditPresetEntry::Held(_) => false,
        });
        let in_held = state.held_info.iter().any(|h| {
            h.name
                .as_deref()
                .is_some_and(|n| n.eq_ignore_ascii_case(candidate))
        });
        in_valid || in_held
    }

    fn persist_locked(&self, state: &EditPresetState) -> Result<(), SpkError> {
        let Some(ref path) = self.path else {
            return Ok(());
        };
        let arr: Vec<Value> = state
            .entries
            .iter()
            .map(|e| match e {
                EditPresetEntry::Valid(_, raw) | EditPresetEntry::Held(raw) => raw.clone(),
            })
            .collect();
        let top = json!({
            "version": 1,
            "presets": arr,
        });
        let bytes = serde_json::to_vec_pretty(&top)
            .map_err(|e| SpkError::Storage(format!("Encode edit-presets: {e}")))?;
        atomic_write_bytes(path, &bytes)
    }
}

// ============================================================================
// 4. `.cube` 3D LUT Parser (`CubeParser`) & `"SPKLUT01"` `LutStore`
// ============================================================================

pub const MAX_CUBE_FILE_BYTES: u64 = 40 << 20; // 40 MiB

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum CubeLutRefusal {
    #[error("Not a 3D LUT")]
    NotThreeD,
    #[error("The table is incomplete: {rows} of {expected} rows")]
    Incomplete { rows: usize, expected: usize },
    #[error("The table has more rows than its size: {rows} for {expected}")]
    TooManyRows { rows: usize, expected: usize },
    #[error("Contains a value that is not a number")]
    NotANumber,
    #[error("Larger than 65 × 65 × 65")]
    TooLarge,
    #[error("Smaller than 2 × 2 × 2")]
    TooSmall,
    #[error("Row {0} does not hold three numbers")]
    BadRow(usize),
    #[error("The table's domain is empty")]
    EmptyDomain,
    #[error("The file is too large to be a LUT ({bytes} bytes)")]
    FileTooLarge { bytes: u64 },
    #[error("The file could not be read")]
    Unreadable,
    #[error("Already imported as “{name}”")]
    Duplicate { name: String },
}

impl From<CubeLutRefusal> for SpkError {
    fn from(err: CubeLutRefusal) -> Self {
        SpkError::InvalidParam(err.to_string())
    }
}

/// Hostile-input safe `.cube` 3D LUT parser (`CubeLUT.swift:203-368` 1:1 parity).
pub struct CubeParser;

impl CubeParser {
    pub fn parse_file(path: &Path, encoding: LutEncoding) -> Result<(CubeLutData, Option<String>), CubeLutRefusal> {
        let meta = std::fs::metadata(path).map_err(|_| CubeLutRefusal::Unreadable)?;
        if !meta.is_file() {
            return Err(CubeLutRefusal::Unreadable);
        }
        if meta.len() > MAX_CUBE_FILE_BYTES {
            return Err(CubeLutRefusal::FileTooLarge { bytes: meta.len() });
        }
        let bytes = std::fs::read(path).map_err(|_| CubeLutRefusal::Unreadable)?;
        Self::parse_bytes(&bytes, encoding)
    }

    pub fn parse_bytes(
        bytes: &[u8],
        encoding: LutEncoding,
    ) -> Result<(CubeLutData, Option<String>), CubeLutRefusal> {
        if (bytes.len() as u64) > MAX_CUBE_FILE_BYTES {
            return Err(CubeLutRefusal::FileTooLarge {
                bytes: bytes.len() as u64,
            });
        }
        if bytes.contains(&0) {
            return Err(CubeLutRefusal::NotThreeD);
        }
        let Ok(mut text) = std::str::from_utf8(bytes) else {
            return Err(CubeLutRefusal::NotThreeD);
        };
        if let Some(stripped) = text.strip_prefix('\u{FEFF}') {
            text = stripped;
        }

        let mut title: Option<String> = None;
        let mut size: u32 = 0;
        let mut expected_rows: usize = 0;
        let mut values: Vec<f32> = Vec::new();
        let mut rows: usize = 0;
        let mut domain_min = [0.0f32; 3];
        let mut domain_max = [1.0f32; 3];

        let is_cube_space = |c: u8| matches!(c, b' ' | b'\t' | 0x0B | 0x0C);
        let is_letter = |c: u8| c.is_ascii_alphabetic() || c == b'_';

        let raw_lines: Vec<&str> = text.split('\n').collect();
        for (line_idx, raw_line) in raw_lines.iter().enumerate() {
            let line_no_cr = raw_line.strip_suffix('\r').unwrap_or(raw_line);
            let before_comment = match line_no_cr.find('#') {
                Some(idx) => &line_no_cr[..idx],
                None => line_no_cr,
            };
            let trimmed = before_comment.trim_matches(|c: char| {
                c.is_ascii() && is_cube_space(c as u8)
            });
            if trimmed.is_empty() {
                continue;
            }

            let first_byte = trimmed.as_bytes()[0];
            if is_letter(first_byte) {
                let word_end = trimmed
                    .as_bytes()
                    .iter()
                    .position(|&b| is_cube_space(b))
                    .unwrap_or(trimmed.len());
                let keyword = &trimmed[..word_end];
                let rest = trimmed[word_end..].trim();

                match keyword {
                    "TITLE" => {
                        let clean_t = rest.trim_matches('"').trim();
                        if !clean_t.is_empty() {
                            title = Some(clean_t.to_owned());
                        }
                        continue;
                    }
                    "LUT_1D_SIZE" | "LUT_1D_INPUT_RANGE" => {
                        return Err(CubeLutRefusal::NotThreeD);
                    }
                    "LUT_3D_SIZE" => {
                        let nums = parse_line_numbers(rest, 1)?;
                        if size != 0 || rows != 0 || nums.len() != 1 || nums[0] != nums[0].round() {
                            return Err(CubeLutRefusal::NotThreeD);
                        }
                        if nums[0] < f64::from(CubeLutData::MIN_SIZE) {
                            return Err(CubeLutRefusal::TooSmall);
                        }
                        if nums[0] > f64::from(CubeLutData::MAX_SIZE) {
                            return Err(CubeLutRefusal::TooLarge);
                        }
                        size = nums[0] as u32;
                        expected_rows = (size as usize).pow(3);
                        values.reserve(expected_rows * 3);
                    }
                    "DOMAIN_MIN" | "DOMAIN_MAX" => {
                        let nums = parse_line_numbers(rest, 3)?;
                        if rows != 0 || nums.len() != 3 {
                            return Err(CubeLutRefusal::NotThreeD);
                        }
                        if !nums
                            .iter()
                            .all(|&v| v.is_finite() && (v as f32).is_finite())
                        {
                            return Err(CubeLutRefusal::NotANumber);
                        }
                        let triple = [nums[0] as f32, nums[1] as f32, nums[2] as f32];
                        if keyword == "DOMAIN_MIN" {
                            domain_min = triple;
                        } else {
                            domain_max = triple;
                        }
                    }
                    "LUT_3D_INPUT_RANGE" => {
                        let nums = parse_line_numbers(rest, 2)?;
                        if rows != 0 || nums.len() != 2 {
                            return Err(CubeLutRefusal::NotThreeD);
                        }
                        if !nums
                            .iter()
                            .all(|&v| v.is_finite() && (v as f32).is_finite())
                        {
                            return Err(CubeLutRefusal::NotANumber);
                        }
                        domain_min = [nums[0] as f32; 3];
                        domain_max = [nums[1] as f32; 3];
                    }
                    "nan" | "NaN" | "NAN" | "inf" | "Inf" | "INF" | "infinity" | "Infinity" => {
                        if size == 0 {
                            return Err(CubeLutRefusal::NotThreeD);
                        }
                        return Err(CubeLutRefusal::NotANumber);
                    }
                    _ => {
                        if rows > 0 {
                            return Err(CubeLutRefusal::NotANumber);
                        }
                        continue;
                    }
                }
                continue;
            }

            // Data row
            if size == 0 {
                return Err(CubeLutRefusal::NotThreeD);
            }
            let nums = parse_line_numbers(trimmed, 3)?;
            if nums.len() != 3 {
                return Err(CubeLutRefusal::BadRow(rows + 1));
            }
            if !nums
                .iter()
                .all(|&v| v.is_finite() && (v as f32).is_finite())
            {
                return Err(CubeLutRefusal::NotANumber);
            }
            rows += 1;
            if rows > expected_rows {
                // Count remaining data lines to report exact total row count.
                let mut extra = rows;
                for tail_raw in &raw_lines[(line_idx + 1)..] {
                    let t_nc = tail_raw.strip_suffix('\r').unwrap_or(tail_raw);
                    let t_bc = match t_nc.find('#') {
                        Some(idx) => &t_nc[..idx],
                        None => t_nc,
                    };
                    let t_tr = t_bc.trim();
                    if !t_tr.is_empty() && !is_letter(t_tr.as_bytes()[0]) {
                        extra += 1;
                    }
                }
                return Err(CubeLutRefusal::TooManyRows {
                    rows: extra,
                    expected: expected_rows,
                });
            }
            values.push(nums[0] as f32);
            values.push(nums[1] as f32);
            values.push(nums[2] as f32);
        }

        if size == 0 {
            return Err(CubeLutRefusal::NotThreeD);
        }
        if rows != expected_rows {
            return Err(CubeLutRefusal::Incomplete {
                rows,
                expected: expected_rows,
            });
        }
        for c in 0..3 {
            if !(domain_max[c] > domain_min[c]) {
                return Err(CubeLutRefusal::EmptyDomain);
            }
            if !(domain_max[c] - domain_min[c]).is_finite() {
                return Err(CubeLutRefusal::NotANumber);
            }
        }

        let lut = CubeLutData::new(size, domain_min, domain_max, encoding, values)
            .ok_or(CubeLutRefusal::NotANumber)?;
        Ok((lut, title))
    }

    /// Formats a [`CubeLutData`] back into standard `.cube` text (`CubeParser.text`).
    pub fn format_cube_text(lut: &CubeLutData, title: Option<&str>) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        if let Some(t) = title {
            let _ = writeln!(&mut out, "TITLE \"{t}\"");
        }
        let _ = writeln!(&mut out, "LUT_3D_SIZE {}", lut.size);
        if lut.domain_min != [0.0, 0.0, 0.0] || lut.domain_max != [1.0, 1.0, 1.0] {
            let _ = writeln!(
                &mut out,
                "DOMAIN_MIN {} {} {}",
                lut.domain_min[0], lut.domain_min[1], lut.domain_min[2]
            );
            let _ = writeln!(
                &mut out,
                "DOMAIN_MAX {} {} {}",
                lut.domain_max[0], lut.domain_max[1], lut.domain_max[2]
            );
        }
        for row in lut.values_rgb.chunks_exact(3) {
            let _ = writeln!(&mut out, "{} {} {}", row[0], row[1], row[2]);
        }
        out
    }

    /// CPU trilinear lookup matching `CubeLUT.lookup` (`CubeLUT.swift:180-199`).
    pub fn lookup_trilinear(lut: &CubeLutData, x: [f32; 3]) -> [f32; 3] {
        let n = lut.size as usize;
        let top = (lut.size - 1) as f32;
        let mut p = [0.0f32; 3];
        for c in 0..3 {
            let k = x[c].clamp(lut.domain_min[c], lut.domain_max[c]);
            p[c] = ((k - lut.domain_min[c]) / (lut.domain_max[c] - lut.domain_min[c]) * top)
                .clamp(0.0, top);
        }
        let i0 = [
            p[0].floor().min(top - 1.0) as usize,
            p[1].floor().min(top - 1.0) as usize,
            p[2].floor().min(top - 1.0) as usize,
        ];
        let f = [
            p[0] - (i0[0] as f32),
            p[1] - (i0[1] as f32),
            p[2] - (i0[2] as f32),
        ];
        let at = |r: usize, g: usize, b: usize| -> [f32; 3] {
            let idx = 3 * (r + n * (g + n * b));
            [
                lut.values_rgb[idx],
                lut.values_rgb[idx + 1],
                lut.values_rgb[idx + 2],
            ]
        };
        let mix = |a: [f32; 3], b: [f32; 3], t: f32| -> [f32; 3] {
            [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
            ]
        };
        let x00 = mix(at(i0[0], i0[1], i0[2]), at(i0[0] + 1, i0[1], i0[2]), f[0]);
        let x10 = mix(
            at(i0[0], i0[1] + 1, i0[2]),
            at(i0[0] + 1, i0[1] + 1, i0[2]),
            f[0],
        );
        let x01 = mix(
            at(i0[0], i0[1], i0[2] + 1),
            at(i0[0] + 1, i0[1], i0[2] + 1),
            f[0],
        );
        let x11 = mix(
            at(i0[0], i0[1] + 1, i0[2] + 1),
            at(i0[0] + 1, i0[1] + 1, i0[2] + 1),
            f[0],
        );
        mix(mix(x00, x10, f[1]), mix(x01, x11, f[1]), f[2])
    }

    /// Evaluates LUT preserving out-of-domain residual `o = lookup(k) + (x - k)` mixed by `intensity_pct` (`0..=100`).
    pub fn apply_with_residual(
        lut: &CubeLutData,
        x: [f32; 3],
        intensity_pct: f32,
    ) -> [f32; 3] {
        let t = (intensity_pct / 100.0).clamp(0.0, 1.0);
        let k = [
            x[0].clamp(lut.domain_min[0], lut.domain_max[0]),
            x[1].clamp(lut.domain_min[1], lut.domain_max[1]),
            x[2].clamp(lut.domain_min[2], lut.domain_max[2]),
        ];
        let looked = Self::lookup_trilinear(lut, k);
        let with_res = [
            looked[0] + (x[0] - k[0]),
            looked[1] + (x[1] - k[1]),
            looked[2] + (x[2] - k[2]),
        ];
        [
            x[0] + (with_res[0] - x[0]) * t,
            x[1] + (with_res[1] - x[1]) * t,
            x[2] + (with_res[2] - x[2]) * t,
        ]
    }
}

fn parse_line_numbers(s: &str, want: usize) -> Result<Vec<f64>, CubeLutRefusal> {
    let mut out = Vec::with_capacity(want + 1);
    for tok in s.split(|c: char| matches!(c, ' ' | '\t' | '\x0B' | '\x0C')) {
        if tok.is_empty() {
            continue;
        }
        if tok.len() > 64 {
            return Err(CubeLutRefusal::NotANumber);
        }
        let v: f64 = tok.parse().map_err(|_| CubeLutRefusal::NotANumber)?;
        if !v.is_finite() {
            return Err(CubeLutRefusal::NotANumber);
        }
        out.push(v);
        if out.len() > want {
            break;
        }
    }
    Ok(out)
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LutAsset {
    pub id: String,
    pub name: String,
    pub size: u32,
    pub encoding: LutEncoding,
    pub imported_ms: i64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LutImportOutcome {
    Added(LutAsset),
    Restored(LutAsset),
    Refused(CubeLutRefusal),
}

/// Content-addressed managed `.spklut` store (`LUTStore.swift` / `<root>/LUTs/index.json` + `<32-hex>.spklut`).
#[derive(Debug)]
pub struct LutStore {
    folder: PathBuf,
    inner: Mutex<LutStoreState>,
}

#[derive(Debug)]
struct LutStoreState {
    assets: Vec<LutAsset>,
    present_ids: HashSet<String>,
    writable: bool,
}

impl LutStore {
    pub fn default_folder_in(root: &Path) -> PathBuf {
        root.join("LUTs")
    }

    pub fn new(folder: impl Into<PathBuf>) -> Self {
        let folder = folder.into();
        let mut state = LutStoreState {
            assets: Vec::new(),
            present_ids: HashSet::new(),
            writable: true,
        };
        Self::load_from_disk(&folder, &mut state);
        Self {
            folder,
            inner: Mutex::new(state),
        }
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn spklut_path(&self, id: &str) -> PathBuf {
        self.folder.join(format!("{id}.spklut"))
    }

    fn index_path(folder: &Path) -> PathBuf {
        folder.join("index.json")
    }

    fn load_from_disk(folder: &Path, state: &mut LutStoreState) {
        let idx_path = Self::index_path(folder);
        if !idx_path.exists() {
            return;
        }
        let Ok(bytes) = std::fs::read(&idx_path) else {
            state.writable = false;
            return;
        };
        let Ok(Value::Object(mut top)) = serde_json::from_slice::<Value>(&bytes) else {
            let aside = folder.join(format!("index.damaged-{}.json", now_ms()));
            if std::fs::rename(&idx_path, aside).is_err() {
                state.writable = false;
            }
            return;
        };
        let ver = top.get("version").and_then(Value::as_i64).unwrap_or(0);
        if ver > 1 {
            state.writable = false;
            return;
        }
        let Some(Value::Array(list)) = top.remove("luts") else {
            return;
        };
        let mut seen = HashSet::new();
        for item in list {
            if let Ok(asset) = serde_json::from_value::<LutAsset>(item) {
                if asset.id.len() == 32
                    && asset.id.chars().all(|c| c.is_ascii_hexdigit())
                    && (CubeLutData::MIN_SIZE..=CubeLutData::MAX_SIZE).contains(&asset.size)
                    && !asset.name.is_empty()
                    && seen.insert(asset.id.clone())
                {
                    let spk_path = folder.join(format!("{}.spklut", asset.id));
                    if let Ok(raw) = std::fs::read(&spk_path) {
                        if CubeLutData::from_spklut_bytes(&raw, asset.encoding, Some(&asset.id))
                            .is_some()
                        {
                            state.present_ids.insert(asset.id.clone());
                        }
                    }
                    state.assets.push(asset);
                }
            }
        }
    }

    pub fn list_assets(&self) -> Vec<LutAsset> {
        let mut list = self.inner.lock().assets.clone();
        list.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        list
    }

    pub fn is_present(&self, id: &str) -> bool {
        self.inner.lock().present_ids.contains(id)
    }

    pub fn import_cube_file(&self, path: &Path, encoding: LutEncoding) -> LutImportOutcome {
        let file_name = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("LUT.cube")
            .to_owned();
        let default_stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("LUT");

        match CubeParser::parse_file(path, encoding) {
            Err(refusal) => LutImportOutcome::Refused(refusal),
            Ok((lut, _title)) => self.commit_imported_lut(lut, default_stem, Some(file_name)),
        }
    }

    pub fn import_cube_bytes(
        &self,
        bytes: &[u8],
        display_name: &str,
        encoding: LutEncoding,
    ) -> LutImportOutcome {
        match CubeParser::parse_bytes(bytes, encoding) {
            Err(refusal) => LutImportOutcome::Refused(refusal),
            Ok((lut, title)) => {
                let chosen = if display_name.trim().is_empty() {
                    title.as_deref().unwrap_or("LUT")
                } else {
                    display_name.trim()
                };
                self.commit_imported_lut(lut, chosen, None)
            }
        }
    }

    fn commit_imported_lut(
        &self,
        lut: CubeLutData,
        name_raw: &str,
        file_name: Option<String>,
    ) -> LutImportOutcome {
        let mut guard = self.inner.lock();
        if !guard.writable {
            return LutImportOutcome::Refused(CubeLutRefusal::Unreadable);
        }
        if let Some(existing) = guard.assets.iter().find(|a| a.id == lut.id).cloned() {
            if guard.present_ids.contains(&lut.id) {
                return LutImportOutcome::Refused(CubeLutRefusal::Duplicate {
                    name: existing.name,
                });
            }
            // Self-heal missing `.spklut` table on disk!
            let spklut_bytes = lut.to_spklut_bytes();
            if atomic_write_bytes(&self.spklut_path(&lut.id), &spklut_bytes).is_err() {
                return LutImportOutcome::Refused(CubeLutRefusal::Unreadable);
            }
            guard.present_ids.insert(lut.id.clone());
            return LutImportOutcome::Restored(existing);
        }

        let spklut_bytes = lut.to_spklut_bytes();
        if atomic_write_bytes(&self.spklut_path(&lut.id), &spklut_bytes).is_err() {
            return LutImportOutcome::Refused(CubeLutRefusal::Unreadable);
        }

        let clean_name: String = name_raw.trim().chars().take(80).collect();
        let asset = LutAsset {
            id: lut.id.clone(),
            name: if clean_name.is_empty() {
                "LUT".to_owned()
            } else {
                clean_name
            },
            size: lut.size,
            encoding: lut.encoding,
            imported_ms: now_ms(),
            file: file_name,
        };
        guard.present_ids.insert(asset.id.clone());
        guard.assets.push(asset.clone());
        let _ = self.persist_index_locked(&guard);
        LutImportOutcome::Added(asset)
    }

    /// Reads and SHA-256-verifies `<id>.spklut` from disk (`CubeLutData::from_spklut_bytes`).
    pub fn load_lut_data(&self, id: &str) -> Option<CubeLutData> {
        let asset = {
            let guard = self.inner.lock();
            guard.assets.iter().find(|a| a.id == id)?.clone()
        };
        let bytes = std::fs::read(self.spklut_path(id)).ok()?;
        CubeLutData::from_spklut_bytes(&bytes, asset.encoding, Some(&asset.id))
    }

    pub fn rename(&self, id: &str, new_name: &str) -> Result<bool, SpkError> {
        let clean: String = new_name.trim().chars().take(80).collect();
        if clean.is_empty() {
            return Ok(false);
        }
        let mut guard = self.inner.lock();
        let Some(asset) = guard.assets.iter_mut().find(|a| a.id == id) else {
            return Ok(false);
        };
        asset.name = clean;
        self.persist_index_locked(&guard)?;
        Ok(true)
    }

    pub fn set_encoding(&self, id: &str, encoding: LutEncoding) -> Result<bool, SpkError> {
        let mut guard = self.inner.lock();
        let Some(asset) = guard.assets.iter_mut().find(|a| a.id == id) else {
            return Ok(false);
        };
        asset.encoding = encoding;
        self.persist_index_locked(&guard)?;
        Ok(true)
    }

    pub fn remove(&self, id: &str, export_in_progress: bool) -> Result<bool, SpkError> {
        if export_in_progress {
            return Err(SpkError::InvalidParam(
                "Cannot remove a managed LUT while an export batch is running.".to_owned(),
            ));
        }
        let mut guard = self.inner.lock();
        let before = guard.assets.len();
        guard.assets.retain(|a| a.id != id);
        if guard.assets.len() == before {
            return Ok(false);
        }
        guard.present_ids.remove(id);
        let _ = std::fs::remove_file(self.spklut_path(id));
        self.persist_index_locked(&guard)?;
        Ok(true)
    }

    pub fn bytes_on_disk(&self) -> u64 {
        let Ok(rd) = std::fs::read_dir(&self.folder) else {
            return 0;
        };
        rd.flatten()
            .filter_map(|e| e.metadata().ok())
            .filter(|m| m.is_file())
            .map(|m| m.len())
            .sum()
    }

    fn persist_index_locked(&self, state: &LutStoreState) -> Result<(), SpkError> {
        let top = json!({
            "version": 1,
            "luts": state.assets,
        });
        let bytes = serde_json::to_vec_pretty(&top)
            .map_err(|e| SpkError::Storage(format!("Encode LUT index.json: {e}")))?;
        atomic_write_bytes(&Self::index_path(&self.folder), &bytes)
    }
}

// ============================================================================
// 5. Transparent PNG `WatermarkStore` (`WatermarkStore.swift` / `Watermarks/`)
// ============================================================================

pub const PNG_SIGNATURE: [u8; 8] = [0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A];
pub const WATERMARK_MAX_LONG_SIDE: u32 = 8192;
pub const WATERMARK_MAX_BYTES: usize = 50 * 1_048_576; // 50 MiB
pub const WATERMARK_THUMBNAIL_SIDE: u32 = 256;
pub const WATERMARK_BITMAP_CACHE_BUDGET: usize = 96 * 1_048_576; // 96 MiB

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatermarkMark {
    pub id: Uuid,
    pub name: String,
    pub added_ms: i64,
    pub w: u32,
    pub h: u32,
    pub sha256: String,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum WatermarkRefusal {
    #[error("Only a PNG with a transparent background.")]
    NotPng,
    #[error("Only a PNG with a transparent background.")]
    Unreadable,
    #[error("Only a PNG with a transparent background.\nThis image has no transparent area.")]
    NoAlphaChannel,
    #[error("Only a PNG with a transparent background.\nThis image has no transparent area.")]
    AllOpaque,
    #[error("Watermark exceeds maximum allowed dimensions or 50 MB size ({long_side} px, {bytes} bytes).")]
    TooLarge { long_side: u32, bytes: usize },
    #[error("The picture could not be read.")]
    CouldNotRead,
    #[error("The watermark could not be saved.")]
    CouldNotKeep,
}

impl From<WatermarkRefusal> for SpkError {
    fn from(err: WatermarkRefusal) -> Self {
        SpkError::InvalidParam(err.to_string())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WatermarkAdded {
    New(WatermarkMark),
    Existing(WatermarkMark),
}

impl WatermarkAdded {
    pub fn mark(&self) -> &WatermarkMark {
        match self {
            Self::New(m) | Self::Existing(m) => m,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct BitmapCacheKey {
    id: Uuid,
    sha256: String,
    width: u32,
}

/// Persistent transparent PNG watermark library (`Watermarks/<uuid>.png` + bare JSON array `index.json`).
#[derive(Debug)]
pub struct WatermarkStore {
    folder: PathBuf,
    caches_folder: PathBuf,
    inner: Mutex<WatermarkState>,
}

#[derive(Debug)]
struct WatermarkState {
    marks: Vec<WatermarkMark>,
    bitmap_cache: HashMap<BitmapCacheKey, RgbaImage>,
    bitmap_lru: VecDeque<BitmapCacheKey>,
    bitmap_bytes: usize,
}

impl WatermarkStore {
    pub fn default_folder_in(root: &Path) -> PathBuf {
        root.join("Watermarks")
    }

    pub fn new(folder: impl Into<PathBuf>, caches_folder: impl Into<PathBuf>) -> Self {
        let folder = folder.into();
        let caches_folder = caches_folder.into();
        let mut store = Self {
            folder,
            caches_folder,
            inner: Mutex::new(WatermarkState {
                marks: Vec::new(),
                bitmap_cache: HashMap::new(),
                bitmap_lru: VecDeque::new(),
                bitmap_bytes: 0,
            }),
        };
        store.reload();
        store
    }

    pub fn folder(&self) -> &Path {
        &self.folder
    }

    pub fn file_path(&self, id: Uuid) -> PathBuf {
        self.folder.join(format!("{id}.png"))
    }

    pub fn thumbnail_path(&self, id: Uuid) -> PathBuf {
        self.caches_folder.join(format!("{id}.png"))
    }

    fn index_path(&self) -> PathBuf {
        self.folder.join("index.json")
    }

    pub fn reload(&mut self) {
        let mut guard = self.inner.lock();
        let idx_path = self.index_path();
        let mut list: Vec<WatermarkMark> = Vec::new();
        let mut rewrite = false;

        if let Ok(bytes) = std::fs::read(&idx_path) {
            if let Ok(parsed) = serde_json::from_slice::<Vec<WatermarkMark>>(&bytes) {
                list = parsed;
            } else {
                rewrite = true;
            }
        }

        let mut seen = HashSet::new();
        let before = list.len();
        list.retain(|m| self.file_path(m.id).is_file() && seen.insert(m.id));
        if list.len() != before {
            rewrite = true;
        }

        // Recover any orphaned `<uuid>.png` files missing from `index.json`!
        if let Ok(rd) = std::fs::read_dir(&self.folder) {
            let mut orphans = Vec::new();
            for entry in rd.flatten() {
                let p = entry.path();
                if p.extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("png"))
                {
                    if let Some(id) = p
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .and_then(|s| Uuid::parse_str(s).ok())
                    {
                        if !seen.contains(&id) {
                            orphans.push((id, p));
                        }
                    }
                }
            }
            orphans.sort_by_key(|(id, _)| *id);
            for (id, p) in orphans {
                if let Ok(data) = std::fs::read(&p) {
                    if let Ok((w, h)) = image::image_dimensions(&p) {
                        let next_num = list.len() + 1;
                        list.push(WatermarkMark {
                            id,
                            name: format!("Watermark {next_num}"),
                            added_ms: now_ms(),
                            w,
                            h,
                            sha256: sha256_hex(&data),
                        });
                        rewrite = true;
                    }
                }
            }
        }

        Self::sort_marks(&mut list);
        guard.marks = list;
        if rewrite {
            let _ = self.save_index_locked(&guard);
        }
    }

    fn sort_marks(list: &mut [WatermarkMark]) {
        list.sort_by(|a, b| {
            b.added_ms
                .cmp(&a.added_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    pub fn list(&self) -> Vec<WatermarkMark> {
        self.inner.lock().marks.clone()
    }

    pub fn available_id_strings(&self) -> HashSet<String> {
        self.inner
            .lock()
            .marks
            .iter()
            .map(|m| m.id.to_string())
            .collect()
    }

    pub fn validate_png_bytes(data: &[u8]) -> Result<DynamicImage, WatermarkRefusal> {
        if data.len() < 8 || data[..8] != PNG_SIGNATURE {
            return Err(WatermarkRefusal::NotPng);
        }
        if data.len() > WATERMARK_MAX_BYTES {
            let (w, h) = image::load_from_memory_with_format(data, ImageFormat::Png)
                .map(|img| img.dimensions())
                .unwrap_or((0, 0));
            return Err(WatermarkRefusal::TooLarge {
                long_side: w.max(h),
                bytes: data.len(),
            });
        }
        let img = image::load_from_memory_with_format(data, ImageFormat::Png)
            .map_err(|_| WatermarkRefusal::Unreadable)?;
        let has_alpha_channel = img.color().has_alpha() || png_has_trns_chunk(data);
        if !has_alpha_channel {
            return Err(WatermarkRefusal::NoAlphaChannel);
        }
        let rgba = img.to_rgba8();
        if !rgba.pixels().any(|px| px[3] < 255) {
            return Err(WatermarkRefusal::AllOpaque);
        }
        let (w, h) = img.dimensions();
        let long_side = w.max(h);
        if long_side > WATERMARK_MAX_LONG_SIDE {
            return Err(WatermarkRefusal::TooLarge {
                long_side,
                bytes: data.len(),
            });
        }
        Ok(img)
    }

    pub fn add_file(&self, path: &Path) -> Result<WatermarkAdded, WatermarkRefusal> {
        let meta = std::fs::metadata(path).map_err(|_| WatermarkRefusal::CouldNotRead)?;
        if meta.len() as usize > WATERMARK_MAX_BYTES {
            let mut f = std::fs::File::open(path).map_err(|_| WatermarkRefusal::CouldNotRead)?;
            let mut head = [0u8; 8];
            use std::io::Read;
            if f.read_exact(&mut head).is_err() || head != PNG_SIGNATURE {
                return Err(WatermarkRefusal::NotPng);
            }
            return Err(WatermarkRefusal::TooLarge {
                long_side: 0,
                bytes: meta.len() as usize,
            });
        }
        let bytes = std::fs::read(path).map_err(|_| WatermarkRefusal::CouldNotRead)?;
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        self.add_bytes(&bytes, Some(stem))
    }

    pub fn add_bytes(
        &self,
        data: &[u8],
        name: Option<&str>,
    ) -> Result<WatermarkAdded, WatermarkRefusal> {
        let hash = sha256_hex(data);
        {
            let guard = self.inner.lock();
            if let Some(same) = guard.marks.iter().find(|m| m.sha256 == hash).cloned() {
                return Ok(WatermarkAdded::Existing(same));
            }
        }
        let decoded = Self::validate_png_bytes(data)?;
        let (w, h) = decoded.dimensions();
        let id = Uuid::new_v4();
        let dst = self.file_path(id);
        atomic_write_bytes(&dst, data).map_err(|_| WatermarkRefusal::CouldNotKeep)?;

        // Write <= 256 px thumbnail PNG in caches folder.
        let long = w.max(h);
        let thumb_img = if long > WATERMARK_THUMBNAIL_SIDE {
            decoded.resize(
                WATERMARK_THUMBNAIL_SIDE,
                WATERMARK_THUMBNAIL_SIDE,
                FilterType::Lanczos3,
            )
        } else {
            decoded
        };
        let thumb_path = self.thumbnail_path(id);
        if let Some(parent) = thumb_path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let _ = thumb_img.save_with_format(&thumb_path, ImageFormat::Png);

        let mut guard = self.inner.lock();
        if let Some(same) = guard.marks.iter().find(|m| m.sha256 == hash).cloned() {
            let _ = std::fs::remove_file(&dst);
            let _ = std::fs::remove_file(&thumb_path);
            return Ok(WatermarkAdded::Existing(same));
        }

        let trimmed = name.unwrap_or("").trim();
        let mark_name = if trimmed.is_empty() {
            format!("Watermark {}", guard.marks.len() + 1)
        } else {
            trimmed.to_owned()
        };
        let mark = WatermarkMark {
            id,
            name: mark_name,
            added_ms: now_ms(),
            w,
            h,
            sha256: hash,
        };
        guard.marks.push(mark.clone());
        Self::sort_marks(&mut guard.marks);
        if self.save_index_locked(&guard).is_err() {
            guard.marks.retain(|m| m.id != id);
            let _ = std::fs::remove_file(&dst);
            let _ = std::fs::remove_file(&thumb_path);
            return Err(WatermarkRefusal::CouldNotKeep);
        }
        Ok(WatermarkAdded::New(mark))
    }

    pub fn rename(&self, id: Uuid, new_name: &str) -> Result<bool, SpkError> {
        let trimmed = new_name.trim();
        if trimmed.is_empty() {
            return Ok(false);
        }
        let mut guard = self.inner.lock();
        let Some(m) = guard.marks.iter_mut().find(|m| m.id == id) else {
            return Ok(false);
        };
        m.name = trimmed.to_owned();
        self.save_index_locked(&guard)?;
        Ok(true)
    }

    pub fn delete(&self, id: Uuid) -> Result<bool, SpkError> {
        let mut guard = self.inner.lock();
        let before = guard.marks.len();
        guard.marks.retain(|m| m.id != id);
        if guard.marks.len() == before {
            return Ok(false);
        }
        let keys_to_drop: Vec<BitmapCacheKey> = guard
            .bitmap_cache
            .keys()
            .filter(|k| k.id == id)
            .cloned()
            .collect();
        for k in keys_to_drop {
            if let Some(img) = guard.bitmap_cache.remove(&k) {
                guard.bitmap_bytes = guard.bitmap_bytes.saturating_sub(img.as_raw().len());
            }
            guard.bitmap_lru.retain(|x| x != &k);
        }
        let _ = std::fs::remove_file(self.file_path(id));
        let _ = std::fs::remove_file(self.thumbnail_path(id));
        self.save_index_locked(&guard)?;
        Ok(true)
    }

    /// Decodes a watermark PNG into premultiplied sRGB8 RGBA resampled to `target_width` (Lanczos3),
    /// cached inside the 96 MiB LRU bitmap shelf (`WatermarkStore.bitmap`).
    pub fn bitmap_premultiplied_rgba8(&self, id: Uuid, target_width: Option<u32>) -> Option<RgbaImage> {
        let mark = {
            let guard = self.inner.lock();
            guard.marks.iter().find(|m| m.id == id)?.clone()
        };
        let w = target_width.unwrap_or(mark.w).max(1);
        let key = BitmapCacheKey {
            id,
            sha256: mark.sha256.clone(),
            width: w,
        };
        {
            let mut guard = self.inner.lock();
            if let Some(hit) = guard.bitmap_cache.get(&key).cloned() {
                guard.bitmap_lru.retain(|x| x != &key);
                guard.bitmap_lru.push_back(key);
                return Some(hit);
            }
        }

        let data = std::fs::read(self.file_path(id)).ok()?;
        let decoded = image::load_from_memory_with_format(&data, ImageFormat::Png).ok()?;
        let resized = if w == decoded.width() {
            decoded.to_rgba8()
        } else {
            let h = ((f64::from(decoded.height()) * f64::from(w)) / f64::from(decoded.width()))
                .round()
                .max(1.0) as u32;
            image::imageops::resize(&decoded.to_rgba8(), w, h, FilterType::Lanczos3)
        };
        let mut premul = resized;
        for px in premul.pixels_mut() {
            let a = u16::from(px[3]);
            px[0] = ((u16::from(px[0]) * a + 127) / 255) as u8;
            px[1] = ((u16::from(px[1]) * a + 127) / 255) as u8;
            px[2] = ((u16::from(px[2]) * a + 127) / 255) as u8;
        }

        let mut guard = self.inner.lock();
        let added_bytes = premul.as_raw().len();
        guard.bitmap_cache.insert(key.clone(), premul.clone());
        guard.bitmap_lru.push_back(key);
        guard.bitmap_bytes += added_bytes;
        while guard.bitmap_bytes > WATERMARK_BITMAP_CACHE_BUDGET && guard.bitmap_lru.len() > 1 {
            if let Some(oldest) = guard.bitmap_lru.pop_front() {
                if let Some(evicted) = guard.bitmap_cache.remove(&oldest) {
                    guard.bitmap_bytes = guard.bitmap_bytes.saturating_sub(evicted.as_raw().len());
                }
            }
        }
        Some(premul)
    }

    fn save_index_locked(&self, state: &WatermarkState) -> Result<(), SpkError> {
        // Bare JSON array (`WatermarkStore.swift:5`)!
        let bytes = serde_json::to_vec_pretty(&state.marks)
            .map_err(|e| SpkError::Storage(format!("Encode Watermarks/index.json: {e}")))?;
        atomic_write_bytes(&self.index_path(), &bytes)
    }
}

fn png_has_trns_chunk(data: &[u8]) -> bool {
    let mut i = 8usize;
    while i + 8 <= data.len() {
        let len = u32::from_be_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]) as usize;
        let kind = &data[i + 4..i + 8];
        if kind == b"tRNS" {
            return true;
        }
        if kind == b"IDAT" || kind == b"IEND" {
            return false;
        }
        i = i.saturating_add(12 + len);
    }
    false
}

fn sha256_hex(data: &[u8]) -> String {
    let digest = Sha256::digest(data);
    let mut s = String::with_capacity(64);
    for &b in &digest[..] {
        use std::fmt::Write;
        let _ = write!(&mut s, "{b:02x}");
    }
    s
}

fn merge_unknown_json_fields(old: &Value, new: &mut Value) {
    if let (Value::Object(old_map), Value::Object(new_map)) = (old, new) {
        for (k, old_v) in old_map {
            match new_map.get_mut(k) {
                None => {
                    new_map.insert(k.clone(), old_v.clone());
                }
                Some(new_v) => merge_unknown_json_fields(old_v, new_v),
            }
        }
    }
}

pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), SpkError> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp_name = format!(
        ".{}.partial-{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("file"),
        Uuid::new_v4()
    );
    let tmp_path = path.with_file_name(tmp_name);
    std::fs::write(&tmp_path, bytes)?;
    if path.exists() {
        let _ = std::fs::remove_file(path);
    }
    std::fs::rename(&tmp_path, path)?;
    Ok(())
}

fn now_ms() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}
