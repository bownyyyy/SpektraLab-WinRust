//! `spk-contracts` — Shared contracts, 140-field wire schema, domain models, stock catalog,
//! `"SPKR"` v1 constants reader, dynamic BCP-47 live i18n, studio theme palette, and zero-copy `wgpu`
//! service traits for `SpektraLab` 2.5.0 on Windows 11.

pub mod blob;
pub mod catalog;
pub mod gpu_types;
pub mod i18n;
pub mod identity;
pub mod model;
pub mod theme;
pub mod traits;
pub mod wire;

use std::path::{Path, PathBuf};

/// Unified error type returned across `SpektraLab` service traits and asset loaders.
#[derive(Debug, thiserror::Error)]
pub enum SpkError {
    #[error("GPU error: {0}")]
    Gpu(String),
    #[error("Asset error: {0}")]
    Asset(String),
    #[error("Invalid parameter: {0}")]
    InvalidParam(String),
    #[error("I/O error: {0}")]
    Io(String),
    #[error("Storage error: {0}")]
    Storage(String),
    #[error("Render cancelled")]
    Cancelled,
    #[error("{0}")]
    Other(String),
}

impl From<std::io::Error> for SpkError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err.to_string())
    }
}

/// Resolves paths to `assets/spektralab/` and untouched upstream `src/spektrafilm/data/`
/// in both workspace dev/test builds and portable packaged Windows distributions.
#[derive(Clone, Debug)]
pub struct AssetLocator {
    root: PathBuf,
}

impl AssetLocator {
    /// Discovers the repository or portable distribution root containing `assets/spektralab`.
    pub fn discover() -> Result<Self, SpkError> {
        if let Ok(env_root) = std::env::var("SPEKTRALAB_WINRUST_ROOT").or_else(|_| std::env::var("SPEKTRALAB_ROOT")) {
            let p = PathBuf::from(env_root);
            if p.join("assets").join("spektralab").is_dir() {
                return Ok(Self { root: p });
            }
        }
        let manifest_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf);
        if let Some(p) = manifest_root {
            if p.join("assets").join("spektralab").is_dir() {
                return Ok(Self { root: p });
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                for candidate in [exe_dir.to_path_buf(), exe_dir.join(".."), exe_dir.join("../..")] {
                    if candidate.join("assets").join("spektralab").is_dir() {
                        return Ok(Self { root: candidate });
                    }
                }
            }
        }
        Err(SpkError::Asset(
            "Could not locate assets/spektralab directory".to_owned(),
        ))
    }

    pub fn from_root(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    pub fn root(&self) -> &Path {
        &self.root
    }

    pub fn spektralab_assets_dir(&self) -> PathBuf {
        self.root.join("assets").join("spektralab")
    }

    pub fn upstream_data_dir(&self) -> PathBuf {
        self.root.join("src").join("spektrafilm").join("data")
    }

    pub fn upstream_baselines_dir(&self) -> PathBuf {
        self.root.join("tests").join("baselines")
    }

    /// Resolves a stock profile JSON path across extended product profiles (`assets/spektralab/profiles`)
    /// and untouched upstream open profiles (`src/spektrafilm/data/profiles`).
    pub fn resolve_stock_profile_json(&self, stock_id: &str) -> Option<PathBuf> {
        let ext = self
            .spektralab_assets_dir()
            .join("profiles")
            .join(format!("{stock_id}.json"));
        if ext.is_file() {
            return Some(ext);
        }
        let upstream = self
            .upstream_data_dir()
            .join("profiles")
            .join(format!("{stock_id}.json"));
        if upstream.is_file() {
            return Some(upstream);
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use std::io::Read;

    use super::*;
    use crate::blob::{half_to_f64, SpkrBlob};
    use crate::catalog::{load_supporters, OverscanCatalog, StockCatalog};
    use crate::gpu_types::InvalidationKind;
    use crate::i18n::{I18nStore, Language};
    use crate::model::{
        agent_tools, validate_agent_call, AdjustLayout, AdjustTool, ClipboardGroup,
        ColourBalanceZone, ConvexQuad, CubeLutData, Curve5x256, CurveMode, CurvePoint,
        DecodeSettings, ExportColour, ExportFormat, ExportRecipe, FrameEdit, Layer2Params,
        LutEncoding, MaskMadeOn, ParametricCurve, PrintLayout, PrintPaper, PrintPlacement,
        PrintRecipe, PrintSheetPlan, RawExposureTreatment, ToneViewMode,
        MASK_LAYERS_NOT_COPIED_NOTE, SPKLUT_MAGIC,
    };
    use crate::wire::{
        classify_wire_delta, compute_wire_delta, default_wire_payload, parse_scene_curve_csv,
        transport_schema_json, validate_wire_delta, WIRE_SCHEMA_FIELDS,
    };

    #[test]
    fn verify_stock_catalog_130_entries_and_pairing_rules() {
        let loc = AssetLocator::discover().expect("discover assets");
        let cat = StockCatalog::load_from_file(&loc.spektralab_assets_dir().join("StockCatalog.json"))
            .expect("load StockCatalog.json");

        assert_eq!(cat.all().len(), 130, "expected 130 total stocks");
        assert_eq!(cat.filming_stocks().count(), 121, "expected 121 filming stocks");
        assert_eq!(cat.printing_stocks().count(), 9, "expected 9 printing stocks");

        // Every single stock in StockCatalog.json must resolve to a profile JSON on disk
        // (either in assets/spektralab/profiles or untouched src/spektrafilm/data/profiles).
        for stock in cat.all() {
            assert!(
                loc.resolve_stock_profile_json(&stock.id).is_some(),
                "missing profile JSON on disk for stock '{}'",
                stock.id
            );
        }

        // Pairing rules: slide is scanned (never printed), B&W -> silver paper, colour -> colour paper.
        assert_eq!(
            cat.why_not_printed("fujifilm_velvia_50", "kodak_portra_endura"),
            Some("This film is a slide: it is scanned, not printed.")
        );
        assert_eq!(cat.default_print_for_film("fujifilm_velvia_50"), None);
        assert!(cat
            .why_not_printed("ilford_hp5_plus_400", "kodak_portra_endura")
            .is_some());
        assert_eq!(
            cat.why_not_printed("ilford_hp5_plus_400", "ilford_multigrade_iv_rc"),
            None
        );
        assert_eq!(
            cat.why_not_printed("kodak_portra_400", "kodak_portra_endura"),
            None
        );
    }

    #[test]
    fn verify_overscan_supporters_and_darkroom_json_assets() {
        let loc = AssetLocator::discover().expect("discover assets");
        let assets = loc.spektralab_assets_dir();

        let overscan = OverscanCatalog::load_from_file(&assets.join("overscan_formats.json"))
            .expect("load overscan_formats.json");
        assert_eq!(overscan.formats.len(), 16, "expected 16 overscan formats");
        let cine_count = overscan.formats.iter().filter(|f| f.cine.is_some()).count();
        assert_eq!(cine_count, 5, "expected 5 cine overscan formats");
        assert!(overscan.get("135").is_some());

        let supporters = load_supporters(&assets.join("Supporters.json")).expect("Supporters.json");
        assert!(!supporters.is_empty());

        for extra_json in [
            "print_luts.json",
            "neutral_print_filters_colour.json",
            "neutral_print_filters_product.json",
            "paper_grades.json",
            "luts/minilab/index.json",
        ] {
            let p = assets.join(extra_json);
            let txt = std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("read {extra_json}: {e}"));
            let val: serde_json::Value =
                serde_json::from_str(&txt).unwrap_or_else(|e| panic!("parse {extra_json}: {e}"));
            assert!(val.is_object() || val.is_array());
        }
    }

    #[test]
    fn verify_spkr_constants_blob_zst_and_compressed_luts() {
        let loc = AssetLocator::discover().expect("discover assets");
        let assets = loc.spektralab_assets_dir();

        let blob = SpkrBlob::open_file(&assets.join("spektralab_constants.bin.zst"))
            .expect("decompress & parse spektralab_constants.bin.zst");
        assert_eq!(blob.entry_count(), 71, "expected 71 SPKR v1 constant entries");

        let (wl, wl_dims, wl_ndim) = blob
            .get_f64("spectral/wavelengths")
            .expect("spectral/wavelengths");
        assert_eq!(wl_ndim, 1);
        assert_eq!(wl_dims[0], 81);
        assert_eq!(wl.len(), 81);

        let (irr, dims, ndim) = blob
            .get_f32("hanatos/spectra_lut")
            .expect("hanatos/spectra_lut table");
        assert_eq!(ndim, 3);
        assert_eq!(&dims[..3], &[192, 192, 81]);
        assert_eq!(irr.len(), 192 * 192 * 81);

        assert!(blob.find("filters/kg3").is_some());
        assert!(blob.find("filters/lens_canon").is_some());

        let print_lut_entries = blob
            .entries()
            .iter()
            .filter(|e| e.name.starts_with("print_lut/"))
            .count();
        assert_eq!(print_lut_entries, 8, "expected 8 baked 33^3 print LUTs");
        let print_axes_entries = blob
            .entries()
            .iter()
            .filter(|e| e.name.starts_with("print_lut_axes/"))
            .count();
        assert_eq!(print_axes_entries, 8, "expected 8 baked 3x33 print LUT axes");

        // Verify pure-Rust ruzstd decompression of DI .cube.zst and minilab .lut3d.zst
        for rel in [
            "luts/di/DIView-Cineon-to-ProPhoto.cube.zst",
            "luts/minilab/kodak_portra_400__kodak_portra_endura.lut3d.zst",
            "luts/minilab/kodak_portra_400__kodak_portra_endura_pp.lut3d.zst",
        ] {
            let bytes = std::fs::read(assets.join(rel)).expect(rel);
            let mut cursor = std::io::Cursor::new(&bytes);
            let mut dec = ruzstd::decoding::StreamingDecoder::new(&mut cursor).expect("zstd init");
            let mut raw = Vec::new();
            dec.read_to_end(&mut raw).expect("zstd decode");
            assert!(raw.len() > 100_000, "{rel} decompressed unexpectedly small");
        }

        // Verify IEEE-754 half_to_f64 edge cases
        assert_eq!(half_to_f64(0x0000), 0.0);
        assert_eq!(half_to_f64(0x3C00), 1.0);
        assert_eq!(half_to_f64(0xBC00), -1.0);
        assert!((half_to_f64(0x0001) - 5.9604644775390625e-8).abs() < 1e-15);
    }

    #[test]
    fn verify_all_four_i18n_bundles_and_live_switching() {
        let loc = AssetLocator::discover().expect("discover assets");
        let store = I18nStore::load_from_dir(
            &loc.spektralab_assets_dir().join("i18n"),
            Language::English,
        )
        .expect("load 4 i18n JSON bundles");

        let en_count = store.key_count(Language::English);
        assert!(
            en_count > 1999,
            "expected consolidated studio dictionary > 1999 keys, got {en_count}"
        );
        for lang in Language::ALL {
            assert_eq!(
                store.key_count(lang),
                en_count,
                "expected exact key-count parity ({en_count}) in {}",
                lang.code()
            );
            let audit = store.audit_locale(lang.code());
            assert_eq!(audit.total_reference_keys, en_count);
            assert_eq!(audit.translated_keys, en_count);
            assert!(
                audit.missing_keys.is_empty(),
                "unexpected missing keys in {}: {:?}",
                lang.code(),
                &audit.missing_keys[..audit.missing_keys.len().min(5)]
            );
            assert!(
                audit.extra_keys.is_empty(),
                "unexpected extra keys in {}: {:?}",
                lang.code(),
                &audit.extra_keys[..audit.extra_keys.len().min(5)]
            );
            assert!((audit.coverage_pct - 100.0).abs() < 1e-4);
        }

        store.set_language(Language::SimplifiedChinese);
        assert_eq!(store.language(), Language::SimplifiedChinese);
        let zh_export = store.tr("Export");
        assert!(!zh_export.is_empty());

        store.set_language(Language::Japanese);
        assert_eq!(store.language(), Language::Japanese);
        let formatted = store.tr_fmt("%1$@ · %2$@", &["Portra 400", "Endura"]);
        assert_eq!(formatted, "Portra 400 · Endura");
    }

    #[test]
    fn verify_140_wire_fields_and_invalidation_matrix() {
        assert_eq!(WIRE_SCHEMA_FIELDS.len(), 140);
        let live_count = WIRE_SCHEMA_FIELDS.iter().filter(|f| f.live_mutable).count();
        assert_eq!(live_count, 8, "expected exact 8 live_mutable fields");

        let schema = transport_schema_json();
        assert_eq!(schema["fields"].as_array().unwrap().len(), 140);

        let open_payload = default_wire_payload(true);
        assert_eq!(open_payload.get("product_defaults"), Some(&serde_json::json!(true)));
        validate_wire_delta(&open_payload, true).expect("valid product_defaults open payload");

        // Live-mutable delta -> LiveMutableReprint
        let mut next = open_payload.clone();
        next.insert("print_exposure".into(), serde_json::json!(1.25));
        let delta_live = compute_wire_delta(&open_payload, &next);
        validate_wire_delta(&delta_live, false).expect("valid live delta");
        assert_eq!(classify_wire_delta(&delta_live), InvalidationKind::LiveMutableReprint);

        // preview_long_edge alone -> DropLiveTierOnly
        let mut next_edge = open_payload.clone();
        next_edge.insert("preview_long_edge".into(), serde_json::json!(2560));
        let delta_edge = compute_wire_delta(&open_payload, &next_edge);
        assert_eq!(classify_wire_delta(&delta_edge), InvalidationKind::DropLiveTierOnly);

        // Non-live print field -> ReprintOnly
        let mut next_print = open_payload.clone();
        next_print.insert("glare_amount".into(), serde_json::json!(2.0));
        let delta_print = compute_wire_delta(&open_payload, &next_print);
        assert_eq!(classify_wire_delta(&delta_print), InvalidationKind::ReprintOnly);

        // Shoot field -> ShootFullRebuild
        let mut next_shoot = open_payload.clone();
        next_shoot.insert("exposure_compensation_ev".into(), serde_json::json!(0.7));
        let delta_shoot = compute_wire_delta(&open_payload, &next_shoot);
        assert_eq!(classify_wire_delta(&delta_shoot), InvalidationKind::ShootFullRebuild);

        // Scene curve CSV validation
        assert!(parse_scene_curve_csv("").unwrap().is_empty());
        assert_eq!(parse_scene_curve_csv("0,1,0,1,0,1,0,1,0,1").unwrap().len(), 10);
        assert!(parse_scene_curve_csv("0,0.5,1").is_err());
    }

    #[test]
    fn verify_models_print_layout_recipes_curves_clipboard_and_agent_tools() {
        // 13 PrintPaper cases (no 12x18) + 3 built-in PrintRecipes
        assert_eq!(PrintPaper::ALL.len(), 13);
        assert_eq!(PrintRecipe::built_in().len(), 3);

        let plan = PrintSheetPlan::make(
            &PrintLayout {
                paper: PrintPaper::A4,
                placement: PrintPlacement::Fit,
                ..PrintLayout::default()
            },
            6000,
            4000,
            200.0,
        );
        assert!(plan.refusal.is_none());
        assert!(plan.landscape, "Auto orientation turns A4 landscape for 6000x4000");
        assert_eq!(plan.sheet_width_px, 3508);
        assert_eq!(plan.sheet_height_px, 2480);

        // 5 built-in ExportRecipes with exact fixed UUIDs
        let recipes = ExportRecipe::built_in();
        assert_eq!(recipes.len(), 5);
        assert_eq!(recipes[0].built_name(), "JPEG · sRGB");
        assert_eq!(recipes[3].built_name(), "TIFF 16-bit · ProPhoto");
        assert!(!recipes[3].may_band());
        let prophoto_jpeg = ExportRecipe {
            format: ExportFormat::JPEG,
            colour: ExportColour::ProPhoto,
            ..ExportRecipe::default()
        };
        assert!(prophoto_jpeg.may_band());

        // Curve5x256 identity & composition + Layer2Params white/black point scale
        let mut curve = Curve5x256::default();
        let lut = curve.bake_table();
        assert!((lut[0][0] - 0.0).abs() < 1e-6);
        assert!((lut[0][255] - 1.0).abs() < 1e-6);
        curve.point[0].points = vec![
            CurvePoint { x: 0.1, y: 0.2 },
            CurvePoint { x: 0.9, y: 0.8 },
        ];
        let lut_moved = curve.bake_table();
        assert!((lut_moved[0][0] - 0.2).abs() < 1e-5, "endpoint moved in X clamps flat");
        assert!((lut_moved[0][255] - 0.8).abs() < 1e-5);

        let l2 = Layer2Params {
            whites: 50.0,
            blacks: -50.0,
            ..Layer2Params::default()
        };
        assert!((l2.shader_white_point() - 0.50).abs() < 1e-6);
        assert!((l2.shader_black_point() - 0.50).abs() < 1e-6);

        // ConvexQuad inside test (including mirrored winding)
        let quad = ConvexQuad {
            corners: [[0.2, 0.2], [0.8, 0.2], [0.8, 0.8], [0.2, 0.8]],
        };
        assert!(quad.contains(0.5, 0.5));
        assert!(!quad.contains(0.1, 0.5));
        let flipped_quad = ConvexQuad {
            corners: [[0.8, 0.2], [0.2, 0.2], [0.2, 0.8], [0.8, 0.8]],
        };
        assert!(flipped_quad.contains(0.5, 0.5));

        // ClipboardGroup offered (19) & default_selection (14)
        assert_eq!(ClipboardGroup::OFFERED.len(), 19);
        assert_eq!(ClipboardGroup::default_selection().len(), 14);
        assert_eq!(MASK_LAYERS_NOT_COPIED_NOTE, "Mask layers are not copied.");

        // 16 AgentTools & strict validator with exit code 2 on refusal
        let tools = agent_tools();
        assert_eq!(tools.len(), 16);
        assert_eq!(tools.iter().filter(|t| t.touches_frames).count(), 2);

        assert!(validate_agent_call("list_sources", None).is_ok());
        let ok_dev = validate_agent_call(
            "set_develop",
            Some(&serde_json::json!({ "image": "img-1", "film_exposure_ev": 1.5 })),
        );
        assert!(ok_dev.is_ok());

        let bad_tool = validate_agent_call("unknown_tool", None).unwrap_err();
        assert_eq!(bad_tool.exit_code(), 2);

        let bad_range = validate_agent_call(
            "set_develop",
            Some(&serde_json::json!({ "image": "img-1", "film_exposure_ev": 12.0 })),
        )
        .unwrap_err();
        assert_eq!(bad_range.exit_code(), 2);
    }

    #[test]
    fn verify_source_diff_parity_contracts() {
        // 1. Layer2Params WB gain & enabled flag
        let l2 = Layer2Params {
            temperature: 100.0,
            tint: -50.0,
            ..Layer2Params::default()
        };
        assert!(l2.enabled);
        let wb = l2.wb_gain();
        assert!((wb[0] - 1.18).abs() < 1e-6);
        assert!((wb[1] - 1.06).abs() < 1e-6);
        assert!((wb[2] - 0.82).abs() < 1e-6);

        // 2. CurveMath.swift 9-point ParametricCurve & non-decreasing monotonicity
        let pc = ParametricCurve {
            shadows: -100.0,
            darks: 100.0,
            lights: -100.0,
            highlights: 100.0,
            splits: [25.0, 50.0, 75.0],
        };
        let nine = pc.to_point_curve();
        assert_eq!(nine.points.len(), 9);
        assert!((nine.points[0].x - 0.0).abs() < 1e-6 && (nine.points[0].y - 0.0).abs() < 1e-6);
        assert!((nine.points[8].x - 1.0).abs() < 1e-6 && (nine.points[8].y - 1.0).abs() < 1e-6);
        for w in nine.points.windows(2) {
            assert!(w[1].y >= w[0].y, "9-point parametric curve must stay non-decreasing");
        }
        let mut prev = 0.0f32;
        for i in 0..=255 {
            let y = pc.eval((i as f32) / 255.0);
            assert!(y + 1e-5 >= prev, "monotone cubic eval folded at {i}");
            prev = y;
        }

        // 3. ColourWheels (4 zones), ToneViewMode (2 cases), CurveMode, AdjustTool (12) & AdjustLayout
        let mut l2_wheels = Layer2Params::default();
        assert!(l2_wheels.wheels.is_neutral());
        l2_wheels.wheels.zone_mut(ColourBalanceZone::Shadows).saturation = 12.0;
        assert!(!l2_wheels.wheels.is_neutral());
        assert_eq!(ToneViewMode::default(), ToneViewMode::HighlightsShadows);
        assert_eq!(CurveMode::default(), CurveMode::Point);
        assert_eq!(AdjustTool::DEFAULT_ORDER.len(), 12);
        let custom_order = AdjustTool::order_from(&[AdjustTool::Lut, AdjustTool::Curve, AdjustTool::Lut]);
        assert_eq!(custom_order.len(), 12);
        assert_eq!(custom_order[0], AdjustTool::Lut);
        assert_eq!(custom_order[1], AdjustTool::Curve);
        let layout = AdjustLayout::default();
        assert_eq!(layout.order.len(), 12);
        assert!(!layout.presets_open);

        // 4. Dual crop (crop + print_crop), set_applies_film, MaskMadeOn, DecodeSettings defaults
        let mut fe = FrameEdit::default();
        fe.film_edge.active = true;
        fe.date_back.active = true;
        fe.print_crop.crop_w = 0.8;
        assert!(fe.applies_film());
        fe.set_applies_film(false);
        assert!(!fe.applies_film());
        assert!(!fe.film_edge.active);
        assert!(!fe.date_back.active);
        fe.set_applies_film(true);
        assert!(fe.applies_film());
        assert!(fe.film_edge.active);
        assert!(fe.date_back.active);

        let dec = DecodeSettings::default();
        assert_eq!(dec.raw_exposure_treatment, RawExposureTreatment::SourceReferencePlusOne);
        assert!((dec.raw_exposure_treatment.ev_offset() - 1.0).abs() < 1e-6);
        assert!(!dec.lens_correction);
        assert!(dec.hide_distorted_areas);
        assert!(dec.chromatic_aberration_enabled);
        assert!((dec.distortion_amount - 100.0).abs() < 1e-6);
        assert!((dec.vignette_amount - 0.0).abs() < 1e-6);

        let made = MaskMadeOn::new(true, "sony-fe-35");
        assert!(made.matches(true, "sony-fe-35"));
        assert!(!made.matches(true, "other-lens"));
        assert!(!made.matches(false, "sony-fe-35"));

        // 5. CubeLutData "SPKLUT01" binary container & 32-hex SHA-256 identity
        let lut = CubeLutData::identity(17, LutEncoding::SRgb).expect("identity 17^3 LUT");
        assert_eq!(lut.id.len(), 32);
        let bytes = lut.to_spklut_bytes();
        assert_eq!(&bytes[..8], &SPKLUT_MAGIC);
        assert_eq!(bytes.len(), 40 + 17 * 17 * 17 * 12);
        let roundtrip =
            CubeLutData::from_spklut_bytes(&bytes, LutEncoding::SRgb, Some(&lut.id))
                .expect("read back .spklut");
        assert_eq!(roundtrip, lut);
        assert!(
            CubeLutData::from_spklut_bytes(&bytes, LutEncoding::SRgb, Some("00000000000000000000000000000000"))
                .is_none()
        );
    }
}
