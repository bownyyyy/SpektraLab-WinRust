//! Only a verified CC0 reference RAW and a new catalog under target/; no installed catalog or camera.
use spk_app::SpektraLabShell;
use spk_contracts::model::{CropState, ExportFormat, ExportRecipe, ExportSize};
use spk_io::{ExifMetadata, SpkRawIoService};
use spk_storage::catalog_db::ImportMode;
use std::{
    path::{Path, PathBuf},
    sync::Arc,
};
fn open(p: &Path) -> SpektraLabShell {
    let mut s = SpektraLabShell::bootstrap_production_in(p.join("state"), false).unwrap();
    let io = Arc::new(
        SpkRawIoService::new()
            .unwrap()
            .with_proxy_cache_dir(p.join("proxy")),
    );
    s.io = io.clone();
    s.concrete_io = Some(io);
    s
}
fn output(s: &mut SpektraLabShell, dir: &Path, label: &str) -> PathBuf {
    let i = s.primary_photo_idx;
    let photo = s.records[i].path.clone();
    let e = s.active_edit();
    let rec = ExportRecipe {
        format: ExportFormat::JPEG,
        size: if label.ends_with("-native") {
            ExportSize::Full
        } else {
            ExportSize::LongEdge(648)
        },
        quality: 100,
        ..Default::default()
    };
    let path = s
        .gpu_session
        .export_full_on_gpu(
            &photo,
            label,
            &[],
            1,
            1,
            &e,
            &rec,
            None,
            &dir.join(label),
            false,
            s.engine.as_ref(),
            s.io.as_ref(),
            s.grading.as_ref(),
            s.concrete_io.as_deref(),
            Some(&s.overscan_catalog),
        )
        .unwrap()
        .written_path;
    let exif = ExifMetadata::read_from_path(&path);
    println!(
        "{label}: {:?} EXIF {:?} ISO {:?} orientation {}",
        image::image_dimensions(&path),
        exif.camera_model,
        exif.iso,
        exif.orientation
    );
    assert_eq!(exif.camera_model.as_deref(), Some("DC-G9"));
    assert_eq!(exif.iso, Some(200));
    assert_eq!(exif.orientation, 1);
    path
}
fn project_error(
    full: &image::RgbImage,
    part: &image::RgbImage,
    x0: f64,
    y0: f64,
    w: f64,
    h: f64,
) -> f64 {
    let (mut count, mut sum) = (0, 0f64);
    for y in 2..part.height() - 2 {
        for x in (2..part.width() - 2).step_by(4) {
            let u = (x as f64 + 0.5) / part.width() as f64;
            let v = (y as f64 + 0.5) / part.height() as f64;
            let sx = ((x0 + w * u) * full.width() as f64).floor() as u32;
            let sy = ((y0 + h * v) * full.height() as f64).floor() as u32;
            for c in 0..3 {
                sum += (f64::from(part[(x, y)][c])
                    - f64::from(full[(sx.min(full.width() - 1), sy.min(full.height() - 1))][c]))
                .abs();
                count += 1;
            }
        }
    }
    sum / count as f64
}
#[test]
#[ignore = "verified public RW2 + native GPU required"]
fn camera_inset_then_offcenter_crop_undo_reopen_export() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/raw-camera-geometry");
    let original = root.join("3217.RW2").canonicalize().unwrap();
    use std::process::Command;
    let hash = || {
        let o = Command::new("certutil")
            .args(["-hashfile"])
            .arg(&original)
            .arg("SHA256")
            .output()
            .unwrap();
        assert!(o.status.success());
        assert!(String::from_utf8_lossy(&o.stdout)
            .contains("d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686"));
    };
    hash();
    let tmp = root.join(format!("workflow-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&tmp).unwrap();
    println!("new scratch {}", tmp.display());
    {
        let s = open(&tmp);
        let store = s.concrete_storage.as_ref().unwrap();
        let catalog = store.create_catalog("Public RAW", &tmp).unwrap();
        let report = store
            .import_into_source(
                &catalog.id,
                std::slice::from_ref(&original),
                Some(ImportMode::Reference),
                true,
            )
            .unwrap();
        assert_eq!(report.0.added, 1);
    }
    let mut s = open(&tmp);
    assert_eq!(s.records.len(), 1);
    let id = s.active_image_id();
    // Isolate geometry (no film look or grain); this same setting is held fixed across every export.
    s.edits_by_id.get_mut(&id).unwrap().film_simulation_enabled = false;
    s.record_history_step("Fixture neutral film", "Develop");
    let neutral = s.active_edit().print_crop;
    assert_eq!(
        (
            neutral.crop_x,
            neutral.crop_y,
            neutral.crop_w,
            neutral.crop_h
        ),
        (0., 0., 1., 1.)
    );
    let whole = output(&mut s, &tmp, "uncropped");
    assert_eq!(image::image_dimensions(&whole).unwrap(), (648, 365));
    let whole_native = output(&mut s, &tmp, "uncropped-native");
    assert_eq!(image::image_dimensions(whole_native).unwrap(), (5184, 2920));
    let crop = CropState {
        crop_x: 0.51,
        crop_y: 0.125,
        crop_w: 0.4,
        crop_h: 0.5,
        ..neutral.clone()
    };
    s.edits_by_id.get_mut(&id).unwrap().print_crop = crop.clone();
    s.record_history_step("Off-center public fixture crop", "Crop");
    assert!(s.undo());
    assert_eq!(s.active_edit().print_crop, neutral);
    drop(s);
    let mut s = open(&tmp);
    assert_eq!(s.active_edit().print_crop, neutral);
    let undo = output(&mut s, &tmp, "undo-after-reopen");
    assert_eq!(
        image::open(&whole).unwrap().into_rgb8(),
        image::open(undo).unwrap().into_rgb8()
    );
    assert!(s.redo());
    assert_eq!(s.active_edit().print_crop, crop);
    drop(s);
    let mut s = open(&tmp);
    assert_eq!(s.active_edit().print_crop, crop);
    let cropped = output(&mut s, &tmp, "crop-after-reopen");
    assert_eq!(image::image_dimensions(&cropped).unwrap(), (648, 456));
    let crop_native = output(&mut s, &tmp, "crop-native");
    assert_eq!(image::image_dimensions(crop_native).unwrap(), (2074, 1460));
    let a = image::open(whole).unwrap().into_rgb8();
    let z = image::open(cropped).unwrap().into_rgb8();
    let target = project_error(&a, &z, 0.51, 0.125, 0.4, 0.5);
    let incorrect = project_error(&a, &z, 0.0, 0.125, 0.4, 0.5);
    println!("visual correspondence (8-bit avg abs difference): requested region {target:.3} / wrong left region {incorrect:.3}");
    assert!(
        target < incorrect * 0.7,
        "off-center view does not match real source region"
    );
    hash();
}
