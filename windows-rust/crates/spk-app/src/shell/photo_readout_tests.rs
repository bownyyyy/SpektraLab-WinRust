use super::*;
use std::sync::Arc;

fn temp() -> PathBuf {
    let root = std::env::temp_dir().join(format!("spk-source-readout-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir_all(&root).unwrap();
    root
}
fn real(s: &mut SpektraLabShell, path: &Path, id: &str) {
    let mut r = s.demo_specs[0].record.clone();
    r.id = id.into();
    r.source_id = "test-originals".into();
    r.path = path.to_str().unwrap().into();
    r.file_name = path.file_name().unwrap().to_str().unwrap().into();
    r.offline = false;
    s.records = vec![r];
    s.primary_photo_idx = 0;
    s.frame_dirty = true;
}
fn settle(s: &mut SpektraLabShell, ctx: &egui::Context) {
    let until = Instant::now() + Duration::from_secs(15);
    loop {
        s.poll_source_info(ctx);
        if s.source_info.running.is_none() && s.source_info.facts.is_some() {
            return;
        }
        assert!(Instant::now() < until, "metadata failed to finish");
        std::thread::sleep(Duration::from_millis(5));
    }
}
fn painted_text(
    s: &mut SpektraLabShell,
    ctx: &egui::Context,
    gpu: Option<&egui_wgpu::RenderState>,
) -> Vec<String> {
    let input = egui::RawInput {
        screen_rect: Some(egui::Rect::from_min_size(
            egui::Pos2::ZERO,
            egui::vec2(1600.0, 1000.0),
        )),
        ..Default::default()
    };
    let mut rendered = ctx.run_ui(input, |ui| s.render_studio_ui(ui, gpu));
    rendered.textures_delta.clear();
    rendered
        .shapes
        .into_iter()
        .filter_map(|shape| match shape.shape {
            egui::Shape::Text(t) if shape.clip_rect.contains(t.pos + t.galley.size() * 0.5) => {
                Some(t.galley.job.text.clone())
            }
            _ => None,
        })
        .collect()
}

#[test]
fn record_identity_not_row_number_and_never_claim_preview_as_native() {
    let dir = temp();
    let ctx = egui::Context::default();
    let mut s = SpektraLabShell::bootstrap().unwrap();
    let demo_id = s.records[0].id.clone();
    let original = s.selected_photo_readout();
    s.records.swap(0, 1);
    let moved = s.records.iter().position(|r| r.id == demo_id).unwrap();
    s.primary_photo_idx = moved;
    assert_eq!(s.selected_photo_readout().strip, original.strip);
    assert_eq!(s.selected_photo_readout().size, original.size);
    let demo = painted_text(&mut s, &ctx, None);
    assert!(demo.contains(&original.strip), "demo EXIF not painted");
    let path = dir.join("untagged.png");
    image::RgbImage::new(123, 47).save(&path).unwrap();
    real(&mut s, &path, &demo_id);
    assert!(s.selected_photo_readout().strip.is_empty());
    settle(&mut s, &ctx);
    let got = s.selected_photo_readout();
    assert_eq!((got.size, got.iso, got.raw), (Some([123, 47]), None, false));
    assert!(got.strip.is_empty() && got.shutter.is_empty() && got.aperture.is_empty());
    let untagged = painted_text(&mut s, &ctx, None);
    assert!(untagged.iter().any(|t| t == "untagged.png"));
    assert!(!untagged.contains(&original.strip), "demo EXIF leaked into real photo");
    let (w, h, stem) = s.active_photo_dimensions_and_stem();
    assert_eq!((w, h, stem.as_str()), (123, 47, "untagged"));
    let bad = dir.join("broken.RW2");
    std::fs::write(&bad, b"not a camera file").unwrap();
    real(&mut s, &bad, "corrupt");
    settle(&mut s, &ctx);
    let v = s.selected_photo_readout();
    assert_eq!((v.size, v.iso), (None, None));
    assert!(v.strip.is_empty() && !v.raw);
    let missing = dir.join("missing.RW2");
    real(&mut s, &missing, "missing");
    settle(&mut s, &ctx);
    assert_eq!(s.selected_photo_readout().size, None);
    s.records.clear();
    assert_eq!(s.active_photo_dimensions_and_stem(), (0, 0, String::new()));
    assert!(s.selected_photo_readout().strip.is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
fn removed_reordered_replaced_or_offline_row_cannot_publish_old_facts() {
    let dir = temp();
    let ctx = egui::Context::default();
    let mut s = SpektraLabShell::bootstrap().unwrap();
    let a = dir.join("a.png");
    let b = dir.join("b.png");
    image::RgbImage::new(33, 31).save(&a).unwrap();
    image::RgbImage::new(120, 11).save(&b).unwrap();
    real(&mut s, &a, "reused");
    let akey = s.selected_source_key().unwrap();
    // Deterministically hold a worker reply while the selected row and its file change.
    let (tx, rx) = mpsc::channel();
    s.source_info.running = Some(rx);
    s.source_info.active = Some(akey.clone());
    real(&mut s, &b, "reused");
    s.poll_source_info(&ctx);
    assert!(s.selected_photo_readout().size.is_none());
    tx.send((akey, Original::read(&a, None))).unwrap();
    settle(&mut s, &ctx);
    assert_eq!(s.selected_photo_readout().size, Some([120, 11]));
    s.publish_source_geometry(Some(DecodedGeometry {
        path: a.clone(),
        stamp: stamp(&a).unwrap(),
        size: [1, 2],
        raw: true,
    }));
    assert_eq!(s.selected_photo_readout().size, Some([120, 11]));
    let before = stamp(&b).unwrap();
    s.publish_source_geometry(Some(DecodedGeometry {
        path: b.clone(),
        stamp: before,
        size: [120, 11],
        raw: false,
    }));
    image::RgbImage::new(257, 41).save(&b).unwrap();
    assert_ne!(stamp(&b), Some(before));
    s.source_info.checked = None;
    settle(&mut s, &ctx);
    assert_eq!(s.selected_photo_readout().size, Some([257, 41]));
    s.records[0].offline = true;
    assert_eq!(s.selected_photo_readout().size, None);
    s.records.clear();
    s.poll_source_info(&ctx);
    assert!(s.source_info.facts.is_none());
    std::fs::remove_dir_all(dir).unwrap();
}
#[test]
#[ignore = "local verified CC0 Panasonic RW2s + actual GPU viewport required"]
fn public_raw_darkroom_bindings_follow_selected_original() {
    use spk_contracts::gpu_types::{
        default_instance_descriptor, preferred_backends, select_best_adapter,
    };
    use spk_io::SpkRawIoService;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/raw-camera-geometry");
    let work = temp();
    let ctx = egui::Context::default();
    let mut s = SpektraLabShell::bootstrap_production_in(work.join("settings"), false).unwrap();
    let io = Arc::new(
        SpkRawIoService::new()
            .unwrap()
            .with_proxy_cache_dir(work.join("proxy")),
    );
    s.io = io.clone();
    s.concrete_io = Some(io);
    let gfx = preferred_backends();
    let instance = wgpu::Instance::new(default_instance_descriptor(gfx));
    let available_adapters = pollster::block_on(instance.enumerate_adapters(gfx));
    let adapter = select_best_adapter(&available_adapters).unwrap().clone();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: adapter.limits(),
        ..Default::default()
    }))
    .unwrap();
    let target_format = wgpu::TextureFormat::Bgra8Unorm;
    let renderer = Arc::new(egui::epaint::mutex::RwLock::new(egui_wgpu::Renderer::new(
        &device,
        target_format,
        Default::default(),
    )));
    let rs = egui_wgpu::RenderState {
        instance,
        available_adapters,
        adapter,
        device,
        queue,
        target_format,
        renderer,
    };
    s.settings_ui.preview_long_edge_px = 800;
    s.settings_ui.prefer_system_wic_raw = false;
    let mut previous_strip: Option<String> = None;
    for (name, hash, size, iso, shutter) in [
        (
            "3217",
            "d14e7823411f247ae3b95df30e68c7cc32f7e1d54b2e10396f406ed985579686",
            [5184, 2920],
            200,
            "1/60 s",
        ),
        (
            "3219",
            "cfb015a89d7af92306328868e6d87ac7974c427612608016821dfb336e8e3faa",
            [5184, 3888],
            200,
            "1/60 s",
        ),
        (
            "4096",
            "350f4ad0839383b3e7bcb0feb2dda827fc81e97ab59917df2a1d824bb979234d",
            [6000, 4000],
            640,
            "1/20 s",
        ),
    ] {
        let path = root.join(format!("{name}.RW2")).canonicalize().unwrap();
        let hashout = std::process::Command::new("certutil")
            .args(["-hashfile"])
            .arg(&path)
            .arg("SHA256")
            .output()
            .unwrap();
        assert!(
            hashout.status.success() && String::from_utf8_lossy(&hashout.stdout).contains(hash)
        );
        real(&mut s, &path, name);
        s.edits_by_id
            .entry(name.to_owned())
            .or_default()
            .film_simulation_enabled = false;
        assert!(s.selected_photo_readout().size.is_none());
        let until = Instant::now() + Duration::from_secs(90);
        loop {
            // Same async submit, completion filtering, texture binding and metadata polling used by render_studio_ui.
            s.pump_async_viewport_canvas(&ctx, Some(&rs));
            s.poll_source_info(&ctx);
            if s.selected_photo_readout().size.is_some() {
                break;
            }
            assert!(
                Instant::now() < until,
                "real viewport / metadata did not settle: {name}"
            );
            std::thread::sleep(Duration::from_millis(15));
        }
        let info = s.selected_photo_readout();
        assert_eq!(
            (info.size, info.iso, info.raw),
            (Some(size), Some(iso), true)
        );
        assert_eq!(info.shutter, shutter);
        assert_eq!(info.aperture, "f/8");
        assert!(
            info.strip.contains(shutter)
                && info.strip.contains("f/8")
                && info.strip.contains(&format!("ISO {iso}"))
        );
        let painted = painted_text(&mut s, &ctx, Some(&rs));
        assert!(painted.contains(&info.strip), "RAW EXIF not painted: {name}");
        assert!(painted.iter().any(|t| t == &format!("{name}.RW2")));
        assert!(painted.contains(&format!("ISO {iso}")), "histogram ISO not painted: {name}");
        if let Some(previous) = previous_strip.replace(info.strip.clone()) {
            if previous != info.strip {
                assert!(!painted.contains(&previous), "previous photo EXIF painted on {name}");
            }
        }
        println!("{name}: {:?} | {}", info.size, info.strip);
        let (w, h, stem) = s.active_photo_dimensions_and_stem();
        assert_eq!((w, h, stem.as_str()), (size[0], size[1], name));
        assert!(
            s.evaluated
                .as_ref()
                .unwrap()
                .width
                .max(s.evaluated.as_ref().unwrap().height)
                < size[0]
        );
    }
    drop(s);
    drop(rs);
    std::fs::remove_dir_all(work).unwrap();
}
