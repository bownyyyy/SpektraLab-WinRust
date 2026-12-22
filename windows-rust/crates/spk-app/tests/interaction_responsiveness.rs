//! Regressions for work amplification, rather than timing thresholds that vary by machine.
use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape};
use spk_app::{
    shortcuts::StudioShortcutAction as Action, toolbar::SortField, SpektraLabShell, StudioMode,
};
use spk_contracts::model::ColourLabel;
use spk_storage::catalog_db::ImportMode;
use std::{
    collections::HashMap,
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("spk-ui-latency-{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn frame(
    s: &mut SpektraLabShell,
    ctx: &Context,
    gpu: Option<&egui_wgpu::RenderState>,
    events: Vec<Event>,
) -> Option<Pos2> {
    let input = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, egui::vec2(1440.0, 900.0))),
        events,
        ..Default::default()
    };
    let mut out = ctx.run_ui(input, |ui| s.render_studio_ui(ui, gpu));
    out.textures_delta.clear();
    out.shapes.iter().find_map(|s| {
        let Shape::Text(t) = &s.shape else {
            return None;
        };
        let mid = t.pos + t.galley.size() * 0.5;
        (t.galley.job.text == "Film Exposure" && s.clip_rect.contains(mid))
            .then(|| Pos2::new(t.pos.x + t.galley.size().x + 65.0, mid.y))
    })
}

fn settle_page(shell: &mut SpektraLabShell, ctx: &Context, n: usize) {
    let start = Instant::now();
    loop {
        frame(shell, ctx, None, vec![]);
        if shell.visible_record_indices().len() == n && shell.thumbnail_handles.len() == n {
            break;
        }
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "catalog didn't settle"
        );
        std::thread::sleep(Duration::from_millis(3));
    }
}

#[test]
fn metadata_reorders_and_filters_without_redeveloping_unchanged_pixels() {
    let fixture = Fixture::new();
    let mut s =
        SpektraLabShell::bootstrap_production_in(fixture.0.join("isolated"), false).unwrap();
    let store = s.concrete_storage.as_ref().unwrap().clone();
    let source = store.create_catalog("perf", &fixture.0).unwrap().id;
    let paths: Vec<_> = (0..4)
        .map(|i| fixture.0.join(format!("photo-{i}.bmp")))
        .collect();
    for (i, p) in paths.iter().enumerate() {
        image::RgbImage::from_pixel(24, 16, image::Rgb([12, 38 + i as u8, 91]))
            .save(p)
            .unwrap();
    }
    store
        .import_into_source(&source, &paths, Some(ImportMode::Reference), false)
        .unwrap();
    s.sort_field = SortField::Rating;
    s.sort_ascending = true;
    s.sync_from_storage_if_populated();
    s.mode = StudioMode::Library;
    let ctx = Context::default();
    spk_app::configure_windows_fonts(&ctx);
    settle_page(&mut s, &ctx, 4);
    let id = s.active_image_id();
    assert_eq!(s.primary_photo_idx, 0);
    // Sentinel cannot be produced by this fixture. A new canvas evaluation replaces it.
    const SENTINEL: u32 = 3_000_001;
    s.evaluated.as_mut().unwrap().histogram_256x4[0] = SENTINEL;
    let warm: HashMap<_, _> = s
        .thumbnail_handles
        .iter()
        .map(|(k, h)| (k.clone(), (h.id(), s.thumbnail_rgba_cache[k].2.clone())))
        .collect();
    for action in [Action::SetRating(5), Action::SetColorRed] {
        s.apply_shortcut_actions(&ctx, &[action]);
        settle_page(&mut s, &ctx, 4);
        assert_eq!(s.active_image_id(), id);
        assert_eq!(s.primary_photo_idx, 3, "rating sort must still take effect");
        assert_eq!(s.evaluated.as_ref().unwrap().histogram_256x4[0], SENTINEL);
        for (k, (texture, pixels)) in &warm {
            assert_eq!(s.thumbnail_handles[k].id(), *texture);
            assert!(
                Arc::ptr_eq(&s.thumbnail_rgba_cache[k].2, pixels),
                "unnecessary CPU thumbnail develop"
            );
        }
    }
    assert_eq!(
        (s.records[3].rating, s.records[3].color_label),
        (5, ColourLabel::Red)
    );
    s.facet_filter.min_rating = 5;
    settle_page(&mut s, &ctx, 1);
    assert_eq!(s.active_image_id(), id);
    assert!(Arc::ptr_eq(&s.thumbnail_rgba_cache[&id].2, &warm[&id].1));
    assert_eq!(s.evaluated.as_ref().unwrap().histogram_256x4[0], SENTINEL);
    assert_eq!(
        s.thumbnail_rgba_cache.len(),
        1,
        "off-page images must be evicted"
    );

    let mut edit = s.active_edit();
    edit.exposure_compensation_ev += 1.25;
    store
        .save_frame_edit_for_source(&source, &id, &edit, "External edit", "Test")
        .unwrap();
    s.facet_filter.min_rating = 0;
    settle_page(&mut s, &ctx, 4);
    assert_eq!(s.active_edit(), edit);
    assert!(!Arc::ptr_eq(&s.thumbnail_rgba_cache[&id].2, &warm[&id].1));
    assert_ne!(s.evaluated.as_ref().unwrap().histogram_256x4[0], SENTINEL);

    // Same catalog ID/path, different original. Metadata-only reuse must not mask it.
    let old = s.thumbnail_rgba_cache[&id].2.clone();
    let file = &s.records[s.primary_photo_idx].path;
    image::RgbImage::from_pixel(48, 32, image::Rgb([220, 13, 4]))
        .save(file)
        .unwrap();
    s.apply_shortcut_actions(&ctx, &[Action::SetRating(4)]);
    settle_page(&mut s, &ctx, 4);
    assert!(*old != *s.thumbnail_rgba_cache[&id].2);
}

fn drag(
    s: &mut SpektraLabShell,
    ctx: &Context,
    gpu: Option<&egui_wgpu::RenderState>,
    browser: bool,
) {
    s.mode = StudioMode::Develop;
    s.i18n.set_locale_code("en");
    s.develop_ui.film_open = false;
    s.develop_ui.paper_open = false;
    s.develop_ui.enlarger_open = false;
    s.develop_ui.decode_open = true;
    s.layers_open = false;
    s.right_browser_open = browser;
    s.records.truncate(2);
    s.primary_photo_idx = 0;
    let mut track = None;
    let start = Instant::now();
    for _ in 0..3 {
        track = frame(s, ctx, gpu, vec![]);
    }
    while s.evaluated.is_none() || s.async_gpu_worker.is_busy() {
        assert!(start.elapsed() < Duration::from_secs(60), "no main preview");
        std::thread::sleep(Duration::from_millis(5));
        track = frame(s, ctx, gpu, vec![]);
    }
    let p = track.expect("visible Film Exposure slider");
    let button = |pos, pressed| Event::PointerButton {
        pos,
        button: PointerButton::Primary,
        pressed,
        modifiers: Modifiers::NONE,
    };
    let id = s.active_image_id();
    let before = s.thumbnail_rgba_cache[&id].2.clone();
    let initial = s.active_edit().exposure_compensation_ev;
    frame(s, ctx, gpu, vec![Event::PointerMoved(p), button(p, true)]);
    let mut end = p;
    let mut times = Vec::new();
    let mut changes = 0;
    for dx in [12.0, 18.0, 24.0, 30.0, 36.0, 42.0] {
        let last = s.active_edit().exposure_compensation_ev;
        end = Pos2::new(p.x + dx, p.y);
        let t = Instant::now();
        frame(s, ctx, gpu, vec![Event::PointerMoved(end)]);
        times.push(t.elapsed().as_secs_f64() * 1e3);
        changes += usize::from(s.active_edit().exposure_compensation_ev != last);
        assert!(
            Arc::ptr_eq(&before, &s.thumbnail_rgba_cache[&id].2),
            "recomputed during drag"
        );
    }
    assert!(changes >= 3);
    assert_ne!(s.active_edit().exposure_compensation_ev, initial);
    frame(s, ctx, gpu, vec![button(end, false)]);
    let after = s.thumbnail_rgba_cache[&id].2.clone();
    assert!(
        *after != *before,
        "released thumbnail did not reflect final edit"
    );
    frame(s, ctx, gpu, vec![]);
    assert!(
        Arc::ptr_eq(&after, &s.thumbnail_rgba_cache[&id].2),
        "double develop on release"
    );
    if gpu.is_some() {
        times.sort_by(f64::total_cmp);
        println!("native Develop UI, browser={browser}: {} moved frames, median={:.2} ms, max={:.2} ms (not presentation latency)", times.len(), (times[2]+times[3])/2.0, times[5]);
    }
}

#[test]
fn pointer_drag_refreshes_thumbnails_once_on_release_with_and_without_the_browser() {
    for browser in [false, true] {
        let mut shell = SpektraLabShell::bootstrap().unwrap();
        let ctx = Context::default();
        spk_app::configure_windows_fonts(&ctx);
        drag(&mut shell, &ctx, None, browser);
    }
}

#[test]
#[ignore = "requires a native GPU; measures the production viewport worker, not CPU fallback"]
fn native_gpu_drag_preserves_preview_and_thumbnail_scheduling() {
    use spk_contracts::gpu_types::{
        default_instance_descriptor, preferred_backends, select_best_adapter,
    };
    let backends = preferred_backends();
    let instance = wgpu::Instance::new(default_instance_descriptor(backends));
    let available_adapters = pollster::block_on(instance.enumerate_adapters(backends));
    let adapter = select_best_adapter(&available_adapters)
        .expect("GPU")
        .clone();
    let info = adapter.get_info();
    println!("{} {:?}", info.name, info.backend);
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
    for browser in [false, true] {
        let fixture = Fixture::new();
        let mut s =
            SpektraLabShell::bootstrap_production_in(fixture.0.join("isolated"), false).unwrap();
        let ctx = Context::default();
        spk_app::configure_windows_fonts(&ctx);
        drag(&mut s, &ctx, Some(&rs), browser);
        assert!(s.canvas_textures.is_zero_copy_gpu());
    }
}
