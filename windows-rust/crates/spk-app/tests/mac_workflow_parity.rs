//! Behavior derived from app/SpektraLab/Sources/Mac/History/{MacHistoryPage,MacHistoryCheck}.swift
//! at JamesQiu2005/SpektraLab main 7c3196a7210d404bb17e4563a4edc4b8acbe1578.
//! Production application bootstrap, catalog, shortcuts and SQLite; no user images, pipe or GPU.
use std::path::PathBuf;
use spk_app::{shortcuts::StudioShortcutAction as A, SpektraLabShell};
use spk_contracts::model::{ClipboardGroup, ColourLabel, FrameEdit};
use spk_storage::catalog_db::ImportMode;

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("spk_mac_workflow_{}", uuid::Uuid::new_v4()));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn open(&self) -> SpektraLabShell {
        SpektraLabShell::bootstrap_production_in(self.0.join("data"), false).unwrap()
    }
    fn make_catalog(&self) -> String {
        let shell = self.open();
        let storage = shell.concrete_storage.as_ref().unwrap();
        let source = storage.create_catalog("Fixture", &self.0).unwrap();
        let png = self.0.join("synthetic.png");
        image::RgbImage::from_pixel(8, 8, image::Rgb([3, 4, 5])).save(&png).unwrap();
        storage.import_into_source(&source.id, &[png], Some(ImportMode::Reference), true).unwrap();
        source.id
    }
}
impl Drop for Scratch {
    fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); }
}
fn edit_ev(shell: &mut SpektraLabShell, ev: f32) {
    let id = shell.active_image_id();
    shell.edits_by_id.get_mut(&id).unwrap().exposure_compensation_ev = ev;
    shell.record_history_step("Fixture exposure", "Develop");
}
fn assert_state(shell: &SpektraLabShell, source: &str, ev: f32, len: usize, index: usize) {
    let id = shell.active_image_id();
    let key = format!("{source}/{id}");
    let store = shell.concrete_storage.as_ref().unwrap();
    let view = store.view_history(&key).unwrap().unwrap();
    assert_eq!(view.entries.len(), len);
    assert_eq!(view.cursor_id, view.entries[index].id);
    assert_eq!(shell.timelines[&id].cursor, index);
    assert_eq!(shell.timelines[&id].entries.len(), len);
    assert_eq!(shell.active_edit().exposure_compensation_ev, ev);
    assert_eq!(store.load_frame_edit_in_source(source, &id).unwrap().exposure_compensation_ev, ev);
    assert_eq!(serde_json::from_str::<FrameEdit>(&view.entries[index].edit_json).unwrap().exposure_compensation_ev, ev);
}
#[test]
fn catalog_history_survives_relaunch_and_branches_only_after_a_new_edit() {
    let tmp = Scratch::new();
    let source = tmp.make_catalog();
    let mut shell = tmp.open();
    assert_eq!(shell.records.len(), 1);
    let original = shell.active_edit().exposure_compensation_ev;
    for ev in [0.25, 0.5, 0.75] { edit_ev(&mut shell, ev); }
    assert_state(&shell, &source, 0.75, 4, 3);
    let ctx = egui::Context::default();
    shell.apply_shortcut_actions(&ctx, &[A::Undo]);
    assert_state(&shell, &source, 0.5, 4, 2);
    drop(shell);
    let mut shell = tmp.open();
    assert_state(&shell, &source, 0.5, 4, 2);
    shell.apply_shortcut_actions(&ctx, &[A::Redo]);
    assert_state(&shell, &source, 0.75, 4, 3);
    assert!(shell.go_to_history_step(0));
    assert_state(&shell, &source, original, 4, 0);
    assert!(!shell.undo());
    edit_ev(&mut shell, original); // a no-op must not discard the redo tail
    assert_state(&shell, &source, original, 4, 0);
    edit_ev(&mut shell, -0.25);
    assert_state(&shell, &source, -0.25, 2, 1);
    assert!(!shell.redo());
    assert!(shell.clear_active_history());
    assert_state(&shell, &source, -0.25, 1, 0);
    drop(shell);
    let mut shell = tmp.open();
    assert_state(&shell, &source, -0.25, 1, 0);
    assert!(!shell.undo() && !shell.redo());
}
#[test]
fn production_demo_reopens_at_its_saved_cursor_not_factory_ev() {
    let tmp = Scratch::new();
    let mut shell = tmp.open();
    let start = shell.active_edit();
    edit_ev(&mut shell, 0.875);
    edit_ev(&mut shell, 1.25);
    assert!(shell.undo());
    let id = shell.active_image_id();
    drop(shell);
    let mut shell = tmp.open();
    assert_eq!(shell.active_edit().exposure_compensation_ev, 0.875);
    assert_eq!(shell.storage.load_frame_edit(&id).unwrap(), shell.active_edit());
    assert!(shell.go_to_history_step(0));
    assert_eq!(shell.active_edit(), start);
    assert!(shell.redo());
    assert!(shell.redo());
    assert_eq!(shell.active_edit().exposure_compensation_ev, 1.25);
}

#[test]
fn library_shortcuts_target_only_sorted_visible_rows_and_persist_metadata_and_paste() {
    use spk_app::{StudioMode, toolbar::SortField};
    let tmp = Scratch::new();
    let source = tmp.make_catalog();
    {
        let shell = tmp.open();
        let storage = shell.concrete_storage.as_ref().unwrap();
        for name in ["match-b.png", "match-a.png"] {
            let path = tmp.0.join(name);
            image::RgbImage::from_pixel(8, 8, image::Rgb([7, 8, 9])).save(&path).unwrap();
            storage.import_into_source(&source, &[path], Some(ImportMode::Reference), true).unwrap();
        }
    }
    let mut shell = tmp.open();
    shell.mode = StudioMode::Library;
    shell.browser_search = "match".into();
    shell.sort_field = SortField::Name;
    shell.sort_ascending = true;
    let ctx = egui::Context::default();
    spk_app::configure_windows_fonts(&ctx);
    let run = |s: &mut SpektraLabShell, a| {
        // User actions are scoped to the settled database page, not stale rows.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
        while s.visible_record_indices().len() != 2 {
            let raw = egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO, egui::vec2(1440.0, 900.0),
                )),
                ..Default::default()
            };
            ctx.run_ui(raw, |ui| s.render_studio_ui(ui, None)).textures_delta.clear();
            assert!(std::time::Instant::now() < deadline, "catalog query did not settle");
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        s.apply_shortcut_actions(&ctx, &[a]);
    };
    assert!(shell.visible_record_indices().is_empty(), "stale page must not be actionable");
    run(&mut shell, A::FirstPhoto);
    assert_eq!(shell.records[shell.primary_photo_idx].file_name, "match-a.png");
    run(&mut shell, A::NextPhoto);
    assert_eq!(shell.records[shell.primary_photo_idx].file_name, "match-b.png");
    run(&mut shell, A::InvertSelection);
    assert_eq!(shell.multi_selected.len(), 1);
    assert_eq!(shell.records[shell.primary_photo_idx].file_name, "match-a.png");
    run(&mut shell, A::SelectAll);
    assert_eq!(shell.multi_selected.len(), 2);
    run(&mut shell, A::SetRating(4));
    run(&mut shell, A::SetColorYellow);
    let mut source_edit = shell.active_edit();
    source_edit.exposure_compensation_ev = 1.25;
    shell.clipboard_ui.copied_edit = Some(source_edit);
    shell.clipboard_ui.selected_groups = [ClipboardGroup::FilmExposure].into_iter().collect();
    run(&mut shell, A::PasteSettings);
    run(&mut shell, A::PasteSettings);
    run(&mut shell, A::InvertSelection);
    assert!(shell.multi_selected.is_empty());
    run(&mut shell, A::SetRating(1)); // empty selection does not change the focused photo
    run(&mut shell, A::SelectAll);
    run(&mut shell, A::SelectNone);
    assert!(shell.multi_selected.is_empty());
    run(&mut shell, A::SetColorRed);
    drop(shell);
    let shell = tmp.open();
    assert_eq!(shell.records.len(), 3);
    for r in &shell.records {
        let view = shell.concrete_storage.as_ref().unwrap().view_history(&format!("{source}/{}", r.id)).unwrap();
        if r.file_name.starts_with("match") {
            assert_eq!((r.rating, r.color_label), (4, ColourLabel::Yellow));
            assert_eq!(shell.edits_by_id[&r.id].exposure_compensation_ev, 1.25);
            let entries = view.unwrap().entries;
            assert_eq!(entries.iter().filter(|e| e.origin == "Paste").count(), 1);
        } else {
            assert_eq!((r.rating, r.color_label), (0, ColourLabel::None));
            assert!(view.is_none());
        }
    }
}

#[test]
fn cancel_and_missing_candidates_do_not_import_and_defaults_only_touch_receipted_images() {
    use spk_app::ActiveCover;
    let tmp = Scratch::new();
    let mut shell = tmp.open();
    assert!(shell.import_ui.staged_files.is_empty());
    let png = tmp.0.join("new.png");
    image::RgbImage::from_pixel(8, 8, image::Rgb([1, 2, 3])).save(&png).unwrap();
    let ctx = egui::Context::default();
    let before = shell.records.len();
    shell.import_ui.staged_files = vec![(png.clone(), true)];
    shell.apply_shortcut_actions(&ctx, &[A::OpenImport, A::Escape]);
    assert_eq!(shell.active_cover, ActiveCover::None);
    assert_eq!(shell.records.len(), before);
    assert!(shell.concrete_storage.as_ref().unwrap().selected_source_id().is_none());
    shell.import_ui.staged_files = vec![(tmp.0.join("missing.png"), true)];
    assert!(!shell.import_staged_into_studio());
    assert_eq!(shell.records.len(), before);
    shell.import_ui.staged_files = vec![(png.clone(), true)];
    shell.apply_shortcut_actions(&ctx, &[A::OpenImport, A::ConfirmEnter]);
    assert_eq!(shell.active_cover, ActiveCover::None);
    assert_eq!(shell.records.len(), 1);
    assert_eq!(shell.records[0].file_name, "new.png");
    edit_ev(&mut shell, 1.625);
    let id = shell.active_image_id();
    let other = tmp.0.join("next.png");
    image::RgbImage::from_pixel(8, 8, image::Rgb([4, 5, 6])).save(&other).unwrap();
    shell.import_ui.staged_files = vec![(png, true), (other, true)];
    assert!(shell.import_staged_into_studio());
    assert_eq!(shell.records.len(), 2);
    assert_eq!(shell.edits_by_id[&id].exposure_compensation_ev, 1.625);
    drop(shell);
    assert_eq!(tmp.open().edits_by_id[&id].exposure_compensation_ev, 1.625);
}
