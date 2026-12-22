//! Real SQLite catalog, no real photo library or global agent pipe. A full
//! storage query is checked separately from the real, event-driven bounded browser.
use image::{Rgb, RgbImage};
use spk_app::{toolbar::SortField, SpektraLabShell};
use spk_storage::catalog_db::{ExtendedImageQuery, ImageSortBy, ImportMode};
use std::{collections::BTreeSet, fs, path::PathBuf};
use uuid::Uuid;

struct Fixture(PathBuf);
impl Fixture {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!("spk-selection-test-{}", Uuid::new_v4()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Fixture {
    fn drop(&mut self) {
        // Never recurse outside the freshly generated fixture.
        let Some(name) = self.0.file_name().and_then(|s| s.to_str()) else {
            return;
        };
        if self.0.parent() == Some(std::env::temp_dir().as_path())
            && name
                .strip_prefix("spk-selection-test-")
                .is_some_and(|id| Uuid::parse_str(id).is_ok())
        {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
}

#[test]
fn real_catalog_over_500_preserves_selection_through_row_shifts_and_focus_deletion() {
    let fixture = Fixture::new();
    let mut shell = SpektraLabShell::bootstrap_production_in(fixture.0.join("app"), false).unwrap();
    let store = shell.concrete_storage.as_ref().unwrap().clone();
    let source = store
        .open_catalog(&fixture.0.join("Synthetic.spkcatalog"))
        .unwrap();
    let photos = fixture.0.join("fixtures");
    fs::create_dir(&photos).unwrap();
    let files: Vec<_> = (0..503)
        .map(|i| photos.join(format!("frame-{i:04}.png")))
        .collect();
    RgbImage::from_pixel(1, 1, Rgb([32, 96, 192]))
        .save(&files[0])
        .unwrap();
    let png = fs::read(&files[0]).unwrap();
    for p in &files[1..] {
        fs::write(p, &png).unwrap();
    }
    let (receipt, _) = store
        .import_into_source(&source.id, &files, Some(ImportMode::Reference), false)
        .unwrap();
    assert_eq!(receipt.added, 503);
    let query = ExtendedImageQuery {
        sort_by: ImageSortBy::FileName,
        ..Default::default()
    };
    let (tail, total) = store
        .query_images_extended(Some(&source.id), None, &query, 500, 20)
        .unwrap();
    assert_eq!(total, 503);
    assert_eq!(tail.len(), 3);
    assert_eq!(tail[0].file_name, "frame-0500.png");

    let album=store.create_user_collection(Some(&source.id),"Review",spk_contracts::model::CollectionKind::Album,None).unwrap();
    let members=store.query_images_extended(Some(&source.id),None,&query,1,501).unwrap().0
        .into_iter().map(|r|r.id).collect::<Vec<_>>();
    assert_eq!(store.add_images_to_collection(Some(&source.id),&album.id,&members).unwrap(),501);
    shell.sync_from_storage_if_populated();
    shell.sort_field = SortField::Name;
    shell.sort_ascending = true;
    exercise_window_ui(&mut shell);
    let by_name =
        |s: &SpektraLabShell, n: &str| s.records.iter().position(|r| r.file_name == n).unwrap();
    let primary = by_name(&shell, "frame-0200.png");
    let companion = by_name(&shell, "frame-0280.png");
    shell.primary_photo_idx = primary;
    shell.multi_selected = BTreeSet::from([primary, companion]);
    let primary_id = shell.records[primary].id.clone();
    let companion_id = shell.records[companion].id.clone();
    let first = shell.records[by_name(&shell, "frame-0010.png")].id.clone();
    assert_eq!(store.set_trashed(&source.id, &[first], true).unwrap(), 1);
    shell.sync_from_storage_if_populated();
    assert_eq!(shell.records[shell.primary_photo_idx].id, primary_id);
    assert_eq!(
        shell.multi_selected,
        BTreeSet::from([
            by_name(&shell, "frame-0200.png"),
            by_name(&shell, "frame-0280.png")
        ])
    );

    assert_eq!(
        store.set_trashed(&source.id, &[primary_id], true).unwrap(),
        1
    );
    shell.sync_from_storage_if_populated();
    assert_eq!(
        shell.records[shell.primary_photo_idx].file_name,
        "frame-0201.png"
    );
    assert!(shell
        .multi_selected
        .iter()
        .any(|&idx| shell.records[idx].id == companion_id));
    assert!(shell.multi_selected.contains(&shell.primary_photo_idx));
}

fn exercise_window_ui(shell: &mut SpektraLabShell) {
    use egui::{Context, Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Shape, Vec2};
    let ctx = Context::default();
    spk_app::configure_windows_fonts(&ctx);
    shell.mode = spk_app::StudioMode::Library;
    shell.i18n.set_locale_code("en");
    let mut clock = 0.0;
    let mut draw = |s: &mut SpektraLabShell, events: Vec<Event>| {
        clock += 0.1;
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1440.0, 900.0))),
            events,
            time: Some(clock),
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| s.render_studio_ui(ui, None));
        out.textures_delta.clear();
        out.shapes
            .into_iter()
            .filter_map(|shape| match shape.shape {
                Shape::Text(t) => Some((t.galley.job.text.clone(), t.pos + t.galley.size() * 0.5)),
                _ => None,
            })
            .collect::<Vec<_>>()
    };
    fn wait_for<F>(s: &mut SpektraLabShell, draw: &mut F, label: &str) -> Vec<(String, Pos2)>
    where
        F: FnMut(&mut SpektraLabShell, Vec<Event>) -> Vec<(String, Pos2)>,
    {
        let begin = std::time::Instant::now();
        loop {
            let labels = draw(s, vec![]);
            if labels.iter().any(|(txt, _)| txt.contains(label)) {
                return labels;
            }
            assert!(
                begin.elapsed() < std::time::Duration::from_secs(30),
                "expected {label}; labels {:?}",
                labels.iter().map(|(t, _)| t).take(40).collect::<Vec<_>>()
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
    }
    fn click<F>(s: &mut SpektraLabShell, draw: &mut F, labels: &[(String, Pos2)], button: &str)
    where
        F: FnMut(&mut SpektraLabShell, Vec<Event>) -> Vec<(String, Pos2)>,
    {
        let pos = labels
            .iter()
            .find(|(label, _)| label == button)
            .unwrap_or_else(|| panic!("missing {button}"))
            .1;
        for pressed in [true, false] {
            draw(
                s,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button: PointerButton::Primary,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
    }
    let first = wait_for(shell, &mut draw, "Page 1/2");
    assert!(first
        .iter()
        .any(|(s, _)| s.contains("503 variants / 503 originals")));
    let original = shell
        .records
        .iter()
        .position(|r| r.file_name == "frame-0199.png")
        .unwrap();
    shell.primary_photo_idx = original;
    shell.multi_selected = BTreeSet::from([original]);
    click(shell, &mut draw, &first, "Next page");
    wait_for(shell, &mut draw, "Page 2/2");
    assert_eq!(shell.records.len(), 3);
    assert_eq!(shell.records[0].file_name, "frame-0500.png");
    let active = shell.active_image_id();
    shell.apply_shortcut_actions(&ctx, &[spk_app::shortcuts::StudioShortcutAction::SetRating(4)]);
    let second = wait_for(shell, &mut draw, "Page 2/2");
    assert_eq!(shell.active_image_id(), active, "rating must not jump back to page one");
    assert_eq!(shell.records[shell.primary_photo_idx].rating, 4);
    click(shell, &mut draw, &second, "Previous page");
    let back = wait_for(shell, &mut draw, "Page 1/2");
    assert_eq!(
        shell.records[shell.primary_photo_idx].file_name,
        "frame-0199.png"
    );
    click(shell, &mut draw, &back, "Next page");
    wait_for(shell, &mut draw, "Page 2/2");
    shell.browser_search = "frame-0502".into();
    wait_for(shell, &mut draw, "1 variants / 1 originals");
    assert_eq!(shell.records[0].file_name, "frame-0502.png");
    shell.browser_search = "no-matching-frame".into();
    wait_for(shell, &mut draw, "0 variants / 0 originals");
    assert!(shell.records.is_empty());
    shell.browser_search.clear();
    let all=wait_for(shell, &mut draw, "503 variants / 503 originals");
    click(shell,&mut draw,&all,"Review");
    let scoped=wait_for(shell,&mut draw,"501 variants / 501 originals");
    assert_eq!(shell.records[0].file_name,"frame-0001.png");
    click(shell,&mut draw,&scoped,"Next page");
    let tail=wait_for(shell,&mut draw,"Page 2/2");
    assert_eq!(shell.records.len(),1);
    assert_eq!(shell.records[0].file_name,"frame-0501.png");
    click(shell,&mut draw,&tail,"Filters");
    let facets=wait_for(shell,&mut draw,"(501)");
    assert!(facets.iter().any(|(s,_)|s.contains("501") && s.starts_with("All")));
    shell.browser_search="frame-0502".into();
    wait_for(shell,&mut draw,"0 variants / 0 originals");
    assert!(shell.records.is_empty());
    shell.browser_search.clear();
    shell.lib_tab=spk_app::views::library::LibraryNavTab::Library;
    let scoped=wait_for(shell,&mut draw,"501 variants / 501 originals");
    click(shell,&mut draw,&scoped,"All Images");
    wait_for(shell,&mut draw,"503 variants / 503 originals");
}

#[test]
fn small_catalog_scopes_persist_variants_and_never_exports_an_offline_original() {
    use egui::{Context,Pos2,RawInput,Rect,Vec2};
    use spk_app::shortcuts::StudioShortcutAction as Action;
    let fixture=Fixture::new();
    let mut shell=SpektraLabShell::bootstrap_production_in(fixture.0.join("app"),false).unwrap();
    let store=shell.concrete_storage.as_ref().unwrap().clone();
    let source=store.open_catalog(&fixture.0.join("Small.spkcatalog")).unwrap();
    shell.sync_from_storage_if_populated();
    assert!(shell.records.is_empty(),"Opening an empty catalog must not show bundled demo images");
    let f=fixture.0.join("original.png");
    let g=fixture.0.join("outside.png");
    for file in [&f,&g] {RgbImage::from_pixel(13,7,Rgb([33,111,21])).save(file).unwrap();}
    let (receipt,_)=store.import_into_source(&source.id,&[f.clone(),g],Some(ImportMode::Reference),false).unwrap();
    let original=&receipt.added_image_ids[0];
    let album=store.create_user_collection(Some(&source.id),"One original",spk_contracts::model::CollectionKind::Album,None).unwrap();
    store.add_images_to_collection(Some(&source.id),&album.id,std::slice::from_ref(original)).unwrap();
    store.set_rating(&source.id,std::slice::from_ref(original),Some(4)).unwrap();
    shell.sync_from_storage_if_populated();
    shell.active_collection_id=album.id;
    shell.mode=spk_app::StudioMode::Library;
    shell.i18n.set_locale_code("en");
    let ctx=Context::default();spk_app::configure_windows_fonts(&ctx);
    let settled=|s:&mut SpektraLabShell,n:usize|{
        let start=std::time::Instant::now();
        loop{
            let input=RawInput{screen_rect:Some(Rect::from_min_size(Pos2::ZERO,Vec2::new(1280.,800.))),..Default::default()};
            let mut rendered=ctx.run_ui(input,|ui|s.render_studio_ui(ui,None));rendered.textures_delta.clear();
            if s.records.len()==n && s.visible_record_indices().len()==n {break;}
            assert!(start.elapsed()<std::time::Duration::from_secs(15),"stale scope: wanted {n}, got {}",s.records.len());
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
    };
    settled(&mut shell,1);
    assert_eq!(shell.records[0].file_name,"original.png");
    shell.apply_shortcut_actions(&ctx,&[Action::CloneVariant]);settled(&mut shell,2);
    assert_eq!(shell.records[shell.primary_photo_idx].variant_index,2);
    assert_eq!(shell.records[shell.primary_photo_idx].rating,4);
    shell.apply_shortcut_actions(&ctx,&[Action::NewVariant]);settled(&mut shell,3);
    assert_eq!(shell.records[shell.primary_photo_idx].variant_index,3);
    assert_eq!(shell.records[shell.primary_photo_idx].rating,0);
    let app=fixture.0.join("app");
    drop(shell);drop(store);
    let mut reopened=SpektraLabShell::bootstrap_production_in(app,false).unwrap();
    assert_eq!(reopened.records.iter().filter(|r|r.file_name=="original.png").count(),3);
    reopened.primary_photo_idx=reopened.records.iter().position(|r|r.file_name=="original.png").unwrap();
    fs::rename(&f,fixture.0.join("disconnected.png")).unwrap();
    reopened.export_ui.destination_folder=fixture.0.join("must-not-exist");
    reopened.run_active_export();
    assert!(reopened.export_ui.last_outcome_note.as_deref().unwrap().contains("original.png"));
    assert!(!reopened.export_ui.destination_folder.exists());
}
