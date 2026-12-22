//! Offline export-panel and recipe-contract checks; generated state only.
use egui::{Event, Modifiers, PointerButton, Pos2, RawInput, Rect, Vec2};
use spk_app::views::export::{
    show_export_screen, ExportModeTab, ExportUiState, HdrHeifRefusal as Why, IsoHeifEncoderState as Cap,
};
use spk_contracts::{
    i18n::{I18nStore, Language}, model::{ExportFormat, ExportRecipe, FrameEdit}, theme::StudioPalette, AssetLocator,
};

fn heif() -> (ExportUiState, FrameEdit, usize) {
    let mut state = ExportUiState::default();
    let i = state.recipes.iter().position(|r| r.format == ExportFormat::HEIF).unwrap();
    state.active_recipe_idx = i;
    state.checked_recipe_ids.clear();
    state.checked_recipe_ids.insert(state.recipes[i].id);
    let mut edit = FrameEdit::default();
    edit.hdr.enable_hdr = true;
    edit.film_simulation_enabled = true;
    (state, edit, i)
}

#[test]
fn omitted_serialized_option_stays_false_and_standard_recipes_are_unchanged() {
    let (_, _, i) = heif();
    let r = ExportRecipe::built_in()[i].clone();
    let old = serde_json::to_value(&r).unwrap();
    assert!(old.get("iso_hdr_heif").is_none());
    let mut new: ExportRecipe = serde_json::from_value(old.clone()).unwrap();
    assert!(!new.iso_hdr_heif);
    assert_eq!(serde_json::to_value(&new).unwrap(), old);
    new.iso_hdr_heif = true;
    let explicit = serde_json::to_value(&new).unwrap();
    assert_eq!(explicit["iso_hdr_heif"], true);
    assert!(serde_json::from_value::<ExportRecipe>(explicit).unwrap().iso_hdr_heif);
}

#[test]
fn preflights_entire_batch_without_downgrading_requested_mode() {
    let (mut state, mut edit, i) = heif();
    let other = (i + 1) % state.recipes.len();
    state.active_recipe_idx = other;
    state.checked_recipe_ids.insert(state.recipes[other].id);
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Available), Some(Why::ChooseIso));
    state.recipes[i].iso_hdr_heif = true;
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Checking), Some(Why::Checking));
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Unavailable), Some(Why::NoEncoder));
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Available), None);
    edit.film_simulation_enabled = false;
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Available), Some(Why::NeedFilm));
    edit.hdr.enable_hdr = false;
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Available), Some(Why::NeedHdr));
    assert!(state.recipes[i].iso_hdr_heif);
    state.recipes[i].iso_hdr_heif = false;
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Unavailable), None);
    state.recipes[i].iso_hdr_heif = true;
    state.mode = ExportModeTab::PrintLayout;
    assert_eq!(state.hdr_heif_refusal_for(&edit, Cap::Unavailable), None);
    assert!(state.recipes[i].iso_hdr_heif);
}

fn painted(
    ctx: &egui::Context, i18n: &I18nStore, ui_state: &mut ExportUiState, edit: &FrameEdit,
    events: Vec<Event>,
) -> Vec<(String, Pos2)> {
    fn collect(shape: &egui::epaint::Shape, text: &mut Vec<(String, Pos2)>) {
        match shape {
            egui::epaint::Shape::Text(t) => {
                text.push((t.galley.job.text.clone(), t.pos + t.galley.size() * 0.5));
            }
            egui::epaint::Shape::Vec(xs) => xs.iter().for_each(|x| collect(x, text)),
            _ => {}
        }
    }
    let raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(1600.0, 1400.0))),
        events,
        ..Default::default()
    };
    let mut output = ctx.run_ui(raw, |ui| {
        show_export_screen(ui, &StudioPalette::DARK, i18n, ui_state, edit, "synthetic", 64, 48, None);
    });
    let mut text = Vec::new();
    for s in &output.shapes { collect(&s.shape, &mut text); }
    output.textures_delta.clear();
    text
}

fn click(ctx: &egui::Context, i18n: &I18nStore, state: &mut ExportUiState, edit: &FrameEdit, pos: Pos2) {
    for pressed in [true, false] {
        painted(ctx, i18n, state, edit, vec![
            Event::PointerMoved(pos), Event::PointerButton { pos, button: PointerButton::Primary, pressed, modifiers: Modifiers::NONE },
        ]);
    }
}

#[test]
fn actual_panel_only_opts_in_on_an_explicit_supported_click() {
    let (mut state, edit, i) = heif();
    let ctx = egui::Context::default();
    spk_app::configure_windows_fonts(&ctx);
    let dir = AssetLocator::discover().unwrap().spektralab_assets_dir().join("i18n");
    let i18n = I18nStore::load_from_dir(&dir, Language::English).unwrap();
    let until = std::time::Instant::now() + std::time::Duration::from_secs(10);
    let labels = loop {
        let labels = painted(&ctx, &i18n, &mut state, &edit, vec![]);
        if labels.iter().any(|(s,_)| s == "ISO gain map")
            && !labels.iter().any(|(s,_)| s.starts_with("Checking the Windows")) { break labels; }
        assert!(std::time::Instant::now() < until, "control/probe never became ready");
        std::thread::sleep(std::time::Duration::from_millis(20));
    };
    assert!(!state.recipes[i].iso_hdr_heif, "rendering must not rewrite old recipes");
    let unsupported = labels.iter().any(|(s,_)| s.starts_with("No compatible Windows"));
    let pos = labels.iter().find(|(s,_)| s == "ISO gain map").unwrap().1;
    click(&ctx, &i18n, &mut state, &edit, pos);
    if unsupported {
        assert!(!state.recipes[i].iso_hdr_heif);
    } else {
        assert!(state.recipes[i].iso_hdr_heif);
        let labels = painted(&ctx, &i18n, &mut state, &edit, vec![]);
        assert!(labels.iter().any(|(s,_)| s.contains("not the Apple Camera HDR layout")));
        click(&ctx, &i18n, &mut state, &edit, labels.iter().find(|(s,_)| s == "Standard HEIF").unwrap().1);
        assert!(!state.recipes[i].iso_hdr_heif);
    }
}


#[test]
fn real_windows_export_button_uses_the_selected_recipe_and_film_curve() {
    if spk_io::export::probe_iso_heif_gain_map_encoder().is_err() {
        eprintln!("No compatible WIC ISO HEIF encoder; disabled-state behavior is covered separately.");
        return;
    }
    use image::{ImageBuffer, Rgba};
    let root = std::env::temp_dir().join(format!("spk_iso_panel_{}", uuid::Uuid::new_v4()));
    let source = root.join("synthetic.png");
    let out = root.join("out");
    std::fs::create_dir_all(&out).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup { fn drop(&mut self) { let _ = std::fs::remove_dir_all(&self.0); } }
    let _cleanup = Cleanup(root.clone());
    ImageBuffer::<Rgba<u16>, Vec<u16>>::from_fn(128, 96, |x,y| {
        let a = ((x * 65535) / 127) as u16;
        let b = ((y * 65535) / 95) as u16;
        Rgba([a, b, a.max(b), 65535])
    }).save(&source).unwrap();
    let mut shell = spk_app::SpektraLabShell::bootstrap_production_in(root.join("app"), false).unwrap();
    // Exercise the real-source path. Mutating a sample row does not make it an imported original.
    let storage=shell.concrete_storage.as_ref().unwrap().clone();
    let catalog=storage.open_catalog(&root.join("HDR-preview.spkcatalog")).unwrap();
    let (receipt,_)=storage.import_into_source(&catalog.id, std::slice::from_ref(&source),
        Some(spk_storage::catalog_db::ImportMode::Reference),true).unwrap();
    assert_eq!(receipt.added,1);
    shell.sync_from_storage_if_populated();
    assert_eq!(shell.records.len(),1);
    assert_eq!(shell.records[0].file_name,"synthetic.png");
    shell.primary_photo_idx = 0;
    let (mut state, mut edit, i) = heif();
    state.destination_folder = out.clone();
    state.recipes[i].iso_hdr_heif = true;
    edit.film_stock = "kodak_portra_400".into();
    edit.print_stock = "kodak_portra_endura".into();
    shell.edits_by_id.insert(shell.active_image_id(), edit.clone());
    shell.export_ui = state;
    let until = std::time::Instant::now() + std::time::Duration::from_secs(8);
    while shell.export_ui.has_unsupported_hdr_heif(&edit) {
        assert!(std::time::Instant::now() < until, "native probe did not become ready");
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    shell.run_active_export();
    let files = std::fs::read_dir(&out).unwrap().map(|e| e.unwrap().path()).collect::<Vec<_>>();
    assert_eq!(files.len(), 1, "export result: {:?}", shell.export_ui.last_outcome_note);
    let file = std::fs::read(&files[0]).unwrap();
    assert!(file.windows(4).any(|v| v == b"tmap"), "no ISO tone map item in published HEIF");
}
