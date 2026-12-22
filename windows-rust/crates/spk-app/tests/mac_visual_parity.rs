//! Behavioral geometry checks against macOS source revision 7c3196a, not pixel-golden claims.
use egui::{
    Color32, Context, Event, FontDefinitions, FontFamily, Modifiers, PointerButton, Pos2, RawInput,
    Rect, Shape, Vec2,
};
use spk_app::{
    to_color32,
    toolbar::{show_top_toolbar, SortField, StudioMode, TopToolbarProps},
    widgets::histogram::{show_histogram_panel, HistogramProps},
};
use spk_contracts::{i18n::I18nStore, theme::StudioPalette, traits::ColorSpaceTarget};

fn studio() -> (Context, I18nStore) {
    let ctx = Context::default();
    let mut fonts = FontDefinitions::default();
    let chain = fonts.families[&FontFamily::Proportional].clone();
    for name in ["ui-medium", "ui-regular", "ui-semibold", "ui-bold"] {
        fonts
            .families
            .insert(FontFamily::Name(name.into()), chain.clone());
    }
    ctx.set_fonts(fonts);
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/spektralab/i18n");
    (
        ctx,
        I18nStore::load_with_external_dirs(&dir, &[], "en").unwrap(),
    )
}

fn toolbar(
    ctx: &Context,
    tr: &I18nStore,
    width: f32,
    mode: &mut StudioMode,
    events: Vec<Event>,
) -> Vec<Shape> {
    toolbar_at_native(ctx,tr,width,mode,events,1.0)
}

fn toolbar_at_native(ctx:&Context,tr:&I18nStore,width:f32,mode:&mut StudioMode,events:Vec<Event>,scale:f32)->Vec<Shape>{
    let mut raw = RawInput {
        screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(width, 35.0))),
        events,
        ..Default::default()
    };
    raw.viewports.get_mut(&egui::ViewportId::ROOT).unwrap().native_pixels_per_point=Some(scale);
    let mut output = ctx.run_ui(raw, |ui| {
        assert!((ui.ctx().pixels_per_point()-scale).abs()<1e-5);
        show_top_toolbar(
            ui,
            &StudioPalette::DARK,
            tr,
            TopToolbarProps {
                mode,
                sidebar_open: true,
                full_grid: false,
                light_table_active: false,
                crop_active: false,
                right_browser_open: false,
                is_fullscreen: false,
                compare_split: false,
                compare_full_original: false,
                can_undo: false,
                can_redo: false,
                has_clipboard: false,
                sort_field: &mut SortField::Name,
                sort_ascending: &mut true,
                canvas_gamut: &mut ColorSpaceTarget::DisplayP3,
                // width is already expressed in logical points; do not apply this scale to it again.
                ui_scale_factor: scale,
            },
        );
    });
    output.textures_delta.clear();
    output.shapes.into_iter().map(|s| s.shape).collect()
}

fn filled_rect(shapes: &[Shape], width: f32, height: f32, color: Color32) -> Rect {
    shapes
        .iter()
        .find_map(|s| match s {
            Shape::Rect(r)
                if r.fill == color
                    && (r.rect.width() - width).abs() < 0.02
                    && (r.rect.height() - height).abs() < 0.02 =>
            {
                Some(r.rect)
            }
            _ => None,
        })
        .unwrap_or_else(|| panic!("missing rectangle {width} x {height}"))
}

#[test]
fn workspace_switch_centres_at_the_logical_breakpoint_and_uses_full_hit_row() {
    let (ctx, tr) = studio();
    let mut mode = StudioMode::Develop;
    let shapes = toolbar(&ctx, &tr, 1200.0, &mut mode, vec![]);
    let track = filled_rect(&shapes, 216.0, 26.0, to_color32(StudioPalette::DARK.card));
    assert!((track.center().x - 600.0).abs() < 0.01);
    let selected = filled_rect(
        &shapes,
        68.0,
        22.0,
        to_color32(StudioPalette::DARK.selection),
    );
    assert!((selected.center().x - 600.0).abs() < 0.01);
    let pt = Pos2::new(track.center().x + 72.0, track.top() - 1.0);
    for pressed in [true, false] {
        toolbar(
            &ctx,
            &tr,
            1200.0,
            &mut mode,
            vec![
                Event::PointerMoved(pt),
                Event::PointerButton {
                    pos: pt,
                    button: PointerButton::Primary,
                    pressed,
                    modifiers: Modifiers::NONE,
                },
            ],
        );
    }
    assert_eq!(
        mode,
        StudioMode::Edit,
        "outer 2 pt must be clickable on both sides of the track"
    );
    let narrow = toolbar(&ctx, &tr, 1199.0, &mut mode, vec![]);
    let inline = filled_rect(&narrow, 216.0, 26.0, to_color32(StudioPalette::DARK.card));
    assert!((inline.center().x - 599.5).abs() > 1.0);
}

#[test]
fn histogram_draws_one_luma_mesh_three_256_point_lines_and_left_aligns_lone_exif() {
    let (ctx, tr) = studio();
    let mut open = true;
    let counts = vec![50u32; 1024];
    let render = |open: &mut bool, hdr: bool| {
        let mut output = ctx.run_ui(
            RawInput {
                screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(320.0, 170.0))),
                ..Default::default()
            },
            |ui| {
                show_histogram_panel(
                    ui,
                    &StudioPalette::DARK,
                    &tr,
                    HistogramProps {
                        open,
                        histogram_256x4: &counts,
                        hdr_bins_64: &[1; 64],
                        hdr_enabled: hdr,
                        hdr_peak_stops: 2.0,
                        iso: None,
                        shutter: "1/125",
                        aperture: "",
                    },
                );
            },
        );
        output.textures_delta.clear();
        output
            .shapes
            .into_iter()
            .map(|s| s.shape)
            .collect::<Vec<_>>()
    };
    let shapes = render(&mut open, false);
    let card = filled_rect(&shapes, 316.0, 138.0, to_color32(StudioPalette::DARK.plot));
    assert_eq!(
        shapes
            .iter()
            .filter(|s| matches!(s,Shape::Path(p) if p.points.len()==256))
            .count(),
        3
    );
    assert_eq!(
        shapes
            .iter()
            .filter(|s| matches!(s,Shape::Mesh(m) if m.vertices.len()==512))
            .count(),
        1
    );
    let shutter = shapes
        .iter()
        .find_map(|s| match s {
            Shape::Text(t) if t.galley.job.text == "1/125" => Some(t),
            _ => None,
        })
        .unwrap();
    assert!((shutter.pos.x - card.left() - 14.0).abs() < 0.01);
    let hdr = render(&mut open, true);
    for label in ["SDR", "HDR"] {
        assert!(hdr
            .iter()
            .any(|s| matches!(s,Shape::Text(t) if t.galley.job.text==label)));
    }
    open = false;
    let folded = render(&mut open, false);
    filled_rect(&folded, 316.0, 32.0, to_color32(StudioPalette::DARK.plot));
    assert!(folded
        .iter()
        .all(|s| !matches!(s,Shape::Path(p) if p.points.len()==256)));
}

#[test]
fn edit_curve_only_adds_on_the_curve_and_cannot_delete_an_endpoint() {
    use spk_app::widgets::curve_editor::{show_curve_editor, CurveEditorProps, CurveEditorTarget};
    use spk_contracts::model::{Curve5x256, CurveMode};

    let (ctx, tr) = studio();
    let mut edit = Curve5x256::default();
    let mut selection = None;
    let mut channel = 0;
    let mut mode = CurveMode::Point;
    let mut clock = 0.0;
    let mut draw = |edit: &mut Curve5x256, selection: &mut Option<usize>, events| {
        clock += 0.3;
        let raw = RawInput {
            screen_rect: Some(Rect::from_min_size(Pos2::ZERO, Vec2::new(316.0, 620.0))),
            time: Some(clock),
            events,
            ..Default::default()
        };
        let mut out = ctx.run_ui(raw, |ui| {
            show_curve_editor(
                ui,
                &StudioPalette::DARK,
                &tr,
                CurveEditorProps {
                    id_salt: "fixture",
                    target: CurveEditorTarget::EditLayer2,
                    curve: edit,
                    active_channel: &mut channel,
                    mode: &mut mode,
                    selected_point: selection,
                    latitude: None,
                    histogram_256x4: None,
                    hdr_white_x: None,
                },
            );
        });
        out.textures_delta.clear();
        out.shapes.into_iter().map(|s| s.shape).collect::<Vec<_>>()
    };
    let shapes = draw(&mut edit, &mut selection, vec![]);
    let plot = filled_rect(&shapes, 300.0, 300.0, to_color32(StudioPalette::DARK.plot));
    let mut click = |edit: &mut Curve5x256, selection: &mut Option<usize>, pos: Pos2, button| {
        for pressed in [true, false] {
            draw(
                edit,
                selection,
                vec![
                    Event::PointerMoved(pos),
                    Event::PointerButton {
                        pos,
                        button,
                        pressed,
                        modifiers: Modifiers::NONE,
                    },
                ],
            );
        }
    };
    selection = Some(0);
    click(
        &mut edit,
        &mut selection,
        plot.left_top() + Vec2::new(60.0, 24.0),
        PointerButton::Primary,
    );
    assert_eq!(edit.point[0].points.len(), 2);
    assert_eq!(selection, None);
    click(
        &mut edit,
        &mut selection,
        plot.center() + Vec2::new(0.0, 9.0),
        PointerButton::Primary,
    );
    assert_eq!(edit.point[0].points.len(), 3);
    assert_eq!(selection, Some(1));
    assert!(
        (edit.point[0].points[1].y - 0.5).abs() < 0.01,
        "point lands on the spline, not at the pointer"
    );
    click(
        &mut edit,
        &mut selection,
        plot.left_bottom(),
        PointerButton::Secondary,
    );
    click(
        &mut edit,
        &mut selection,
        plot.right_top(),
        PointerButton::Secondary,
    );
    assert_eq!(edit.point[0].points.len(), 3);
    click(
        &mut edit,
        &mut selection,
        plot.center(),
        PointerButton::Secondary,
    );
    assert_eq!(edit.point[0].points.len(), 2);
}

#[test]
fn native_100_125_150_percent_scaling_preserves_toolbar_breakpoint_and_click_target() {
    for scale in [1.0,1.25,1.5] {
        let (ctx,tr)=studio();
        let mut mode=StudioMode::Develop;
        for (width,centered) in [(1199.0,false),(1200.0,true)] {
            let shapes=toolbar_at_native(&ctx,&tr,width,&mut mode,vec![],scale);
            let track=filled_rect(&shapes,216.,26.,to_color32(StudioPalette::DARK.card));
            assert_eq!((track.center().x-width/2.).abs()<1.,centered);
            if centered {
                let pt=Pos2::new(track.center().x+72.,track.center().y);
                for pressed in [true,false] {
                    toolbar_at_native(&ctx,&tr,width,&mut mode,vec![Event::PointerMoved(pt),Event::PointerButton{
                        pos:pt,button:PointerButton::Primary,pressed,modifiers:Modifiers::NONE}],scale);
                }
                assert_eq!(mode,StudioMode::Edit);
            }
        }
    }
}
