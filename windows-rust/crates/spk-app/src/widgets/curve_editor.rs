//! Shared 5-channel (`RGB, Luma, R, G, B`) `CurveEditor` (`CurvePanel.swift` & `CurveMath.swift`):
//! - Used for both **Develop `Decode Curve`** (`[-8..+8 EV]` stop domain with `LatitudeReply`
//!   Scene Latitude dynamic-range histogram & knees drawn behind the curve) and **Edit `Curve`**
//!   (`0..255` domain with 256-bin channel-aware histogram backdrop + `hdrLine` SDR-white
//!   marker & `%` HDR share when `Enable HDR` is active).
//! - **Point Mode**: Unbounded points, monotone Fritsch–Carlson cubic spline sampled across all 256
//!   steps (strictly clamped within `plot_rect` — zero overshoot), BOTH endpoints movable in X and Y,
//!   press near the curve to add, double-click/right-click/drag-outside/`Delete` to remove, `Alt`-drag `0.25x` fine
//!   precision, live `Input / Output` tabular readout.
//! - **Parametric Mode**: 4 zone sliders (`Highlights`, `Lights`, `Darks`, `Shadows` `-100..+100`)
//!   + 3 directly draggable split lines on the plot AND sleek studio split scrubbers (`0..100`
//!   enforcing `ParametricCurve::SPLIT_GAP = 0.05` = 5 units), composing `point(parametric(in))`.

use egui::{
    Align2, Color32, CornerRadius, CursorIcon, Key, Pos2, Rect, Sense,
    Shape, Stroke, Ui, Vec2,
};
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{Curve5x256, CurveMode, CurvePoint, ParametricCurve};
use spk_contracts::theme::StudioPalette;
use spk_contracts::traits::LatitudeReply;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::widgets::controls::{segmented_pills, studio_pill_button, studio_slider, SliderSpec};

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum CurveEditorTarget {
    DecodeScene,
    EditLayer2,
}

pub struct CurveEditorProps<'a> {
    pub id_salt: &'a str,
    pub target: CurveEditorTarget,
    pub curve: &'a mut Curve5x256,
    pub active_channel: &'a mut usize,
    pub mode: &'a mut CurveMode,
    pub selected_point: &'a mut Option<usize>,
    pub latitude: Option<&'a LatitudeReply>,
    pub histogram_256x4: Option<&'a [u32]>,
    pub hdr_white_x: Option<(f32, f32)>, // (sdr_white_x in 0..1, hdr_share in 0..1)
}

// Avoid re-baking 1,280 spline samples on unrelated pointer moves/repaints.
// Compare the edit, not its address: the shell regularly clones editing state.
struct BakedCurve { edit: Curve5x256, table: [[f32; 256]; 5] }
fn cached_bake(ui: &Ui, salt: &str, edit: &Curve5x256) -> std::sync::Arc<BakedCurve> {
    let id = ui.make_persistent_id((salt, "baked_curve"));
    if let Some(cached) = ui.data(|d|d.get_temp::<std::sync::Arc<BakedCurve>>(id)) {
        if &cached.edit == edit { return cached; }
    }
    let baked = std::sync::Arc::new(BakedCurve { edit: edit.clone(), table: edit.bake_table() });
    ui.data_mut(|d|d.insert_temp(id, baked.clone()));
    baked
}

pub fn show_curve_editor(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    props: CurveEditorProps<'_>,
) -> bool {
    let mut changed = false;
    let ch = (*props.active_channel).min(4);
    *props.active_channel = ch;

    // 1. Mode toggle (`Point` vs `Parametric`) — Note: `Edit` section header already owns section `↺`,
    //    so only show a clean `Reset` pill on `DecodeScene` when modified (zero duplicate `↺`!).
    ui.horizontal(|ui| {
        let pt_lbl = i18n.tr("Point");
        let pm_lbl = i18n.tr("Parametric");
        if segmented_pills(
            ui,
            palette,
            &format!("{}_mode", props.id_salt),
            props.mode,
            &[(CurveMode::Point, &pt_lbl), (CurveMode::Parametric, &pm_lbl)],
            Some(172.0),
            24.0,
        ) {
            *props.selected_point = None;
        }
        if props.target == CurveEditorTarget::DecodeScene && !props.curve.is_identity() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_pill_button(
                    ui,
                    palette,
                    &format!("{}_dec_rst", props.id_salt),
                    &i18n.tr("Reset"),
                    false,
                    false,
                    true,
                    22.0,
                )
                .clicked()
                {
                    *props.curve = Curve5x256::default();
                    *props.selected_point = None;
                    changed = true;
                }
            });
        }
    });

    ui.add_space(4.0);

    // Capture One channel word bar with underline & modified dot
    let luma_lbl = i18n.tr("Luma");
    let red_lbl = i18n.tr("Red");
    let grn_lbl = i18n.tr("Green");
    let blu_lbl = i18n.tr("Blue");
    let ch_names = [
        ("RGB", to_color32(palette.text)), (luma_lbl.as_str(), to_color32(palette.text)),
        (red_lbl.as_str(), Color32::from_rgb(0xd9,0x58,0x4b)),
        (grn_lbl.as_str(), Color32::from_rgb(0x5d,0xbb,0x6a)),
        (blu_lbl.as_str(), Color32::from_rgb(0x4a,0x73,0xd8)),
    ];
    let (bar, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(),36.0),Sense::hover());
    ui.painter().hline(bar.x_range(),bar.bottom()-0.25,Stroke::new(0.5,to_color32(palette.rule)));
    let slot = bar.width()/5.0;
    for (i,&(name,_)) in ch_names.iter().enumerate() {
        let hit = Rect::from_min_size(Pos2::new(bar.left()+slot*i as f32,bar.top()),Vec2::new(slot,bar.height()));
        let resp=ui.interact(hit,ui.make_persistent_id((props.id_salt,"curve_tab",i)),Sense::click());
        if resp.clicked() && *props.active_channel != i { *props.active_channel=i; *props.selected_point=None; }
        let on = *props.active_channel == i;
        resp.widget_info(||egui::WidgetInfo::selected(egui::Role::Tab,true,on,name));
        resp.on_hover_cursor(CursorIcon::PointingHand);
        let ink=to_color32(if on {palette.accent} else {palette.secondary_text});
        let word=ui.painter().layout_no_wrap(name.to_owned(),ui_font(13.0,if on {Weight::Semibold} else {Weight::Medium}),ink);
        let moved=!props.curve.point[i].is_identity() || !props.curve.parametric[i].is_identity();
        let group_w=word.size().x+if moved {7.0} else {0.0};
        let x=hit.center().x-group_w*0.5;
        let y=hit.center().y-word.size().y*0.5;
        let p=ui.painter().with_clip_rect(hit);
        p.galley(Pos2::new(x,y),word,ink);
        if moved { p.circle_filled(Pos2::new(x+group_w-2.0,hit.center().y),2.0,if on {ink} else {to_color32(palette.dim)}); }
        if on { p.hline(x-2.0..=x+group_w+2.0,bar.bottom()-1.0,Stroke::new(2.0,ink)); }
    }
    let ch = *props.active_channel;

    // Source-style square point plot (up to 300 points inside); compact parametric preview.
    let plot_h = if *props.mode == CurveMode::Point { ui.available_width().clamp(80.0,316.0) } else { (ui.available_width()*0.3).clamp(64.0,96.0) };
    let (outer_rect, plot_resp) = ui.allocate_exact_size(
        Vec2::new(ui.available_width(), plot_h),
        Sense::click_and_drag(),
    );
    let painter = ui.painter().with_clip_rect(outer_rect);
    // Same eight-point inset on every side keeps endpoint handles and hit testing in register.
    let plot_rect = outer_rect.shrink(8.0);
    painter.rect_filled(plot_rect, CornerRadius::ZERO, to_color32(palette.plot));

    // Backdrop A: Scene Latitude window & stop distribution behind Develop's `Decode Curve`
    if props.target == CurveEditorTarget::DecodeScene {
        if let Some(lat) = props.latitude {
            draw_scene_latitude_backdrop(&painter, plot_rect, palette, lat);
        }
    } else if let Some(hist) = props.histogram_256x4 {
        // Backdrop B: 256-point channel-aware histogram behind Edit's `Curve`
        super::histogram::draw_curve_backdrop(ui, &painter, plot_rect, hist, ch, palette);
    }

    // Quarter grid lines + identity diagonal
    for q in 0..=4 {
        let t = q as f32 * 0.25;
        let gx = plot_rect.left() + plot_rect.width() * t;
        let gy = plot_rect.top() + plot_rect.height() * t;
        let g_stroke = Stroke::new(0.5, to_color32(palette.rule));
        painter.line_segment(
            [Pos2::new(gx, plot_rect.top()), Pos2::new(gx, plot_rect.bottom())],
            g_stroke,
        );
        painter.line_segment(
            [Pos2::new(plot_rect.left(), gy), Pos2::new(plot_rect.right(), gy)],
            g_stroke,
        );
    }
    if !props.curve.point[ch].is_identity() || !props.curve.parametric[ch].is_identity() {
        painter.line_segment([plot_rect.left_bottom(), plot_rect.right_top()], Stroke::new(0.5,to_color32(palette.rule)));
    }

    // Edit Curve HDR SDR-white marker (`hdrLine`) + `%` share badge
    if props.target == CurveEditorTarget::EditLayer2 {
        if let Some((wx, share)) = props.hdr_white_x {
            let hx = plot_rect.left() + wx.clamp(0.1, 0.95) * plot_rect.width();
            painter.line_segment(
                [Pos2::new(hx, plot_rect.top()), Pos2::new(hx, plot_rect.bottom())],
                Stroke::new(1.2, to_color32(palette.accent).gamma_multiply(0.85)),
            );
            painter.text(
                Pos2::new(hx + 4.0, plot_rect.top() + 10.0),
                Align2::LEFT_CENTER,
                format!("SDR · {:.0}% HDR", share * 100.0),
                ui_font(10.0, Weight::Semibold),
                to_color32(palette.accent),
            );
        }
    }

    // Parametric interactive split lines directly on plot when in Parametric mode
    if *props.mode == CurveMode::Parametric {
        let gap_u = ParametricCurve::SPLIT_GAP * 100.0;
        let splits_norm = props.curve.parametric[ch].clamped_splits();
        for s_idx in 0..3 {
            let sx = plot_rect.left() + splits_norm[s_idx] * plot_rect.width();
            let hit_r = Rect::from_min_max(
                Pos2::new(sx - 6.0, plot_rect.top()),
                Pos2::new(sx + 6.0, plot_rect.bottom()),
            );
            let s_resp = ui.interact(
                hit_r,
                ui.make_persistent_id((props.id_salt, "pm_split_line", ch, s_idx)),
                Sense::drag(),
            );
            let active_s = s_resp.hovered() || s_resp.dragged();
            if active_s {
                ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
            }
            if s_resp.dragged() {
                let pm = &mut props.curve.parametric[ch];
                let lo = if s_idx == 0 {
                    gap_u
                } else {
                    pm.splits[s_idx - 1] + gap_u
                };
                let hi = if s_idx == 2 {
                    100.0 - gap_u
                } else {
                    pm.splits[s_idx + 1] - gap_u
                };
                let delta_pct = (s_resp.drag_delta().x / plot_rect.width().max(1.0)) * 100.0;
                pm.splits[s_idx] = (pm.splits[s_idx] + delta_pct).clamp(lo, hi);
                changed = true;
            }
            let line_c = if active_s {
                to_color32(palette.accent)
            } else {
                to_color32(palette.secondary_text).gamma_multiply(0.50)
            };
            painter.line_segment(
                [Pos2::new(sx, plot_rect.top()), Pos2::new(sx, plot_rect.bottom())],
                Stroke::new(if active_s { 1.5 } else { 1.0 }, line_c),
            );
            // Small bottom triangle marker
            painter.add(Shape::convex_polygon(
                vec![
                    Pos2::new(sx, plot_rect.bottom() - 6.0),
                    Pos2::new(sx - 4.0, plot_rect.bottom()),
                    Pos2::new(sx + 4.0, plot_rect.bottom()),
                ],
                line_c,
                Stroke::NONE,
            ));
        }
    }

    // Faint inactive-channel curves (256-bin strictly clamped to [0, 1])
    let baked = cached_bake(ui,props.id_salt,props.curve);
    for (other_ch, &(_, other_col)) in ch_names.iter().enumerate() {
        if other_ch == ch {
            continue;
        }
        if !props.curve.point[other_ch].is_identity()
            || !props.curve.parametric[other_ch].is_identity()
        {
            let pts: Vec<Pos2> = (0..=127)
                .map(|k| {
                    let i = (k * 255 + 63) / 127;
                    let x = plot_rect.left() + (i as f32 / 255.0) * plot_rect.width();
                    let y =
                        plot_rect.bottom() - baked.table[other_ch][i].clamp(0.0, 1.0) * plot_rect.height();
                    Pos2::new(x, y)
                })
                .collect();
            painter.add(Shape::line(
                pts,
                Stroke::new(0.75, other_col.gamma_multiply(0.35)),
            ));
        }
    }

    // Active channel composed curve (`point(parametric(x))`) — full 256 samples, clamped in plot_rect
    let active_col = ch_names[ch].1;
    let active_pts: Vec<Pos2> = (0..=255)
        .map(|i| {
            let x = plot_rect.left() + (i as f32 / 255.0) * plot_rect.width();
            let y = plot_rect.bottom() - baked.table[ch][i].clamp(0.0, 1.0) * plot_rect.height();
            Pos2::new(x, y)
        })
        .collect();
    painter.add(Shape::line(active_pts, Stroke::new(1.0, if ch <= 1 {active_col.gamma_multiply(0.85)} else {active_col})));

    // 3. Point Mode interactive control points (`ends_in_x: true`, unbounded count)
    if *props.mode == CurveMode::Point {
        let p_curve = &mut props.curve.point[ch];
        p_curve.ends_in_x = true;

        let to_screen = |pt: CurvePoint| -> Pos2 {
            Pos2::new(
                plot_rect.left() + pt.x.clamp(0.0, 1.0) * plot_rect.width(),
                plot_rect.bottom() - pt.y.clamp(0.0, 1.0) * plot_rect.height(),
            )
        };

        if plot_resp.hovered() || plot_resp.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        }

        // Keyboard Delete / Backspace removes selected point (keeping >= 2 points)
        if let Some(sel_idx) = *props.selected_point {
            if !ui.ctx().egui_wants_keyboard_input()
                && ui.input(|i| i.key_pressed(Key::Delete) || i.key_pressed(Key::Backspace))
                && p_curve.points.len() > 2
                && sel_idx > 0 && sel_idx < p_curve.points.len() - 1
            {
                p_curve.points.remove(sel_idx);
                *props.selected_point = None;
                changed = true;
            }
        }

        // Double-click interior point deletes it; double-click endpoint resets to (0,0) or (1,1)
        if plot_resp.double_clicked() {
            if let Some(pos) = plot_resp.interact_pointer_pos() {
                if let Some(hit) = p_curve
                    .points
                    .iter()
                    .position(|&pt| to_screen(pt).distance(pos) <= 11.0)
                {
                    if hit == 0 {
                        p_curve.points[0] = CurvePoint { x: 0.0, y: 0.0 };
                        changed = true;
                    } else if hit + 1 == p_curve.points.len() {
                        let last = p_curve.points.len() - 1;
                        p_curve.points[last] = CurvePoint { x: 1.0, y: 1.0 };
                        changed = true;
                    } else if hit > 0 && hit + 1 < p_curve.points.len() {
                        p_curve.points.remove(hit);
                        *props.selected_point = None;
                        changed = true;
                    }
                }
            }
        } else if plot_resp.secondary_clicked() {
            if let Some(pos) = plot_resp.interact_pointer_pos() {
                if let Some(hit) = p_curve
                    .points
                    .iter()
                    .position(|&pt| to_screen(pt).distance(pos) <= 11.0)
                {
                    if hit > 0 && hit + 1 < p_curve.points.len() {
                        p_curve.points.remove(hit);
                        *props.selected_point = None;
                        changed = true;
                    }
                }
            }
        } else if plot_resp.drag_started() || plot_resp.clicked() {
            // Use the *press*, not the position after passing egui's drag threshold.
            if let Some(pos) = ui.input(|i| i.pointer.press_origin()).or_else(||plot_resp.interact_pointer_pos()) {
                let nearest = p_curve.points.iter().enumerate()
                    .map(|(i,&q)|(i,to_screen(q).distance(pos)))
                    .filter(|(_,d)|*d<=22.0).min_by(|a,b|a.1.total_cmp(&b.1)).map(|(i,_)|i);
                let selected = nearest.or_else(|| {
                    if !plot_rect.contains(pos) { return None; }
                    let x = (pos.x-plot_rect.left())/plot_rect.width();
                    let first=p_curve.points.first()?.x;
                    let last=p_curve.points.last()?.x;
                    if x<=first+0.01 || x>=last-0.01 { return None; }
                    let at=CurvePoint{x,y:p_curve.eval(x)};
                    if (pos.y-to_screen(at).y).abs()>22.0 {return None;}
                    let i=p_curve.points.partition_point(|q|q.x<x);
                    p_curve.points.insert(i,at);
                    changed=true;
                    Some(i)
                });
                *props.selected_point=selected;
                let id=ui.make_persistent_id((props.id_salt,"curve_grab_offset",ch));
                if let Some(i)=selected {
                    ui.data_mut(|d|d.insert_temp(id,to_screen(p_curve.points[i])-pos));
                }
            }
        }

        if plot_resp.dragged() {
            if let (Some(sel), Some(pos)) = (*props.selected_point, plot_resp.interact_pointer_pos())
            {
                if sel < p_curve.points.len() {
                    let out_dist = plot_rect.distance_to_pos(pos);
                    if out_dist > 36.0 && sel > 0 && sel + 1 < p_curve.points.len() {
                        p_curve.points.remove(sel);
                        *props.selected_point = None;
                        changed = true;
                    } else {
                        let min_x = if sel > 0 {
                            p_curve.points[sel - 1].x + 0.005
                        } else {
                            0.0
                        };
                        let max_x = if sel + 1 < p_curve.points.len() {
                            p_curve.points[sel + 1].x - 0.005
                        } else {
                            1.0
                        };
                        let alt = ui.input(|i| i.modifiers.alt);
                        let grab=ui.make_persistent_id((props.id_salt,"curve_grab_offset",ch));
                        let pos=pos+ui.data(|d|d.get_temp::<Vec2>(grab)).unwrap_or(Vec2::ZERO);
                        let (nx, ny) = if alt {
                            let d = plot_resp.drag_delta();
                            let cur = p_curve.points[sel];
                            (
                                (cur.x + (d.x / plot_rect.width()) * 0.25)
                                    .clamp(min_x.min(max_x), max_x.max(min_x)),
                                (cur.y - (d.y / plot_rect.height()) * 0.25).clamp(0.0, 1.0),
                            )
                        } else {
                            (
                                ((pos.x - plot_rect.left()) / plot_rect.width())
                                    .clamp(min_x.min(max_x), max_x.max(min_x)),
                                ((plot_rect.bottom() - pos.y) / plot_rect.height()).clamp(0.0, 1.0),
                            )
                        };
                        p_curve.points[sel] = CurvePoint { x: nx, y: ny };
                        changed = true;

                        // Crosshair while dragging (`CurvePanel.swift:28`)
                        let sp = to_screen(p_curve.points[sel]);
                        let ch_s = Stroke::new(1.0, to_color32(palette.accent).gamma_multiply(0.6));
                        painter.line_segment(
                            [Pos2::new(sp.x, plot_rect.top()), Pos2::new(sp.x, plot_rect.bottom())],
                            ch_s,
                        );
                        painter.line_segment(
                            [Pos2::new(plot_rect.left(), sp.y), Pos2::new(plot_rect.right(), sp.y)],
                            ch_s,
                        );
                    }
                }
            }
        }

        for (idx, &pt) in p_curve.points.iter().enumerate() {
            let sq = Rect::from_center_size(to_screen(pt),Vec2::splat(9.0));
            let accent = to_color32(palette.accent);
            if *props.selected_point == Some(idx) {
                painter.rect_filled(sq,0,accent);
            } else {
                let hover=plot_resp.hover_pos().is_some_and(|p|p.distance(sq.center())<=10.0);
                painter.rect_stroke(sq,0,Stroke::new(if hover {2.0} else {1.25},accent),egui::StrokeKind::Inside);
            }
        }

        // Localized Input / Output tabular readout bar beneath plot
        ui.add_space(4.0);
        let in_lbl = i18n.tr("Input");
        let out_lbl = i18n.tr("Output");
        let readout = if let Some(sel) = (*props.selected_point).filter(|&i| i < p_curve.points.len())
        {
            let pt = p_curve.points[sel];
            if props.target == CurveEditorTarget::DecodeScene {
                let in_ev = pt.x * 16.0 - 8.0;
                let out_ev = pt.y * 16.0 - 8.0;
                format!("{in_lbl}: {:+.1} EV   {out_lbl}: {:+.1} EV", in_ev, out_ev)
            } else {
                format!(
                    "{in_lbl}: {:3}   {out_lbl}: {:3}",
                    (pt.x * 255.0).round() as i32,
                    (pt.y * 255.0).round() as i32
                )
            }
        } else if let Some(ptr) = plot_resp.hover_pos().filter(|p| plot_rect.contains(*p)) {
            let ux = ((ptr.x - plot_rect.left()) / plot_rect.width()).clamp(0.0, 1.0);
            let uy = ((plot_rect.bottom() - ptr.y) / plot_rect.height()).clamp(0.0, 1.0);
            if props.target == CurveEditorTarget::DecodeScene {
                format!(
                    "{in_lbl}: {:+.1} EV   {out_lbl}: {:+.1} EV",
                    ux * 16.0 - 8.0,
                    uy * 16.0 - 8.0
                )
            } else {
                format!(
                    "{in_lbl}: {:3}   {out_lbl}: {:3}",
                    (ux * 255.0).round() as i32,
                    (uy * 255.0).round() as i32
                )
            }
        } else if props.target == CurveEditorTarget::DecodeScene {
            let pts_lbl = crate::views::tr_quad(i18n, "pts", "pts", "控制点", "控制點", "点");
            format!("{} {pts_lbl} · -8..+8 EV", p_curve.points.len())
        } else {
            let pts_lbl = crate::views::tr_quad(i18n, "pts", "pts", "控制点", "控制點", "点");
            format!(
                "{in_lbl}: —   {out_lbl}: —   ({} {pts_lbl})",
                p_curve.points.len()
            )
        };
        ui.label(
            egui::RichText::new(readout)
                .font(ui_font(10.8, Weight::Medium))
                .color(to_color32(palette.dim)),
        );
    } else {
        // 4. Parametric Mode: custom studio split scrubber pills (zero raw `egui::DragValue`!) + 4 zone sliders
        ui.add_space(5.0);
        let pm = &mut props.curve.parametric[ch];
        let gap_u = ParametricCurve::SPLIT_GAP * 100.0; // 5.0 units

        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(i18n.tr("Splits"))
                    .size(11.0)
                    .color(to_color32(palette.dim)),
            );
            ui.spacing_mut().item_spacing.x = 6.0;
            for s_idx in 0..3 {
                let lo = if s_idx == 0 {
                    gap_u
                } else {
                    pm.splits[s_idx - 1] + gap_u
                };
                let hi = if s_idx == 2 {
                    100.0 - gap_u
                } else {
                    pm.splits[s_idx + 1] - gap_u
                };
                let mut v = pm.splits[s_idx].clamp(lo, hi);
                let (pill_r, pill_resp) =
                    ui.allocate_exact_size(Vec2::new(50.0, 21.0), Sense::click_and_drag());
                if pill_resp.hovered() || pill_resp.dragged() {
                    ui.ctx().set_cursor_icon(CursorIcon::ResizeHorizontal);
                }
                let bg = if pill_resp.hovered() || pill_resp.dragged() {
                    to_color32(palette.card_hover())
                } else {
                    to_color32(palette.card)
                };
                ui.painter().rect_filled(pill_r, CornerRadius::same(5), bg);
                ui.painter().rect_stroke(
                    pill_r,
                    CornerRadius::same(5),
                    Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
                    egui::StrokeKind::Inside,
                );
                ui.painter().text(
                    pill_r.center(),
                    Align2::CENTER_CENTER,
                    format!("{v:.0}%"),
                    ui_font(10.8, Weight::Semibold),
                    to_color32(palette.text),
                );
                if pill_resp.double_clicked() {
                    let defaults = [25.0f32, 50.0, 75.0];
                    v = defaults[s_idx].clamp(lo, hi);
                    pm.splits[s_idx] = v;
                    changed = true;
                } else if pill_resp.dragged() {
                    let scale = if ui.input(|i| i.modifiers.alt) { 0.15 } else { 0.45 };
                    v = (v + pill_resp.drag_delta().x * scale).clamp(lo, hi);
                    pm.splits[s_idx] = v;
                    changed = true;
                }
            }
        });

        ui.add_space(2.0);
        changed |= studio_slider(
            ui,
            palette,
            &format!("{}_pm_hi", props.id_salt),
            &mut pm.highlights,
            SliderSpec::new(&i18n.tr("Highlights"), -100.0, 100.0, 0.0).show_plus(true),
        );
        changed |= studio_slider(
            ui,
            palette,
            &format!("{}_pm_lt", props.id_salt),
            &mut pm.lights,
            SliderSpec::new(&i18n.tr("Lights"), -100.0, 100.0, 0.0).show_plus(true),
        );
        changed |= studio_slider(
            ui,
            palette,
            &format!("{}_pm_dk", props.id_salt),
            &mut pm.darks,
            SliderSpec::new(&i18n.tr("Darks"), -100.0, 100.0, 0.0).show_plus(true),
        );
        changed |= studio_slider(
            ui,
            palette,
            &format!("{}_pm_sh", props.id_salt),
            &mut pm.shadows,
            SliderSpec::new(&i18n.tr("Shadows"), -100.0, 100.0, 0.0).show_plus(true),
        );
    }

    changed
}

fn draw_scene_latitude_backdrop(
    painter: &egui::Painter,
    rect: Rect,
    palette: &StudioPalette,
    lat: &LatitudeReply,
) {
    let ev_to_x =
        |ev: f32| -> f32 { rect.left() + ((ev + 8.0) / 16.0).clamp(0.0, 1.0) * rect.width() };
    let low_x = ev_to_x(lat.medium_low_ev);
    let high_x = ev_to_x(lat.medium_high_ev);

    painter.rect_filled(
        Rect::from_min_max(Pos2::new(low_x, rect.top()), Pos2::new(high_x, rect.bottom())),
        CornerRadius::ZERO,
        to_color32(palette.latitude_inside).gamma_multiply(0.14),
    );
    painter.line_segment(
        [Pos2::new(low_x, rect.top()), Pos2::new(low_x, rect.bottom())],
        Stroke::new(1.0, to_color32(palette.latitude_edge).gamma_multiply(0.45)),
    );
    painter.line_segment(
        [Pos2::new(high_x, rect.top()), Pos2::new(high_x, rect.bottom())],
        Stroke::new(1.0, to_color32(palette.latitude_edge).gamma_multiply(0.45)),
    );

    if !lat.bins_256.is_empty() {
        let cols = 128usize;
        let col_w = rect.width() / (cols as f32);
        for c in 0..cols {
            let b0 = (c * lat.bins_256.len()) / cols;
            let b1 = (((c + 1) * lat.bins_256.len()) / cols).max(b0 + 1);
            let avg =
                lat.bins_256[b0..b1.min(lat.bins_256.len())].iter().sum::<f32>() / ((b1 - b0) as f32);
            let h = avg.clamp(0.0, 1.0) * rect.height() * 0.62;
            if h > 0.5 {
                let x0 = rect.left() + (c as f32) * col_w;
                let ev = ((c as f32 + 0.5) / (cols as f32)) * 16.0 - 8.0;
                let bar_c = if ev >= lat.medium_low_ev && ev <= lat.medium_high_ev {
                    to_color32(palette.latitude_inside).gamma_multiply(0.40)
                } else {
                    to_color32(palette.latitude_beyond).gamma_multiply(0.50)
                };
                painter.rect_filled(
                    Rect::from_min_max(
                        Pos2::new(x0, rect.bottom() - h),
                        Pos2::new(x0 + col_w + 0.4, rect.bottom()),
                    ),
                    CornerRadius::ZERO,
                    bar_c,
                );
            }
        }
    }
}
