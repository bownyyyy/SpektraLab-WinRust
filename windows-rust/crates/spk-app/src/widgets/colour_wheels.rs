//! Capture One Colour Balance Wheels (`ColourPads.swift` + `MacColourWheel.swift`):
//! - **`136 px` left column** of 3 vertical selector tiles stacked `Highlights -> Midtones -> Shadows`,
//!   each drawing a miniature radial-vignette warped wheel + zone label + tabular `200° · 30%` / `None` readout.
//! - **1 large interactive warped wheel** beside it:
//!   - Smooth GPU-interpolated radial hue-saturation vignette mesh (`epaint::Mesh`) blooming from
//!     neutral studio charcoal at center (`r = 0`) into rich Capture One warped hues at `ring_r`
//!   - Piecewise-linear hue warp (`0..120° -> 0..90°` putting Green 120° at 12 o'clock top,
//!     `120..180° -> 90..180°` Cyan left, `180..360°` Blue/Magenta bottom, Red 0° right)
//!   - Interior puck at `reach = sqrt(saturation / 100)` with `0.04` center snap deadzone
//!   - Latched drag target (`Puck`, `StrengthArc`, `LumaArc`) so dragging past `100%` never jumps arcs
//!   - Left external **Strength arc** (`230°..130°`), Right external **Luminance arc** (`-50°..+50°`)
//!   - `Alt`-drag `0.25x` fine movement, double-click part reset
//! - Bottom **`Luminance` slider (`-100..+100`)** + conditional **`Master` reset row**.

use egui::{
    Align2, Color32, CornerRadius, CursorIcon, FontFamily, FontId, Mesh, Pos2, Sense, Shape,
    Stroke, Ui, Vec2,
};
use spk_contracts::i18n::I18nStore;
use spk_contracts::model::{ColourBalanceZone, ColourWheelValue, ColourWheels};
use spk_contracts::theme::StudioPalette;

use crate::to_color32;
use crate::typography::{ui_font, Weight};
use crate::widgets::controls::{studio_pill_button, studio_slider, SliderSpec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WheelDragTarget {
    Puck,
    StrengthArc,
    LumaArc,
}

/// Piecewise-linear hue -> display ring angle (degrees CCW from 3 o'clock right, Y up).
#[inline]
pub fn warped_ring_angle_deg(hue_deg: f32) -> f32 {
    let h = hue_deg.rem_euclid(360.0);
    if h <= 120.0 {
        h * 0.75
    } else if h <= 180.0 {
        90.0 + (h - 120.0) * 1.5
    } else {
        h
    }
}

/// Inverse of [`warped_ring_angle_deg`]: display ring angle -> model hue degrees.
#[inline]
pub fn unwarped_hue_deg(angle_deg: f32) -> f32 {
    let a = angle_deg.rem_euclid(360.0);
    if a <= 90.0 {
        a / 0.75
    } else if a <= 180.0 {
        120.0 + (a - 90.0) / 1.5
    } else {
        a
    }
}

fn hsv_to_rgb(h_deg: f32, s: f32, v: f32) -> Color32 {
    let h = (h_deg.rem_euclid(360.0)) / 60.0;
    let i = h.floor() as i32;
    let f = h - (i as f32);
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let (r, g, b) = match i.rem_euclid(6) {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    Color32::from_rgb((r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8)
}

#[inline]
fn lerp_color(a: Color32, b: Color32, t: f32) -> Color32 {
    let t = t.clamp(0.0, 1.0);
    Color32::from_rgba_unmultiplied(
        (a.r() as f32 + (b.r() as f32 - a.r() as f32) * t).round() as u8,
        (a.g() as f32 + (b.g() as f32 - a.g() as f32) * t).round() as u8,
        (a.b() as f32 + (b.b() as f32 - a.b() as f32) * t).round() as u8,
        255,
    )
}

pub fn show_colour_wheels(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    id_salt: &str,
    wheels: &mut ColourWheels,
    active_zone: &mut ColourBalanceZone,
) -> bool {
    let mut changed = false;
    if *active_zone == ColourBalanceZone::Master {
        *active_zone = ColourBalanceZone::Highlights;
    }

    let avail_w = ui.available_width().max(260.0);
    let selector_col_w = 136.0f32;
    let gap = 10.0f32;
    let wheel_side = (avail_w - selector_col_w - gap).clamp(128.0, 184.0);

    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = gap;

        // 1. Left `136 px` column of 3 vertical selector tiles: Highlights -> Midtones -> Shadows
        ui.allocate_ui_with_layout(
            Vec2::new(selector_col_w, wheel_side),
            egui::Layout::top_down(egui::Align::Min),
            |ui| {
                ui.spacing_mut().item_spacing.y = 6.0;
                let tile_h = (wheel_side - 12.0) / 3.0;
                let zones = [
                    (ColourBalanceZone::Highlights, i18n.tr("Highlights")),
                    (ColourBalanceZone::Midtones, i18n.tr("Midtones")),
                    (ColourBalanceZone::Shadows, i18n.tr("Shadows")),
                ];

                for (z, title) in zones {
                    let val = wheels.zone(z);
                    let picked = *active_zone == z;
                    let (t_rect, resp) = ui.allocate_exact_size(
                        Vec2::new(selector_col_w, tile_h.max(38.0)),
                        Sense::click(),
                    );
                    if resp.hovered() {
                        ui.ctx().set_cursor_icon(CursorIcon::PointingHand);
                    }
                    let bg = if picked {
                        to_color32(palette.card)
                    } else if resp.hovered() {
                        to_color32(palette.card).gamma_multiply(0.65)
                    } else {
                        to_color32(palette.plot)
                    };
                    ui.painter().rect_filled(t_rect, CornerRadius::same(7), bg);
                    if picked {
                        ui.painter().rect_stroke(
                            t_rect,
                            CornerRadius::same(7),
                            Stroke::new(1.5, to_color32(palette.selection_frame)),
                            egui::StrokeKind::Inside,
                        );
                    } else {
                        ui.painter().rect_stroke(
                            t_rect,
                            CornerRadius::same(7),
                            Stroke::new(1.0, to_color32(palette.rule).gamma_multiply(0.45)),
                            egui::StrokeKind::Inside,
                        );
                    }

                    // Mini warped wheel face with radial chroma vignette
                    let mini_r = ((tile_h - 10.0) * 0.5).clamp(11.5, 17.5);
                    let mini_c = Pos2::new(t_rect.left() + 8.0 + mini_r, t_rect.center().y);
                    draw_warped_wheel_face(ui.painter(), palette, mini_c, mini_r, None, val, true);

                    let txt_x = mini_c.x + mini_r + 8.0;
                    ui.painter().text(
                        Pos2::new(txt_x, t_rect.center().y - 6.5),
                        Align2::LEFT_CENTER,
                        &title,
                        FontId::new(12.0, FontFamily::Proportional),
                        if picked {
                            to_color32(palette.text)
                        } else {
                            to_color32(palette.secondary_text)
                        },
                    );
                    let sub_txt = if val.saturation > 0.05 || val.luma.abs() > 0.05 {
                        if val.luma.abs() > 0.05 && val.saturation <= 0.05 {
                            format!("L {:+.0}", val.luma)
                        } else {
                            format!("{:.0}° · {:.0}%", val.hue_deg.rem_euclid(360.0), val.saturation)
                        }
                    } else {
                        i18n.tr("None")
                    };
                    ui.painter().text(
                        Pos2::new(txt_x, t_rect.center().y + 7.5),
                        Align2::LEFT_CENTER,
                        sub_txt,
                        ui_font(10.5, Weight::Medium),
                        to_color32(palette.dim),
                    );

                    if resp.clicked() && !picked {
                        *active_zone = z;
                    }
                    if resp.double_clicked() {
                        *wheels.zone_mut(z) = ColourWheelValue::default();
                        changed = true;
                    }
                }
            },
        );

        // 2. Right large interactive warped wheel + external Strength & Luminance arcs
        let (w_rect, w_resp) =
            ui.allocate_exact_size(Vec2::splat(wheel_side), Sense::click_and_drag());
        if w_resp.hovered() || w_resp.dragged() {
            ui.ctx().set_cursor_icon(CursorIcon::Crosshair);
        }
        let center = w_rect.center();
        let arc_r = (wheel_side * 0.5 - 7.5).max(36.0);
        let ring_r = (arc_r - 12.5).max(24.0);

        let drag_target_id = ui.make_persistent_id((id_salt, "wheel_drag_target"));
        let z_val = wheels.zone_mut(*active_zone);

        if w_resp.double_clicked() {
            ui.data_mut(|d| d.remove::<WheelDragTarget>(drag_target_id));
            if let Some(pos) = w_resp.interact_pointer_pos() {
                let d = pos.distance(center);
                if d > ring_r + 5.0 {
                    if pos.x < center.x {
                        z_val.saturation = 0.0;
                    } else {
                        z_val.luma = 0.0;
                    }
                } else {
                    z_val.hue_deg = 0.0;
                    z_val.saturation = 0.0;
                }
                changed = true;
            }
        } else {
            if w_resp.drag_started() || w_resp.clicked() {
                if let Some(pos) = w_resp.interact_pointer_pos() {
                    let dx = pos.x - center.x;
                    let dy = center.y - pos.y;
                    let dist = (dx * dx + dy * dy).sqrt();
                    let target = if dist > ring_r + 5.5 {
                        if dx < 0.0 {
                            WheelDragTarget::StrengthArc
                        } else {
                            WheelDragTarget::LumaArc
                        }
                    } else {
                        WheelDragTarget::Puck
                    };
                    ui.data_mut(|d| d.insert_temp(drag_target_id, target));

                    let alt = ui.input(|i| i.modifiers.alt);
                    if !alt {
                        let ang_deg = dy.atan2(dx).to_degrees().rem_euclid(360.0);
                        match target {
                            WheelDragTarget::StrengthArc => {
                                let reach =
                                    ((230.0 - ang_deg.clamp(130.0, 230.0)) / 100.0).clamp(0.0, 1.0);
                                z_val.saturation = (reach * reach * 100.0).clamp(0.0, 100.0);
                                changed = true;
                            }
                            WheelDragTarget::LumaArc => {
                                let signed = if ang_deg > 180.0 {
                                    ang_deg - 360.0
                                } else {
                                    ang_deg
                                };
                                z_val.luma =
                                    ((signed.clamp(-50.0, 50.0) / 50.0) * 100.0).clamp(-100.0, 100.0);
                                changed = true;
                            }
                            WheelDragTarget::Puck => {
                                let reach = (dist / ring_r).clamp(0.0, 1.0);
                                if reach <= 0.04 {
                                    z_val.saturation = 0.0;
                                } else {
                                    z_val.hue_deg = unwarped_hue_deg(ang_deg);
                                    z_val.saturation = (reach * reach * 100.0).clamp(0.0, 100.0);
                                }
                                changed = true;
                            }
                        }
                    }
                }
            }

            if w_resp.dragged() {
                let target = ui
                    .data_mut(|d| d.get_temp::<WheelDragTarget>(drag_target_id))
                    .unwrap_or(WheelDragTarget::Puck);
                let alt = ui.input(|i| i.modifiers.alt);
                let delta = w_resp.drag_delta();

                match target {
                    WheelDragTarget::Puck => {
                        if alt {
                            // Smooth 0.25x relative micro-adjustment on Cartesian puck vector
                            let cur_reach = (z_val.saturation / 100.0).clamp(0.0, 1.0).sqrt();
                            let cur_ang = warped_ring_angle_deg(z_val.hue_deg).to_radians();
                            let px = cur_reach * cur_ang.cos() + (delta.x / ring_r) * 0.25;
                            let py = cur_reach * cur_ang.sin() - (delta.y / ring_r) * 0.25;
                            let r = (px * px + py * py).sqrt().min(1.0);
                            if r <= 0.035 {
                                z_val.saturation = 0.0;
                            } else {
                                let new_ang = py.atan2(px).to_degrees().rem_euclid(360.0);
                                z_val.hue_deg = unwarped_hue_deg(new_ang);
                                z_val.saturation = (r * r * 100.0).clamp(0.0, 100.0);
                            }
                            changed = true;
                        } else if let Some(pos) = w_resp.interact_pointer_pos() {
                            let dx = pos.x - center.x;
                            let dy = center.y - pos.y;
                            let reach = ((dx * dx + dy * dy).sqrt() / ring_r).clamp(0.0, 1.0);
                            if reach <= 0.04 {
                                z_val.saturation = 0.0;
                            } else {
                                let ang_deg = dy.atan2(dx).to_degrees().rem_euclid(360.0);
                                z_val.hue_deg = unwarped_hue_deg(ang_deg);
                                z_val.saturation = (reach * reach * 100.0).clamp(0.0, 100.0);
                            }
                            changed = true;
                        }
                    }
                    WheelDragTarget::StrengthArc => {
                        if alt {
                            let cur_reach = (z_val.saturation / 100.0).clamp(0.0, 1.0).sqrt();
                            let next_r = (cur_reach - (delta.y / (arc_r * 1.6)) * 0.25).clamp(0.0, 1.0);
                            z_val.saturation = (next_r * next_r * 100.0).clamp(0.0, 100.0);
                            changed = true;
                        } else if let Some(pos) = w_resp.interact_pointer_pos() {
                            let dx = (pos.x - center.x).min(-1e-3);
                            let dy = center.y - pos.y;
                            let ang_deg = dy.atan2(dx).to_degrees().rem_euclid(360.0);
                            let reach =
                                ((230.0 - ang_deg.clamp(130.0, 230.0)) / 100.0).clamp(0.0, 1.0);
                            z_val.saturation = (reach * reach * 100.0).clamp(0.0, 100.0);
                            changed = true;
                        }
                    }
                    WheelDragTarget::LumaArc => {
                        if alt {
                            z_val.luma =
                                (z_val.luma - (delta.y / (arc_r * 1.4)) * 50.0 * 0.25).clamp(-100.0, 100.0);
                            changed = true;
                        } else if let Some(pos) = w_resp.interact_pointer_pos() {
                            let dx = (pos.x - center.x).max(1e-3);
                            let dy = center.y - pos.y;
                            let ang_deg = dy.atan2(dx).to_degrees();
                            z_val.luma =
                                ((ang_deg.clamp(-50.0, 50.0) / 50.0) * 100.0).clamp(-100.0, 100.0);
                            changed = true;
                        }
                    }
                }
            }

            if ui.input(|i| i.pointer.any_released()) {
                ui.data_mut(|d| d.remove::<WheelDragTarget>(drag_target_id));
            }
        }

        draw_warped_wheel_face(
            ui.painter(),
            palette,
            center,
            ring_r,
            Some(arc_r),
            *z_val,
            false,
        );
    });

    ui.add_space(6.0);

    // 3. Picked zone's Luminance slider (`-100..+100`)
    {
        let z_mut = wheels.zone_mut(*active_zone);
        changed |= studio_slider(
            ui,
            palette,
            &format!("{id_salt}_wheel_luma"),
            &mut z_mut.luma,
            SliderSpec::new(&i18n.tr("Luminance"), -100.0, 100.0, 0.0)
                .show_plus(true)
                .gradient(
                    Color32::from_rgb(0x26, 0x28, 0x2D),
                    Color32::from_rgb(0xCA, 0xC8, 0xC4),
                ),
        );
    }

    // 4. Conditional Master reset row when legacy Master offset is non-neutral (`ColourPads.swift:55, 107`)
    if !wheels.master.is_neutral() {
        ui.add_space(3.0);
        ui.horizontal(|ui| {
            ui.label(
                egui::RichText::new(i18n.tr("Master"))
                    .size(12.0)
                    .color(to_color32(palette.text)),
            );
            ui.label(
                egui::RichText::new(format!(
                    "{:.0}° · {:.0}%",
                    wheels.master.hue_deg, wheels.master.saturation
                ))
                .font(ui_font(11.0, Weight::Medium))
                .color(to_color32(palette.dim)),
            );
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                if studio_pill_button(
                    ui,
                    palette,
                    &format!("{id_salt}_master_rst"),
                    &i18n.tr("Reset"),
                    false,
                    false,
                    true,
                    22.0,
                )
                .clicked()
                {
                    wheels.master = ColourWheelValue::default();
                    changed = true;
                }
            });
        });
    }

    changed
}

fn draw_warped_wheel_face(
    painter: &egui::Painter,
    palette: &StudioPalette,
    center: Pos2,
    ring_r: f32,
    arc_r: Option<f32>,
    val: ColourWheelValue,
    small: bool,
) {
    let is_light = palette.is_light();
    let neutral_center = if is_light {
        Color32::from_rgb(0xD8, 0xDC, 0xE2)
    } else {
        Color32::from_rgb(0x1E, 0x22, 0x28)
    };

    // 1. Multi-ring GPU vertex-interpolated radial hue-saturation vignette mesh
    let sectors = if small { 36usize } else { 72usize };
    let inner_r = (ring_r - if small { 1.4 } else { 2.2 }).max(4.0);
    let mid_r = inner_r * 0.56;

    let mut mesh = Mesh::default();
    let c_idx = 0u32;
    mesh.colored_vertex(center, neutral_center);

    // Ring 1 (`mid_r`, gentle vignette) & Ring 2 (`inner_r`, richer studio chroma vignette)
    for k in 0..=sectors {
        let ang_deg = (k as f32 / sectors as f32) * 360.0;
        let rad = ang_deg.to_radians();
        let hue = unwarped_hue_deg(ang_deg);
        let rim_hue_c = hsv_to_rgb(
            hue,
            if is_light { 0.62 } else { 0.72 },
            if is_light { 0.88 } else { 0.62 },
        );
        let mid_c = lerp_color(neutral_center, rim_hue_c, if small { 0.26 } else { 0.30 });
        let edge_c = lerp_color(neutral_center, rim_hue_c, if small { 0.68 } else { 0.78 });

        let (s, c) = rad.sin_cos();
        mesh.colored_vertex(Pos2::new(center.x + mid_r * c, center.y - mid_r * s), mid_c);
        mesh.colored_vertex(
            Pos2::new(center.x + inner_r * c, center.y - inner_r * s),
            edge_c,
        );
    }

    for k in 0..sectors as u32 {
        let m0 = 1 + k * 2;
        let e0 = 2 + k * 2;
        let m1 = 1 + (k + 1) * 2;
        let e1 = 2 + (k + 1) * 2;
        // Center fan -> mid ring
        mesh.add_triangle(c_idx, m0, m1);
        // Mid ring -> outer vignette quad
        mesh.add_triangle(m0, e0, m1);
        mesh.add_triangle(m1, e0, e1);
    }
    painter.add(Shape::mesh(mesh));

    // 2. Subtle darkroom reticle inside large wheel (50% saturation circle + cardinal axes)
    if !small {
        let guide_c = Color32::from_white_alpha(if is_light { 38 } else { 22 });
        painter.circle_stroke(center, inner_r * 0.5, Stroke::new(0.8, guide_c));
        painter.line_segment(
            [
                Pos2::new(center.x - inner_r + 2.0, center.y),
                Pos2::new(center.x + inner_r - 2.0, center.y),
            ],
            Stroke::new(0.8, guide_c),
        );
        painter.line_segment(
            [
                Pos2::new(center.x, center.y - inner_r + 2.0),
                Pos2::new(center.x, center.y + inner_r - 2.0),
            ],
            Stroke::new(0.8, guide_c),
        );
    }

    // 3. Crisp high-chroma warped Capture One hue ring + inner hairline bevel
    let ring_w = if small { 2.0 } else { 3.2 };
    for i in 0..sectors {
        let a0 = (i as f32 / sectors as f32) * 360.0;
        let a1 = ((i + 1) as f32 / sectors as f32) * 360.0;
        let mid_a = 0.5 * (a0 + a1);
        let hue = unwarped_hue_deg(mid_a);
        let col = hsv_to_rgb(hue, 0.85, 0.95);
        let r0 = a0.to_radians();
        let r1 = a1.to_radians();
        let p0 = Pos2::new(center.x + ring_r * r0.cos(), center.y - ring_r * r0.sin());
        let p1 = Pos2::new(center.x + ring_r * r1.cos(), center.y - ring_r * r1.sin());
        painter.line_segment([p0, p1], Stroke::new(ring_w, col));
    }
    painter.circle_stroke(
        center,
        ring_r + ring_w * 0.5 + 0.5,
        Stroke::new(0.8, Color32::from_black_alpha(95)),
    );

    // Center crosshair dot
    painter.circle_filled(
        center,
        if small { 1.4 } else { 2.0 },
        to_color32(palette.dim),
    );

    // 4. Puck at `reach = sqrt(saturation / 100)`
    let reach = (val.saturation / 100.0).clamp(0.0, 1.0).sqrt();
    let ring_ang = warped_ring_angle_deg(val.hue_deg).to_radians();
    let puck_pos = Pos2::new(
        center.x + reach * inner_r * ring_ang.cos(),
        center.y - reach * inner_r * ring_ang.sin(),
    );
    if small {
        painter.circle_filled(
            puck_pos + Vec2::new(0.0, 0.6),
            3.2,
            Color32::from_black_alpha(120),
        );
        painter.circle_filled(puck_pos, 2.8, to_color32(palette.selection));
    } else {
        if val.saturation > 0.05 {
            painter.line_segment(
                [center, puck_pos],
                Stroke::new(1.0, Color32::from_white_alpha(80)),
            );
            // Hue tick on outer ring
            let t0 = Pos2::new(
                center.x + (ring_r - 3.8) * ring_ang.cos(),
                center.y - (ring_r - 3.8) * ring_ang.sin(),
            );
            let t1 = Pos2::new(
                center.x + (ring_r + 3.8) * ring_ang.cos(),
                center.y - (ring_r + 3.8) * ring_ang.sin(),
            );
            painter.line_segment([t0, t1], Stroke::new(2.0, to_color32(palette.selection)));
        }
        let puck_fill = if val.saturation > 0.05 {
            hsv_to_rgb(val.hue_deg, (0.25 + 0.65 * reach).clamp(0.0, 1.0), 0.92)
        } else {
            neutral_center
        };
        painter.circle_filled(
            puck_pos + Vec2::new(0.0, 1.2),
            6.2,
            Color32::from_black_alpha(145),
        );
        painter.circle_filled(puck_pos, 5.2, puck_fill);
        painter.circle_stroke(
            puck_pos,
            5.4,
            Stroke::new(1.8, to_color32(palette.selection_frame)),
        );
    }

    // 5. External Strength (left: 230°..130°) & Luminance (right: -50°..+50°) arcs on large wheel
    if let Some(ar) = arc_r {
        let steps = 24usize;
        let hue_col = hsv_to_rgb(val.hue_deg, 0.85, 0.96);

        // Left arc: 230° (foot = neutral) -> 130° (head = full strength hue)
        for s in 0..steps {
            let t0 = s as f32 / steps as f32;
            let t1 = (s + 1) as f32 / steps as f32;
            let a0 = (230.0 - 100.0 * t0).to_radians();
            let a1 = (230.0 - 100.0 * t1).to_radians();
            let tm = 0.5 * (t0 + t1);
            let c = lerp_color(Color32::from_rgb(0x88, 0x8C, 0x94), hue_col, tm);
            painter.line_segment(
                [
                    Pos2::new(center.x + ar * a0.cos(), center.y - ar * a0.sin()),
                    Pos2::new(center.x + ar * a1.cos(), center.y - ar * a1.sin()),
                ],
                Stroke::new(2.8, c),
            );
        }
        let s_ang = (230.0 - 100.0 * reach).to_radians();
        let s_thumb = Pos2::new(center.x + ar * s_ang.cos(), center.y - ar * s_ang.sin());
        painter.circle_filled(
            s_thumb + Vec2::new(0.0, 0.8),
            4.2,
            Color32::from_black_alpha(120),
        );
        painter.circle_filled(s_thumb, 3.8, to_color32(palette.selection));

        // Right arc: -50° (dark grey) -> +50° (bright white)
        for s in 0..steps {
            let t0 = s as f32 / steps as f32;
            let t1 = (s + 1) as f32 / steps as f32;
            let a0 = (-50.0 + 100.0 * t0).to_radians();
            let a1 = (-50.0 + 100.0 * t1).to_radians();
            let g_u8 = (52.0 + 192.0 * (0.5 * (t0 + t1))) as u8;
            painter.line_segment(
                [
                    Pos2::new(center.x + ar * a0.cos(), center.y - ar * a0.sin()),
                    Pos2::new(center.x + ar * a1.cos(), center.y - ar * a1.sin()),
                ],
                Stroke::new(2.8, Color32::from_rgb(g_u8, g_u8, g_u8)),
            );
        }
        // Zero-luma center tick at 0° (3 o'clock)
        painter.line_segment(
            [
                Pos2::new(center.x + ar - 3.5, center.y),
                Pos2::new(center.x + ar + 3.5, center.y),
            ],
            Stroke::new(1.0, to_color32(palette.dim)),
        );
        let l_norm = (val.luma / 100.0).clamp(-1.0, 1.0);
        let l_ang = (50.0 * l_norm).to_radians();
        let l_thumb = Pos2::new(center.x + ar * l_ang.cos(), center.y - ar * l_ang.sin());
        painter.circle_filled(
            l_thumb + Vec2::new(0.0, 0.8),
            4.2,
            Color32::from_black_alpha(120),
        );
        painter.circle_filled(l_thumb, 3.8, to_color32(palette.selection));
    }
}
