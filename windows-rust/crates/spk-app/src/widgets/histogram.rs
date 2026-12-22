//! Develop/Edit inspector histogram. The SDR view follows the macOS 7c3196a
//! HistogramPanel/HistogramPlot. Windows' current HDR feed is an aggregate, not RGB:
//! draw it as a separate trace, never invent individual channel measurements.
#[path = "histogram_display.rs"]
mod display;

use crate::{
    to_color32,
    typography::{ui_font, Weight},
};
use display::{SdrDisplay, BINS, CHANNELS};
use egui::{
    Align2, Color32, CornerRadius, CursorIcon, Mesh, Pos2, Rect, Sense, Shape, Stroke, Ui, Vec2,
};
use spk_contracts::{i18n::I18nStore, theme::StudioPalette};
use std::sync::Arc;

pub struct HistogramProps<'a> {
    pub open: &'a mut bool,
    pub histogram_256x4: &'a [u32],
    pub hdr_bins_64: &'a [u32],
    pub hdr_enabled: bool,
    pub hdr_peak_stops: f32,
    pub iso: Option<u32>,
    pub shutter: &'a str,
    pub aperture: &'a str,
}

const HEAD: f32 = 32.0;
const PLOT: f32 = 84.0;
const FOOT: f32 = 22.0;
const INSET: f32 = 14.0;
const SWATCHES: [Color32; 3] = [
    Color32::from_rgb(0xd9, 0x58, 0x4b),
    Color32::from_rgb(0x5d, 0xbb, 0x6a),
    Color32::from_rgb(0x4a, 0x73, 0xd8),
];

fn display_rows(ui: &Ui, hist: &[u32]) -> Option<Arc<SdrDisplay>> {
    let counts: &[u32; BINS * CHANNELS] = hist.try_into().ok()?;
    let id = egui::Id::unique("spk.inspector.latest-sdr-display");
    if let Some(hit) = ui.data(|d| d.get_temp::<Arc<SdrDisplay>>(id)) {
        if &hit.counts == counts {
            return Some(hit);
        }
    }
    let next = Arc::new(SdrDisplay::new(*counts));
    ui.data_mut(|d| d.insert_temp(id, Arc::clone(&next)));
    Some(next)
}

fn curve(rect: Rect, y: &[f32]) -> Vec<Pos2> {
    let step = rect.width() / (y.len() - 1) as f32;
    y.iter()
        .enumerate()
        .map(|(i, v)| {
            Pos2::new(
                rect.left() + i as f32 * step,
                rect.bottom() - v * (rect.height() - 2.0),
            )
        })
        .collect()
}

// A single triangle strip (rather than one overlapping translucent rect per interval).
fn envelope(p: &egui::Painter, points: &[Pos2], bottom: f32, color: Color32) {
    let mut mesh = Mesh::default();
    mesh.reserve_vertices(points.len() * 2);
    mesh.reserve_triangles(points.len().saturating_sub(1) * 2);
    for (i, &pt) in points.iter().enumerate() {
        let k = 2 * i as u32;
        mesh.colored_vertex(pt, color);
        mesh.colored_vertex(Pos2::new(pt.x, bottom), color);
        if i != 0 {
            mesh.add_triangle(k - 2, k - 1, k);
            mesh.add_triangle(k, k - 1, k + 1);
        }
    }
    p.add(Shape::mesh(mesh));
}

/// The curve editor consumes the same display transform and cache as the histogram card.
pub(super) fn draw_curve_backdrop(
    ui: &Ui,
    painter: &egui::Painter,
    rect: Rect,
    hist: &[u32],
    channel: usize,
    palette: &StudioPalette,
) {
    let Some(display) = display_rows(ui, hist) else {
        return;
    };
    if channel <= 1 {
        envelope(
            painter,
            &curve(rect, &display.rows[3]),
            rect.bottom(),
            to_color32(palette.dim).gamma_multiply(0.4),
        );
    }
    for (i, color) in SWATCHES.into_iter().enumerate() {
        if channel == 0 || channel == i + 2 {
            let points = curve(rect, &display.rows[i]);
            if channel != 0 {
                envelope(painter, &points, rect.bottom(), color.gamma_multiply(0.22));
            }
            painter.add(Shape::line(
                points,
                Stroke::new(1.0, color.gamma_multiply(0.8)),
            ));
        }
    }
}

pub fn show_histogram_panel(
    ui: &mut Ui,
    palette: &StudioPalette,
    i18n: &I18nStore,
    props: HistogramProps<'_>,
) {
    // The enclosing Windows tool column already supplies its outer margin.
    let full_w = ui.available_width().max(2.0 * INSET + 1.0);
    let expanded = *props.open;
    let h = HEAD + if expanded { PLOT + FOOT } else { 0.0 };
    let (bounds, _) = ui.allocate_exact_size(Vec2::new(full_w, h), Sense::hover());
    // The shell supplies 10 points of padding; the reference card's horizontal margin is 12.
    let card = bounds.shrink2(Vec2::new(2.0, 0.0));
    ui.painter().rect_filled(card, 12, to_color32(palette.plot));
    let header = Rect::from_min_size(card.min, Vec2::new(card.width(), HEAD));
    let response = ui.interact(
        header,
        ui.make_persistent_id("hist_hdr_toggle"),
        Sense::click(),
    );
    response.widget_info(|| {
        egui::WidgetInfo::selected(
            egui::Role::DisclosureTriangle,
            true,
            expanded,
            i18n.tr("Histogram"),
        )
    });
    if response.clicked() {
        *props.open = !expanded;
        ui.ctx().request_repaint();
    }
    if response.has_focus() {
        ui.painter().rect_stroke(
            header.shrink(1.0),
            10,
            Stroke::new(1.0, to_color32(palette.accent)),
            egui::StrokeKind::Inside,
        );
    }
    response.on_hover_cursor(CursorIcon::PointingHand);
    let left = card.left() + INSET;
    let x = left + 6.5;
    let y = header.center().y;
    let (a, b, c) = if expanded {
        ((-3.8, -1.7), (0.0, 2.0), (3.8, -1.7))
    } else {
        ((-1.7, -3.8), (2.0, 0.0), (-1.7, 3.8))
    };
    let point = |(dx, dy)| Pos2::new(x + dx, y + dy);
    ui.painter().add(Shape::line(
        vec![point(a), point(b), point(c)],
        Stroke::new(1.4, to_color32(palette.secondary_text)),
    ));
    ui.painter().text(
        Pos2::new(left + 20.0, y),
        Align2::LEFT_CENTER,
        i18n.tr("Histogram"),
        ui_font(13.0, Weight::Semibold),
        to_color32(palette.text),
    );
    if !expanded {
        return;
    }

    let stops =
        if props.hdr_enabled && props.hdr_peak_stops.is_finite() && !props.hdr_bins_64.is_empty() {
            props.hdr_peak_stops.clamp(0.0, 4.0)
        } else {
            0.0
        };
    let has_hdr = stops > 0.05;
    let plot_box = Rect::from_min_max(
        Pos2::new(left, header.bottom()),
        Pos2::new(card.right() - INSET, header.bottom() + PLOT),
    );
    let plot = Rect::from_min_max(
        plot_box.min,
        Pos2::new(
            plot_box.right(),
            plot_box.bottom() - if has_hdr { 17.0 } else { 0.0 },
        ),
    );
    let hdr_frac = if has_hdr {
        (0.15 * stops).min(0.4)
    } else {
        0.0
    };
    let white = plot.right() - hdr_frac * plot.width();
    let sdr = Rect::from_min_max(plot.min, Pos2::new(white, plot.bottom()));
    let painter = ui.painter().with_clip_rect(plot);
    let rule = to_color32(palette.rule);
    if has_hdr {
        let tail = Rect::from_min_max(Pos2::new(white, plot.top()), plot.max);
        painter.rect_filled(tail, 0, Color32::from_black_alpha(41));
        for stop in 1..=4 {
            if stop as f32 >= stops - 0.01 {
                break;
            }
            let x = white + tail.width() * stop as f32 / stops;
            painter.vline(
                x,
                plot.y_range(),
                Stroke::new(0.5, rule.gamma_multiply(0.8)),
            );
        }
    }
    for q in 1..4 {
        painter.vline(
            left + sdr.width() * q as f32 / 4.0,
            plot.y_range(),
            Stroke::new(0.5, rule),
        );
    }
    for t in 1..3 {
        painter.hline(
            plot.x_range(),
            plot.top() + plot.height() * t as f32 / 3.0,
            Stroke::new(0.5, rule),
        );
    }

    if let Some(display) = display_rows(ui, props.histogram_256x4) {
        let pts = curve(sdr, &display.rows[3]);
        envelope(
            &painter,
            &pts,
            plot.bottom(),
            to_color32(palette.dim).gamma_multiply(0.55),
        );
        for (row, color) in display.rows.iter().zip(SWATCHES) {
            painter.add(Shape::line(
                curve(sdr, row),
                Stroke::new(1.1, color.gamma_multiply(0.9)),
            ));
        }
    }
    if has_hdr {
        // Legacy max-channel counts are spaced in *linear headroom*. Locate each one on the
        // logarithmic stop axis instead of pretending that its index already denotes an EV.
        let bins = props.hdr_bins_64;
        let max = bins.iter().copied().max().unwrap_or(0) as f32;
        if max > 0.0 && bins.len() >= 2 {
            let tail: Vec<_> = bins
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    let t = i as f32 / (bins.len() - 1) as f32;
                    let level = 1.0 + t * (stops.exp2() - 1.0);
                    Pos2::new(
                        white + level.log2() / stops * (plot.right() - white),
                        plot.bottom() - (v as f32 / max).sqrt() * (plot.height() - 2.0),
                    )
                })
                .collect();
            painter.add(Shape::line(
                tail,
                Stroke::new(1.1, to_color32(palette.accent)),
            ));
        }
        painter.vline(
            white,
            plot.y_range(),
            Stroke::new(0.75, to_color32(palette.text).gamma_multiply(0.55)),
        );
        let y = plot.bottom() + 2.75;
        let span = ui.painter();
        span.hline(
            left..=white - 0.5,
            y,
            Stroke::new(1.5, to_color32(palette.text).gamma_multiply(0.85)),
        );
        span.hline(
            white + 0.5..=plot.right(),
            y,
            Stroke::new(1.5, to_color32(palette.dim)),
        );
        for (lo, hi, label, ink) in [
            (left, white, "SDR", palette.secondary_text),
            (white, plot.right(), "HDR", palette.dim),
        ] {
            span.text(
                Pos2::new((lo + hi) * 0.5, y + 7.75),
                Align2::CENTER_CENTER,
                i18n.tr(label),
                ui_font(10.0, Weight::Medium),
                to_color32(ink),
            );
        }
    }
    painter.hline(plot.x_range(), plot.bottom() - 0.25, Stroke::new(0.5, rule));
    let response = ui.interact(
        plot,
        ui.make_persistent_id("hist_plot_hover"),
        Sense::hover(),
    );
    if let Some(mouse) = response.hover_pos().filter(|p| plot.contains(*p)) {
        let caption = if has_hdr && mouse.x > white {
            format!(
                "+{:.1} EV",
                stops * (mouse.x - white) / (plot.right() - white)
            )
        } else {
            format!(
                "L {:3}",
                (255.0 * (mouse.x - left) / sdr.width())
                    .round()
                    .clamp(0.0, 255.0) as u32
            )
        };
        painter.vline(
            mouse.x,
            plot.y_range(),
            Stroke::new(0.75, to_color32(palette.secondary_text)),
        );
        let text = painter.layout_no_wrap(
            caption,
            ui_font(10.0, Weight::Medium),
            to_color32(palette.text),
        );
        let pos = Pos2::new(
            (mouse.x + 5.0)
                .min(plot.right() - text.size().x - 3.0)
                .max(left + 3.0),
            plot.top() + 3.0,
        );
        painter.rect_filled(
            Rect::from_min_size(pos, text.size()).expand(2.0),
            CornerRadius::same(2),
            to_color32(palette.plot),
        );
        painter.galley(pos, text, to_color32(palette.text));
        // Keep Windows' clipping diagnostics available on demand, not covering the RGB curves.
        if let Ok(counts) = <&[u32; 1024]>::try_from(props.histogram_256x4) {
            let rows = &counts[3 * BINS..];
            let total = rows.iter().map(|&n| u64::from(n)).sum::<u64>();
            if total != 0 {
                let pct =
                    |xs: &[u32]| xs.iter().map(|&n| n as f64).sum::<f64>() * 100.0 / total as f64;
                response.on_hover_text(format!(
                    "{}: {:.2}%\n{}: {:.2}%",
                    i18n.tr("Shadow Clip"),
                    pct(&rows[..2]),
                    i18n.tr("Highlight Clip"),
                    pct(&rows[254..])
                ));
            }
        }
    }

    let iso = props.iso.map(|v| format!("ISO {v}")).unwrap_or_default();
    let ink = to_color32(palette.secondary_text);
    let items: Vec<_> = [iso.as_str(), props.shutter, props.aperture]
        .into_iter()
        .filter(|v| !v.is_empty())
        .map(|s| {
            ui.painter()
                .layout_no_wrap(s.to_owned(), ui_font(11.0, Weight::Medium), ink)
        })
        .collect();
    let room = plot.width() - items.iter().map(|g| g.size().x).sum::<f32>();
    let gap = room.max(0.0) / items.len().saturating_sub(1).max(1) as f32;
    let mut x = left;
    let footer = Rect::from_min_max(
        Pos2::new(left, plot_box.bottom()),
        Pos2::new(plot.right(), card.bottom()),
    );
    let p = ui.painter().with_clip_rect(footer);
    for g in items {
        let size = g.size();
        p.galley(Pos2::new(x, footer.center().y - size.y * 0.5), g, ink);
        x += size.x + gap;
    }
}
