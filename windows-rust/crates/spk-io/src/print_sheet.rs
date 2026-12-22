//! Exact 13-paper `PrintSheetComposer` (`PrintSheetComposer.swift` + `PrintLayout.swift` §8.2):
//! - Consumes authoritative [`PrintSheetPlan`] rectangles (`sheet`, `cell`, `area`, `placed`, `picture`)
//! - Supports all 13 [`PrintPaper`] sizes (`A5, A4, A3, A3+, Letter, Legal, Tabloid, 4×6 in, 5×7 in,
//!   8×10 in, 11×14 in, 13×19 in, Custom`), linked/unlinked margins (`0..1000 mm`), white inner
//!   photo border (`0..50 mm`), `Fit` / `Fill` placement, `3×3` position grid, `72..1200 PPI`,
//!   and SDR `JPEG` (8-bit) / `TIFF` (16-bit) output.

use image::imageops::FilterType;
use image::{ImageBuffer, Rgba};

use spk_contracts::model::{ExportFormat, PrintLayout, PrintRefusal, PrintSheetPlan};
use spk_contracts::SpkError;

/// Default maximum sheet megapixel safety cap (`200 MP`, matching `PrintLayout` desktop limit).
pub const DEFAULT_PRINT_SHEET_LIMIT_MP: f64 = 200.0;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PrintSheetBuffer {
    Rgba8 {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    Rgba16 {
        width: u32,
        height: u32,
        pixels: Vec<u16>,
    },
}

impl PrintSheetBuffer {
    pub fn width(&self) -> u32 {
        match self {
            Self::Rgba8 { width, .. } | Self::Rgba16 { width, .. } => *width,
        }
    }

    pub fn height(&self) -> u32 {
        match self {
            Self::Rgba8 { height, .. } | Self::Rgba16 { height, .. } => *height,
        }
    }

    pub fn bit_depth(&self) -> u8 {
        match self {
            Self::Rgba8 { .. } => 8,
            Self::Rgba16 { .. } => 16,
        }
    }
}

pub struct PrintSheetComposer;

impl PrintSheetComposer {
    /// Print Layout exports strictly SDR `JPEG` (8-bit) or `TIFF` (16-bit) (`windows_architecture.md` §4.3).
    pub fn validate_format(format: ExportFormat) -> Result<(), SpkError> {
        match format {
            ExportFormat::JPEG | ExportFormat::TIFF => Ok(()),
            other => Err(SpkError::InvalidParam(format!(
                "Print Layout supports SDR JPEG or TIFF 16-bit output, not {}",
                other.title()
            ))),
        }
    }

    /// Formats a human-readable refusal message from [`PrintRefusal`].
    pub fn refusal_message(refusal: &PrintRefusal) -> String {
        match refusal {
            PrintRefusal::NoRoom => {
                "Margins and photo border leave no printable room on the selected paper".to_owned()
            }
            PrintRefusal::NoPicture => "Cannot compose an empty 0x0 picture onto a print sheet".to_owned(),
            PrintRefusal::TooLarge { megapixels, limit } => format!(
                "Print sheet requires {megapixels:.1} MP, exceeding the {limit:.0} MP limit"
            ),
            PrintRefusal::FillTooLarge { megapixels, limit } => format!(
                "Fill placement requires {megapixels:.1} MP before cropping, exceeding the {limit:.0} MP limit"
            ),
        }
    }

    /// Estimates working memory in bytes beside the source picture (`PrintSheetComposer.swift:48-53`).
    pub fn working_bytes(plan: &PrintSheetPlan, bits_per_channel: u8) -> u64 {
        let bpp = (bits_per_channel as u64) / 2; // 4 bytes for 8-bit RGBA, 8 bytes for 16-bit RGBA
        let sheet = (plan.sheet_width_px as u64) * (plan.sheet_height_px as u64) * bpp;
        let fill = if plan.picture == plan.placed {
            0
        } else {
            (plan.placed.width().max(0) as u64) * (plan.placed.height().max(0) as u64) * bpp
        };
        let encoder_overhead = sheet * if bits_per_channel == 16 { 6 } else { 3 } / 10;
        sheet + encoder_overhead + fill
    }

    /// Computes the maximum pixel dimensions `(target_w, target_h)` the engine/exporter needs to
    /// render for `layout`, never exceeding `(source_w, source_h)` (`PrintSheetPlan.effectivePPI`).
    pub fn target_render_dimensions(
        layout: &PrintLayout,
        source_w: u32,
        source_h: u32,
        limit_mp: f64,
    ) -> Result<(PrintSheetPlan, u32, u32), SpkError> {
        let plan = PrintSheetPlan::make(layout, source_w, source_h, limit_mp);
        if let Some(refusal) = &plan.refusal {
            return Err(SpkError::InvalidParam(Self::refusal_message(refusal)));
        }
        let placed_w = plan.placed.width().max(1) as u32;
        let placed_h = plan.placed.height().max(1) as u32;
        // Never ask the darkroom render to upscale beyond source pixels; PrintSheetComposer scales on sheet if needed.
        if placed_w >= source_w || placed_h >= source_h {
            Ok((plan, source_w, source_h))
        } else {
            Ok((plan, placed_w, placed_h))
        }
    }

    fn validate_plan_geometry(plan: &PrintSheetPlan) -> Result<(), SpkError> {
        if let Some(refusal) = &plan.refusal {
            return Err(SpkError::InvalidParam(Self::refusal_message(refusal)));
        }
        let r = plan.picture;
        let p = plan.placed;
        if r.is_empty()
            || p.is_empty()
            || r.min_x < 0
            || r.min_y < 0
            || (r.max_x as u32) > plan.sheet_width_px
            || (r.max_y as u32) > plan.sheet_height_px
        {
            return Err(SpkError::InvalidParam(Self::refusal_message(&PrintRefusal::NoRoom)));
        }
        if r.min_x < p.min_x || r.min_y < p.min_y || r.max_x > p.max_x || r.max_y > p.max_y {
            return Err(SpkError::InvalidParam(
                "Picture rectangle on sheet is not contained inside placed rectangle".into(),
            ));
        }
        Ok(())
    }

    /// Composes an 8-bit RGBA picture onto paper white (`[255, 255, 255, 255]`) according to `plan`.
    pub fn compose_rgba8(
        pic_rgba8: &[u8],
        pic_w: u32,
        pic_h: u32,
        plan: &PrintSheetPlan,
    ) -> Result<Vec<u8>, SpkError> {
        Self::validate_plan_geometry(plan)?;
        let expected = (pic_w as usize)
            .checked_mul(pic_h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| SpkError::InvalidParam("Picture dimension overflow".into()))?;
        if pic_rgba8.len() != expected || pic_w == 0 || pic_h == 0 {
            return Err(SpkError::InvalidParam(format!(
                "Invalid 8-bit RGBA picture buffer ({} bytes for {}x{})",
                pic_rgba8.len(),
                pic_w,
                pic_h
            )));
        }

        let sheet_w = plan.sheet_width_px as usize;
        let sheet_h = plan.sheet_height_px as usize;
        let sheet_bytes = sheet_w
            .checked_mul(sheet_h)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| SpkError::Io("Print sheet memory overflow".into()))?;

        // Fill entire sheet (outer margins + inner white photo border) with paper white 0xFF
        let mut sheet = vec![0xFFu8; sheet_bytes];

        let r = plan.picture;
        let p = plan.placed;
        let pw = p.width() as u32;
        let ph = p.height() as u32;
        let rw = r.width() as usize;
        let rh = r.height() as usize;

        let copy_rect = |src_buf: &[u8], src_w: usize, src_x0: usize, src_y0: usize, dst: &mut [u8]| {
            for dy in 0..rh {
                let sy = src_y0 + dy;
                let ty = (r.min_y as usize) + dy;
                let src_off = (sy * src_w + src_x0) * 4;
                let dst_off = (ty * sheet_w + (r.min_x as usize)) * 4;
                dst[dst_off..dst_off + rw * 4].copy_from_slice(&src_buf[src_off..src_off + rw * 4]);
            }
        };

        if pic_w == pw && pic_h == ph {
            copy_rect(
                pic_rgba8,
                pw as usize,
                (r.min_x - p.min_x) as usize,
                (r.min_y - p.min_y) as usize,
                &mut sheet,
            );
        } else {
            let src_img = ImageBuffer::<Rgba<u8>, &[u8]>::from_raw(pic_w, pic_h, pic_rgba8)
                .ok_or_else(|| SpkError::InvalidParam("Failed wrapping 8-bit picture buffer".into()))?;
            let scaled = image::imageops::resize(&src_img, pw, ph, FilterType::Lanczos3);
            copy_rect(
                scaled.as_raw(),
                pw as usize,
                (r.min_x - p.min_x) as usize,
                (r.min_y - p.min_y) as usize,
                &mut sheet,
            );
        }

        Ok(sheet)
    }

    /// Composes a 16-bit RGBA picture onto paper white (`[65535, 65535, 65535, 65535]`) according to `plan`.
    pub fn compose_rgba16(
        pic_rgba16: &[u16],
        pic_w: u32,
        pic_h: u32,
        plan: &PrintSheetPlan,
    ) -> Result<Vec<u16>, SpkError> {
        Self::validate_plan_geometry(plan)?;
        let expected = (pic_w as usize)
            .checked_mul(pic_h as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| SpkError::InvalidParam("Picture dimension overflow".into()))?;
        if pic_rgba16.len() != expected || pic_w == 0 || pic_h == 0 {
            return Err(SpkError::InvalidParam(format!(
                "Invalid 16-bit RGBA picture buffer ({} u16s for {}x{})",
                pic_rgba16.len(),
                pic_w,
                pic_h
            )));
        }

        let sheet_w = plan.sheet_width_px as usize;
        let sheet_h = plan.sheet_height_px as usize;
        let sheet_u16_len = sheet_w
            .checked_mul(sheet_h)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| SpkError::Io("Print sheet memory overflow".into()))?;

        // Fill entire sheet (outer margins + inner white photo border) with 16-bit paper white 0xFFFF
        let mut sheet = vec![0xFFFFu16; sheet_u16_len];

        let r = plan.picture;
        let p = plan.placed;
        let pw = p.width() as u32;
        let ph = p.height() as u32;
        let rw = r.width() as usize;
        let rh = r.height() as usize;

        let copy_rect = |src_buf: &[u16], src_w: usize, src_x0: usize, src_y0: usize, dst: &mut [u16]| {
            for dy in 0..rh {
                let sy = src_y0 + dy;
                let ty = (r.min_y as usize) + dy;
                let src_off = (sy * src_w + src_x0) * 4;
                let dst_off = (ty * sheet_w + (r.min_x as usize)) * 4;
                dst[dst_off..dst_off + rw * 4].copy_from_slice(&src_buf[src_off..src_off + rw * 4]);
            }
        };

        if pic_w == pw && pic_h == ph {
            copy_rect(
                pic_rgba16,
                pw as usize,
                (r.min_x - p.min_x) as usize,
                (r.min_y - p.min_y) as usize,
                &mut sheet,
            );
        } else {
            let src_img = ImageBuffer::<Rgba<u16>, &[u16]>::from_raw(pic_w, pic_h, pic_rgba16)
                .ok_or_else(|| SpkError::InvalidParam("Failed wrapping 16-bit picture buffer".into()))?;
            let scaled = image::imageops::resize(&src_img, pw, ph, FilterType::Lanczos3);
            copy_rect(
                scaled.as_raw(),
                pw as usize,
                (r.min_x - p.min_x) as usize,
                (r.min_y - p.min_y) as usize,
                &mut sheet,
            );
        }

        Ok(sheet)
    }

    pub fn compose(picture: &PrintSheetBuffer, plan: &PrintSheetPlan) -> Result<PrintSheetBuffer, SpkError> {
        match picture {
            PrintSheetBuffer::Rgba8 {
                width,
                height,
                pixels,
            } => {
                let sheet = Self::compose_rgba8(pixels, *width, *height, plan)?;
                Ok(PrintSheetBuffer::Rgba8 {
                    width: plan.sheet_width_px,
                    height: plan.sheet_height_px,
                    pixels: sheet,
                })
            }
            PrintSheetBuffer::Rgba16 {
                width,
                height,
                pixels,
            } => {
                let sheet = Self::compose_rgba16(pixels, *width, *height, plan)?;
                Ok(PrintSheetBuffer::Rgba16 {
                    width: plan.sheet_width_px,
                    height: plan.sheet_height_px,
                    pixels: sheet,
                })
            }
        }
    }
}
