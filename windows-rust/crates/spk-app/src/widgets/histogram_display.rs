//! Display transform for the SDR inspector. It acts on measured counts, not on image pixels.
//! Reference: SpektraLab 7c3196a, HistogramPlot.swift (HistogramDisplay).
use std::sync::OnceLock;

pub(super) const BINS: usize = 256;
pub(super) const CHANNELS: usize = 4;

pub(super) struct SdrDisplay {
    pub rows: [[f32; BINS]; CHANNELS],
    pub counts: [u32; BINS * CHANNELS],
}

fn kernel(sigma: f32) -> Vec<f32> {
    let radius = (3.0 * sigma) as i32 + 1;
    let mut values: Vec<_> = (-radius..=radius)
        .map(|k| (-0.5 * (k as f32 / sigma).powi(2)).exp())
        .collect();
    let sum: f32 = values.iter().sum();
    for v in &mut values {
        *v /= sum;
    }
    values
}

fn smooth(values: &[f32; BINS], filter: &[f32], i: usize) -> f32 {
    let radius = filter.len() / 2;
    let index = i as isize - radius as isize;
    if i >= radius && i + radius < BINS {
        values[i - radius..=i + radius]
            .iter()
            .zip(filter)
            .map(|(n, k)| n * k)
            .sum()
    } else {
        filter
            .iter()
            .enumerate()
            .map(|(j, k)| k * values[(index + j as isize).clamp(0, BINS as isize - 1) as usize])
            .sum()
    }
}

impl SdrDisplay {
    pub(super) fn new(counts: [u32; BINS * CHANNELS]) -> Self {
        static FILTERS: OnceLock<(Vec<f32>, Vec<f32>)> = OnceLock::new();
        let (fine, broad) = FILTERS.get_or_init(|| (kernel(1.2), kernel(6.0)));
        let mut rows = [[0.0; BINS]; CHANNELS];
        let mut peak = 1.0_f32;
        for (samples, row) in counts.chunks_exact(BINS).zip(&mut rows) {
            // Omit hard clip spikes only from the displayed curve. Retain original counts
            // for the pointer's diagnostics and for cache invalidation.
            let values: [f32; BINS] = std::array::from_fn(|i| {
                if (2..254).contains(&i) {
                    samples[i] as f32
                } else {
                    0.0
                }
            });
            for (i, y) in row.iter_mut().enumerate() {
                *y = smooth(&values, fine, i);
                peak = peak.max(smooth(&values, broad, i));
            }
        }
        let scale = 1.0 / (peak * 1.1);
        for v in rows.iter_mut().flatten() {
            *v = (*v * scale).sqrt().min(1.0);
        }
        Self { rows, counts }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn flat_midtones_and_weaker_channels_share_one_compressed_scale() {
        let mut counts = [0; BINS * CHANNELS];
        counts[..256].fill(100);
        counts[256..512].fill(4);
        let shown = SdrDisplay::new(counts);
        assert!((shown.rows[0][128] - (100.0_f32 / 110.0).sqrt()).abs() < 1e-5);
        assert!((shown.rows[1][128] / shown.rows[0][128] - 0.2).abs() < 1e-5);
    }
    #[test]
    fn pure_endpoint_spikes_never_suppress_a_narrow_midtones_peak() {
        let mut counts = [0; BINS * CHANNELS];
        counts[0] = u32::MAX;
        counts[1] = u32::MAX;
        counts[254] = u32::MAX;
        counts[255] = u32::MAX;
        let blank = SdrDisplay::new(counts);
        assert!(blank.rows.iter().flatten().all(|v| *v == 0.0));
        counts[121] = 100;
        let shown = SdrDisplay::new(counts);
        assert_eq!(shown.rows[0][121], 1.0);
        assert!(shown.rows[0][118] > 0.0);
        assert_eq!(shown.rows[0][126], 0.0);
    }
}
