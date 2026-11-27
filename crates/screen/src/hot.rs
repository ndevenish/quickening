//! Hot pixels (docs/spotfinding.md §4): pixels that are strong on most frames. A Bragg
//! spot recurs at a pixel on a few percent of frames at most, even with preferred
//! orientation (albion, docs/validation.md §3), so a high fraction separates them.

use std::sync::atomic::{AtomicU32, Ordering};

/// Per-pixel counts of the frames on which each pixel is strong, shared by the workers.
#[derive(Debug)]
pub struct StrongCounts {
    counts: Vec<AtomicU32>,
}

impl StrongCounts {
    pub fn new(n_pixels: usize) -> Self {
        StrongCounts {
            counts: (0..n_pixels).map(|_| AtomicU32::new(0)).collect(),
        }
    }

    /// Count one frame's strong pixels (raster indices, each at most once).
    pub fn add(&self, strong: &[u32]) {
        for &i in strong {
            self.counts[i as usize].fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The counts, once all frames are added.
    pub fn counts(&self) -> Vec<u32> {
        self.counts
            .iter()
            .map(|c| c.load(Ordering::Relaxed))
            .collect()
    }
}

/// Hot pixels: strong on at least `fraction` of `n_frames` frames. `true` = hot.
pub fn hot_pixels(counts: &[u32], n_frames: usize, fraction: f64) -> Vec<bool> {
    if n_frames == 0 {
        return vec![false; counts.len()];
    }
    // At least one frame, so a pixel never strong is never hot.
    let min = ((fraction * n_frames as f64).ceil() as u64).max(1);
    counts.iter().map(|&c| u64::from(c) >= min).collect()
}

/// How many pixels are strong on at least each of `fractions` of `n_frames` frames, for
/// the log.
pub fn census(counts: &[u32], n_frames: usize, fractions: &[f64]) -> Vec<usize> {
    fractions
        .iter()
        .map(|&f| {
            hot_pixels(counts, n_frames, f)
                .iter()
                .filter(|&&h| h)
                .count()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_and_threshold() {
        let c = StrongCounts::new(6);
        for _ in 0..10 {
            c.add(&[0, 2]);
        }
        for _ in 0..5 {
            c.add(&[2, 3]);
        }
        c.add(&[5]);
        let counts = c.counts();
        assert_eq!(counts, [10, 0, 15, 5, 0, 1]);
        // 16 frames: ≥ 50% is 8 frames, ≥ 90% is 15 (rounded up).
        assert_eq!(
            hot_pixels(&counts, 16, 0.5),
            [true, false, true, false, false, false]
        );
        assert_eq!(
            hot_pixels(&counts, 16, 0.9),
            [false, false, true, false, false, false]
        );
        assert_eq!(census(&counts, 16, &[0.0, 0.5, 0.9]), [4, 2, 1]);
        assert!(hot_pixels(&counts, 0, 0.5).iter().all(|&h| !h));
    }
}
