//! Spot filters (docs/spotfinding.md §1 step 4).

use crate::Spot;

/// Size and peak–centroid filters, with DIALS' defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpotFilter {
    /// Minimum pixels per spot. DIALS' `Auto` is 3 for `SENSOR_PAD` panels (Eiger,
    /// Pilatus), else 6; see [`SpotFilter::auto_min_spot_size`].
    pub min_spot_size: u32,
    pub max_spot_size: u32,
    /// Maximum distance (px) between the peak pixel's centre and the centroid.
    pub max_separation: f64,
}

impl Default for SpotFilter {
    fn default() -> Self {
        SpotFilter {
            min_spot_size: 3,
            max_spot_size: 1000,
            max_separation: 2.0,
        }
    }
}

impl SpotFilter {
    /// DIALS' `min_spot_size = Auto` for a panel type.
    pub fn auto_min_spot_size(panel_type: &str) -> u32 {
        if panel_type == "SENSOR_PAD" { 3 } else { 6 }
    }

    pub fn accepts(&self, s: &Spot) -> bool {
        if s.n < self.min_spot_size || s.n > self.max_spot_size {
            return false;
        }
        let Some((cx, cy)) = s.centroid() else {
            return false;
        };
        let (px, py) = (f64::from(s.peak_xy.0) + 0.5, f64::from(s.peak_xy.1) + 0.5);
        ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() <= self.max_separation
    }
}
