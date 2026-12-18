//! Monochromatic beam (dxtbx `Beam`).

use serde::{Deserialize, Serialize};

use crate::geometry::{Vec3, length, scale};

fn monochromatic() -> String {
    "monochromatic".into()
}

/// A monochromatic X-ray beam. Field order is dxtbx's `to_dict` order.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Beam {
    #[serde(rename = "__id__", default = "monochromatic")]
    pub id: String,
    /// Unit vector from sample towards source (dxtbx convention).
    pub direction: Vec3,
    /// Wavelength in Å.
    pub wavelength: f64,
    pub divergence: f64,
    pub sigma_divergence: f64,
    pub polarization_normal: Vec3,
    pub polarization_fraction: f64,
    pub flux: f64,
    pub transmission: f64,
    pub probe: String,
    pub sample_to_source_distance: f64,
    /// Incident wavevectors at consecutive image boundaries, in inverse Å.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub s0_at_scan_points: Vec<Vec3>,
}

impl Beam {
    /// The beam vector s0 = -direction / λ (Å⁻¹), pointing from source to sample.
    pub fn s0(&self) -> Vec3 {
        let d = self.direction;
        scale(d, -1.0 / (length(d) * self.wavelength))
    }
}
