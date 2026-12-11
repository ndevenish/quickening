//! What to simulate. Plain data: the `quicken sim` command fills it from PHIL.

use crate::detector::Preset;
use crate::math::{M3, V3};

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub seed: u64,
    pub mode: Mode,
    /// Nominal wavelength (Å).
    pub wavelength: f64,
    /// Fraction of polarisation in the plane normal to (0, 1, 0).
    pub polarization: f64,
    /// Beam divergence, σ (degrees): the angular spread of a spot.
    pub divergence_deg: f64,
    /// Beam size at the sample, σ (mm).
    pub beam_size_mm: f64,
    pub detector: Preset,
    /// Sample–detector distance (mm).
    pub distance: f64,
    /// Beam centre (px).
    pub beam_centre: [f64; 2],
    pub saturation_value: u32,
    /// 16 or 32.
    pub bit_depth: u32,
    /// Frame time (s), written to the NeXus file.
    pub exposure_time: f64,
    /// Mosaic spread, σ (degrees).
    pub mosaicity_deg: f64,
    /// Prediction limit (Å).
    pub d_min: f64,
    pub background: Background,
    pub scale: Scale,
}

#[derive(Debug, Clone, PartialEq)]
pub enum Mode {
    Rotation(RotationConfig),
    Stills(StillsConfig),
}

impl Mode {
    pub fn n_images(&self) -> usize {
        match self {
            Mode::Rotation(r) => r.n_images,
            Mode::Stills(s) => s.n_images,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct RotationConfig {
    /// Rotation axis (dxtbx lab frame).
    pub axis: V3,
    /// Start angle and oscillation width per image (degrees).
    pub start: f64,
    pub width: f64,
    pub n_images: usize,
    /// The crystal's `U`; `None` for a random orientation from the seed.
    pub orientation: Option<M3>,
    /// The amplitude of the illuminated-volume variation over the sweep (0 = none).
    pub scale_variation: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct StillsConfig {
    pub n_images: usize,
    /// The fraction of frames with a crystal.
    pub hit_rate: f64,
    /// Lognormal σ of the crystal volume factor (mean 1).
    pub size_sigma: f64,
    /// Relative σ of each cell length (equal lengths stay equal).
    pub cell_sigma: f64,
    /// Mosaic domain size (Å); 0 for none.
    pub domain_size: f64,
    /// Relative σ of the beam's spectrum within a shot (partiality width).
    pub bandwidth: f64,
    /// Relative σ of the shot-to-shot wavelength.
    pub wavelength_sigma: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Background {
    /// Air scatter at the beam (counts/pixel/image, normal incidence at the
    /// detector distance).
    pub air: f64,
    pub rings: Vec<Ring>,
    pub beamstop: Option<Beamstop>,
}

/// A powder or solvent ring.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ring {
    /// d spacing (Å).
    pub d: f64,
    /// Gaussian σ in d* (Å⁻¹).
    pub width: f64,
    /// Peak counts/pixel/image (normal incidence at the detector distance).
    pub intensity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Beamstop {
    /// Shadow radius on the detector (mm).
    pub radius_mm: f64,
    /// The arm: direction on the detector (degrees from the fast axis) and width (mm);
    /// width 0 for no arm.
    pub arm_angle_deg: f64,
    pub arm_width_mm: f64,
    /// Fraction transmitted through the shadow.
    pub transmission: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scale {
    /// Photons per unit of (intensity × geometric factors).
    Fixed(f64),
    /// Choose k so that ideal processing reaches CC½ = `cc_half` at `d` (docs/sim.md §3).
    Calibrate {
        d: f64,
        cc_half: f64,
        relative_error: f64,
    },
}

/// Hexagonal ice rings (the d spacings DIALS' ice-ring filter uses), with relative
/// powder intensities.
pub const ICE_RINGS: &[(f64, f64)] = &[
    (3.897, 1.00),
    (3.669, 0.60),
    (3.441, 0.70),
    (2.671, 0.25),
    (2.249, 0.35),
    (2.072, 0.25),
    (1.948, 0.05),
    (1.918, 0.15),
    (1.883, 0.10),
    (1.721, 0.05),
];
