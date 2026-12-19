//! Synthetic rotation shoeboxes for `quicken bench`: each rotation kernel
//! and its staged scalar reference run on the same boxes. Each run returns
//! one digest of output bits per box, so the two can be compared exactly.
use crate::rotation_box::ScanGeometry;
use crate::rotation_reference::{
    FitGrid, GRID, HALF, Kabsch, POINTS, Pixels, Spec, transform, transform_reference,
};
use crate::shoebox::{FOREGROUND, VALID, rotation_background, rotation_background_reference};
use quicken_index::detector::Panel;
use quicken_index::linalg::{V3, norm, normalize, scale};
use quicken_reflection::table::Shoebox;

/// The kernels timed by `quicken bench`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// The foreground/background mask plane of each box.
    MaskPlane,
    /// The robust Poisson GLM background.
    Background,
    /// The forward transform of the spot and its background.
    Transform,
    /// The profile fit against a fixed reference profile.
    Fit,
}

impl Kernel {
    pub const ALL: [Kernel; 4] = [
        Kernel::MaskPlane,
        Kernel::Background,
        Kernel::Transform,
        Kernel::Fit,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Kernel::MaskPlane => "rotation.mask_plane",
            Kernel::Background => "rotation.background",
            Kernel::Transform => "rotation.transform",
            Kernel::Fit => "rotation.fit",
        }
    }
}

#[derive(Debug)]
struct Case {
    s1: V3,
    phi: f64,
    shoebox: Shoebox,
    data: Vec<f64>,
    background: Vec<f64>,
    foreground: Vec<bool>,
    grid: Option<FitGrid>,
}

/// Boxes on a 9XYK-like sweep: an Eiger 9M with parallax at 200 mm,
/// 0.2° images, σ_b 0.03° and σ_m 0.4°.
#[derive(Debug)]
pub struct Workload {
    panel: Panel,
    s0: V3,
    axis: V3,
    spec: Spec,
    sigma_b: f64,
    profile: Vec<f64>,
    cases: Vec<Case>,
}

/// A deterministic generator, so every run times the same boxes.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f64 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
}

fn digest(words: impl IntoIterator<Item = u64>) -> u64 {
    words.into_iter().fold(0xcbf29ce484222325, |h, w| {
        (h ^ w).wrapping_mul(0x100000001b3)
    })
}

impl Workload {
    pub fn new(boxes: usize) -> Result<Self, String> {
        let pixel = 0.075;
        let size = [3108usize, 3262];
        let panel = Panel::new(
            [
                -(size[0] as f64) * pixel / 2.,
                size[1] as f64 * pixel / 2.,
                -200.,
            ],
            [1., 0., 0.],
            [0., -1., 0.],
            [pixel; 2],
            size,
            Some((3.96, 0.45)),
        )?;
        let s0 = [0., 0., -1. / 0.9763];
        let axis = [1., 0., 0.];
        let oscillation = 0.2f64.to_radians();
        let (sigma_b, sigma_m) = (0.03f64.to_radians(), 0.4f64.to_radians());
        let spec = Spec {
            sigma_b,
            sigma_m,
            n_sigma: 4.5,
            first_frame: 0,
            first_angle: 0.,
            oscillation,
        };
        let mut w = Self {
            panel,
            s0,
            axis,
            spec,
            sigma_b,
            profile: gaussian_profile(),
            cases: Vec::with_capacity(boxes),
        };
        let mut rng = Lcg(0x9e3779b97f4a7c15);
        while w.cases.len() < boxes {
            let px = [
                50. + rng.next() * (size[0] as f64 - 100.),
                50. + rng.next() * (size[1] as f64 - 100.),
            ];
            let lab = w.panel.mm_to_lab(w.panel.px_to_mm(px));
            let s1 = scale(normalize(lab), norm(s0));
            let frame = 100. + rng.next() * 1600.;
            let geometry = w.scan().bounds(s1, frame)?;
            if geometry.zeta.abs() < 0.05 {
                continue;
            }
            let case = w.case(s1, frame * oscillation, geometry.bbox, &mut rng)?;
            w.cases.push(case);
        }
        Ok(w)
    }

    fn scan(&self) -> ScanGeometry<'_> {
        ScanGeometry {
            panel: &self.panel,
            beam: self.s0,
            axis: self.axis,
            frames: [0, 1800],
            oscillation: self.spec.oscillation,
            sigma_b: self.sigma_b,
            sigma_m: self.spec.sigma_m,
        }
    }

    fn case(&self, s1: V3, phi: f64, bbox: [i32; 6], rng: &mut Lcg) -> Result<Case, String> {
        let plane = self.scan().mask_plane(s1, bbox)?;
        let [x0, x1, y0, y1, z0, z1] = bbox;
        let (w, h, d) = ((x1 - x0) as usize, (y1 - y0) as usize, (z1 - z0) as usize);
        let mask: Vec<u8> = plane.repeat(d).iter().map(|&m| m | VALID).collect();
        let (cx, cy, cz) = (w as f64 / 2., h as f64 / 2., d as f64 / 2.);
        let data: Vec<f32> = (0..w * h * d)
            .map(|i| {
                let (x, y, z) = ((i % w) as f64, (i / w % h) as f64, (i / (w * h)) as f64);
                let r2 =
                    ((x - cx) / 1.5).powi(2) + ((y - cy) / 1.5).powi(2) + ((z - cz) / 2.).powi(2);
                (0.4 + 60. * (-r2 / 2.).exp() + 1.5 * rng.next()).floor() as f32
            })
            .collect();
        let mut shoebox = Shoebox {
            panel: 0,
            bbox,
            background: vec![0.; data.len()],
            data,
            mask,
        };
        rotation_background(&mut shoebox)?;
        let cs = Kabsch::new(self.axis, self.s0, s1, phi);
        let grid = FitGrid::transform(&self.spec, &self.panel, &cs, &shoebox);
        Ok(Case {
            s1,
            phi,
            data: shoebox.data.iter().map(|&v| f64::from(v)).collect(),
            background: shoebox.background.iter().map(|&v| f64::from(v)).collect(),
            foreground: shoebox
                .mask
                .iter()
                .map(|&c| c & (VALID | FOREGROUND) == VALID | FOREGROUND)
                .collect(),
            shoebox,
            grid,
        })
    }

    pub fn boxes(&self) -> usize {
        self.cases.len()
    }

    pub fn voxels(&self) -> usize {
        self.cases.iter().map(|c| c.shoebox.data.len()).sum()
    }

    /// Run `kernel` (or its staged reference) on every box.
    pub fn run(&self, kernel: Kernel, reference: bool) -> Vec<u64> {
        let scan = self.scan();
        self.cases
            .iter()
            .map(|c| {
                let cs = || Kabsch::new(self.axis, self.s0, c.s1, c.phi);
                match kernel {
                    Kernel::MaskPlane => {
                        let bbox = c.shoebox.bbox;
                        let plane = if reference {
                            scan.mask_plane_reference(c.s1, bbox)
                        } else {
                            scan.mask_plane(c.s1, bbox)
                        };
                        digest(plane.unwrap_or_default().into_iter().map(u64::from))
                    }
                    Kernel::Background => {
                        let mut sb = c.shoebox.clone();
                        let ok = if reference {
                            rotation_background_reference(&mut sb)
                        } else {
                            rotation_background(&mut sb)
                        };
                        digest([u64::from(ok.is_ok()), u64::from(sb.background[0].to_bits())])
                    }
                    Kernel::Transform => {
                        let pixels = Pixels {
                            bbox: c.shoebox.bbox,
                            data: &c.data,
                            background: Some(&c.background),
                            mask: &c.foreground,
                        };
                        let out = if reference {
                            transform_reference(&self.spec, &self.panel, &cs(), pixels)
                        } else {
                            transform(&self.spec, &self.panel, &cs(), pixels)
                        };
                        let (p, b) = out.unwrap_or_default();
                        digest(p.iter().chain(b.iter().flatten()).map(|v| v.to_bits()))
                    }
                    Kernel::Fit => {
                        let fit = c.grid.as_ref().and_then(|g| {
                            if reference {
                                g.fit_reference(&self.spec, &cs(), &self.profile)
                            } else {
                                g.fit(&self.spec, &cs(), &self.profile)
                            }
                        });
                        fit.map_or(0, |f| {
                            digest([f.intensity, f.variance, f.correlation].map(f64::to_bits))
                        })
                    }
                }
            })
            .collect()
    }
}

/// A unit-sum Gaussian on the profile grid, standing in for a reference.
fn gaussian_profile() -> Vec<f64> {
    let mut p: Vec<f64> = (0..POINTS)
        .map(|i| {
            let c = [i % GRID, i / GRID % GRID, i / (GRID * GRID)].map(|k| k as f64 - HALF as f64);
            (-(c[0] * c[0] + c[1] * c[1] + c[2] * c[2]) / 4.).exp()
        })
        .collect();
    let total: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= total);
    p
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kernels_match_their_references() {
        let w = Workload::new(24).unwrap();
        assert_eq!(w.boxes(), 24);
        assert!(w.cases.iter().all(|c| c.grid.is_some()));
        for kernel in Kernel::ALL {
            assert_eq!(
                w.run(kernel, false),
                w.run(kernel, true),
                "{}",
                kernel.name()
            );
        }
    }
}
