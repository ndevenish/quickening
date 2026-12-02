//! One crystal through DIALS' `EllipsoidIntegrator.run` (docs/dials-integration.md
//! §3): macro cycles of reindexing, outlier rejection, initial integration of the
//! strong spots and refinement; then prediction and integration of every reflection.

use quicken_index::linalg::{M3, V3, add, dot, inverse, mat_vec, norm, normalize, scale, sub};
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::table::{Shoebox, flags};

use crate::geometry::{Setup, angle};
use crate::mcd::{fast_mcd, maha_dist_sq};
use crate::model::{self, Kind, Mosaicity, Predicted};
use crate::radial::RadialProfile;
use crate::refiner::{self, Solver, SpotData, Stage};
use crate::shoebox::{self, BackgroundModel, PanelImage};
use crate::stats::{FULL_PARTIALITY, chisq_quantile};

/// More DIALS reflection flags.
pub mod more_flags {
    pub const REFERENCE_SPOT: u64 = 1 << 6;
    pub const DONT_INTEGRATE: u64 = 1 << 7;
    pub const INTEGRATED_SUM: u64 = 1 << 8;
    pub const OVERLOADED: u64 = 1 << 10;
    pub const FAILED_DURING_BACKGROUND_MODELLING: u64 = 1 << 18;
    pub const FAILED_DURING_SUMMATION: u64 = 1 << 19;
}
use more_flags::*;

/// `profile.ellipsoid` parameters, and `prediction.d_min`.
#[derive(Debug, Clone)]
pub struct Params {
    pub background: BackgroundModel,
    pub model: Kind,
    pub n_macro_cycles: usize,
    pub n_cycles: usize,
    pub min_n_reflections: usize,
    pub max_iter: usize,
    pub ll_tolerance: f64,
    pub mosaicity_max_limit: f64,
    pub max_cell_volume_change_fraction: f64,
    pub max_separation: f64,
    pub outlier_probability: f64,
    pub fail_on_bad_index: bool,
    pub d_min: Option<f64>,
    pub prediction_probability: f64,
}

impl Default for Params {
    fn default() -> Params {
        Params {
            background: BackgroundModel::Glm,
            model: Kind::Simple6,
            n_macro_cycles: 3,
            n_cycles: 1,
            min_n_reflections: 10,
            max_iter: 100,
            ll_tolerance: 1e-3,
            mosaicity_max_limit: 0.004,
            max_cell_volume_change_fraction: 0.2,
            max_separation: 2.0,
            outlier_probability: 0.975,
            fail_on_bad_index: false,
            d_min: None,
            prediction_probability: FULL_PARTIALITY,
        }
    }
}

/// The crystal's space group and the reciprocal metrics it allows.
#[derive(Debug, Clone)]
pub struct Symmetry {
    pub group: SpaceGroup,
    pub metric_basis: Vec<M3>,
}

/// One indexed strong spot.
#[derive(Debug, Clone)]
pub struct Strong {
    pub panel: usize,
    pub xyzobs_px: V3,
    pub hkl: [i32; 3],
    pub flags: u64,
    pub shoebox: Shoebox,
}

/// One integrated reflection.
#[derive(Debug, Clone)]
pub struct Row {
    pub pred: Predicted,
    pub d: f64,
    pub bbox: [i32; 6],
    pub flags: u64,
    pub intensity: (f64, f64),
    pub background: (f64, f64),
    pub background_mean: f64,
    pub lp: f64,
    pub qe: Option<f64>,
    pub partiality: (f64, f64),
    pub xyzobs_px: (V3, V3),
    pub xyzobs_mm: (V3, V3),
}

/// A crystal's integration result.
#[derive(Debug, Clone)]
pub struct Integrated {
    pub a: M3,
    pub model: Mosaicity,
    pub rows: Vec<Row>,
    /// Pixel RMSDs before and after the last refinement.
    pub rmsd: ([f64; 2], [f64; 2]),
}

impl Integrated {
    pub fn n_integrated(&self) -> usize {
        self.rows
            .iter()
            .filter(|r| r.flags & INTEGRATED_SUM != 0)
            .count()
    }

    /// Mean I/σ of the summation-integrated reflections (DIALS' summary).
    pub fn i_over_sigma(&self) -> f64 {
        let v: Vec<f64> = self
            .rows
            .iter()
            .filter(|r| r.flags & INTEGRATED_SUM != 0 && r.intensity.1 > 0.0)
            .map(|r| r.intensity.0 / r.intensity.1.sqrt())
            .collect();
        v.iter().sum::<f64>() / v.len() as f64
    }
}

/// A spot after preprocessing: reindexed, predicted, filtered and integrated.
#[derive(Debug, Clone)]
struct Reference {
    hkl: [i32; 3],
    panel: usize,
    flags: u64,
    xyzobs_px: V3,
    xyzcal_px: V3,
    shoebox: Shoebox,
}

/// Elapsed worker time accumulated for one crystal, including failed stages.
#[derive(Debug, Default)]
pub struct Profile {
    pub preprocess: std::time::Duration,
    pub refinement: std::time::Duration,
    pub prediction: std::time::Duration,
    pub summation: std::time::Duration,
}

struct Phase<'a>(&'a mut std::time::Duration, std::time::Instant);

impl<'a> Phase<'a> {
    fn start(slot: Option<&'a mut std::time::Duration>) -> Option<Self> {
        slot.map(|slot| Self(slot, std::time::Instant::now()))
    }
}

impl Drop for Phase<'_> {
    fn drop(&mut self) {
        *self.0 += self.1.elapsed();
    }
}

/// Integrate one still crystal (`a`: columns `a*, b*, c*`) on its image.
pub fn integrate(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    sym: &Symmetry,
    spots: &[Strong],
    params: &Params,
) -> Result<Integrated, String> {
    let radial = match params.background {
        BackgroundModel::Radial => Some(radial_profile(setup, image)?),
        _ => None,
    };
    integrate_profiled(setup, image, a, sym, spots, params, radial.as_ref(), None)
}

/// Integrate a single still crystal and optionally time its stages. `radial` is the
/// image's [`radial_profile`], required by the `Radial` background and ignored otherwise:
/// crystals on one image share it.
#[allow(clippy::too_many_arguments)]
pub fn integrate_profiled(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    sym: &Symmetry,
    spots: &[Strong],
    params: &Params,
    radial: Option<&RadialProfile>,
    mut profile: Option<&mut Profile>,
) -> Result<Integrated, String> {
    if params.background == BackgroundModel::Radial && radial.is_none() {
        return Err("the radial background needs the image's radial profile".into());
    }
    let mut a = a;
    let mut init: Vec<Strong> = spots.to_vec();
    let mut model: Option<Mosaicity> = None;
    let mut reference = Vec::new();
    let mut rmsd = ([0.0; 2], [0.0; 2]);
    let solver = Solver {
        max_iter: params.max_iter,
        ll_tolerance: params.ll_tolerance,
    };
    for _ in 0..params.n_macro_cycles {
        let prep = Phase::start(profile.as_deref_mut().map(|p| &mut p.preprocess));
        let (refs, sigma_d) = preprocess(setup, image, &a, &mut init, params, radial)?;
        drop(prep);
        let _refinement = Phase::start(profile.as_deref_mut().map(|p| &mut p.refinement));
        let mut data = refs
            .iter()
            .map(|r| {
                let (rr, ctot, mobs, sobs) =
                    refiner::reflection_statistics(setup, r.xyzobs_px, &r.shoebox)?;
                if ctot.is_nan() || ctot <= 0.0 {
                    return Err(
                        "Strong spot found with <= 0 counts! Check spotfinding results".to_string(),
                    );
                }
                if !(sobs[0][0] > 0.0 && sobs[1][1] > 0.0) {
                    return Err("Strong spot variance <= 0. Check spotfinding results".to_string());
                }
                Ok(SpotData {
                    hkl: r.hkl,
                    r: rr,
                    ctot,
                    mobs,
                    sobs,
                })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let mut ctot: Vec<f64> = data.iter().map(|d| d.ctot).collect();
        refiner::damp_weights(&mut ctot);
        for (d, c) in data.iter_mut().zip(ctot) {
            d.ctot = c;
        }
        let m = model.get_or_insert_with(|| Mosaicity::from_sigma_d(params.model, sigma_d));
        m.n_obs = data.len();
        let before = refiner::rmsd_px(setup, &data, &a, &m.sigma()).unwrap_or([0.0; 2]);
        for _ in 0..params.n_cycles {
            refiner::refine(
                setup,
                &data,
                &mut a,
                &sym.metric_basis,
                m,
                Stage::Profile,
                solver,
            )?;
            m.check(params.mosaicity_max_limit)?;
            let v0 = volume(&a);
            refiner::refine(
                setup,
                &data,
                &mut a,
                &sym.metric_basis,
                m,
                Stage::Crystal,
                solver,
            )?;
            let v1 = volume(&a);
            let f = (v1 - v0).abs() / v0;
            if f > params.max_cell_volume_change_fraction {
                return Err(format!(
                    "Cell volume change fraction ({f:.2}) greater than {} (max_cell_volume_change_fraction) in this cycle\n  Initial cell volume {v0:.2}, final cell volume {v1:.2}",
                    params.max_cell_volume_change_fraction
                ));
            }
        }
        let after = refiner::rmsd_px(setup, &data, &a, &m.sigma()).unwrap_or([0.0; 2]);
        rmsd = (before, after);
        reference = refs;
        // The references' predictions with the refined crystal, for matching.
        for r in &mut reference {
            let s2 = add(setup.s0, mat_vec(&a, r.hkl.map(f64::from)));
            let s1 = scale(normalize(s2), norm(setup.s0));
            if let Some(px) = setup.panels[r.panel].ray_px(s1) {
                r.xyzcal_px = [px[0], px[1], 0.0];
            }
        }
    }
    let model = model.ok_or("no macro cycles")?;
    let sigma = model.sigma();

    // Predict.
    let prediction = Phase::start(profile.as_deref_mut().map(|p| &mut p.prediction));
    let d_min = params.d_min.unwrap_or_else(|| setup.max_resolution());
    let hkls = index_generator(&a, &sym.group, d_min);
    let predicted = model::predict(setup, &a, &sigma, &hkls, params.prediction_probability);
    let mut rows: Vec<Row> = Vec::with_capacity(predicted.len());
    let base_flags = match_reference(&predicted, &reference);
    for (p, f) in predicted.iter().zip(base_flags) {
        rows.push(Row {
            pred: *p,
            d: 1.0 / norm(mat_vec(&a, p.hkl.map(f64::from))),
            bbox: [0; 6],
            flags: f,
            intensity: (0.0, 0.0),
            background: (0.0, 0.0),
            background_mean: 0.0,
            lp: 0.0,
            qe: None,
            partiality: (0.0, 0.0),
            xyzobs_px: ([0.0; 3], [0.0; 3]),
            xyzobs_mm: ([0.0; 3], [0.0; 3]),
        });
    }

    drop(prediction);
    let _summation = Phase::start(profile.map(|p| &mut p.summation));
    // Integrate (`final_integrator`).
    for r in &mut rows {
        r.bbox = model::bbox(setup, r.pred.panel, r.pred.s2, &sigma, FULL_PARTIALITY, 4)?;
    }
    rows.retain(|r| {
        let p = &setup.panels[r.pred.panel].geom;
        let [x0, x1, y0, y1, ..] = r.bbox;
        x1 > 0 && y1 > 0 && x0 < p.image_size[0] as i32 && y0 < p.image_size[1] as i32
    });
    let qe_on = setup.panels.first().is_some_and(|p| p.mu > 0.0);
    for r in &mut rows {
        let panel = &setup.panels[r.pred.panel];
        let mut sb = shoebox::allocate(r.pred.panel, r.bbox);
        shoebox::extract(&mut sb, image[r.pred.panel])?;
        if shoebox::check_overload(&mut sb, panel.trusted_range[1]) {
            r.flags |= OVERLOADED;
        }
        model::mask(setup, &mut sb, r.pred.s2, &sigma, FULL_PARTIALITY)?;
        if params.background.fit(&mut sb, radial).is_err() {
            r.flags |= DONT_INTEGRATE | FAILED_DURING_BACKGROUND_MODELLING;
        }
        r.background_mean = shoebox::mean_background(&sb);
        let s = shoebox::summation(&sb);
        r.intensity = (s.intensity, s.variance);
        r.background = (s.background, s.background_variance);
        r.flags |= if s.success {
            INTEGRATED_SUM
        } else {
            FAILED_DURING_SUMMATION
        };
        r.lp = lp(setup, r.pred.s1);
        if qe_on {
            r.qe = Some(qe(panel.mu, panel.thickness, r.pred.s1, panel.normal()));
        }
        let c = shoebox::centroid(&sb);
        let mm = panel.geom.px_to_mm([c.px[0], c.px[1]]);
        let ps = panel.geom.pixel_size;
        r.xyzobs_px = (c.px, c.variance);
        r.xyzobs_mm = (
            [mm[0], mm[1], 0.0],
            [
                c.variance[0] * ps[0] * ps[0],
                c.variance[1] * ps[1] * ps[1],
                0.0,
            ],
        );
    }
    for r in &mut rows {
        r.partiality = model::partiality(setup, &model, r.pred.s2)
            .ok_or("partiality: degenerate reflection")?;
    }
    Ok(Integrated {
        a,
        model,
        rows,
        rmsd,
    })
}

/// The image's radial background profile, for the `Radial` background: around the beam
/// centre, so a single panel the beam meets is needed.
pub fn radial_profile(setup: &Setup, image: &[&dyn PanelImage]) -> Result<RadialProfile, String> {
    if image.len() != 1 || setup.panels.len() != 1 {
        return Err("the radial background supports single-panel detectors only".into());
    }
    let centre = setup.panels[0]
        .ray_px(setup.s0)
        .ok_or("the direct beam does not meet the panel")?;
    RadialProfile::build(image[0], centre)
}

fn volume(a: &M3) -> f64 {
    // The real-space volume: 1 / det(A).
    1.0 / quicken_index::linalg::det(a).abs()
}

/// `reindex` and `initial_integrator`: the spots to refine against, and σ_D.
fn preprocess(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: &M3,
    init: &mut [Strong],
    params: &Params,
    radial: Option<&RadialProfile>,
) -> Result<(Vec<Reference>, f64), String> {
    let s0 = setup.s0;
    let s0_len = norm(s0);
    let a_inv = inverse(a).ok_or("singular crystal")?;
    // Index.
    let mut selected = Vec::new();
    for (i, sp) in init.iter_mut().enumerate() {
        let p = &setup.panels[sp.panel];
        let s1 = scale(
            normalize(p.pixel_lab([sp.xyzobs_px[0], sp.xyzobs_px[1]])),
            s0_len,
        );
        let hf = mat_vec(&a_inv, sub(s1, s0));
        let h = hf.map(|v| (v + 0.5).floor() as i32);
        if h != sp.hkl {
            sp.hkl = h;
            if params.fail_on_bad_index {
                return Err("Bad index".into());
            }
        }
        let dh = [0, 1, 2].map(|k| f64::from(h[k]) - hf[k]);
        if h != [0, 0, 0] && norm(dh) < 0.3 {
            selected.push(i);
        }
    }
    // Predict.
    struct Pred {
        i: usize,
        s1: V3,
        xyzcal: V3,
    }
    let mut preds = Vec::with_capacity(selected.len());
    for &i in &selected {
        let sp = &init[i];
        let s2 = add(s0, mat_vec(a, sp.hkl.map(f64::from)));
        let s1 = scale(normalize(s2), s0_len);
        let px = setup.panels[sp.panel]
            .ray_px(s1)
            .ok_or("a prediction misses the detector")?;
        preds.push(Pred {
            i,
            s1,
            xyzcal: [px[0], px[1], 0.0],
        });
    }
    // Outliers.
    let xr: Vec<f64> = preds
        .iter()
        .map(|p| init[p.i].xyzobs_px[0] - p.xyzcal[0])
        .collect();
    let yr: Vec<f64> = preds
        .iter()
        .map(|p| init[p.i].xyzobs_px[1] - p.xyzcal[1])
        .collect();
    let (t, s) = fast_mcd(&xr, &yr)?;
    let cutoff = chisq_quantile(2, params.outlier_probability);
    let mut kept = Vec::new();
    for (k, p) in preds.into_iter().enumerate() {
        let d2 = maha_dist_sq([xr[k], yr[k]], &t, &s)?;
        if d2 < cutoff && xr[k].hypot(yr[k]) < params.max_separation {
            kept.push(p);
        }
    }
    if kept.len() < params.min_n_reflections {
        return Err(format!(
            "Too few reflections to perform refinement: got {}, expected {}",
            kept.len(),
            params.min_n_reflections
        ));
    }
    // Initial integration.
    let pairs: Vec<(&Shoebox, V3)> = kept.iter().map(|p| (&init[p.i].shoebox, p.s1)).collect();
    let sigma_d = shoebox::beam_divergence(setup, &pairs)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("no beam divergence estimate")?;
    let mut refs = Vec::with_capacity(kept.len());
    for p in &kept {
        let sp = &init[p.i];
        let panel = &setup.panels[sp.panel];
        let s1_obs = panel.pixel_lab([sp.xyzobs_px[0], sp.xyzobs_px[1]]);
        let bbox = shoebox::bbox_2d(setup, sp.panel, s1_obs, sigma_d * 6.0)?;
        let mut sb = shoebox::allocate(sp.panel, bbox);
        shoebox::extract(&mut sb, image[sp.panel])?;
        shoebox::mask_2d(setup, &mut sb, s1_obs, sigma_d * 3.0);
        shoebox::merge_strong(&mut sb, &sp.shoebox)?;
        let mut fl = sp.flags | flags::INDEXED;
        if params.background.fit(&mut sb, radial).is_err() {
            fl |= DONT_INTEGRATE | FAILED_DURING_BACKGROUND_MODELLING;
        }
        let summed = shoebox::summation(&sb);
        fl |= if summed.success {
            INTEGRATED_SUM
        } else {
            FAILED_DURING_SUMMATION
        };
        let c = shoebox::centroid(&sb);
        refs.push(Reference {
            hkl: sp.hkl,
            panel: sp.panel,
            flags: fl,
            xyzobs_px: c.px,
            xyzcal_px: p.xyzcal,
            shoebox: sb,
        });
    }
    Ok((refs, sigma_d))
}

/// DIALS `IndexGenerator`: every `h` with `d ≥ d_min`, not systematically absent, in
/// `h`, `k`, `l` order with `l` fastest.
pub fn index_generator(a: &M3, group: &SpaceGroup, d_min: f64) -> Vec<[i32; 3]> {
    let Some(rows) = inverse(a) else {
        return Vec::new();
    };
    let hmax = rows.map(|r| (norm(r) / d_min).floor() as i32);
    let q_max = 1.0 / (d_min * d_min);
    let mut out = Vec::new();
    for h in -hmax[0]..=hmax[0] {
        for k in -hmax[1]..=hmax[1] {
            for l in -hmax[2]..=hmax[2] {
                let hkl = [h, k, l];
                if hkl == [0, 0, 0] {
                    continue;
                }
                let r = mat_vec(a, hkl.map(f64::from));
                if dot(r, r) <= q_max && !group.is_absent(hkl) {
                    out.push(hkl);
                }
            }
        }
    }
    out
}

/// `match_with_reference`: flags each prediction takes from the strong spot with its
/// index on its panel (the nearest, if several): `strong`, `indexed`,
/// `used_in_refinement`, and `reference_spot` within 2 px.
fn match_reference(pred: &[Predicted], refs: &[Reference]) -> Vec<u64> {
    use std::collections::HashMap;
    let mut by_key: HashMap<([i32; 3], usize), Vec<usize>> = HashMap::new();
    for (i, p) in pred.iter().enumerate() {
        by_key.entry((p.hkl, p.panel)).or_default().push(i);
    }
    let mut out = vec![0u64; pred.len()];
    let mut groups: HashMap<([i32; 3], usize), Vec<usize>> = HashMap::new();
    for (j, r) in refs.iter().enumerate() {
        if by_key.contains_key(&(r.hkl, r.panel)) {
            groups.entry((r.hkl, r.panel)).or_default().push(j);
        }
    }
    let dist2 = |i: usize, j: usize| {
        let (a, b) = (pred[i].xyzcal_px, refs[j].xyzcal_px);
        (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>()
    };
    for (key, bs) in groups {
        let as_ = &by_key[&key];
        let mut pairs = Vec::new();
        if as_.len() == 1 && bs.len() == 1 {
            pairs.push((as_[0], bs[0]));
        } else {
            let mut matched: HashMap<usize, (usize, f64)> = HashMap::new();
            for &i in as_ {
                let (j, d) = bs
                    .iter()
                    .map(|&j| (j, dist2(i, j)))
                    .min_by(|x, y| x.1.total_cmp(&y.1))
                    .expect("non-empty");
                match matched.get(&j) {
                    Some(&(_, dj)) if d >= dj => {}
                    _ => {
                        matched.insert(j, (i, d));
                    }
                }
            }
            pairs.extend(matched.into_iter().map(|(j, (i, _))| (i, j)));
        }
        for (i, j) in pairs {
            let rf = refs[j].flags;
            let mut f = rf & (flags::STRONG | flags::INDEXED | flags::USED_IN_REFINEMENT);
            if dist2(i, j).sqrt() < 2.0 {
                f |= REFERENCE_SPOT;
            }
            out[i] |= f;
        }
    }
    out
}

/// The stills Lorentz–polarisation correction (L = 1): `1/P`.
fn lp(setup: &Setup, s1: V3) -> f64 {
    let s0 = setup.s0;
    let (pn, pf) = (setup.polarization_normal, setup.polarization_fraction);
    let (s1l, s0l) = (norm(s1), norm(s0));
    let p1 = dot(pn, s1) / s1l;
    let p2 = (1.0 - 2.0 * pf) * (1.0 - p1 * p1);
    let p3 = dot(s1, s0) / (s1l * s0l);
    let p4 = pf * (1.0 + p3 * p3);
    1.0 / (p2 + p4)
}

/// The detector quantum efficiency correction.
fn qe(mu: f64, t0: f64, s1: V3, n: V3) -> f64 {
    let c = angle(n, s1).cos().abs();
    1.0 - (-mu * t0 / c).exp()
}
