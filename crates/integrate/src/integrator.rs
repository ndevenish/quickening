//! One crystal through DIALS' `EllipsoidIntegrator.run` (docs/dials-integration.md
//! §3): macro cycles of reindexing, outlier rejection, initial integration of the
//! strong spots and refinement; then prediction and integration of every reflection.

use quicken_index::linalg::{M3, V3, add, dot, inverse, mat_vec, norm, normalize, scale, sub};
use quicken_index::symmetry::SpaceGroup;
use quicken_reflection::table::{Shoebox, flags};

use crate::geometry::{Setup, angle};
use crate::mcd::{fast_mcd, maha_dist_sq};
use crate::model::{self, Kind, Mosaicity, Predicted};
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
    /// For [`integrate_fixed`]: refine the orientation (only) when at least this many
    /// spots index; `None` never refines.
    pub fixed_orientation_min_n: Option<usize>,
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
            fixed_orientation_min_n: None,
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
    /// Whether [`integrate_fixed`] refined the orientation.
    pub orientation_refined: bool,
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

/// A reference spot as prediction matching uses it.
#[derive(Debug, Clone, Copy)]
struct Matched {
    hkl: [i32; 3],
    panel: usize,
    flags: u64,
    xyzcal_px: V3,
}

impl From<&Reference> for Matched {
    fn from(r: &Reference) -> Matched {
        Matched {
            hkl: r.hkl,
            panel: r.panel,
            flags: r.flags,
            xyzcal_px: r.xyzcal_px,
        }
    }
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
    integrate_profiled(setup, image, a, sym, spots, params, None)
}

/// Integrate a single still crystal and optionally time its stages.
pub fn integrate_profiled(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    sym: &Symmetry,
    spots: &[Strong],
    params: &Params,
    mut profile: Option<&mut Profile>,
) -> Result<Integrated, String> {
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
        let (refs, sigma_d) = preprocess(setup, image, &a, &mut init, params)?;
        drop(prep);
        let _refinement = Phase::start(profile.as_deref_mut().map(|p| &mut p.refinement));
        let data = spot_data(setup, &refs)?;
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
    let matched: Vec<Matched> = reference.iter().map(Matched::from).collect();
    predict_and_sum(setup, image, a, sym, model, &matched, rmsd, params, profile)
}

/// Integrate one still crystal without refinement: the input crystal `a` and a fixed
/// RLP mosaicity `model`, for crystals whose strong spots cannot support refinement.
/// `spots` (as indexed, possibly none) only set the `strong`/`indexed` flags of the
/// predictions they match.
#[allow(clippy::too_many_arguments)]
pub fn integrate_fixed(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    sym: &Symmetry,
    spots: &[Strong],
    model: &Mosaicity,
    params: &Params,
    profile: Option<&mut Profile>,
) -> Result<Integrated, String> {
    if let Some(min_n) = params.fixed_orientation_min_n
        && let Ok((a1, refs, rmsd)) =
            refine_orientation(setup, image, a, spots, model, params, min_n)
    {
        let matched: Vec<Matched> = refs
            .iter()
            .map(|r| {
                let s2 = add(setup.s0, mat_vec(&a1, r.hkl.map(f64::from)));
                let px = setup.panels[r.panel]
                    .ray_px(scale(normalize(s2), norm(setup.s0)))
                    .unwrap_or([r.xyzcal_px[0], r.xyzcal_px[1]]);
                Matched {
                    hkl: r.hkl,
                    panel: r.panel,
                    flags: r.flags | flags::USED_IN_REFINEMENT,
                    xyzcal_px: [px[0], px[1], 0.0],
                }
            })
            .collect();
        let mut r = predict_and_sum(
            setup,
            image,
            a1,
            sym,
            model.clone(),
            &matched,
            rmsd,
            params,
            profile,
        )?;
        r.orientation_refined = true;
        return Ok(r);
    }
    let s0_len = norm(setup.s0);
    let matched: Vec<Matched> = spots
        .iter()
        .filter(|sp| sp.hkl != [0, 0, 0] && sp.panel < setup.panels.len())
        .filter_map(|sp| {
            let s2 = add(setup.s0, mat_vec(&a, sp.hkl.map(f64::from)));
            let px = setup.panels[sp.panel].ray_px(scale(normalize(s2), s0_len))?;
            Some(Matched {
                hkl: sp.hkl,
                panel: sp.panel,
                // Not refined against: no `used_in_refinement`.
                flags: (sp.flags | flags::INDEXED) & !flags::USED_IN_REFINEMENT,
                xyzcal_px: [px[0], px[1], 0.0],
            })
        })
        .collect();
    predict_and_sum(
        setup,
        image,
        a,
        sym,
        model.clone(),
        &matched,
        ([0.0; 2], [0.0; 2]),
        params,
        profile,
    )
}

/// Prediction and summation integration of every reflection (`final_integrator`).
#[allow(clippy::too_many_arguments)]
fn predict_and_sum(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    sym: &Symmetry,
    model: Mosaicity,
    reference: &[Matched],
    rmsd: ([f64; 2], [f64; 2]),
    params: &Params,
    mut profile: Option<&mut Profile>,
) -> Result<Integrated, String> {
    let sigma = model.sigma();

    // Predict.
    let prediction = Phase::start(profile.as_deref_mut().map(|p| &mut p.prediction));
    let d_min = params.d_min.unwrap_or_else(|| setup.max_resolution());
    let hkls = index_generator(&a, &sym.group, d_min);
    let predicted = model::predict(setup, &a, &sigma, &hkls, params.prediction_probability);
    let mut rows: Vec<Row> = Vec::with_capacity(predicted.len());
    let base_flags = match_reference(&predicted, reference);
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
        if params.background.fit(&mut sb).is_err() {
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
        orientation_refined: false,
    })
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
    let kept: Vec<(&Strong, V3, V3)> = kept.iter().map(|p| (&init[p.i], p.s1, p.xyzcal)).collect();
    initial_integration(setup, image, &kept, params)
}

/// `initial_integrator`: integrate each spot (`(spot, predicted s1, predicted px)`) in a
/// shoebox from σ_D about its observed position, its strong pixels in the foreground.
/// Returns the references and σ_D.
fn initial_integration(
    setup: &Setup,
    image: &[&dyn PanelImage],
    kept: &[(&Strong, V3, V3)],
    params: &Params,
) -> Result<(Vec<Reference>, f64), String> {
    let pairs: Vec<(&Shoebox, V3)> = kept.iter().map(|p| (&p.0.shoebox, p.1)).collect();
    let sigma_d = shoebox::beam_divergence(setup, &pairs)
        .filter(|v| v.is_finite() && *v > 0.0)
        .ok_or("no beam divergence estimate")?;
    let mut refs = Vec::with_capacity(kept.len());
    for &(sp, _, xyzcal) in kept {
        let panel = &setup.panels[sp.panel];
        let s1_obs = panel.pixel_lab([sp.xyzobs_px[0], sp.xyzobs_px[1]]);
        let bbox = shoebox::bbox_2d(setup, sp.panel, s1_obs, sigma_d * 6.0)?;
        let mut sb = shoebox::allocate(sp.panel, bbox);
        shoebox::extract(&mut sb, image[sp.panel])?;
        shoebox::mask_2d(setup, &mut sb, s1_obs, sigma_d * 3.0);
        shoebox::merge_strong(&mut sb, &sp.shoebox)?;
        let mut fl = sp.flags | flags::INDEXED;
        if params.background.fit(&mut sb).is_err() {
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
            xyzcal_px: xyzcal,
            shoebox: sb,
        });
    }
    Ok((refs, sigma_d))
}

/// The references reduced for refinement, their weights damped.
fn spot_data(setup: &Setup, refs: &[Reference]) -> Result<Vec<SpotData>, String> {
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
    Ok(data)
}

/// The largest rotation (degrees) orientation-only refinement may apply.
const MAX_ORIENTATION_CHANGE_DEG: f64 = 2.0;

/// Orientation-only refinement for [`integrate_fixed`]: the spots reindexed with `a`
/// (within 0.3 of an integer, without DIALS' FastMCD and separation cut: an EMC
/// orientation can be several pixels off), integrated as references, and the three
/// rotations refined against the fixed `model`; one pass then drops spots beyond
/// max(`max_separation`, 3× the median residual) and refits. The refined `A`, the
/// references used, and the RMSDs before and after.
type Oriented = (M3, Vec<Reference>, ([f64; 2], [f64; 2]));

fn refine_orientation(
    setup: &Setup,
    image: &[&dyn PanelImage],
    a: M3,
    spots: &[Strong],
    model: &Mosaicity,
    params: &Params,
    min_n: usize,
) -> Result<Oriented, String> {
    let s0 = setup.s0;
    let s0_len = norm(s0);
    let a_inv = inverse(&a).ok_or("singular crystal")?;
    let mut selected: Vec<Strong> = Vec::new();
    for sp in spots {
        let p = &setup.panels[sp.panel];
        let s1 = scale(
            normalize(p.pixel_lab([sp.xyzobs_px[0], sp.xyzobs_px[1]])),
            s0_len,
        );
        let hf = mat_vec(&a_inv, sub(s1, s0));
        let h = hf.map(|v| (v + 0.5).floor() as i32);
        let dh = [0, 1, 2].map(|k| f64::from(h[k]) - hf[k]);
        if h != [0, 0, 0] && norm(dh) < 0.3 {
            let mut sp = sp.clone();
            sp.hkl = h;
            selected.push(sp);
        }
    }
    let solver = Solver {
        max_iter: params.max_iter,
        ll_tolerance: params.ll_tolerance,
    };
    let fit = |a0: M3, spots: &[Strong]| -> Result<Oriented, String> {
        if spots.len() < min_n {
            return Err(format!(
                "too few spots for orientation refinement: got {}, expected {min_n}",
                spots.len()
            ));
        }
        let mut kept = Vec::with_capacity(spots.len());
        for sp in spots {
            let s2 = add(s0, mat_vec(&a0, sp.hkl.map(f64::from)));
            let s1 = scale(normalize(s2), s0_len);
            let px = setup.panels[sp.panel]
                .ray_px(s1)
                .ok_or("a prediction misses the detector")?;
            kept.push((sp, s1, [px[0], px[1], 0.0]));
        }
        let (refs, _) = initial_integration(setup, image, &kept, params)?;
        let data = spot_data(setup, &refs)?;
        let mut m = model.clone();
        let sigma = m.sigma();
        let mut a1 = a0;
        let before = refiner::rmsd_px(setup, &data, &a1, &sigma).unwrap_or([0.0; 2]);
        refiner::refine(setup, &data, &mut a1, &[], &mut m, Stage::Crystal, solver)?;
        let after = refiner::rmsd_px(setup, &data, &a1, &sigma).unwrap_or([0.0; 2]);
        Ok((a1, refs, (before, after)))
    };
    let (mut a1, mut refs, (before, mut after)) = fit(a, &selected)?;
    // One outlier pass on the refined residuals.
    let resid: Vec<f64> = refs
        .iter()
        .map(|r| {
            let s2 = add(s0, mat_vec(&a1, r.hkl.map(f64::from)));
            setup.panels[r.panel]
                .ray_px(scale(normalize(s2), s0_len))
                .map_or(f64::INFINITY, |px| {
                    (r.xyzobs_px[0] - px[0]).hypot(r.xyzobs_px[1] - px[1])
                })
        })
        .collect();
    let mut sorted = resid.clone();
    sorted.sort_by(f64::total_cmp);
    let cut = params.max_separation.max(3.0 * sorted[sorted.len() / 2]);
    if resid.iter().any(|&d| d > cut) {
        let inliers: Vec<Strong> = selected
            .iter()
            .zip(&resid)
            .filter(|&(_, &d)| d <= cut)
            .map(|(sp, _)| sp.clone())
            .collect();
        let (a2, refs2, (_, after2)) = fit(a, &inliers)?;
        (a1, refs, after) = (a2, refs2, after2);
    }
    // The rotation applied (the cell is fixed, so A₁ = R·A).
    let r = quicken_index::linalg::mat_mul(&a1, &a_inv);
    let angle = ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0)
        .clamp(-1.0, 1.0)
        .acos();
    if angle.to_degrees() > MAX_ORIENTATION_CHANGE_DEG {
        return Err(format!(
            "orientation refinement turned the crystal by {:.2}°",
            angle.to_degrees()
        ));
    }
    Ok((a1, refs, (before, after)))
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
fn match_reference(pred: &[Predicted], refs: &[Matched]) -> Vec<u64> {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geometry::PanelModel;
    use crate::shoebox::VecImage;
    use quicken_index::detector::Panel;

    /// A 256² panel 100 mm downstream, λ = 1 Å, a 25 Å cubic crystal tilted.
    fn setup() -> (Setup, M3) {
        let n = 256;
        let p = 0.172;
        let h = n as f64 * p / 2.0;
        let geom = Panel::new(
            [-h, h, -100.0],
            [1.0, 0.0, 0.0],
            [0.0, -1.0, 0.0],
            [p, p],
            [n, n],
            None,
        )
        .unwrap();
        let setup = Setup {
            s0: [0.0, 0.0, -1.0],
            polarization_normal: [0.0, 1.0, 0.0],
            polarization_fraction: 0.5,
            panels: vec![PanelModel {
                geom,
                trusted_range: [-1.0, 1e6],
                mu: 0.0,
                thickness: 0.0,
            }],
        };
        let (c, s) = (0.3f64.cos(), 0.3f64.sin());
        let r = 1.0 / 25.0;
        // Columns a*, b*, c*: rotated about x by 0.3 rad.
        let a = [[r, 0.0, 0.0], [0.0, c * r, -s * r], [0.0, s * r, c * r]];
        (setup, a)
    }

    #[test]
    fn fixed_profile_sums_predicted_spots_without_refining() {
        let (setup, a) = setup();
        let model = Mosaicity::from_sigma(
            Kind::Simple6,
            &[[2e-6, 0.0, 0.0], [0.0, 2e-6, 0.0], [0.0, 0.0, 1e-6]],
            20,
        )
        .unwrap();
        let sym = Symmetry {
            group: SpaceGroup::from_name("P1").unwrap(),
            metric_basis: Vec::new(),
        };
        let params = Params {
            background: BackgroundModel::Simple,
            ..Params::default()
        };
        // Flat background 1, and 400 counts in the pixel of each predicted spot.
        let hkls = index_generator(&a, &sym.group, setup.max_resolution());
        let predicted = model::predict(&setup, &a, &model.sigma(), &hkls, FULL_PARTIALITY);
        assert!(predicted.len() > 5, "{} predicted", predicted.len());
        let n = 256;
        let mut data = vec![1.0f32; n * n];
        for p in &predicted {
            let (x, y) = (p.xyzcal_px[0] as usize, p.xyzcal_px[1] as usize);
            if x < n && y < n {
                data[y * n + x] += 400.0;
            }
        }
        let image = VecImage {
            width: n,
            height: n,
            data,
            valid: vec![true; n * n],
        };
        // One indexed strong spot, as `quicken index` flags it after refinement.
        let first = predicted[0];
        let strong = Strong {
            panel: 0,
            xyzobs_px: first.xyzcal_px,
            hkl: first.hkl,
            flags: flags::STRONG | flags::INDEXED | flags::USED_IN_REFINEMENT,
            shoebox: crate::shoebox::allocate(0, [0, 1, 0, 1, 0, 1]),
        };
        let r =
            integrate_fixed(&setup, &[&image], a, &sym, &[strong], &model, &params, None).unwrap();
        assert_eq!(r.a, a);
        assert_eq!(r.model, model);
        assert_eq!(r.rows.len(), predicted.len());
        let matched = r.rows.iter().find(|row| row.pred.hkl == first.hkl).unwrap();
        assert_ne!(matched.flags & flags::STRONG, 0);
        assert_eq!(matched.flags & flags::USED_IN_REFINEMENT, 0);
        // Spots well inside the panel sum to their 400 counts.
        let inside = r.rows.iter().filter(|row| {
            let [x, y, _] = row.pred.xyzcal_px;
            (20.0..236.0).contains(&x) && (20.0..236.0).contains(&y)
        });
        let mut k = 0;
        for row in inside {
            assert_ne!(row.flags & INTEGRATED_SUM, 0);
            assert!((row.intensity.0 - 400.0).abs() < 1.0, "{:?}", row.intensity);
            k += 1;
        }
        assert!(k > 0);
        // Normal integration refuses one strong spot.
        assert!(integrate(&setup, &[&image], a, &sym, &[], &params).is_err());
    }

    /// The misorientation (degrees) between two crystals with the same cell.
    fn misorientation(a: &M3, b: &M3) -> f64 {
        let r = quicken_index::linalg::mat_mul(a, &inverse(b).unwrap());
        ((r[0][0] + r[1][1] + r[2][2] - 1.0) / 2.0)
            .clamp(-1.0, 1.0)
            .acos()
            .to_degrees()
    }

    #[test]
    fn fixed_profile_refines_orientation_from_few_spots() {
        let (setup, truth) = setup();
        let model = Mosaicity::from_sigma(
            Kind::Simple6,
            &[[2e-6, 0.0, 0.0], [0.0, 2e-6, 0.0], [0.0, 0.0, 1e-6]],
            20,
        )
        .unwrap();
        let sym = Symmetry {
            group: SpaceGroup::from_name("P1").unwrap(),
            metric_basis: Vec::new(),
        };
        let hkls = index_generator(&truth, &sym.group, setup.max_resolution());
        let predicted = model::predict(&setup, &truth, &model.sigma(), &hkls, FULL_PARTIALITY);
        // Each true spot split bilinearly over 2×2 pixels, so its centroid is exact.
        let n = 256;
        let mut data = vec![1.0f32; n * n];
        let mut spots = Vec::new();
        for p in predicted.iter().filter(|p| {
            let [x, y, _] = p.xyzcal_px;
            (20.0..236.0).contains(&x) && (20.0..236.0).contains(&y)
        }) {
            let [x, y, _] = p.xyzcal_px;
            let (x0, y0) = ((x - 0.5).floor(), (y - 0.5).floor());
            let (fx, fy) = (x - 0.5 - x0, y - 0.5 - y0);
            let mut sb = crate::shoebox::allocate(
                0,
                [x0 as i32, x0 as i32 + 2, y0 as i32, y0 as i32 + 2, 0, 1],
            );
            for (k, (dx, dy, w)) in [
                (0, 0, (1.0 - fx) * (1.0 - fy)),
                (1, 0, fx * (1.0 - fy)),
                (0, 1, (1.0 - fx) * fy),
                (1, 1, fx * fy),
            ]
            .into_iter()
            .enumerate()
            {
                let c = (400.0 * w) as f32;
                data[(y0 as usize + dy) * n + x0 as usize + dx] += c;
                sb.data[k] = c + 1.0;
                sb.mask[k] = crate::shoebox::VALID | crate::shoebox::FOREGROUND;
            }
            spots.push(Strong {
                panel: 0,
                xyzobs_px: [x, y, 0.5],
                hkl: p.hkl,
                flags: flags::STRONG | flags::INDEXED,
                shoebox: sb,
            });
        }
        spots.truncate(6);
        assert_eq!(spots.len(), 6);
        let image = VecImage {
            width: n,
            height: n,
            data,
            valid: vec![true; n * n],
        };
        // Start 1° off about the beam, which moves spots across the detector. (Turns
        // across the beam mostly move RLPs off the Ewald sphere, which a few stills
        // spots constrain only through the sphere term.)
        let off = quicken_index::linalg::mat_mul(
            &quicken_index::linalg::axis_angle([0.0, 0.0, 1.0], 1f64.to_radians()),
            &truth,
        );
        assert!((misorientation(&off, &truth) - 1.0).abs() < 1e-9);
        let mut params = Params {
            background: BackgroundModel::Simple,
            fixed_orientation_min_n: Some(3),
            ..Params::default()
        };
        let r =
            integrate_fixed(&setup, &[&image], off, &sym, &spots, &model, &params, None).unwrap();
        assert!(r.orientation_refined);
        let left = misorientation(&r.a, &truth);
        let (before, after) = r.rmsd;
        assert!(before[0].hypot(before[1]) > 1.0, "{before:?}");
        // Not zero: with six stills spots the sphere term trades position against
        // each RLP's distance from the Ewald sphere.
        assert!(after[0].hypot(after[1]) < 0.25, "{after:?}");
        // The same optimum as from the truth: six stills spots constrain the turns
        // across the beam only weakly, so that optimum is not the truth itself.
        let from_truth = integrate_fixed(
            &setup,
            &[&image],
            truth,
            &sym,
            &spots,
            &model,
            &params,
            None,
        )
        .unwrap();
        let apart = misorientation(&r.a, &from_truth.a);
        assert!(
            apart < 0.01,
            "{apart}° between the two optima ({left}° from the truth)"
        );
        let used = r
            .rows
            .iter()
            .filter(|row| row.flags & flags::USED_IN_REFINEMENT != 0)
            .count();
        assert!(used >= 3, "{used}");
        // Too few spots: the input orientation is kept.
        params.fixed_orientation_min_n = Some(7);
        let r =
            integrate_fixed(&setup, &[&image], off, &sym, &spots, &model, &params, None).unwrap();
        assert!(!r.orientation_refined);
        assert_eq!(r.a, off);
    }
}
