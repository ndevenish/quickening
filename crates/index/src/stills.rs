//! Indexing one still as `dials.ssx_index` does (DIALS `StillsIndexer`,
//! docs/dials-indexing.md §1, §4.2, §7.1): `fft1d` candidates, the stills candidate
//! choice, global assignment, crystal-only refinement with the Sauter–Poon and Nave
//! outlier passes, and the greedy multiple-lattice loop.

use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::assign::assign;
use crate::combinations::candidate_crystals;
use crate::crystal::Crystal;
use crate::detector::{Geometry, Observation};
use crate::fft1d::Dps;
use crate::known::{KnownSymmetry, imat_vec};
use crate::linalg::{V3, mat_vec, norm};
use crate::outliers::{nave, sauter_poon};
use crate::real_space::real_space_grid_search;
use crate::refine::{Indexed, Prediction, predict, refine_constrained};

/// Elapsed worker time within an indexing attempt.
#[derive(Debug, Default)]
pub struct Profile {
    pub basis_search: Duration,
    pub candidate_selection: Duration,
    pub candidate_refinement: Duration,
    pub joint_refinement: Duration,
}

fn measure<T>(slot: Option<&mut Duration>, f: impl FnOnce() -> T) -> T {
    if let Some(slot) = slot {
        let start = Instant::now();
        let result = f();
        *slot += start.elapsed();
        result
    } else {
        f()
    }
}

/// The DIALS defaults `dials.ssx_index` runs with.
#[derive(Debug, Clone, PartialEq)]
pub struct Params {
    /// The dataset max cell (Å), from [`crate::max_cell`].
    pub max_cell: f64,
    /// `multiple_lattice_search.max_lattices`.
    pub max_lattices: usize,
    /// `basis_vector_combinations.max_refine` (stills: candidates refined).
    pub max_refine: usize,
    /// `basis_vector_combinations.xy_rmsd_threshold` (px).
    pub xy_rmsd_threshold: f64,
    /// `index_assignment.simple.hkl_tolerance`.
    pub hkl_tolerance: f64,
    /// `multiple_lattice_search.recycle_unindexed_reflections_cutoff`.
    pub recycle_cutoff: f64,
    /// `multiple_lattice_search.minimum_angular_separation` (degrees).
    pub min_angular_separation: f64,
    /// `indexing.method`.
    pub method: Method,
    /// `indexing.known_symmetry`, if given.
    pub symmetry: Option<Arc<KnownSymmetry>>,
}

/// The basis-vector search.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Fft1d,
    /// Needs [`Params::symmetry`].
    RealSpaceGridSearch,
}

impl Params {
    pub fn new(max_cell: f64) -> Params {
        Params {
            max_cell,
            max_lattices: 1,
            max_refine: 5,
            xy_rmsd_threshold: 2.0,
            hkl_tolerance: 0.3,
            recycle_cutoff: 0.1,
            min_angular_separation: 5.0,
            method: Method::Fft1d,
            symmetry: None,
        }
    }
}

/// An indexed spot: its lattice, Miller index and prediction.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexedSpot {
    pub lattice: usize,
    pub hkl: [i32; 3],
    pub pred: Prediction,
    /// The predicted centroid (px).
    pub px: [f64; 2],
}

/// One still's result: the lattices, and for each input spot its indexing (`None`:
/// unindexed, including spots rejected as outliers in refinement).
#[derive(Debug, Clone, PartialEq)]
pub struct StillResult {
    pub lattices: Vec<Crystal>,
    pub spots: Vec<Option<IndexedSpot>>,
}

impl StillResult {
    /// Positional RMSDs (px) of a lattice's indexed spots, and their ΔΨ RMSD (rad).
    pub fn rmsds(&self, obs: &[Observation], lattice: usize) -> [f64; 3] {
        let mut s = [0.0; 3];
        let mut n = 0usize;
        for (o, sp) in obs.iter().zip(&self.spots) {
            if let Some(sp) = sp.filter(|s| s.lattice == lattice) {
                s[0] += (o.px[0] - sp.px[0]).powi(2);
                s[1] += (o.px[1] - sp.px[1]).powi(2);
                s[2] += sp.pred.delpsi.powi(2);
                n += 1;
            }
        }
        s.map(|v| (v / n.max(1) as f64).sqrt())
    }
}

/// A reflection in refinement: which spot, which lattice, its index.
#[derive(Debug, Clone, Copy)]
struct Refl {
    spot: usize,
    lattice: usize,
    hkl: [i32; 3],
}

struct Frame<'a> {
    geom: &'a Geometry,
    obs: &'a [Observation],
    params: &'a Params,
}

impl Frame<'_> {
    fn indexed(&self, refl: &[Refl], lattice: usize) -> Vec<Indexed> {
        refl.iter()
            .filter(|r| r.lattice == lattice)
            .map(|r| Indexed {
                hkl: r.hkl,
                obs: self.obs[r.spot],
            })
            .collect()
    }

    /// Refine every lattice against its reflections (beam and detector fixed, so the
    /// lattices are independent).
    fn refine_all(&self, crystals: &[Crystal], refl: &[Refl]) -> Result<Vec<Crystal>, String> {
        crystals
            .iter()
            .enumerate()
            .map(|(l, c)| {
                let constraints = match &self.params.symmetry {
                    Some(s) if c.symmetric => Some(s.metric_basis()),
                    _ => None,
                };
                refine_constrained(self.geom, c, &self.indexed(refl, l), constraints)
                    .map_err(|e| e.0)
            })
            .collect()
    }

    fn predict(&self, crystals: &[Crystal], r: &Refl) -> Option<Prediction> {
        let a = crystals[r.lattice].a_matrix();
        predict(self.geom, &a, r.hkl, self.obs[r.spot].panel)
    }

    fn px(&self, r: &Refl, p: &Prediction) -> [f64; 2] {
        self.geom.panels[self.obs[r.spot].panel].mm_to_px(p.mm)
    }

    /// `StillsIndexer.identify_outliers`: refine, predict, and run Sauter–Poon on the
    /// positional residuals of all lattices together (mm, from pixel positions × the
    /// first panel's pixel size, as DIALS does).
    fn identify_outliers(&self, crystals: &[Crystal], refl: &[Refl]) -> Result<Vec<bool>, String> {
        let refined = self.refine_all(crystals, refl)?;
        let ps = self.geom.panels[0].pixel_size;
        let mut dr = Vec::with_capacity(refl.len());
        for r in refl {
            let p = self.predict(&refined, r).ok_or("prediction failed")?;
            let cal = self.px(r, &p);
            let o = self.obs[r.spot].px;
            let (dx, dy) = ((o[0] - cal[0]) * ps[0], (o[1] - cal[1]) * ps[1]);
            dr.push((dx * dx + dy * dy).sqrt());
        }
        if tracing::enabled!(tracing::Level::TRACE) {
            let before = crate::refine::rmsds(
                &self.indexed(refl, 0),
                &crate::refine::predict_all(self.geom, &crystals[0], &self.indexed(refl, 0)),
            );
            let after = crate::refine::rmsds(
                &self.indexed(refl, 0),
                &crate::refine::predict_all(self.geom, &refined[0], &self.indexed(refl, 0)),
            );
            let mut sorted = dr.clone();
            sorted.sort_by(f64::total_cmp);
            tracing::trace!("identify_outliers: {before:?} → {after:?}; dr {sorted:.3?}");
        }
        sauter_poon(&dr).ok_or_else(|| "No reflections left after removing outliers!".into())
    }

    /// `NaveParameters` for each lattice: acceptance flags over `refl`, and the
    /// crystals with their mosaicity.
    fn nave(
        &self,
        crystals: &[Crystal],
        refl: &[Refl],
    ) -> Result<(Vec<bool>, Vec<Crystal>), String> {
        let wavelength = self.geom.wavelength();
        let mut ok = vec![false; refl.len()];
        let mut out = crystals.to_vec();
        for (l, c) in crystals.iter().enumerate() {
            let a = c.a_matrix();
            let idx: Vec<usize> = (0..refl.len()).filter(|&i| refl[i].lattice == l).collect();
            let mut delpsi = Vec::with_capacity(idx.len());
            let mut d = Vec::with_capacity(idx.len());
            let mut tt = Vec::with_capacity(idx.len());
            for &i in &idx {
                let p = self
                    .predict(crystals, &refl[i])
                    .ok_or("prediction failed")?;
                delpsi.push(p.delpsi);
                let di = 1.0 / norm(mat_vec(&a, refl[i].hkl.map(f64::from)));
                d.push(di);
                tt.push((2.0 * (wavelength / (2.0 * di)).asin()).to_degrees());
            }
            let nv = nave(&delpsi, &d, &tt, c.volume(), wavelength)?;
            for (k, &i) in idx.iter().enumerate() {
                ok[i] = nv.accepted[k];
            }
            out[l].mosaicity = Some(nv.mosaicity);
        }
        Ok((ok, out))
    }

    /// The stills refinement cycle (`StillsIndexer.refine`, and per candidate in
    /// `choose_best_orientation_matrix`): Sauter–Poon, refine, Sauter–Poon again and
    /// Nave, refine, Nave. Returns the refined crystals and the reflections kept.
    fn refine_cycle(
        &self,
        crystals: &[Crystal],
        refl: &[Refl],
    ) -> Result<(Vec<Crystal>, Vec<Refl>), String> {
        let keep = |refl: &[Refl], flags: &[bool]| -> Vec<Refl> {
            refl.iter()
                .zip(flags)
                .filter(|(_, f)| **f)
                .map(|(r, _)| *r)
                .collect()
        };
        let n0 = refl.len();
        let flags = self.identify_outliers(crystals, refl)?;
        let refl = keep(refl, &flags);
        let r1 = self.refine_all(crystals, &refl)?;
        let flags = self.identify_outliers(&r1, &refl)?;
        let (nv0, _) = self.nave(&r1, &refl)?;
        let both: Vec<bool> = flags.iter().zip(&nv0).map(|(a, b)| *a && *b).collect();
        tracing::trace!(
            "refine cycle: {n0} → Sauter–Poon {} → Sauter–Poon {} & Nave {} → {}",
            refl.len(),
            flags.iter().filter(|f| **f).count(),
            nv0.iter().filter(|f| **f).count(),
            both.iter().filter(|f| **f).count()
        );
        let refl = keep(&refl, &both);
        let r2 = self.refine_all(&r1, &refl)?;
        let (_, crystals) = self.nave(&r2, &refl)?;
        Ok((crystals, refl))
    }

    /// Positional RMSD (px) over `refl`, `calc_2D_rmsd_and_displacements`.
    fn rmsd_px(&self, crystals: &[Crystal], refl: &[Refl]) -> Option<f64> {
        let mut s = 0.0;
        for r in refl {
            let p = self.predict(crystals, r)?;
            let cal = self.px(r, &p);
            let o = self.obs[r.spot].px;
            s += (o[0] - cal[0]).powi(2) + (o[1] - cal[1]).powi(2);
        }
        (!refl.is_empty()).then(|| (s / refl.len() as f64).sqrt())
    }

    /// One new lattice from the unindexed spots (`find_lattices`): `fft1d`, the
    /// candidate crystals (not within the angular separation of `existing`), and the
    /// stills choice among the first `max_refine`: lowest RMSD, within the threshold.
    ///
    /// `d_min` is set, as DIALS sets `self.d_min`, to the highest resolution of the
    /// spots searched; only spots with `d > d_min` are assigned indices.
    fn find_lattice(
        &self,
        unindexed: &[bool],
        existing: &[Crystal],
        d_min: &mut Option<f64>,
        mut profile: Option<&mut Profile>,
    ) -> Result<Crystal, String> {
        let idx: Vec<usize> = (0..self.obs.len()).filter(|&i| unindexed[i]).collect();
        let rlps: Vec<V3> = idx.iter().map(|&i| self.obs[i].rlp).collect();
        let sym = self.params.symmetry.as_deref();
        let vectors: Vec<V3> =
            measure(profile.as_deref_mut().map(|p| &mut p.basis_search), || {
                Ok::<_, String>(match self.params.method {
                    Method::Fft1d => {
                        if rlps.len() <= 7 {
                            return Err(format!("too few spots ({}) for fft1d", rlps.len()));
                        }
                        let sols = Dps::new(&rlps, self.params.max_cell).search();
                        tracing::trace!(
                            "fft1d on {} spots: {} vectors {:?}",
                            rlps.len(),
                            sols.len(),
                            sols.iter()
                                .map(|d| format!("{:.1}({:.0})", d.real, d.kval))
                                .collect::<Vec<_>>()
                        );
                        sols.iter().map(|d| d.bvec()).collect()
                    }
                    Method::RealSpaceGridSearch => {
                        let lengths = sym
                            .and_then(KnownSymmetry::primitive_lengths)
                            .ok_or("real_space_grid_search needs a unit cell")?;
                        real_space_grid_search(&rlps, &lengths)
                    }
                })
            })?;
        *d_min = idx.iter().map(|&i| self.obs[i].d()).reduce(f64::min);
        let candidates = measure(
            profile.as_deref_mut().map(|p| &mut p.candidate_selection),
            || candidate_crystals(&vectors),
        );
        let mut candidates = candidates
            .filter(|c| sym.is_none_or(|s| s.find(c).is_some()))
            .filter(|c| {
                existing
                    .iter()
                    .all(|e| e.misorientation_deg(c) >= self.params.min_angular_separation)
            })
            .take(self.params.max_refine);
        let mut best: Option<(f64, Crystal)> = None;
        while let Some(cand) = measure(
            profile.as_deref_mut().map(|p| &mut p.candidate_selection),
            || candidates.next(),
        ) {
            let hkls = assign_within(self.obs, &idx, &[cand], self.params.hkl_tolerance, *d_min);
            let refl: Vec<Refl> = hkls
                .iter()
                .enumerate()
                .filter_map(|(k, a)| {
                    a.map(|(_, hkl)| Refl {
                        spot: idx[k],
                        lattice: 0,
                        hkl,
                    })
                })
                .collect();
            let (crystals, kept) = match measure(
                profile.as_deref_mut().map(|p| &mut p.candidate_refinement),
                || self.refine_cycle(&[cand], &refl),
            ) {
                Ok(r) => r,
                Err(e) => {
                    tracing::trace!(
                        "candidate {:.2?}: {} indexed; failed: {e}",
                        cand.unit_cell(),
                        refl.len()
                    );
                    continue;
                }
            };
            // Drop candidates that refinement took away from the target symmetry.
            if sym.is_some_and(|s| s.find(&crystals[0]).is_none()) {
                tracing::trace!(
                    "candidate {:.2?}: diverged from the target symmetry",
                    cand.unit_cell()
                );
                continue;
            }
            let Some(rmsd) = self.rmsd_px(&crystals, &kept) else {
                continue;
            };
            tracing::trace!(
                "candidate {:.2?}: {} indexed, {} kept, RMSD {rmsd:.8} px → {:.3?}",
                cand.unit_cell(),
                refl.len(),
                kept.len(),
                crystals[0].unit_cell()
            );
            if best.as_ref().is_none_or(|(r, _)| rmsd < *r) {
                best = Some((rmsd, crystals[0]));
            }
        }
        let (rmsd, crystal) = best.ok_or("No suitable indexing solution found")?;
        if rmsd > self.params.xy_rmsd_threshold {
            return Err(format!("RMSD too high, {rmsd:.6}"));
        }
        Ok(crystal)
    }
}

/// [`assign`] for the spots `idx` with `d > d_min` (DIALS `AssignIndicesGlobal`); the
/// result is indexed like `idx`.
fn assign_within(
    obs: &[Observation],
    idx: &[usize],
    crystals: &[Crystal],
    tolerance: f64,
    d_min: Option<f64>,
) -> Vec<Option<(usize, [i32; 3])>> {
    let inside: Vec<usize> = (0..idx.len())
        .filter(|&k| d_min.is_none_or(|d| obs[idx[k]].d() > d))
        .collect();
    let rlps: Vec<V3> = inside.iter().map(|&k| obs[idx[k]].rlp).collect();
    let mut out = vec![None; idx.len()];
    for (k, a) in inside.into_iter().zip(assign(&rlps, crystals, tolerance)) {
        out[k] = a;
    }
    out
}

/// Index one still's spots. Errors where `dials.ssx_index` would not index the image.
pub fn index_still(
    geom: &Geometry,
    obs: &[Observation],
    params: &Params,
) -> Result<StillResult, String> {
    index_still_profiled(geom, obs, params, None)
}

/// Index one still, optionally accumulating elapsed work by stage.
pub fn index_still_profiled(
    geom: &Geometry,
    obs: &[Observation],
    params: &Params,
    mut profile: Option<&mut Profile>,
) -> Result<StillResult, String> {
    let f = Frame { geom, obs, params };
    let n = obs.len();
    let d: Vec<f64> = obs.iter().map(Observation::d).collect();
    let mut crystals: Vec<Crystal> = Vec::new();
    // Assignment from the latest joint indexing (`self.reflections["id"]`).
    let mut ids: Vec<Option<(usize, [i32; 3])>> = vec![None; n];
    let mut refined: Option<(Vec<Crystal>, Vec<Refl>)> = None;
    loop {
        if crystals.len() >= params.max_lattices {
            break;
        }
        if !crystals.is_empty() {
            let d_min = (0..n)
                .filter(|&i| ids[i].is_some())
                .map(|i| d[i])
                .fold(f64::INFINITY, f64::min);
            let in_range: Vec<usize> = (0..n).filter(|&i| d[i] > d_min).collect();
            let unindexed = in_range.iter().filter(|&&i| ids[i].is_none()).count();
            if (unindexed as f64) < params.recycle_cutoff * in_range.len() as f64 {
                break;
            }
        }
        let n_prev = crystals.len();
        let unindexed: Vec<bool> = ids.iter().map(Option::is_none).collect();
        let existing = refined.as_ref().map_or(&[][..], |(c, _)| c.as_slice());
        let mut d_min = None;
        match f.find_lattice(&unindexed, existing, &mut d_min, profile.as_deref_mut()) {
            Ok(c) => crystals.push(c),
            Err(e) if crystals.is_empty() => return Err(e),
            Err(_) => {}
        }
        let all: Vec<usize> = (0..n).collect();
        ids = assign_within(obs, &all, &crystals, params.hkl_tolerance, d_min);
        if crystals.len() == n_prev {
            break;
        }
        // `_apply_symmetry_post_indexing`: the new lattice in the target setting, its
        // spots reindexed.
        let newest_id = crystals.len() - 1;
        if let Some(s) = &params.symmetry {
            match s.symmetrize(&crystals[newest_id]) {
                Some((c, v)) => {
                    crystals[newest_id] = c;
                    for (l, hkl) in ids.iter_mut().flatten() {
                        if *l == newest_id {
                            *hkl = imat_vec(&v, *hkl);
                        }
                    }
                }
                None if newest_id == 0 => return Err("cannot apply the target symmetry".into()),
                None => {
                    crystals.pop();
                    break;
                }
            }
        }
        let newest = crystals[newest_id];
        let misorientation = |c: &Crystal| match &params.symmetry {
            Some(s) => s.misorientation_deg(c, &newest),
            None => c.misorientation_deg(&newest),
        };
        if crystals[..newest_id]
            .iter()
            .any(|c| misorientation(c) < params.min_angular_separation)
        {
            crystals.pop();
            break;
        }
        let refl: Vec<Refl> = ids
            .iter()
            .enumerate()
            .filter_map(|(spot, a)| a.map(|(lattice, hkl)| Refl { spot, lattice, hkl }))
            .collect();
        tracing::trace!(
            "joint assignment: {} spots on {} lattices, cells {:.2?}",
            refl.len(),
            crystals.len(),
            crystals.iter().map(Crystal::unit_cell).collect::<Vec<_>>()
        );
        match measure(
            profile.as_deref_mut().map(|p| &mut p.joint_refinement),
            || f.refine_cycle(&crystals, &refl),
        ) {
            Ok(r) => {
                crystals = r.0.clone();
                refined = Some(r);
            }
            Err(e) if crystals.len() == 1 => return Err(e),
            Err(_) => {
                crystals.pop();
                break;
            }
        }
    }
    let (lattices, refl) = refined.ok_or("None of the experiments could refine.")?;
    let mut spots = vec![None; n];
    for r in &refl {
        let p = f.predict(&lattices, r).ok_or("prediction failed")?;
        spots[r.spot] = Some(IndexedSpot {
            lattice: r.lattice,
            hkl: r.hkl,
            pred: p,
            px: f.px(r, &p),
        });
    }
    // Drop lattices left without reflections, renumbering the rest.
    let used: Vec<bool> = (0..lattices.len())
        .map(|l| spots.iter().flatten().any(|s| s.lattice == l))
        .collect();
    let new_id: Vec<usize> = used
        .iter()
        .scan(0, |k, u| {
            let id = *k;
            *k += usize::from(*u);
            Some(id)
        })
        .collect();
    for s in spots.iter_mut().flatten() {
        s.lattice = new_id[s.lattice];
    }
    let lattices = lattices
        .into_iter()
        .zip(&used)
        .filter(|(_, u)| **u)
        .map(|(c, _)| c)
        .collect();
    Ok(StillResult { lattices, spots })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::{axis_angle, mat_mul, normalize};
    use crate::refine::tests::{geometry, simulate};

    /// A simulated 51 × 62 × 73 Å orthorhombic still, plus noise spots.
    fn simulated() -> (crate::detector::Geometry, Vec<Observation>, usize) {
        let geom = geometry();
        let u = mat_mul(
            &axis_angle(normalize([1.0, 2.0, 3.0]), 0.7),
            &axis_angle([0.0, 1.0, 0.0], 0.3),
        );
        let [a, b, c] =
            [[51.0, 0.0, 0.0], [0.0, 62.0, 0.0], [0.0, 0.0, 73.0]].map(|v| mat_vec(&u, v));
        let truth = Crystal::new(a, b, c);
        let sim = simulate(&geom, &truth, 0.002, 0.3);
        let mut obs: Vec<Observation> = sim.iter().map(|s| s.obs).collect();
        for k in 0..8 {
            let px = [300.0 + 431.0 * f64::from(k), 500.0 + 377.0 * f64::from(k)];
            obs.push(geom.observe(0, px, [0.1, 0.1]));
        }
        (geom, obs, sim.len())
    }

    #[test]
    fn indexes_with_known_symmetry() {
        let (geom, obs, n_sim) = simulated();
        let ks = KnownSymmetry::new(
            Some([51.0, 62.0, 73.0, 90.0, 90.0, 90.0]),
            crate::symmetry::SpaceGroup::from_name("P212121").unwrap(),
        )
        .unwrap();
        for method in [Method::Fft1d, Method::RealSpaceGridSearch] {
            let mut p = Params::new(ks.max_cell().unwrap());
            p.method = method;
            p.symmetry = Some(Arc::new(ks.clone()));
            let r = index_still(&geom, &obs, &p).unwrap();
            assert_eq!(r.lattices.len(), 1);
            let c = r.lattices[0];
            assert!(c.symmetric);
            let uc = c.unit_cell();
            for (got, want) in uc.iter().zip([51.0, 62.0, 73.0, 90.0, 90.0, 90.0]) {
                assert!((got - want).abs() < 0.3, "{method:?}: {uc:?}");
            }
            // Exactly orthorhombic after constrained refinement.
            for a in &uc[3..] {
                assert!((a - 90.0).abs() < 1e-9, "{method:?}: {uc:?}");
            }
            let n = r.spots.iter().flatten().count();
            assert!(n as f64 > 0.8 * n_sim as f64, "{method:?}: {n} of {n_sim}");
            let rmsd = r.rmsds(&obs, 0);
            assert!(rmsd[0] < 1.0 && rmsd[1] < 1.0, "{method:?}: {rmsd:?}");
        }
    }

    #[test]
    fn indexes_a_simulated_still() {
        let geom = geometry();
        let u = mat_mul(
            &axis_angle(normalize([1.0, 2.0, 3.0]), 0.7),
            &axis_angle([0.0, 1.0, 0.0], 0.3),
        );
        let [a, b, c] =
            [[51.0, 0.0, 0.0], [0.0, 62.0, 0.0], [0.0, 0.0, 73.0]].map(|v| mat_vec(&u, v));
        let truth = Crystal::new(a, b, c);
        let sim = simulate(&geom, &truth, 0.002, 0.3);
        let mut obs: Vec<Observation> = sim.iter().map(|s| s.obs).collect();
        // Plus some noise spots.
        for k in 0..8 {
            let px = [300.0 + 431.0 * f64::from(k), 500.0 + 377.0 * f64::from(k)];
            obs.push(geom.observe(0, px, [0.1, 0.1]));
        }
        assert!(obs.len() > 40, "{}", obs.len());
        let rlps: Vec<V3> = obs.iter().map(|o| o.rlp).collect();
        let max_cell = crate::max_cell::max_cell_from_rlps(&rlps).unwrap();
        let r = index_still(&geom, &obs, &Params::new(max_cell)).unwrap();
        assert_eq!(r.lattices.len(), 1);
        let p = r.lattices[0].unit_cell();
        let mut l = [p[0], p[1], p[2]];
        l.sort_by(f64::total_cmp);
        for (got, want) in l.iter().zip([51.0, 62.0, 73.0]) {
            assert!((got - want).abs() / want < 0.01, "{p:?}");
        }
        let n_indexed = r.spots.iter().flatten().count();
        assert!(
            n_indexed as f64 > 0.8 * sim.len() as f64,
            "{n_indexed} of {}",
            sim.len()
        );
        let rmsd = r.rmsds(&obs, 0);
        assert!(rmsd[0] < 1.0 && rmsd[1] < 1.0, "{rmsd:?}");
    }
}
