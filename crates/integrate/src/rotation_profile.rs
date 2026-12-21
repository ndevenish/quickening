//! Match streaming predictions to indexed strong spots, then estimate the
//! Gaussian reciprocal-space profile from the measured shoeboxes.
use crate::rotation::Prediction;
use quicken_index::{
    detector::Panel,
    linalg::{
        M3, V3, angle, axis_angle, cross, dot, mat_mul, mat_vec, norm, norm_sq, normalize, scale,
        sub,
    },
};
use quicken_reflection::table::{Column, ReflectionTable, Shoebox, flags};
use std::collections::HashMap;

const BAD_FOR_REFINEMENT: u64 = 167903232;
const REFERENCE_SPOT: u64 = 1 << 6;

#[derive(Debug)]
struct Hit {
    index: u64,
    pred: Prediction,
    distance: f64,
}

#[derive(Debug)]
struct Reference {
    px: V3,
    flags: u64,
    /// The reference's row in the input table, for its shoebox.
    row: usize,
    best: Option<Hit>,
}

/// Where [`References::estimate`] gets the reference spots' pixels.
pub trait ShoeboxSource {
    /// Pass the shoeboxes of `rows` (ascending, distinct table rows) to `f` in
    /// row order, in one or more batches.
    fn visit(
        &mut self,
        rows: &[usize],
        f: &mut dyn FnMut(Vec<(usize, Shoebox)>) -> Result<(), String>,
    ) -> Result<(), String>;
}

/// A whole shoebox column in memory.
impl ShoeboxSource for &[Shoebox] {
    fn visit(
        &mut self,
        rows: &[usize],
        f: &mut dyn FnMut(Vec<(usize, Shoebox)>) -> Result<(), String>,
    ) -> Result<(), String> {
        let boxes = rows
            .iter()
            .map(|&r| {
                let sb = self.get(r).ok_or("shoebox row beyond the column")?;
                Ok((r, sb.clone()))
            })
            .collect::<Result<_, String>>()?;
        f(boxes)
    }
}

/// The shoebox column of a `.refl` file, decoded a window at a time.
impl ShoeboxSource for quicken_reflection::refl::ShoeboxReader {
    fn visit(
        &mut self,
        rows: &[usize],
        f: &mut dyn FnMut(Vec<(usize, Shoebox)>) -> Result<(), String>,
    ) -> Result<(), String> {
        use quicken_reflection::refl::{Error, ShoeboxReader};
        ShoeboxReader::visit(self, rows, |batch| f(batch).map_err(Error)).map_err(|e| e.0)
    }
}

#[derive(Debug)]
pub struct References {
    refs: Vec<Reference>,
    /// Indices into `refs` by Miller index and entering flag, in table order.
    lookup: HashMap<([i32; 3], bool), Vec<u32>>,
}

/// The reference spot nearest a prediction, from [`References::nearest`].
#[derive(Debug, Clone, Copy)]
pub struct Nearest {
    reference: u32,
    distance: f64,
}

#[derive(Debug)]
pub struct Geometry<'a> {
    pub panel: &'a Panel,
    pub beam: V3,
    pub axis: V3,
    pub setting_inverse: M3,
    pub fixed_crystal_inverse: M3,
    pub angle_at_zero: f64,
    pub width: f64,
    pub degrees: f64,
}

#[derive(Debug)]
pub struct Profile {
    pub sigma_b: f64,
    pub sigma_m: f64,
    pub flags: Vec<(u64, u64)>,
}

impl References {
    /// Bytes held per indexed reference spot: the entry, its lookup slot and
    /// its eventual match. An upper bound for preflight estimates.
    pub const BYTES_PER_SPOT: u64 = (size_of::<Reference>() + 48) as u64;

    /// The indexed spots of experiment `id`. Needs `id`, `miller_index`,
    /// `entering`, `flags`, `xyzcal.px` and `panel`; the pixels come later from a
    /// [`ShoeboxSource`].
    pub fn new(table: &ReflectionTable, id: i32) -> Result<Self, String> {
        macro_rules! column {
            ($name:literal,$kind:ident) => {
                match table.get($name) {
                    Some(Column::$kind(v)) => v,
                    _ => return Err(format!("missing or invalid {} column", $name)),
                }
            };
        }
        let ids = column!("id", Int);
        let hkl = column!("miller_index", MillerIndex);
        let entering = column!("entering", Bool);
        let flags = column!("flags", SizeT);
        let px = column!("xyzcal.px", Vec3Double);
        let panels = column!("panel", SizeT);
        let mut refs = Self {
            refs: Vec::new(),
            lookup: HashMap::new(),
        };
        for i in 0..ids.len() {
            if ids[i] != id
                || flags[i] & flags::INDEXED == 0
                || flags[i] & BAD_FOR_REFINEMENT != 0
                || hkl[i] == [0; 3]
            {
                continue;
            }
            if panels[i] != 0 {
                return Err("reference shoebox panel mismatch".into());
            }
            let index = u32::try_from(refs.refs.len())
                .map_err(|_| "too many reference spots".to_string())?;
            refs.lookup
                .entry((hkl[i], entering[i]))
                .or_default()
                .push(index);
            refs.refs.push(Reference {
                px: px[i],
                flags: flags[i],
                row: i,
                best: None,
            });
        }
        Ok(refs)
    }

    pub fn observe(&mut self, index: u64, pred: Prediction) {
        if let Some(nearest) = self.nearest(&pred) {
            self.record(nearest, index, pred);
        }
    }

    /// The reference spot with the prediction's index nearest to it, the
    /// first of equals. Read-only, so predictions can be matched in
    /// parallel and then recorded in order.
    pub fn nearest(&self, pred: &Prediction) -> Option<Nearest> {
        let candidates = self.lookup.get(&(pred.hkl, pred.entering))?;
        let distance = |&r: &u32| norm_sq(sub(self.refs[r as usize].px, pred.xyz_px));
        let &reference = candidates
            .iter()
            .min_by(|a, b| distance(a).total_cmp(&distance(b)))?;
        Some(Nearest {
            reference,
            distance: distance(&reference),
        })
    }

    /// Keep prediction `index` as its nearest reference's match if it is
    /// closer than the match so far. [`References::observe`] in two steps.
    pub fn record(&mut self, nearest: Nearest, index: u64, pred: Prediction) {
        let Nearest {
            reference,
            distance,
        } = nearest;
        let r = &mut self.refs[reference as usize];
        if r.best.as_ref().is_none_or(|hit| distance < hit.distance) {
            r.best = Some(Hit {
                index,
                pred,
                distance,
            });
        }
    }

    /// Estimate σ_b and σ_m from the matched references, reading their pixels
    /// from `boxes` one batch at a time, so only a batch of shoeboxes is held.
    pub fn estimate(
        self,
        geom: &Geometry<'_>,
        boxes: &mut impl ShoeboxSource,
    ) -> Result<Profile, String> {
        let mut matched: Vec<_> = self
            .refs
            .into_iter()
            .filter_map(|r| Some((r.best?, r.flags, r.row)))
            .collect();
        matched.sort_unstable_by_key(|r| r.0.index);
        let flags = matched
            .iter()
            .map(|(hit, f, _)| {
                let inherited = f & (flags::STRONG | flags::INDEXED | flags::USED_IN_REFINEMENT);
                (
                    hit.index,
                    inherited | if hit.distance < 4. { REFERENCE_SPOT } else { 0 },
                )
            })
            .collect();
        matched.retain(|r| r.0.distance < 4.);
        if matched.len() < 50 && (matched.len() as f64) < 20. * geom.degrees {
            return Err(format!(
                "only {} reference spots matched, need 50 overall or 20 per degree",
                matched.len()
            ));
        }
        let used = |f: u64| f & flags::USED_IN_REFINEMENT != 0;
        let n = matched.iter().filter(|r| used(r.1)).count();
        let step = if matched.len() < 10000 {
            1
        } else if n >= 10000 {
            0
        } else {
            (matched.len() - n) / (10000 - n)
        };
        let axis = mat_vec(
            &quicken_index::linalg::transpose(&geom.setting_inverse),
            geom.axis,
        );
        let mut other = 0;
        let mut selected = Vec::new();
        for (hit, f, row) in matched {
            if !used(f) {
                let take = step > 0 && other % step == 0;
                other += 1;
                if !take {
                    continue;
                }
            }
            let p = hit.pred;
            let zeta = dot(axis, normalize(cross(p.s1, geom.beam))).abs();
            if zeta < 0.05 {
                continue;
            }
            selected.push((p, row, zeta));
        }
        // Spots are independent: measure each batch of shoeboxes, in table
        // row order, in parallel, then combine in selection order so every
        // sum is the serial one.
        use rayon::prelude::*;
        let mut order: Vec<usize> = (0..selected.len()).collect();
        order.sort_unstable_by_key(|&k| selected[k].1);
        let rows: Vec<usize> = order.iter().map(|&k| selected[k].1).collect();
        let mut measured: Vec<Option<Measured>> = vec![None; selected.len()];
        let mut done = 0;
        boxes.visit(&rows, &mut |batch| {
            let keys = order
                .get(done..done + batch.len())
                .ok_or("more reference shoeboxes than requested")?;
            let results = batch
                .par_iter()
                .zip(keys)
                .map(|((row, sb), &k)| {
                    let (p, want, zeta) = &selected[k];
                    if row != want {
                        return Err(format!("reference shoebox row {row}, expected {want}"));
                    }
                    if sb.panel != 0 {
                        return Err("reference shoebox panel mismatch".into());
                    }
                    let mut one = Samples::default();
                    let var = one.add(geom, p, sb, *zeta)?;
                    Ok((one.frames, var))
                })
                .collect::<Result<Vec<_>, String>>()?;
            for (&k, r) in keys.iter().zip(results) {
                measured[k] = Some(r);
            }
            done += batch.len();
            Ok(())
        })?;
        let measured = measured
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .ok_or("reference shoeboxes missing")?;
        let mut variances = Vec::new();
        let mut samples = Samples::default();
        for (frames, var) in measured {
            if !frames.is_empty() {
                let start = samples.frames.len();
                samples.frames.extend(frames);
                samples.spots.push(start..samples.frames.len());
            }
            variances.extend(var);
        }
        if variances.is_empty() || samples.spots.is_empty() {
            return Err("no usable profile pixels".into());
        }
        let sigma_b = (variances.iter().sum::<f64>() / variances.len() as f64).sqrt();
        let sigma_m = simplex(|log_sigma| samples.target(log_sigma.exp()))?;
        Ok(Profile {
            sigma_b,
            sigma_m,
            flags,
        })
    }
}

/// One spot's samples and beam-divergence variance, from [`Samples::add`].
type Measured = (Vec<[f64; 3]>, Option<f64>);

#[derive(Default)]
struct Samples {
    frames: Vec<[f64; 3]>,
    spots: Vec<std::ops::Range<usize>>,
}

impl Samples {
    fn add(
        &mut self,
        g: &Geometry<'_>,
        p: &Prediction,
        sb: &Shoebox,
        zeta: f64,
    ) -> Result<Option<f64>, String> {
        let [x0, x1, y0, y1, z0, z1] = sb.bbox;
        if x0 >= x1
            || y0 >= y1
            || z0 >= z1
            || sb.data.len() != sb.size()
            || sb.mask.len() != sb.size()
        {
            return Err("invalid reference shoebox dimensions".into());
        }
        let start = self.frames.len();
        let (mut weight, mut sum) = (0., 0.);
        let mut i = 0;
        let inverse = |phi: f64| {
            mat_mul(
                &mat_mul(&g.fixed_crystal_inverse, &axis_angle(g.axis, -phi)),
                &g.setting_inverse,
            )
        };
        for z in z0..z1 {
            let phi = g.angle_at_zero + z as f64 * g.width;
            let matrices = [inverse(phi), inverse(phi + g.width)];
            let mut count = 0f32;
            for y in y0..y1 {
                for x in x0..x1 {
                    let lab = g
                        .panel
                        .mm_to_lab(g.panel.px_to_mm([x as f64 + 0.5, y as f64 + 0.5]));
                    let q = sub(scale(normalize(lab), norm(g.beam)), g.beam);
                    let neighbour = matrices
                        .iter()
                        .any(|m| mat_vec(m, q).map(|h| (h + 0.5).floor() as i32) != p.hkl);
                    let value = sb.data[i];
                    if neighbour || sb.mask[i] != 0 {
                        weight += value as f64;
                        sum += value as f64 * angle(lab, p.s1).powi(2);
                    }
                    if !neighbour && sb.mask[i] == 5 {
                        count += value;
                    }
                    i += 1;
                }
            }
            if count > 0. {
                let tau = phi + g.width * 0.5 - p.xyz_mm[2];
                let factor = zeta / std::f64::consts::SQRT_2;
                self.frames.push([
                    (tau - g.width * 0.5) * factor,
                    (tau + g.width * 0.5) * factor,
                    count as f64,
                ]);
            }
        }
        if self.frames.len() > start {
            self.spots.push(start..self.frames.len());
        }
        Ok((weight > 1.).then(|| sum / (weight - 1.)))
    }

    /// The negative log-likelihood of `sigma`. Spot terms are computed in
    /// parallel and summed in spot order.
    fn target(&self, sigma: f64) -> f64 {
        use rayon::prelude::*;
        let terms: Vec<f64> = self
            .spots
            .par_iter()
            .map(|range| {
                let (mut total, mut counts, mut log_sum) = (0., 0., 0.);
                for &[a, b, n] in &self.frames[range.clone()] {
                    let z = (0.5 * (libm::erf(b / sigma) - libm::erf(a / sigma))).max(1e-10);
                    total += z;
                    counts += n;
                    log_sum += n * z.ln();
                }
                (counts - 1.) * total.ln() - log_sum
            })
            .collect();
        let mut loss = 0.;
        for term in terms {
            loss += term;
        }
        loss
    }
}

// scitbx simplex_opt with two vertices in log radians. Monitor the best
// score every ten iterations, before replacing the other vertex.
fn simplex(target: impl Fn(f64) -> f64) -> Result<f64, String> {
    let eval = |x| (x, target(x));
    let mut vertices = [0.1f64, 1.].map(|x| eval(x.to_radians().ln()));
    let mut last = 0.;
    for iter in 1..=500 {
        // scitbx initializes second_indx to zero and only updates it
        // when a new maximum is found. In 1D it therefore stays zero.
        let second = vertices[0].1;
        let worst = usize::from(vertices[1].1 > second);
        let (x, fx) = vertices[1 - worst];
        let (y, fy) = vertices[worst];
        if iter % 10 == 0 {
            if (last - fx).abs() / (fx.abs() + 1e-6) < 1e-3 {
                return Ok(x.exp());
            }
            last = fx;
        }
        let reflected = eval(2. * x - y);
        vertices[worst] = if reflected.1 < fx {
            let expanded = eval(2. * reflected.0 - x);
            if expanded.1 < reflected.1 {
                expanded
            } else {
                reflected
            }
        } else if reflected.1 < second {
            reflected
        } else if reflected.1 < fy {
            let contracted = eval((x + reflected.0) * 0.5);
            if contracted.1 <= reflected.1 {
                contracted
            } else {
                eval((x + y) * 0.5)
            }
        } else {
            eval((x + y) * 0.5)
        };
    }
    Err("sigma_m simplex did not converge".into())
}

#[cfg(test)]
mod tests {
    use super::*;
    use quicken_index::linalg::IDENTITY;

    #[test]
    fn simplex_recovers_a_known_width() {
        let target = 0.37f64.to_radians();
        let fitted = simplex(|x| (x - target.ln()).powi(2)).unwrap();
        assert!((fitted / target - 1.).abs() < 1e-4);
    }

    #[test]
    fn best_prediction_wins_and_distant_spots_are_not_references() {
        let mut table = ReflectionTable::new();
        let index = [1, 0, 0];
        let sb = Shoebox {
            panel: 0,
            bbox: [59, 61, 49, 51, 0, 1],
            data: vec![2.; 4],
            mask: vec![5; 4],
            background: vec![0.; 4],
        };
        for (name, column) in [
            ("id", Column::Int(vec![0, 0])),
            ("panel", Column::SizeT(vec![0, 0])),
            ("miller_index", Column::MillerIndex(vec![index, index])),
            (
                "flags",
                Column::SizeT(vec![flags::INDEXED | flags::STRONG; 2]),
            ),
            ("entering", Column::Bool(vec![true, true])),
            (
                "xyzcal.px",
                Column::Vec3Double(vec![[60., 50., 0.5], [60., 50., 100.5]]),
            ),
        ] {
            table.insert(name, column).unwrap();
        }
        let mut refs = References::new(&table, 0).unwrap();
        for (i, z) in [1.5, 0.5, 102.5].into_iter().enumerate() {
            refs.observe(
                i as u64,
                Prediction {
                    hkl: index,
                    entering: true,
                    s1: [0.1, 0., -1.],
                    xyz_px: [60., 50., z],
                    xyz_mm: [10., 0., 0.0005],
                },
            );
        }
        let panel = Panel::new(
            [-50., 50., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [1.; 2],
            [100; 2],
            None,
        )
        .unwrap();
        let boxes = vec![sb.clone(), sb];
        let model = refs
            .estimate(
                &Geometry {
                    panel: &panel,
                    beam: [0., 0., -1.],
                    axis: [0., 1., 0.],
                    setting_inverse: IDENTITY,
                    fixed_crystal_inverse: [[10., 0., 0.], [0., 10., 0.], [0., 0., 10.]],
                    angle_at_zero: 0.,
                    width: 0.001,
                    degrees: 0.04,
                },
                &mut boxes.as_slice(),
            )
            .unwrap();
        assert_eq!(
            model.flags,
            vec![
                (1, flags::INDEXED | flags::STRONG | REFERENCE_SPOT),
                (2, flags::INDEXED | flags::STRONG)
            ]
        );
        assert!(model.sigma_b > 0. && model.sigma_m > 0.);
    }
}
