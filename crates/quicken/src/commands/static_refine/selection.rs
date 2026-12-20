use super::*;
pub(super) const EXCLUDED: u64 = 1 << 25;
pub(super) const OUTLIER: u64 = 1 << 17;
const USED: u64 = flags::USED_IN_REFINEMENT;
const PRED: u64 = flags::PREDICTED;

pub struct Rows {
    pub(super) by_id: Vec<Vec<usize>>,
    hkl: Vec<[i32; 3]>,
    mm: Vec<V3>,
    var: Vec<V3>,
    s1: Vec<V3>,
}

/// DIALS' `CentroidOutlier` phi blocks over observed angles in radians:
/// `(count, low, width)` with `width` in radians.
fn block_count(radians: &[f64], opt: &Options) -> (usize, f64, f64) {
    let low = radians.iter().copied().fold(f64::INFINITY, f64::min);
    let range = radians.iter().copied().fold(f64::NEG_INFINITY, f64::max) - low;
    let angles: Vec<f64> = radians.iter().map(|a| a.to_degrees()).collect();
    let low_deg = angles.iter().copied().fold(f64::INFINITY, f64::min);
    let span = angles.iter().copied().fold(f64::NEG_INFINITY, f64::max) - low_deg;
    let key = "refinement.reflections.outlier.block_width";
    if span <= 0.
        || !opt.boolean("refinement.reflections.outlier.separate_blocks")
        || opt.get(key) == &Value::None
    {
        return (1, low, 1.);
    }
    let mut width = opt.number(key, 18.);
    if opt.get(key) == &Value::Auto {
        let mut goal = 1.;
        loop {
            let n = ((span / goal).floor() as usize).clamp(1, angles.len());
            let mut counts = vec![0; n];
            for theta in &angles {
                counts[(((theta - low_deg) * n as f64 / span) as usize).min(n - 1)] += 1;
            }
            let min = *counts.iter().min().unwrap();
            if n == 1 || min >= 50 {
                width = width.max(span / n as f64);
                break;
            }
            goal *= if min < 5 { 2. } else { 50. / min as f64 };
        }
    }
    // math.degrees(phi_range / bw), rounded half to even as Python's round.
    let n = ((range / width * 180. / std::f64::consts::PI).round_ties_even() as usize)
        .clamp(1, angles.len());
    (n, low, range / n as f64)
}

/// The block DIALS selects for `phi`: `low + i*width <= phi < low + (i+1)*width`
/// for all but the last block, which takes the rest.
fn block_of(phi: f64, count: usize, low: f64, width: f64) -> usize {
    let mut i = (((phi - low) / width) as usize).min(count - 1);
    while i > 0 && phi < low + i as f64 * width {
        i -= 1;
    }
    while i + 1 < count && phi >= low + (i + 1) as f64 * width {
        i += 1;
    }
    i
}

impl Rows {
    /// Rows from columns already in memory; `by_id` lists each experiment's rows.
    pub(crate) fn from_parts(
        by_id: Vec<Vec<usize>>,
        hkl: Vec<[i32; 3]>,
        mm: Vec<V3>,
        var: Vec<V3>,
        s1: Vec<V3>,
    ) -> Self {
        Self {
            by_id,
            hkl,
            mm,
            var,
            s1,
        }
    }

    pub fn read(table: &ReflectionTable, list: &ExperimentList) -> Result<Self, String> {
        let Some(Column::Int(ids)) = table.get("id") else {
            return Err("expected id column".into());
        };
        let Some(Column::MillerIndex(hkl)) = table.get("miller_index") else {
            return Err("expected miller_index column".into());
        };
        let vec3 = |k: &str| match table.get(k) {
            Some(Column::Vec3Double(v)) => Ok(v.clone()),
            _ => Err(format!("missing vector column {k}")),
        };
        let mut by_id = vec![Vec::new(); list.len()];
        for (i, &id) in ids.iter().enumerate() {
            if id == -1 {
                continue;
            }
            by_id
                .get_mut(id as usize)
                .ok_or_else(|| format!("invalid experiment id {id}"))?
                .push(i);
        }
        if let Some(Column::SizeT(p)) = table.get("panel")
            && p.iter().any(|&v| v != 0)
        {
            return Err("expected panel 0 for single-panel refinement".into());
        }
        for (&i, identifier) in &table.identifiers {
            if !identifier.is_empty()
                && list
                    .experiments
                    .get(i as usize)
                    .is_none_or(|e| e.identifier != *identifier)
            {
                return Err(format!("identifier mismatch for experiment {i}"));
            }
        }
        Ok(Self {
            by_id,
            hkl: hkl.clone(),
            mm: vec3("xyzobs.mm.value")?,
            var: vec3("xyzobs.mm.variance")?,
            s1: vec3("s1").unwrap_or_default(),
        })
    }

    fn observation(&self, i: usize, k: usize, state: &State) -> Observation {
        let mut mm = self.mm[i];
        let mut weights = self.var[i].map(f64::recip);
        let entering = if let Some(axis) = state.axis {
            let s1 = self
                .s1
                .get(i)
                .copied()
                .filter(|v| norm_sq(*v) > 0.)
                .unwrap_or_else(|| {
                    scale(
                        normalize(state.panel.mm_to_lab([mm[0], mm[1]])),
                        norm(state.beam),
                    )
                });
            dot(s1, cross(state.beam, mat_vec(&state.setting, axis))) < 0.
        } else {
            mm[2] = 0.;
            weights[2] = 1e6;
            false
        };
        Observation {
            model: k,
            hkl: self.hkl[i],
            mm,
            entering,
            weights,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn prepare(
        &mut self,
        list: &ExperimentList,
        id: usize,
        k: usize,
        m: &Model,
        opt: &Options,
        results: &mut [Outcome],
        obs: &mut Vec<Observation>,
    ) -> CommandResult {
        let n = m
            .columns
            .iter()
            .flatten()
            .copied()
            .max()
            .map_or(0, |x| x + 1);
        let state = m
            .compose(&vec![0.; n])
            .ok_or("invalid experiment geometry")?;
        // set_obs_s1: rows without a ray (failed predictions of an earlier
        // macrocycle) take the observed one at this cycle's starting geometry,
        // which then fixes their entering flag through prediction.
        self.s1.resize(self.mm.len(), [0.; 3]);
        for &i in &self.by_id[id] {
            if norm(self.s1[i]) < 1e-6 && state.axis.is_some() {
                let mm = self.mm[i];
                self.s1[i] = scale(
                    normalize(state.panel.mm_to_lab([mm[0], mm[1]])),
                    norm(state.beam),
                );
            }
        }
        let scan = list
            .scan(&list.experiments[id])
            .filter(|_| state.axis.is_some());
        let cutoff = opt.number("refinement.reflections.close_to_spindle_cutoff", 0.02);
        let margin = opt
            .number("refinement.reflections.scan_margin", 0.)
            .to_radians();
        let (start, end) = if let Some(s) = scan {
            let (a, b) = super::varying::range_rad(s).ok_or("missing oscillation")?;
            (a.min(b), a.max(b))
        } else {
            (0., 0.)
        };
        let strategy = opt.text("refinement.reflections.weighting_strategy.override");
        let constants = opt
            .triple("refinement.reflections.weighting_strategy.constants")
            .unwrap_or([1.; 3]);
        let psi = opt.number(
            "refinement.reflections.weighting_strategy.delpsi_constant",
            1e6,
        );
        let mut candidates = Vec::new();
        for &i in &self.by_id[id] {
            results[i] = Outcome {
                status: EXCLUDED,
                ..Default::default()
            };
            if self.hkl[i] == [0; 3] {
                continue;
            }
            let mut o = self.observation(i, k, &state);
            if let Some(axis) = state.axis {
                if o.mm[2] < start + margin || o.mm[2] > end - margin {
                    continue;
                }
                let ray = self
                    .s1
                    .get(i)
                    .copied()
                    .filter(|v| norm_sq(*v) > 0.)
                    .unwrap_or_else(|| {
                        scale(
                            normalize(m.panel.mm_to_lab([o.mm[0], o.mm[1]])),
                            norm(m.beam),
                        )
                    });
                if dot(cross(ray, m.beam), mat_vec(&m.setting, axis)).abs() <= cutoff {
                    continue;
                }
            } else {
                o.weights[2] = psi;
            }
            match strategy {
                Some("constant") => o.weights = constants,
                Some("statistical") if scan.is_some() => {}
                Some("stills") if scan.is_none() => {}
                None => {}
                _ => return Err("unsupported or incompatible weighting strategy".into()),
            }
            if !o.mm.iter().all(|v| v.is_finite())
                || !o.weights.iter().all(|&w| w > 0. && w.is_finite())
            {
                return Err(format!("invalid centroid or variance on row {i}"));
            }
            // DIALS' manager drops a selected row whose prediction fails
            // without flagging it excluded.
            results[i].status = 0;
            if let Some(p) = state.predict(&o, &mut []) {
                candidates.push((i, o, sub(p.value, o.mm)));
            }
        }
        if candidates.is_empty() {
            return Err(format!("no suitable reflections for experiment {id}"));
        }
        let angles = candidates
            .iter()
            .map(|(_, o, _)| o.mm[2])
            .collect::<Vec<_>>();
        let (count, low, width) = block_count(&angles, opt);
        let mut groups = vec![Vec::new(); count];
        for (j, &a) in angles.iter().enumerate() {
            groups[block_of(a, count, low, width)].push(j);
        }
        let algorithm = match opt.text("refinement.reflections.outlier.algorithm") {
            Some("auto") | None => {
                if scan.is_some() {
                    "mcd"
                } else {
                    "sauter_poon"
                }
            }
            Some(a) => a,
        };
        let minimum = opt.int(
            "refinement.reflections.outlier.minimum_number_of_reflections",
            20,
        );
        let trials = opt.int("refinement.reflections.outlier.mcd.n_trials", 500);
        let seed = opt.int("refinement.reflections.random_seed", 42) as u64;
        let iqr = opt.number("refinement.reflections.outlier.tukey.iqr_multiplier", 1.5);
        let rejected: Vec<_> = groups
            .par_iter()
            .map(|indices| {
                let residuals: Vec<_> = indices.iter().map(|&j| candidates[j].2).collect();
                let keep = if algorithm == "null" {
                    vec![true; indices.len()]
                } else if indices.len() < minimum {
                    vec![false; indices.len()]
                } else {
                    match algorithm {
                        "mcd" => static_fit::reject::mcd(&residuals, trials),
                        "sauter_poon" => quicken_index::outliers::sauter_poon(
                            &residuals
                                .iter()
                                .map(|r| r[0].hypot(r[1]))
                                .collect::<Vec<_>>(),
                        )
                        .unwrap_or_else(|| vec![false; indices.len()]),
                        _ => static_fit::reject::tukey(&residuals, iqr),
                    }
                };
                indices
                    .iter()
                    .zip(keep)
                    .filter_map(|(&j, ok)| (!ok).then_some(candidates[j].0))
                    .collect::<Vec<_>>()
            })
            .collect();
        for i in rejected.into_iter().flatten() {
            results[i].status = OUTLIER;
        }
        candidates.retain(|(i, _, _)| results[*i].status == 0);
        let degrees = (end - start).to_degrees();
        let key = "refinement.reflections.reflections_per_degree";
        let mut target = match opt.get(key) {
            Value::Auto if degrees > 360. => {
                let one_turn = (candidates.len() as f64 / (degrees / 360.)).ceil();
                one_turn.max(100. * degrees) as usize
            }
            Value::Int(_) | Value::Float(_) if degrees > 0. && opt.number(key, 0.) > 0. => {
                (degrees.round_ties_even().max(1.) * opt.number(key, 0.)) as usize
            }
            _ => candidates.len(),
        };
        target = target.max(opt.int("refinement.reflections.minimum_sample_size", 1000));
        target = target.min(opt.int("refinement.reflections.maximum_sample_size", usize::MAX));
        if target < candidates.len() {
            candidates = static_fit::reject::sample(candidates.len(), target, seed as u32)
                .into_iter()
                .map(|i| candidates[i])
                .collect();
        }
        for (i, o, _) in candidates {
            results[i].status = USED;
            obs.push(o);
        }
        Ok(())
    }

    /// Predict every assigned row of experiment `id`, each with the state
    /// `pick` selects from its observed phi (one state for static models).
    pub(super) fn predict(
        &self,
        id: usize,
        k: usize,
        states: &[State],
        pick: &dyn Fn(f64) -> usize,
        list: &ExperimentList,
        results: &mut [Outcome],
    ) {
        let state = &states[0];
        let scan = list.scan(&list.experiments[id]);
        let range = scan.filter(|_| state.axis.is_some()).and_then(|s| {
            let (start, end) = super::varying::range_rad(s)?;
            Some(start.min(end)..=start.max(end))
        });
        for &i in &self.by_id[id] {
            if self.hkl[i] == [0; 3] || range.as_ref().is_some_and(|r| !r.contains(&self.mm[i][2]))
            {
                continue;
            }
            let state = &states[pick(self.mm[i][2]).min(states.len() - 1)];
            let row = &mut results[i];
            row.still = state.axis.is_none();
            let obs = self.observation(i, k, state);
            let (p, [x, y]) = if let Some(p) = state.predict(&obs, &mut []) {
                row.status |= PRED;
                (p, state.panel.mm_to_px([p.value[0], p.value[1]]))
            } else if !row.still {
                // DIALS maps even a failed crossing's zero angle onto the
                // observed turn. The predicted flag remains clear.
                let tau = std::f64::consts::TAU;
                let phi = tau * (obs.mm[2] / tau).round();
                (
                    Prediction {
                        s1: [0.; 3],
                        value: [0., 0., phi],
                        entering: obs.entering,
                    },
                    [0.; 2],
                )
            } else {
                continue;
            };
            // get_array_index_from_angle(phi, deg=False)
            let z = if let Some((s, (a, w))) = scan
                .filter(|_| !row.still)
                .and_then(|s| Some((s, super::varying::oscillation_rad(s)?)))
            {
                (s.image_range[0] - 1) as f64 + (p.value[2] - a) / w
            } else {
                0.
            };
            row.pred = Some(p);
            row.px = [x, y, z];
        }
    }

    /// Take predicted s1 as the next macrocycle's ray, as DIALS does when it
    /// refines the table its previous cycle wrote.
    pub(super) fn update_s1(&mut self, results: &[Outcome]) {
        self.s1.resize(results.len(), [0.; 3]);
        for (s1, r) in self.s1.iter_mut().zip(results) {
            if let Some(p) = r.pred {
                *s1 = p.s1;
            }
        }
    }

    pub(super) fn write(
        &self,
        t: &mut ReflectionTable,
        results: &[Outcome],
    ) -> Result<Vec<usize>, String> {
        let n = t.nrows();
        let mut flags = match t.remove("flags") {
            Some(Column::SizeT(v)) => v,
            None => vec![0; n],
            _ => return Err("invalid flags column".into()),
        };
        let mut vector = |key| match t.remove(key) {
            Some(Column::Vec3Double(v)) => v,
            _ => vec![[0.; 3]; n],
        };
        let mut mm = vec![[0.; 3]; n];
        let mut px = vector("xyzcal.px");
        let mut s1 = vector("s1");
        let mut entering = vec![false; n];
        if let Some(Column::Bool(previous)) = t.remove("entering") {
            for &i in self.by_id.iter().flatten() {
                entering[i] = previous[i];
            }
        }
        let mut psi = vec![0.; n];
        let mut keep = Vec::new();
        for (i, r) in results.iter().enumerate() {
            flags[i] = flags[i] & !(USED | PRED | EXCLUDED | OUTLIER) | r.status;
            if r.status & USED != 0 {
                keep.push(i);
            }
            if let Some(p) = r.pred {
                mm[i] = p.value;
                if r.still {
                    mm[i][2] = 0.;
                    psi[i] = p.value[2];
                }
                px[i] = r.px;
                s1[i] = p.s1;
                entering[i] = p.entering;
            }
        }
        for (axis, key) in ["x_resid", "y_resid", "phi_resid"].iter().enumerate() {
            if t.get(key).is_some() {
                t.insert(
                    *key,
                    Column::Double(
                        mm.iter()
                            .zip(&self.mm)
                            .map(|(x, y)| x[axis] - y[axis])
                            .collect(),
                    ),
                )?;
            }
        }
        t.insert("flags", Column::SizeT(flags))?;
        t.insert("xyzcal.mm", Column::Vec3Double(mm))?;
        t.insert("xyzcal.px", Column::Vec3Double(px))?;
        t.insert("s1", Column::Vec3Double(s1))?;
        t.insert("entering", Column::Bool(entering))?;
        if results.iter().any(|o| o.still) {
            t.insert("delpsical.rad", Column::Double(psi))?;
        }
        Ok(keep)
    }
}

#[cfg(test)]
mod tests {
    use super::block_of;

    #[test]
    fn blocks_use_dials_comparisons() {
        let (low, width) = (0.1, 0.3);
        // Exactly on a boundary belongs to the upper block, one ulp below to the lower.
        let edge = low + width;
        assert_eq!(block_of(edge, 4, low, width), 1);
        assert_eq!(
            block_of(f64::from_bits(edge.to_bits() - 1), 4, low, width),
            0
        );
        assert_eq!(block_of(low, 4, low, width), 0);
        assert_eq!(block_of(low + 10. * width, 4, low, width), 3);
        for k in 0..1000 {
            let phi = low + 1.2 * k as f64 / 999.;
            let i = block_of(phi, 4, low, width);
            assert!(i == 3 || phi < low + (i + 1) as f64 * width);
            assert!(i == 0 || phi >= low + i as f64 * width);
        }
    }
}
