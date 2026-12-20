//! Scan-varying crystal refinement as DIALS' `ScanVaryingRefiner` with the
//! default `compose_model_per=block`: one composed model per block of
//! `block_width` degrees, crystal parameters smoothed over checkpoints
//! (docs/quicken-refine-plan.md R2).
use super::*;
use quicken_index::smoother::Smoother;

/// The smoothers of the orientation and unit-cell parameter sets, if varying.
#[derive(Clone)]
pub(super) struct Smoothers {
    pub orientation: Option<Smoother>,
    pub cell: Option<Smoother>,
}

/// `BlockCalculator.per_width` for one experiment.
pub(super) struct Blocks {
    start: f64,
    width: f64,
    /// `floor(block_centre)` per block: the frame its model is composed at.
    pub frames: Vec<f64>,
}

/// dxtbx `get_oscillation_range(deg=False)`.
/// dxtbx's oscillation `(start, width)` in radians: it stores the per-image
/// angles converted to radians and takes the width as their first difference.
pub(super) fn oscillation_rad(scan: &dx2rs::Scan) -> Option<(f64, f64)> {
    let osc = scan.oscillation()?;
    let start = osc.first()?.to_radians();
    let width = match osc.get(1) {
        Some(next) if scan.num_images() > 1 => next.to_radians() - start,
        _ => scan.oscillation_width().to_radians(),
    };
    Some((start, width))
}

/// `scan.get_oscillation_range(deg=False)`.
pub(super) fn range_rad(scan: &dx2rs::Scan) -> Option<(f64, f64)> {
    let (start, width) = oscillation_rad(scan)?;
    Some((start, start + scan.num_images() as f64 * width))
}

impl Blocks {
    pub fn new(scan: &dx2rs::Scan, width_deg: f64) -> Result<Self, String> {
        let (start, stop) = range_rad(scan).ok_or("missing oscillation")?;
        if stop <= start {
            return Err("scan-varying refinement needs a positive oscillation".into());
        }
        let width = width_deg.to_radians();
        let count = ((stop - start).abs() / width) as usize + 1;
        let step = width + 1e-11;
        let half = width * (0.5 - 1e-11);
        let (osc, osc_width) = oscillation_rad(scan).ok_or("missing oscillation")?;
        let array_start = (scan.image_range[0] - 1) as f64;
        // get_array_index_from_angle(angle, deg=False)
        let frames = (0..count)
            .map(|n| {
                let angle = start + n as f64 * step + half;
                (array_start + (angle - osc) / osc_width).floor()
            })
            .collect();
        Ok(Self {
            start,
            width: step,
            frames,
        })
    }

    /// The block of observed `phi`: the last block whose closed interval
    /// contains it, as DIALS' sequential assignment leaves it.
    pub fn of(&self, phi: f64) -> Option<usize> {
        let guess = ((phi - self.start) / self.width).floor();
        if !guess.is_finite() {
            return None;
        }
        let guess = guess as i64;
        (guess - 1..=guess + 1)
            .rev()
            .filter(|&n| n >= 0 && (n as usize) < self.frames.len())
            .find(|&n| {
                let b = self.start + n as f64 * self.width;
                b <= phi && phi <= b + self.width
            })
            .map(|n| n as usize)
    }
}

/// Smoother-weighted parameter combinations at frame `t`.
pub(super) fn weights(
    sets: &[(usize, Smoother, Vec<usize>)],
    t: f64,
) -> Vec<(usize, Vec<(usize, f64)>)> {
    sets.iter()
        .map(|(slot, smoother, columns)| {
            let w = smoother.value_weight(t, &vec![0.; columns.len()]);
            let inv = w.sum.recip();
            (
                *slot,
                w.weights
                    .iter()
                    .map(|&(j, x)| (columns[j], x * inv))
                    .collect(),
            )
        })
        .collect()
}

/// `_set_n_intervals` for one smoother scope.
fn intervals(opt: &Options, scope: &str, scan: &dx2rs::Scan) -> Result<usize, String> {
    let base = format!("refinement.parameterisation.crystal.{scope}.smoother");
    if let Some(n) = opt.optional(&format!("{base}.absolute_num_intervals")) {
        return Ok(n as usize);
    }
    let overall = "refinement.parameterisation.interval_width_degrees";
    let width = match opt.optional(overall) {
        Some(w) => w,
        None => match opt.get(&format!("{base}.interval_width_degrees")) {
            Value::Auto => return Err("automatic scan-varying interval widths".into()),
            _ => opt
                .optional(&format!("{base}.interval_width_degrees"))
                .unwrap_or(36.),
        },
    };
    // get_oscillation_range(deg=True): the radian range converted back.
    let (start, stop) = range_rad(scan).ok_or("missing oscillation")?;
    let span = (stop.to_degrees() - start.to_degrees()).abs();
    Ok(((span / width) as usize).max(1))
}

/// The smoothers of experiment `id`, from its (trimmed) scan.
pub(super) fn smoothers(
    list: &ExperimentList,
    id: usize,
    opt: &Options,
) -> Result<Smoothers, String> {
    let scan = list
        .scan(&list.experiments[id])
        .ok_or("scan-varying refinement needs a scan")?;
    let range = [(scan.image_range[0] - 1) as f64, scan.image_range[1] as f64];
    let make = |scope: &str| -> Result<Option<Smoother>, String> {
        let key = format!("refinement.parameterisation.crystal.{scope}.force_static");
        if opt.boolean(&key) {
            return Ok(None);
        }
        Smoother::new(range, intervals(opt, scope, scan)?).map(Some)
    };
    Ok(Smoothers {
        orientation: make("orientation")?,
        cell: make("unit_cell")?,
    })
}

/// Why native scan-varying refinement cannot run these settings, if not.
pub(crate) fn unsupported(opt: &Options, list: &ExperimentList) -> Option<String> {
    let p = "refinement.parameterisation";
    for model in ["beam", "detector", "goniometer"] {
        if !opt.boolean(&format!("{p}.{model}.force_static")) {
            return Some(format!("a scan-varying {model}"));
        }
    }
    if opt.text(&format!("{p}.compose_model_per")) != Some("block") {
        return Some("compose_model_per=image".into());
    }
    if opt.optional(&format!("{p}.block_width")).is_none() {
        return Some("block_width=None".into());
    }
    if opt.boolean(&format!("{p}.set_scan_varying_errors")) {
        return Some("set_scan_varying_errors=True".into());
    }
    let mut crystals = BTreeMap::new();
    for (id, e) in list.experiments.iter().enumerate() {
        if let Some(c) = e.crystal
            && crystals.insert(c, id).is_some()
        {
            return Some("a crystal shared between experiments".into());
        }
        if let Some(scan) = list.scan(e)
            && !scan.is_still()
            && scan.oscillation_width() <= 0.
        {
            return Some("a non-positive oscillation".into());
        }
        if list.scan(e).is_some_and(|s| !s.is_still()) {
            for scope in ["orientation", "unit_cell"] {
                if let Err(e) = intervals(opt, scope, list.scan(e).unwrap()) {
                    return Some(e);
                }
            }
        }
    }
    None
}

/// `_trim_scans_to_observations`: narrow each scan to its observations,
/// widened by the shoebox extent or half a degree.
pub(super) fn trim_scans(
    list: &mut ExperimentList,
    table: &ReflectionTable,
    shoeboxes: bool,
    rows: &Rows,
) -> Result<(), String> {
    let Some(Column::Vec3Double(px)) = table.get("xyzobs.px.value") else {
        return Err("missing xyzobs.px.value".into());
    };
    let bbox = match (shoeboxes, table.get("bbox")) {
        (true, Some(Column::Int6(b))) if b.iter().any(|b| b[4] != 0) => Some(b),
        _ => None,
    };
    for id in 0..list.len() {
        let e = &list.experiments[id];
        let Some(si) = e.scan else { continue };
        let scan = &list.scans[si];
        let own = &rows.by_id[id];
        if own.is_empty() || scan.is_still() {
            continue;
        }
        let (start, stop) = (scan.image_range[0] - 1, scan.image_range[1]);
        let z = own.iter().map(|&i| px[i][2]);
        let min = z.clone().fold(f64::INFINITY, f64::min);
        let max = z.fold(f64::NEG_INFINITY, f64::max);
        if min as i64 == start && max.ceil() as i64 == stop {
            continue;
        }
        let (obs_start, obs_stop) = if let Some(b) = bbox {
            (
                own.iter().map(|&i| b[i][4] as i64).min().unwrap(),
                own.iter().map(|&i| b[i][5] as i64).max().unwrap(),
            )
        } else {
            let half = (0.5 / scan.oscillation_width()).ceil() as i64;
            (min as i64 - half, max.ceil() as i64 + half)
        };
        if obs_start > start || obs_stop < stop {
            let first = start.max(obs_start) + 1;
            let last = obs_stop.min(stop);
            tracing::warn!(
                "The reflections for experiment {id} do not fill the scan range. The scan will be trimmed to images {{{first},{last}}} to match the range of observed data"
            );
            let width = scan.oscillation_width();
            let angle = scan.oscillation().ok_or("missing oscillation")?[0]
                + (first - scan.image_range[0]) as f64 * width;
            let mut trimmed = scan.clone();
            trimmed.set_image_range([first, last], [angle, width]);
            let shared = list
                .experiments
                .iter()
                .enumerate()
                .any(|(j, x)| j != id && x.scan == Some(si));
            if shared {
                list.scans.push(trimmed);
                list.experiments[id].scan = Some(list.scans.len() - 1);
            } else {
                list.scans[si] = trimmed;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scan(images: i64, width: f64) -> dx2rs::Scan {
        let mut s = dx2rs::Scan::still(1, 0., 0.1);
        s.set_image_range([1, images], [0., width]);
        s
    }

    #[test]
    fn blocks_follow_dials_rounding() {
        // 0.1° images, 1° blocks: block 0 centres just below frame 5.
        let b = Blocks::new(&scan(900, 0.1), 1.).unwrap();
        assert_eq!(b.frames.len(), 91);
        assert_eq!(b.frames[0], 4.);
        assert_eq!(b.frames[1], 15.);
        assert_eq!(b.of(0.), Some(0));
        assert_eq!(b.of(0.5f64.to_radians()), Some(0));
        assert_eq!(b.of(1.5f64.to_radians()), Some(1));
        assert_eq!(b.of(90f64.to_radians()), Some(89));
        assert_eq!(b.of(-0.1), None);
    }

    #[test]
    fn weights_are_normalised() {
        let s = Smoother::new([0., 900.], 2).unwrap();
        let w = weights(&[(11, s, vec![7, 8, 9])], 450.);
        let total: f64 = w[0].1.iter().map(|p| p.1).sum();
        assert!((total - 1.).abs() < 1e-15);
        assert_eq!(w[0].1.iter().map(|p| p.0).collect::<Vec<_>>(), [7, 8, 9]);
    }
}
