//! `quicken search_beam_position` for rotation sweeps (docs/quicken-beam-search-plan.md):
//! candidate beam centres from the header, common header errors, point symmetry of the
//! strong spots and a wide grid, each checked by native indexing of a subset of the
//! spots with the beam and detector refined. Reads `find_spots`' output only.

use std::path::{Path, PathBuf};
use std::time::Instant;

use dx2rs::ExperimentList;
use quicken_index::crystal::RefinedCrystal;
use quicken_index::linalg::V3;
use quicken_reflection::refl;
use quicken_reflection::table::{Column, flags};
use quicken_screen::beam::{self, SpotCloud};
use rayon::prelude::*;
use tracing::{debug, info, warn};

use super::CommandResult;
use super::beam_search_file::{
    Candidate, Check, CheckResult, Confidence, PhasePeak, PointSymmetryEstimate, SCHEMA_ID,
    SCHEMA_VERSION, SearchFile, Source, SweepSearch,
};
use crate::params::search_beam_position::Params;

/// Candidates closer than this (px) are one.
const MERGE_PX: f64 = 1.0;
/// Spots kept for the point-symmetry estimate's fine search, as in `screen`.
const CLOUD_CAP: usize = 200_000;
/// The point-symmetry estimate's uncertainty floor (px), as in `screen`'s consensus.
const MIN_SIGMA: f64 = 0.25;
/// The uncertainty (px) assumed for an estimate without one.
const UNKNOWN_SIGMA: f64 = 1.0;
/// A point-symmetry estimate less certain than this (px) does not check a centre.
const MAX_CHECK_SIGMA: f64 = 1.0;
/// The fewest Friedel pairs for the Friedel check: a rank correlation over n pairs has
/// a standard error of about 1/√n, 0.1 here.
const MIN_FRIEDEL_PAIRS: usize = 100;
/// The Friedel correlation at the chosen indexing must beat every ±1 offset by this.
/// On the corpus (docs/quicken-beam-search-parity.md) correct indexings won by at
/// least 0.35, and wrong ones on narrow sim sweeps by at most 0.17.
const FRIEDEL_MARGIN: f64 = 0.25;

/// The strong spots of the input, as the search uses them.
pub(super) struct Spots {
    px: Vec<V3>,
    var: Vec<V3>,
    intensity: Vec<f64>,
    imageset: Vec<i32>,
    strong: Vec<bool>,
    bbox: Option<Vec<[i32; 6]>>,
}

fn read_spots(path: &Path) -> Result<Spots, String> {
    let table = refl::read_deferring(path, |name| name == "shoebox")
        .map_err(|e| format!("{}: {e}", path.display()))?
        .0;
    table_spots(&table)
}
pub(super) fn table_spots(
    table: &quicken_reflection::table::ReflectionTable,
) -> Result<Spots, String> {
    let get = |n: &str| {
        table
            .get(n)
            .ok_or_else(|| format!("the reflections have no {n} column"))
    };
    let (Column::Vec3Double(px), Column::Vec3Double(var)) =
        (get("xyzobs.px.value")?, get("xyzobs.px.variance")?)
    else {
        return Err("unexpected column types in the reflections".into());
    };
    let n = px.len();
    let imageset = match table.get("imageset_id").or(table.get("id")) {
        Some(Column::Int(v)) => v.clone(),
        _ => vec![0; n],
    };
    let strong = match table.get("flags") {
        Some(Column::SizeT(f)) if f.iter().any(|f| f & flags::STRONG != 0) => {
            f.iter().map(|f| f & flags::STRONG != 0).collect()
        }
        _ => vec![true; n],
    };
    let intensity = match table.get("intensity.sum.value") {
        Some(Column::Double(v)) => v.clone(),
        _ => vec![f64::NAN; n],
    };
    Ok(Spots {
        px: px.clone(),
        var: var.clone(),
        intensity,
        imageset,
        strong,
        bbox: match table.get("bbox") {
            Some(Column::Int6(b)) => Some(b.clone()),
            _ => None,
        },
    })
}

/// The single panel's beam centre (px) in experiment `k` of `list`.
fn centre_of(list: &ExperimentList, k: usize) -> Result<[f64; 2], String> {
    let e = &list.experiments[k];
    let beam = list.beam(e).ok_or("missing beam")?;
    let det = list.detector(e).ok_or("missing detector")?;
    det.panels[0]
        .beam_centre_px(beam.s0())
        .ok_or_else(|| "the beam does not meet the detector".into())
}

/// A list holding experiment `k` alone with the detector moved so the beam meets it
/// at `centre` (px).
fn moved(list: &ExperimentList, k: usize, centre: [f64; 2]) -> Result<ExperimentList, String> {
    let mut l = super::rotation_index::single(list, k);
    let s0 = l.beams[0].s0();
    // dials.import's shift is linear in px; repeat for detectors whose px↔mm map is
    // not (parallax), until the centre is within 10⁻⁶ px.
    for _ in 0..5 {
        super::screen::set_beam_centre(&mut l.detectors[0], s0, (centre[0], centre[1]))?;
        let now = centre_of(&l, 0)?;
        if (now[0] - centre[0]).hypot(now[1] - centre[1]) < 1e-6 {
            break;
        }
    }
    Ok(l)
}

/// Up to `max` of `rows`, evenly spread over the sweep (by image).
fn spread(mut rows: Vec<usize>, px: &[V3], max: usize) -> Vec<usize> {
    rows.sort_by(|&a, &b| px[a][2].total_cmp(&px[b][2]).then(a.cmp(&b)));
    if rows.len() <= max {
        return rows;
    }
    let n = rows.len();
    let mut out: Vec<usize> = (0..max).map(|i| rows[i * n / max]).collect();
    out.sort_unstable();
    out
}

/// A candidate before its check.
struct Proposal {
    sources: Vec<Source>,
    centre: [f64; 2],
}

fn propose(list: &mut Vec<Proposal>, source: Source, centre: [f64; 2]) {
    match list
        .iter_mut()
        .find(|p| (p.centre[0] - centre[0]).hypot(p.centre[1] - centre[1]) < MERGE_PX)
    {
        Some(p) => {
            if !p.sources.contains(&source) {
                p.sources.push(source);
            }
        }
        None => list.push(Proposal {
            sources: vec![source],
            centre,
        }),
    }
}

/// A checked candidate: its report row and refined models.
struct Checked {
    record: Candidate,
    list: Option<ExperimentList>,
}

fn round(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round2(c: [f64; 2]) -> [f64; 2] {
    [round(c[0]), round(c[1])]
}

/// Index `rows` from `list`'s sweep `k` with the beam meeting the detector at `centre`.
fn check(
    index_params: &phil_rs::Value,
    list: &ExperimentList,
    k: usize,
    p: &Proposal,
    spots: &Spots,
    rows: &[usize],
    mut cell_limit: Option<f64>,
) -> Checked {
    let started = Instant::now();
    let result = moved(list, k, p.centre).and_then(|base| {
        super::rotation_index::index_spots(
            index_params,
            base,
            rows.to_vec(),
            &spots.px,
            &spots.var,
            None,
            &mut cell_limit,
        )
    });
    let record = trial_record(p, rows.len(), &result, started);
    Checked {
        record,
        list: result.ok().map(|t| t.list),
    }
}

fn trial_record(
    p: &Proposal,
    n: usize,
    result: &Result<super::rotation_index::Indexed, String>,
    started: Instant,
) -> Candidate {
    let mut record = Candidate {
        sources: p.sources.clone(),
        start_px: round2(p.centre),
        indexed: 0,
        indexed_fraction: 0.0,
        rmsd_px: None,
        rmsd_phi_deg: None,
        refined_px: None,
        cell: None,
        passed: false,
        refused: None,
        error: None,
        seconds: 0.0,
    };
    match result {
        Ok(t) => {
            let pixel = t.list.detectors[0].panels[0].pixel_size;
            let indexed = t.hkl.iter().filter(|h| h.is_some()).count();
            record.indexed = indexed;
            record.indexed_fraction = indexed as f64 / n.max(1) as f64;
            record.rmsd_px = Some((t.rmsd[0] / pixel[0]).hypot(t.rmsd[1] / pixel[1]));
            record.rmsd_phi_deg = Some(t.rmsd[2].to_degrees());
            record.refined_px = centre_of(&t.list, 0).ok().map(round2);
            record.cell = t
                .list
                .crystals
                .first()
                .and_then(|c| RefinedCrystal::from_json(c).ok())
                .map(|c| c.basis.unit_cell().map(round));
        }
        Err(e) => record.error = Some(e.clone()),
    }
    record.seconds = round(started.elapsed().as_secs_f64());
    record
}

/// Mark the candidates that pass the acceptance rule's indexing limits; returns them
/// best first. All are within the indexed-fraction tolerance of the best, so they are
/// ranked by RMSD: a centre one reciprocal-lattice row off can index as many spots,
/// but fits them worse (1VQR, 2026-12-21: 80.1% at 0.35 px against 79.7% at 0.24 px).
fn accept(checked: &mut [Checked], params: &Params) -> Vec<usize> {
    let a = &params.acceptance;
    let ok = |c: &Candidate| c.rmsd_px.is_some() && c.refined_px.is_some();
    let best_fraction = checked
        .iter()
        .filter(|c| ok(&c.record))
        .map(|c| c.record.indexed_fraction)
        .fold(0.0, f64::max);
    let near_best =
        |c: &Candidate| c.indexed_fraction >= best_fraction - a.indexed_fraction_tolerance;
    let best_rmsd = checked
        .iter()
        .filter(|c| ok(&c.record) && near_best(&c.record))
        .filter_map(|c| c.record.rmsd_px)
        .fold(f64::INFINITY, f64::min);
    for c in checked.iter_mut() {
        let r = &mut c.record;
        r.passed = ok(r)
            && r.indexed_fraction >= a.min_indexed_fraction
            && near_best(r)
            && r.rmsd_px
                .is_some_and(|x| x <= a.max_rmsd && x <= a.rmsd_ratio * best_rmsd);
    }
    let rmsd = |i: &usize| checked[*i].record.rmsd_px.unwrap_or(f64::INFINITY);
    let mut passing: Vec<usize> = (0..checked.len())
        .filter(|&i| checked[i].record.passed)
        .collect();
    passing.sort_by(|a, b| rmsd(a).total_cmp(&rmsd(b)).then(a.cmp(b)));
    passing
}

fn symmetry_limit(sigma: f64) -> f64 {
    3.0 * sigma.max(MIN_SIGMA).hypot(MIN_SIGMA) + 0.5
}

/// The point-symmetry check: the chosen centre within 3σ (σ floored at 0.25 px) plus
/// 0.5 px of the best point-symmetry estimate, as `screen`'s consensus agrees two. An
/// estimate whose even and odd halves disagree by more than [`MAX_CHECK_SIGMA`] (or
/// whose half failed) is not consistent enough to refuse a candidate.
fn point_symmetry_check(chosen: [f64; 2], ps: &[PointSymmetryEstimate]) -> Check {
    let Some(e) = ps.first() else {
        return Check::not_available("no point-symmetry estimate");
    };
    match e.sigma_px {
        Some(s) if s <= MAX_CHECK_SIGMA => {}
        s => {
            return Check::not_available(format!(
                "point symmetry too uncertain (σ {}) to check",
                s.map_or("unknown".into(), |s| format!("{s:.2} px"))
            ));
        }
    }
    let sigma = e.sigma_px.unwrap_or(UNKNOWN_SIGMA).max(MIN_SIGMA);
    let limit = symmetry_limit(sigma);
    let d = (chosen[0] - e.centre_px[0]).hypot(chosen[1] - e.centre_px[1]);
    Check {
        result: if d <= limit {
            CheckResult::Passed
        } else {
            CheckResult::Failed
        },
        detail: format!("{d:.2} px from point symmetry (limit {limit:.2} px)"),
    }
}

/// Spearman rank correlation.
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let rank = |v: &[f64]| {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&a, &b| v[a].total_cmp(&v[b]));
        let mut r = vec![0.0; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let mean = (i + j) as f64 / 2.0;
            for &k in &idx[i..=j] {
                r[k] = mean;
            }
            i = j + 1;
        }
        r
    };
    let (rx, ry) = (rank(x), rank(y));
    let n = x.len() as f64;
    let (mx, my) = (rx.iter().sum::<f64>() / n, ry.iter().sum::<f64>() / n);
    let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
    for (a, b) in rx.iter().zip(&ry) {
        sxy += (a - mx) * (b - my);
        sxx += (a - mx).powi(2);
        syy += (b - my).powi(2);
    }
    sxy / (sxx * syy).sqrt()
}

/// The Friedel check: the rank correlation of the strong-spot intensities of Friedel
/// pairs, `I(h)` against `I(−h)`, at the chosen indexing and with every index shifted
/// by ±1 along each axis (pairs `h + h' = −2d`). An indexing one reciprocal-lattice
/// row off pairs true Friedel mates at a shift, not at zero. The chosen indexing must
/// beat every shift by [`FRIEDEL_MARGIN`].
fn friedel_check(hkl: &[Option<[i32; 3]>], intensity: &[f64]) -> Check {
    use std::collections::HashMap;
    let mut sum: HashMap<[i32; 3], (f64, u32)> = HashMap::new();
    for (h, &i) in hkl.iter().zip(intensity) {
        if let Some(h) = h
            && i.is_finite()
            && i > 0.0
        {
            let e = sum.entry(*h).or_default();
            e.0 += i;
            e.1 += 1;
        }
    }
    let mean: HashMap<[i32; 3], f64> = sum
        .into_iter()
        .map(|(h, (s, n))| (h, s / f64::from(n)))
        .collect();
    let correlation = |d: [i32; 3]| -> Option<(f64, usize)> {
        let (mut x, mut y) = (Vec::new(), Vec::new());
        for (h, &a) in &mean {
            let mate = [-h[0] - 2 * d[0], -h[1] - 2 * d[1], -h[2] - 2 * d[2]];
            // Each pair once.
            if (h[0], h[1], h[2]) < (mate[0], mate[1], mate[2])
                && let Some(&b) = mean.get(&mate)
            {
                x.push(a);
                y.push(b);
            }
        }
        (x.len() >= MIN_FRIEDEL_PAIRS).then(|| (spearman(&x, &y), x.len()))
    };
    let Some((cc0, n0)) = correlation([0; 3]) else {
        return Check::not_available("too few Friedel pairs");
    };
    let mut worst: Option<(f64, [i32; 3])> = None;
    for axis in 0..3 {
        for sign in [-1, 1] {
            let mut d = [0; 3];
            d[axis] = sign;
            if let Some((cc, _)) = correlation(d)
                && worst.is_none_or(|w| cc > w.0)
            {
                worst = Some((cc, d));
            }
        }
    }
    match worst {
        None => Check::not_available(format!(
            "{n0} Friedel pairs, CC {cc0:.3}; too few pairs at every offset"
        )),
        Some((cc, d)) => Check {
            result: if cc0 >= cc + FRIEDEL_MARGIN {
                CheckResult::Passed
            } else {
                CheckResult::Failed
            },
            detail: format!("Friedel CC {cc0:.3} over {n0} pairs; best offset {d:?}: CC {cc:.3}"),
        },
    }
}

fn on_panel(c: [f64; 2], size: [usize; 2]) -> bool {
    (0..2).all(|i| (0.0..=size[i] as f64).contains(&c[i]))
}

/// The grid: centres within `max_shift` mm of the header at `spacing` mm, on the
/// detector, nearest the header first, excluding the header itself.
fn grid(
    header: [f64; 2],
    size: [usize; 2],
    pixel: [f64; 2],
    g: &crate::params::search_beam_position::Grid,
) -> Vec<[f64; 2]> {
    let n = (g.max_shift / g.spacing).floor() as i64;
    let mut points: Vec<(f64, [f64; 2])> = Vec::new();
    for j in -n..=n {
        for i in -n..=n {
            if i == 0 && j == 0 {
                continue;
            }
            let (dx, dy) = (i as f64 * g.spacing, j as f64 * g.spacing);
            let r = dx.hypot(dy);
            if r > g.max_shift {
                continue;
            }
            let c = [header[0] + dx / pixel[0], header[1] + dy / pixel[1]];
            if on_panel(c, size) {
                points.push((r, c));
            }
        }
    }
    points.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then(a.1[1].total_cmp(&b.1[1]))
            .then(a.1[0].total_cmp(&b.1[0]))
    });
    points.truncate(g.max_trials);
    points.into_iter().map(|(_, c)| c).collect()
}

/// The sources whose passing candidates refine to within `converged` px of `centre`.
fn converged(checked: &[Checked], centre: [f64; 2], tolerance: f64) -> Vec<Source> {
    let mut s: Vec<Source> = checked
        .iter()
        .filter(|c| c.record.passed)
        .filter(|c| {
            c.record
                .refined_px
                .is_some_and(|r| (r[0] - centre[0]).hypot(r[1] - centre[1]) <= tolerance)
        })
        .flat_map(|c| c.record.sources.iter().copied())
        .collect();
    s.sort();
    s.dedup();
    s
}

/// The outcome of one sweep: the report and the chosen models.
pub(super) struct SweepResult {
    pub report: SweepSearch,
    pub chosen: Option<ExperimentList>,
}

/// None triggers fallback. A missing check can never override a failed one.
fn header_decision(
    limits: bool,
    deg: f64,
    friedel: CheckResult,
    symmetry: CheckResult,
) -> Option<Confidence> {
    use CheckResult::*;
    match (limits, friedel, symmetry) {
        (false, _, _) | (_, Failed, _) | (_, _, Failed) => None,
        (_, Passed, _) | (_, _, Passed) => Some(Confidence::HeaderVerified),
        _ if deg.abs() < beam::MIN_ROTATION_SWEEP - 1e-6 => Some(Confidence::Unverified),
        _ => None,
    }
}

fn sauter_poon(
    list: &ExperimentList,
    k: usize,
    header: [f64; 2],
    spots: &Spots,
    rows: &[usize],
    limit: f64,
) -> Result<Vec<PhasePeak>, String> {
    let sweep = super::rotation_index::sweep_of(list, k)?;
    let pixel = sweep.panel.pixel_size;
    let samples = spread(rows.to_vec(), &spots.px, 10000);
    let peaks: Vec<_> = (0..2usize)
        .into_par_iter()
        .filter_map(|half| {
            let mm: Vec<_> = samples
                .iter()
                .skip(half)
                .step_by(2)
                .map(|&r| sweep.centroid_mm(spots.px[r], spots.var[r]).0)
                .collect();
            let p = quicken_index::fft1d::origin::search(&sweep, &mm, limit)?;
            Some(PhasePeak {
                centre_px: round2(std::array::from_fn(|i| header[i] + p.shift[i] / pixel[i])),
                score: round(p.score),
                directions: p.directions,
            })
        })
        .collect();
    info!("Sweep {k}: Sauter–Poon {peaks:?}");
    Ok(peaks)
}

/// A phase maximum can seed indexing even when it cannot verify the result.
/// Require reproducible, strong peaks before using it as independent evidence.
fn phase_support(peaks: &[PhasePeak], refined: [f64; 2], rmsd: Option<f64>, width: f64) -> bool {
    let [a, b] = peaks else { return false };
    let distance = |x: [f64; 2], y: [f64; 2]| (x[0] - y[0]).hypot(x[1] - y[1]);
    // The two halves can favour the same neighbouring lattice row. On narrow
    // sweeps such fits can have small xy residuals but disagree in rotation.
    let phi_limit = (width.abs() / 4.).min(0.025);
    rmsd.is_some_and(|r| r <= phi_limit)
        && distance(a.centre_px, b.centre_px) <= 3.0
        && peaks.iter().all(|p| {
            p.directions >= 5
                && p.score >= 0.75 * p.directions as f64
                && distance(p.centre_px, refined) <= 3.0
        })
}

/// Search sweep `k` of `list`.
pub(super) fn search_sweep(
    params: &Params,
    index_params: &phil_rs::Value,
    list: &ExperimentList,
    k: usize,
    spots: &Spots,
    existing: Option<(
        &Result<super::rotation_index::Indexed, String>,
        Instant,
        Option<f64>,
    )>,
) -> Result<SweepResult, String> {
    let e = &list.experiments[k];
    let det = list.detector(e).ok_or("missing detector")?;
    let panel = &det.panels[0];
    let (size, pixel) = (panel.image_size, panel.pixel_size);
    let header = centre_of(list, k)?;
    let t0 = Instant::now();
    let scan = list.scan(e).ok_or("missing scan")?;
    let sweep_deg = scan.num_images() as f64 * scan.oscillation_width();
    let all: Vec<usize> = (0..spots.px.len())
        .filter(|&r| spots.imageset[r] == k as i32 && spots.strong[r])
        .collect();
    if all.is_empty() {
        return Err(format!("sweep {k}: no strong spots"));
    }
    let intensity: Vec<_> = all.iter().map(|&r| spots.intensity[r]).collect();
    info!(
        "Sweep {k}: header centre ({:.2}, {:.2}) px, {} strong spots, {} per candidate",
        header[0],
        header[1],
        all.len(),
        all.len().min(params.max_spots)
    );

    let attempt;
    let (trial, started, cell_limit) = match existing {
        Some(pair) => pair,
        None => {
            let started = Instant::now();
            let boxes = spots
                .bbox
                .as_ref()
                .map(|b| all.iter().map(|&i| b[i]).collect());
            let mut limit = None;
            attempt = super::rotation_index::index_spots(
                index_params,
                super::rotation_index::single(list, k),
                all.clone(),
                &spots.px,
                &spots.var,
                boxes,
                &mut limit,
            );
            (&attempt, started, limit)
        }
    };
    let mut header_trial = trial_record(
        &Proposal {
            sources: vec![Source::Header],
            centre: header,
        },
        all.len(),
        trial,
        started,
    );
    header_trial.passed = header_trial.refined_px.is_some()
        && header_trial.indexed_fraction >= params.acceptance.min_indexed_fraction
        && header_trial
            .rmsd_px
            .is_some_and(|x| x <= params.acceptance.max_rmsd);
    let header_friedel = match trial {
        Ok(t) if header_trial.passed => friedel_check(&t.hkl, &intensity),
        _ => Check::not_available("header indexing outside limits"),
    };
    let mut ps = Vec::new();
    let mut ps_declined = None;
    // A high Friedel CC can coexist with a biased geometry (36GK r1_90).
    // Check large corrections against point symmetry even if the hkl look right.
    let moved_far = header_trial
        .refined_px
        .is_some_and(|c| (c[0] - header[0]).hypot(c[1] - header[1]) > symmetry_limit(MIN_SIGMA));
    let need_symmetry = header_decision(
        header_trial.passed,
        sweep_deg,
        header_friedel.result,
        CheckResult::NotAvailable,
    )
    .is_none()
        || (moved_far && sweep_deg.abs() >= beam::MIN_ROTATION_SWEEP - 1e-6);
    if need_symmetry && params.point_symmetry.peaks > 0 {
        // Point symmetry on all the sweep's spots.
        let mut cloud = SpotCloud::new(CLOUD_CAP);
        for &r in &all {
            let p = spots.px[r];
            cloud.add(p[2].max(0.0) as usize, &[(p[0] as f32, p[1] as f32)]);
        }
        let points: Vec<(f64, f64)> = all
            .iter()
            .map(|&r| (spots.px[r][0], spots.px[r][1]))
            .collect();

        match beam::spot_estimates_allowed(&cloud, (header[0], header[1]), Some(sweep_deg)) {
            Err(why) => {
                info!("Point symmetry: {why}");
                ps_declined = Some(why.to_string());
            }
            Ok(()) => {
                let window = params
                    .point_symmetry
                    .window
                    .unwrap_or(size[0].max(size[1]) as f64);
                let mask = panel_mask(list, k)?;
                debug!(
                    "mask read at {:.2} s: {} pixels masked",
                    t0.elapsed().as_secs_f64(),
                    mask.as_ref()
                        .map_or(0, |m| m.iter().filter(|&&v| !v).count())
                );
                let found = beam::point_symmetry_wide(
                    size[0],
                    size[1],
                    mask.as_deref(),
                    (header[0], header[1]),
                    &points,
                    &cloud,
                    window,
                    params.point_symmetry.peaks,
                );
                debug!("point symmetry at {:.2} s", t0.elapsed().as_secs_f64());
                if found.is_empty() {
                    ps_declined = Some("no point-symmetry maximum".into());
                }
                for f in found {
                    let c = [header[0] + f.dx, header[1] + f.dy];
                    let sigma = f
                        .sigma
                        .is_finite()
                        .then(|| round(beam::point_symmetry_sigma(f.sigma)));
                    info!(
                        "Point symmetry: ({:.2}, {:.2}) px (± {}), {} spots",
                        c[0],
                        c[1],
                        sigma.map_or("?".into(), |s| format!("{s:.2}")),
                        f.n
                    );
                    ps.push(PointSymmetryEstimate {
                        centre_px: round2(c),
                        sigma_px: sigma,
                        n: f.n,
                    });
                }
            }
        }
    }

    let unverified = header_trial.passed
        && header_friedel.result == CheckResult::NotAvailable
        && sweep_deg.abs() < beam::MIN_ROTATION_SWEEP - 1e-6;
    if let Some(refined) = header_trial.refined_px {
        let psc = point_symmetry_check(refined, &ps);
        if header_decision(
            header_trial.passed,
            sweep_deg,
            header_friedel.result,
            psc.result,
        ) == Some(Confidence::HeaderVerified)
        {
            return Ok(SweepResult {
                chosen: trial.as_ref().ok().map(|t| t.list.clone()),
                report: SweepSearch {
                    experiment: k,
                    header_px: round2(header),
                    spots: all.len(),
                    spots_indexed_per_candidate: 0,
                    point_symmetry: ps,
                    point_symmetry_declined: ps_declined,
                    header_trial,
                    header_friedel: header_friedel.clone(),
                    sauter_poon: vec![],
                    verified_by_sauter_poon: false,
                    candidates: vec![],
                    chosen: None,
                    centre_px: refined,
                    confidence: Confidence::HeaderVerified,
                    converged_sources: vec![Source::Header],
                    point_symmetry_check: psc,
                    friedel_check: header_friedel,
                },
            });
        }
    }
    // With a unit error the header can be many panels away. Its max_cell
    // can exclude every spot from FFT3D even at a corrected centre.
    let cell_limit = cell_limit.filter(|_| on_panel(header, size));
    // Resolve large shifts and known metadata errors before the local search.
    // A local maximum cannot replace an explicit point-symmetry or Friedel veto.
    enum Tier {
        Seeds(Vec<Proposal>),
        Phase(f64),
        Grid,
    }
    let phase_limit = cell_limit.filter(|_| params.sauter_poon);
    let rows = spread(all.clone(), &spots.px, params.max_spots);
    let mut tiers = Vec::new();
    let mut first = Vec::new();
    propose(&mut first, Source::Header, header);
    for e in &ps {
        propose(&mut first, Source::PointSymmetry, e.centre_px);
    }
    if !unverified {
        tiers.push(Tier::Seeds(first));
    }
    if params.header_variants && (!unverified || phase_limit.is_some()) {
        let mut t = Vec::new();
        for (err, c) in beam::header_variants(
            (header[0], header[1]),
            (size[0], size[1]),
            (pixel[0], pixel[1]),
        ) {
            propose(&mut t, header_source(err), [c.0, c.1]);
        }
        tiers.push(Tier::Seeds(t));
    }
    let mut peaks = Vec::new();
    if let Some(limit) = phase_limit {
        tiers.push(Tier::Phase(limit));
    }
    if params.grid.enable && !unverified {
        tiers.push(Tier::Grid);
    }
    let batch = rayon::current_num_threads().max(1);
    let mut checked: Vec<Checked> = Vec::new();
    let mut chosen = None;
    let mut passed_limits = false;
    for stage in tiers {
        let phase_stage = matches!(stage, Tier::Phase(_));
        let mut tier = Vec::new();
        match stage {
            Tier::Seeds(seeds) => tier = seeds,
            Tier::Phase(limit) => {
                peaks = sauter_poon(list, k, header, spots, &all, limit)?;
                for peak in &peaks {
                    if on_panel(peak.centre_px, size) {
                        propose(&mut tier, Source::SauterPoon, peak.centre_px);
                    }
                }
            }
            Tier::Grid => {
                if passed_limits {
                    break;
                }
                for c in grid(header, size, pixel, &params.grid) {
                    propose(&mut tier, Source::Grid, c);
                }
            }
        }
        // Drop proposals already checked (within 1 px), keeping their sources.
        let mut fresh = Vec::new();
        for p in tier {
            match checked.iter_mut().find(|c| {
                let s = c.record.start_px;
                (s[0] - p.centre[0]).hypot(s[1] - p.centre[1]) < MERGE_PX
            }) {
                Some(c) => {
                    for s in p.sources {
                        if !c.record.sources.contains(&s) {
                            c.record.sources.push(s);
                        }
                    }
                }
                None => fresh.push(p),
            }
        }
        let grid_tier = fresh.iter().all(|p| p.sources == [Source::Grid]);
        // The grid goes in batches, nearest first, stopping at the first batch with a
        // passing candidate; other tiers are checked whole.
        let size = if grid_tier { batch } else { fresh.len().max(1) };
        // A merged phase peak can corroborate an already checked candidate.
        let recheck = phase_stage && fresh.is_empty() && !peaks.is_empty();
        for chunk in fresh.chunks(size).chain(recheck.then_some(&[][..])) {
            let results: Vec<Checked> = chunk
                .par_iter()
                .map(|p| check(index_params, list, k, p, spots, &rows, cell_limit))
                .collect();
            for c in &results {
                let r = &c.record;
                match &r.error {
                    Some(e) => info!(
                        "Candidate ({:.2}, {:.2}) {:?}: not indexed ({e})",
                        r.start_px[0], r.start_px[1], r.sources
                    ),
                    None => info!(
                        "Candidate ({:.2}, {:.2}) {:?}: {:.1}% indexed, RMSD {:.3} px, refined to \
                         ({:.2}, {:.2}) ({:.1} s)",
                        r.start_px[0],
                        r.start_px[1],
                        r.sources,
                        100.0 * r.indexed_fraction,
                        r.rmsd_px.unwrap_or(f64::NAN),
                        r.refined_px.map_or(f64::NAN, |c| c[0]),
                        r.refined_px.map_or(f64::NAN, |c| c[1]),
                        r.seconds
                    ),
                }
            }
            checked.extend(results);
            // The best passing candidate that the independent checks do not refuse.
            let passing = accept(&mut checked, params);
            passed_limits = !passing.is_empty();
            for i in passing {
                checked[i].record.refused = None;
                let refined = checked[i].record.refined_px.expect("passed");
                let psc = point_symmetry_check(refined, &ps);
                let models = checked[i].list.as_ref().expect("passed");
                let hkl = super::rotation_index::assign_spots(
                    index_params,
                    models,
                    &all,
                    &spots.px,
                    &spots.var,
                )?;
                let fc = friedel_check(&hkl, &intensity);
                // Phase evidence supplements missing checks but never overrides a veto.
                let phase_ok = sweep_deg.abs() < beam::MIN_ROTATION_SWEEP - 1e-6
                    && phase_support(
                        &peaks,
                        refined,
                        checked[i].record.rmsd_phi_deg,
                        scan.oscillation_width(),
                    );
                if psc.failed() || fc.failed() || !(psc.passed() || fc.passed() || phase_ok) {
                    info!(
                        "Candidate refined to ({:.2}, {:.2}) refused: {}; {}",
                        refined[0], refined[1], psc.detail, fc.detail
                    );
                    let reason = if peaks.is_empty() {
                        ""
                    } else {
                        "; no sufficient Sauter–Poon support"
                    };
                    checked[i].record.refused =
                        Some(format!("{}; {}{reason}", psc.detail, fc.detail));
                    continue;
                }
                chosen = Some((i, fc));
                break;
            }
            if passed_limits {
                break;
            }
        }
        if chosen.is_some() || (passed_limits && phase_limit.is_none()) {
            break;
        }
    }

    let chosen_index = chosen.as_ref().map(|(i, _)| *i);
    let (centre, confidence, sources, psc, fc, models) = match chosen {
        Some((i, fc)) => {
            let refined = checked[i].record.refined_px.expect("passed");
            let sources = converged(&checked, refined, params.acceptance.converged);
            let mut families: Vec<u8> = sources.iter().map(|s| s.family()).collect();
            families.sort_unstable();
            families.dedup();
            let confidence = if families.len() >= 2 {
                Confidence::Agreed
            } else {
                Confidence::Single
            };
            (
                refined,
                confidence,
                sources,
                point_symmetry_check(refined, &ps),
                fc,
                checked[i].list.clone(),
            )
        }
        None if unverified => {
            warn!("Sweep {k}: retaining unverified header, insufficient independent evidence");
            (
                header,
                Confidence::Unverified,
                vec![Source::Header],
                Check::not_available("narrow sweep"),
                header_friedel.clone(),
                None,
            )
        }
        None => (
            header,
            Confidence::Failed,
            Vec::new(),
            Check::not_available("no candidate passed"),
            Check::not_available("no candidate passed"),
            None,
        ),
    };
    match confidence {
        Confidence::Failed => warn!(
            "Sweep {k}: no candidate centre passed; keeping the header ({:.2}, {:.2})",
            header[0], header[1]
        ),
        c => info!(
            "Sweep {k}: beam centre ({:.2}, {:.2}) px, {:.2} px from the header ({:?}, from \
             {sources:?}); {}; {}",
            centre[0],
            centre[1],
            (centre[0] - header[0]).hypot(centre[1] - header[1]),
            c,
            psc.detail,
            fc.detail
        ),
    }
    Ok(SweepResult {
        report: SweepSearch {
            experiment: k,
            header_px: round2(header),
            spots: all.len(),
            spots_indexed_per_candidate: rows.len(),
            point_symmetry: ps,
            point_symmetry_declined: ps_declined,
            header_trial,
            header_friedel,
            sauter_poon: peaks,
            verified_by_sauter_poon: chosen_index.is_some() && !psc.passed() && !fc.passed(),
            candidates: checked.iter().map(|c| c.record.clone()).collect(),
            chosen: chosen_index,
            centre_px: round2(centre),
            confidence,
            converged_sources: sources,
            point_symmetry_check: psc,
            friedel_check: fc,
        },
        chosen: models,
    })
}

fn header_source(e: beam::HeaderError) -> Source {
    use beam::HeaderError as H;
    match e {
        H::Swapped => Source::Swapped,
        H::MirroredFast => Source::MirroredFast,
        H::MirroredSlow => Source::MirroredSlow,
        H::MirroredBoth => Source::MirroredBoth,
        H::Midpoint => Source::Midpoint,
        H::PixelsAsMm => Source::PixelsAsMm,
        H::MmAsPixels => Source::MmAsPixels,
    }
}

/// The panel's static mask (`true` = usable): an NXmx file's pixel mask (Eiger module
/// gaps; the filewriter's `detectorSpecific/pixel_mask` if there is no NXmx one), the
/// detector's mask rectangles and the imageset's mask file. Only file
/// headers are read, never images. If the NXmx file cannot be opened the search goes
/// on without its pixel mask.
fn panel_mask(list: &ExperimentList, k: usize) -> Result<Option<Vec<bool>>, String> {
    let e = &list.experiments[k];
    let panel = &list.detector(e).ok_or("missing detector")?.panels[0];
    let size = (panel.image_size[0], panel.image_size[1]);
    let imageset = e.imageset.map(|i| &list.imagesets[i]);
    let format_mask = imageset.and_then(|set| {
        let path = Path::new(&set.template);
        if path.to_string_lossy().contains('#') {
            return None;
        }
        let read = |nx: dx2rs::format::nxmx::Nxmx| {
            let m = nx
                .static_mask()?
                .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)));
            match m {
                Some(m) => Ok(Some(m)),
                // Eiger filewriter files keep the gap mask here; the images mark the
                // gaps with overload values, which the search never sees.
                None => nx
                    .filewriter_pixel_mask()
                    .map(|m| m.filter(|m| m.len() == size.0 * size.1)),
            }
        };
        match dx2rs::format::nxmx::Nxmx::open(path).and_then(read) {
            Ok(m) => m,
            Err(err) => {
                warn!("{}: no pixel mask ({err})", path.display());
                None
            }
        }
    });
    let files: Vec<&Path> = imageset
        .and_then(|set| set.mask.as_deref())
        .map(Path::new)
        .into_iter()
        .collect();
    super::with_external_masks(panel.static_mask(format_mask)?, &files, size)
}

/// The output list: the input with each searched sweep's beam and detector replaced
/// by the chosen candidate's refined models (each sweep gets its own).
fn output_list(input: &ExperimentList, results: &[SweepResult]) -> ExperimentList {
    let mut out = input.clone();
    for r in results {
        let Some(chosen) = &r.chosen else {
            continue;
        };
        let k = r.report.experiment;
        out.beams.push(chosen.beams[0].clone());
        out.experiments[k].beam = Some(out.beams.len() - 1);
        out.detectors.push(chosen.detectors[0].clone());
        out.experiments[k].detector = Some(out.detectors.len() - 1);
    }
    // Drop models no experiment uses any more.
    let used_b: Vec<bool> = (0..out.beams.len())
        .map(|i| out.experiments.iter().any(|e| e.beam == Some(i)))
        .collect();
    let used_d: Vec<bool> = (0..out.detectors.len())
        .map(|i| out.experiments.iter().any(|e| e.detector == Some(i)))
        .collect();
    let remap = |used: &[bool]| {
        let mut m = vec![None; used.len()];
        let mut n = 0;
        for (i, &u) in used.iter().enumerate() {
            if u {
                m[i] = Some(n);
                n += 1;
            }
        }
        m
    };
    let (mb, md) = (remap(&used_b), remap(&used_d));
    let mut i = 0;
    out.beams.retain(|_| {
        i += 1;
        used_b[i - 1]
    });
    let mut i = 0;
    out.detectors.retain(|_| {
        i += 1;
        used_d[i - 1]
    });
    for e in &mut out.experiments {
        e.beam = e.beam.and_then(|b| mb[b]);
        e.detector = e.detector.and_then(|d| md[d]);
    }
    out
}

/// Check that the input is what the search supports: single-panel rotation sweeps.
fn unsupported(list: &ExperimentList) -> Option<String> {
    for (k, e) in list.experiments.iter().enumerate() {
        let Some(det) = list.detector(e) else {
            return Some(format!("experiment {k} without a detector"));
        };
        if det.panels.len() != 1 {
            return Some(format!(
                "experiment {k}: a {}-panel detector",
                det.panels.len()
            ));
        }
        if list.goniometer(e).is_none() || list.scan(e).is_none() {
            return Some(format!(
                "experiment {k} is not a rotation sweep (stills: use quicken screen's estimates)"
            ));
        }
        if list.scan(e).is_some_and(|s| s.oscillation_width() == 0.0) {
            return Some(format!("experiment {k} is a still sequence"));
        }
    }
    None
}

/// Search every sweep of `list` with `spots`; returns the output list and report.
pub(crate) fn search(
    params: &Params,
    list: &ExperimentList,
    strong: &Path,
) -> Result<(ExperimentList, SearchFile), String> {
    let started = Instant::now();
    if let Some(why) = unsupported(list) {
        return Err(format!(
            "Not implemented: search_beam_position does not support {why}"
        ));
    }
    let spots = read_spots(strong)?;
    debug!("spots read at {:.2} s", started.elapsed().as_secs_f64());
    let index_params = super::refinement::ROTATION_INDEX
        .resolve(&[], &[])
        .map_err(|e| e.to_string())?
        .value;
    let mut results = Vec::new();
    for k in 0..list.len() {
        results.push(search_sweep(params, &index_params, list, k, &spots, None)?);
    }
    let out = output_list(list, &results);
    let confidence = results
        .iter()
        .map(|r| r.report.confidence)
        .max()
        .unwrap_or(Confidence::Failed);
    let file = SearchFile {
        schema: SCHEMA_ID.into(),
        schema_version: SCHEMA_VERSION,
        quicken_version: crate::VERSION.into(),
        confidence,
        sweeps: results.into_iter().map(|r| r.report).collect(),
        seconds: round(started.elapsed().as_secs_f64()),
    };
    Ok((out, file))
}

pub fn run(params: &Params, inputs: &[PathBuf], workers: Option<usize>) -> CommandResult {
    let (ep, rp) = super::index::inputs_of(inputs)
        .map_err(|_| "search_beam_position needs one .expt and one .refl file".to_string())?;
    let list = dx2rs::serialize::read(ep).map_err(|e| format!("{}: {e}", ep.display()))?;
    let mut builder = rayon::ThreadPoolBuilder::new();
    if let Some(n) = workers {
        builder = builder.num_threads(n);
    }
    let pool = builder.build().map_err(|e| e.to_string())?;
    let (mut out, file) = pool.install(|| search(params, &list, rp))?;
    info!(
        "Beam centre search: {:?} ({:.1} s)",
        file.confidence, file.seconds
    );
    if let Some(path) = &params.output.experiments {
        dx2rs::serialize::write(
            &mut out,
            Path::new(path),
            "quicken.search_beam_position",
            crate::VERSION,
        )
        .map_err(|e| format!("{path}: {e}"))?;
        info!("Saved experiments to {path}");
    }
    if let Some(path) = &params.output.json {
        let text = serde_json::to_string_pretty(&file).map_err(|e| e.to_string())?;
        std::fs::write(path, text + "\n").map_err(|e| format!("{path}: {e}"))?;
        info!("Saved the search report to {path}");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_phase_peaks_require_consistency_and_small_rotation_residuals() {
        let mut peaks = [
            PhasePeak {
                centre_px: [50., 50.],
                score: 9.,
                directions: 10,
            },
            PhasePeak {
                centre_px: [51., 50.],
                score: 8.,
                directions: 10,
            },
        ];
        let centre = [50.5, 50.];
        assert!(phase_support(&peaks, centre, Some(0.013), 0.1));
        assert!(!phase_support(&peaks, centre, Some(0.047), 0.1));
        assert!(!phase_support(&peaks, centre, Some(0.047), 1.0));
        assert!(!phase_support(&peaks, centre, Some(0.013), 0.04));
        assert!(!phase_support(&peaks[..1], centre, Some(0.013), 0.1));
        peaks[0].score = 3.;
        assert!(!phase_support(&peaks, centre, Some(0.013), 0.1));
        peaks[0].score = 9.;
        peaks[0].centre_px = [60., 50.];
        assert!(!phase_support(&peaks, centre, Some(0.013), 0.1));
    }

    #[test]
    fn unit_error_places_header_outside_panel() {
        let size = [4150, 4371];
        assert!(!on_panel([27914.32, 28266.72], size));
        assert!(on_panel([2093.57, 2120.], size));
    }

    #[test]
    fn header_requires_independent_evidence() {
        use CheckResult::*;
        let verified = Some(Confidence::HeaderVerified);
        assert_eq!(header_decision(true, 90., Passed, Failed), None);
        assert!(symmetry_limit(MIN_SIGMA) < 1.758);
        assert_eq!(header_decision(false, 90., Passed, Passed), None);
        assert_eq!(header_decision(true, 10., Failed, NotAvailable), None);
        assert_eq!(
            header_decision(true, 10., NotAvailable, NotAvailable),
            Some(Confidence::Unverified)
        );
        assert_eq!(
            header_decision(true, 20. - 1e-10, NotAvailable, NotAvailable),
            None
        );
        assert_eq!(header_decision(true, 90., Passed, NotAvailable), verified);
        assert_eq!(header_decision(true, 90., NotAvailable, Passed), verified);
        assert_eq!(header_decision(true, 90., Failed, Passed), None);
        assert!(Confidence::Unverified > Confidence::Single);
        assert!(Confidence::Failed > Confidence::Unverified);
    }

    #[test]
    fn friedel_check_finds_an_offset_indexing() {
        // Intensities that obey Friedel's law and vary with h.
        let mut hkl = Vec::new();
        let mut i = Vec::new();
        let value = |h: [i32; 3]| {
            let x = (h[0] * 7 + h[1] * 13 + h[2] * 3).rem_euclid(17) as f64;
            let y = (h[0] * h[0] + 2 * h[1] * h[1] + 3 * h[2] * h[2]) as f64;
            1.0 + x * x + 0.01 * y
        };
        for a in -6..=6 {
            for b in -6..=6 {
                for c in -3..=3 {
                    let h = [a, b, c];
                    // Friedel: I(h) = I(−h) by symmetric construction.
                    let v = value(h).min(value([-a, -b, -c]));
                    hkl.push(Some(h));
                    i.push(v);
                }
            }
        }
        assert_eq!(friedel_check(&hkl, &i).result, CheckResult::Passed);
        // The same spots indexed one row off along k.
        let shifted: Vec<Option<[i32; 3]>> = hkl
            .iter()
            .map(|h| h.map(|h| [h[0], h[1] + 1, h[2]]))
            .collect();
        let c = friedel_check(&shifted, &i);
        assert_eq!(c.result, CheckResult::Failed, "{}", c.detail);
    }

    /// M19 packet 5's gate (docs/quicken-beam-search-plan.md §5): on real indexings the
    /// Friedel check passes the reference and refuses every one-row offset. Run with
    /// `QUICKEN_FRIEDEL_REFL` a `:`-separated list of DIALS `indexed.refl` files:
    /// `cargo test --release friedel_check_on_real -- --ignored --nocapture`.
    #[test]
    #[ignore = "needs indexed.refl files in QUICKEN_FRIEDEL_REFL"]
    fn friedel_check_on_real_indexings() {
        let files = std::env::var("QUICKEN_FRIEDEL_REFL").expect("QUICKEN_FRIEDEL_REFL");
        for file in files.split(':') {
            let table = refl::read_deferring(Path::new(file), |n| n == "shoebox")
                .unwrap()
                .0;
            let Some(Column::MillerIndex(hkl)) = table.get("miller_index") else {
                panic!("{file}: no miller_index");
            };
            let Some(Column::Int(id)) = table.get("id") else {
                panic!("{file}: no id");
            };
            let Some(Column::Double(intensity)) = table.get("intensity.sum.value") else {
                panic!("{file}: no intensity.sum.value");
            };
            let Some(Column::Vec3Double(px)) = table.get("xyzobs.px.value") else {
                panic!("{file}: no xyzobs.px.value");
            };
            let experiments = id.iter().copied().max().unwrap_or(-1) + 1;
            for e in 0..experiments {
                let rows: Vec<usize> = (0..id.len()).filter(|&r| id[r] == e).collect();
                let rows = spread(rows, px, 20_000);
                let i: Vec<f64> = rows.iter().map(|&r| intensity[r]).collect();
                let h: Vec<Option<[i32; 3]>> = rows.iter().map(|&r| Some(hkl[r])).collect();
                let c = friedel_check(&h, &i);
                eprintln!("{file} experiment {e}: reference {}", c.detail);
                assert_eq!(c.result, CheckResult::Passed, "{file} {e}");
                for axis in 0..3 {
                    for sign in [-1, 1] {
                        let shifted: Vec<Option<[i32; 3]>> = h
                            .iter()
                            .map(|x| {
                                x.map(|mut x| {
                                    x[axis] += sign;
                                    x
                                })
                            })
                            .collect();
                        let c = friedel_check(&shifted, &i);
                        eprintln!("  shift {sign:+} on axis {axis}: {}", c.detail);
                        assert_eq!(c.result, CheckResult::Failed, "{file} {e} {axis} {sign}");
                    }
                }
            }
        }
    }

    #[test]
    fn grid_is_nearest_first_and_on_the_detector() {
        let g = crate::params::search_beam_position::Grid {
            enable: true,
            max_shift: 3.0,
            spacing: 1.0,
            max_trials: 1000,
        };
        let pts = grid([5.0, 5.0], [100, 100], [0.1, 0.1], &g);
        let d: Vec<f64> = pts.iter().map(|c| (c[0] - 5.0).hypot(c[1] - 5.0)).collect();
        assert!(d.windows(2).all(|w| w[0] <= w[1]));
        assert!(pts.iter().all(|c| c[0] >= 0.0 && c[1] >= 0.0));
        assert!((d[0] - 10.0).abs() < 1e-9);
    }

    #[test]
    fn proposals_merge_within_a_pixel() {
        let mut l = Vec::new();
        propose(&mut l, Source::Header, [10.0, 10.0]);
        propose(&mut l, Source::PointSymmetry, [10.5, 10.2]);
        propose(&mut l, Source::Grid, [12.0, 10.0]);
        assert_eq!(l.len(), 2);
        assert_eq!(l[0].sources, [Source::Header, Source::PointSymmetry]);
    }
}
