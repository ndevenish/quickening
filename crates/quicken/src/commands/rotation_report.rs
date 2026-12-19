//! DIALS' integration summary tables (`algorithms/integration/report.py`):
//! the profile model, and per image, per resolution and overall statistics
//! over every predicted reflection, integrated or not.
use super::schedule::{Row, flag, integrated};

/// DIALS' `FULL_PARTIALITY`.
const FULL_PARTIALITY: f64 = 0.9973002039367398;
const RESOLUTION_BINS: usize = 20;

/// Sums for one bin. Counts cover every prediction; the means cover the
/// rows DIALS selects for each: integrated, summed or fitted.
#[derive(Default, Clone)]
struct Bin {
    full: usize,
    partial: usize,
    overloaded: usize,
    summed: usize,
    fitted: usize,
    integrated: usize,
    invalid_background: usize,
    invalid_foreground: usize,
    failed_background: usize,
    failed_summation: usize,
    failed_fitting: usize,
    background: f64,
    ios_sum: f64,
    ios_prf: f64,
    cc_prf: f64,
    rmsd_xy: f64,
}

/// I/σ, or zero without a positive variance (`flex_ios`).
fn ios(value: f64, variance: f64) -> f64 {
    if variance > 0. {
        value / variance.sqrt()
    } else {
        0.
    }
}

fn mean(sum: f64, n: usize) -> f64 {
    if n > 0 { sum / n as f64 } else { 0. }
}

impl Bin {
    fn add(&mut self, r: &Row) {
        let f = r.flags;
        let has = |bit: u64| usize::from(f & bit != 0);
        if r.geometry.partiality >= FULL_PARTIALITY {
            self.full += 1;
        } else {
            self.partial += 1;
        }
        self.overloaded += has(flag::OVERLOADED);
        self.invalid_background += has(flag::BACKGROUND_INCLUDES_BAD_PIXELS);
        self.invalid_foreground += has(flag::FOREGROUND_INCLUDES_BAD_PIXELS);
        self.failed_background += has(flag::FAILED_DURING_BACKGROUND_MODELLING);
        self.failed_summation += has(flag::FAILED_DURING_SUMMATION);
        self.failed_fitting += has(flag::FAILED_DURING_PROFILE_FITTING);
        if integrated(f) {
            self.integrated += 1;
            self.background += r.background.mean;
        }
        if f & flag::INTEGRATED_SUM != 0 {
            self.summed += 1;
            self.ios_sum += ios(r.sum.intensity, r.sum.variance);
            let [x, y, _] = r.ray.xyz_px;
            let [ox, oy, _] = r.centroid.px;
            self.rmsd_xy += ((x - ox).powi(2) + (y - oy).powi(2)).sqrt();
        }
        if let Some(fit) = r.fit.filter(|_| f & flag::INTEGRATED_PRF != 0) {
            self.fitted += 1;
            self.ios_prf += ios(fit.intensity, fit.variance);
            self.cc_prf += fit.correlation;
        }
    }

    fn background(&self) -> f64 {
        mean(self.background, self.integrated)
    }
    fn ios_sum(&self) -> f64 {
        mean(self.ios_sum, self.summed)
    }
    fn ios_prf(&self) -> f64 {
        mean(self.ios_prf, self.fitted)
    }
    fn cc_prf(&self) -> f64 {
        mean(self.cc_prf, self.fitted)
    }
    fn rmsd_xy(&self) -> f64 {
        mean(self.rmsd_xy, self.summed)
    }

    fn row(&self, id: usize, label: String) -> Vec<String> {
        let mut row = vec![id.to_string(), label];
        row.extend(
            [
                self.full,
                self.partial,
                self.overloaded,
                0,
                self.summed,
                self.fitted,
            ]
            .map(|n| n.to_string()),
        );
        row.extend(
            [
                self.background(),
                self.ios_sum(),
                self.ios_prf(),
                self.cc_prf(),
                self.rmsd_xy(),
            ]
            .map(|v| format!("{v:.2}")),
        );
        row
    }
}

/// The index of the last edge at or below `x`, or 0 (`Binner::indexer`).
fn bin(edges: &[f64], x: f64) -> usize {
    edges.partition_point(|&e| e <= x).saturating_sub(1)
}

/// cctbx `d_star_sq_as_d`.
fn d_from_d_star_sq(q: f64) -> f64 {
    if q == 0. { -1. } else { 1. / q.sqrt() }
}

/// Ascending d edges of cctbx's equal-volume binning over the predicted
/// indices' d*² range, as DIALS' `resolution_bins`.
fn resolution_edges(min_q: f64, max_q: f64) -> Vec<f64> {
    let d_min = d_from_d_star_sq(max_q);
    let d_max = if min_q != 0. && min_q != max_q {
        1. / min_q.sqrt()
    } else {
        0.
    };
    let mut q_min = if d_max != 0. {
        1. / (d_max * d_max)
    } else {
        0.
    };
    let mut q_max = 1. / (d_min * d_min);
    let span = q_max - q_min;
    q_max += span * 1e-6;
    q_min -= span * 1e-6;
    q_min = q_min.max(0.);
    let volume = |r: f64| 4. / 3. * std::f64::consts::PI * r * r * r;
    let low = volume(q_min.sqrt());
    let per_bin = (volume(q_max.sqrt()) - low) / RESOLUTION_BINS as f64;
    let mut limits = vec![q_min];
    for i in 1..RESOLUTION_BINS {
        let v = (low + i as f64 * per_bin) * 3. / (4. * std::f64::consts::PI);
        limits.push(v.powf(2. / 3.));
    }
    limits.push(q_max);
    limits.into_iter().rev().map(d_from_d_star_sq).collect()
}

/// Bytes the report keeps per reflection: the Spearman pairs and bins.
pub(super) const BYTES_PER_ROW: u64 = 17;

/// Statistics for one experiment, filled row by row in output order.
pub(super) struct Report {
    id: usize,
    resolution: Vec<f64>,
    images: Vec<f64>,
    by_resolution: Vec<Bin>,
    by_image: Vec<Bin>,
    overall: Bin,
    /// Summed and fitted intensities of rows with both, and their bins.
    pairs: Vec<[f64; 2]>,
    pair_bins: Vec<u8>,
}

impl Report {
    /// `d_star_sq` holds the smallest and largest d*² over every
    /// prediction; `array_range` is the scan's zero-based image range.
    pub fn new(id: usize, d_star_sq: [f64; 2], array_range: [i64; 2]) -> Self {
        let resolution = resolution_edges(d_star_sq[0], d_star_sq[1]);
        let images: Vec<f64> = (array_range[0]..=array_range[1])
            .map(|i| i as f64)
            .collect();
        Self {
            id,
            by_resolution: vec![Bin::default(); resolution.len()],
            by_image: vec![Bin::default(); images.len()],
            resolution,
            images,
            overall: Bin::default(),
            pairs: Vec::new(),
            pair_bins: Vec::new(),
        }
    }

    pub fn add(&mut self, r: &Row, d: f64) {
        let b = bin(&self.resolution, d);
        self.by_resolution[b].add(r);
        self.by_image[bin(&self.images, r.ray.xyz_px[2])].add(r);
        self.overall.add(r);
        if r.flags & flag::INTEGRATED_SUM != 0
            && r.flags & flag::INTEGRATED_PRF != 0
            && let Some(fit) = r.fit
        {
            self.pairs.push([r.sum.intensity, fit.intensity]);
            self.pair_bins.push(b as u8);
        }
    }

    /// Log the tables DIALS prints after integrating this experiment.
    pub fn log(&self) {
        let headers = [
            "ID",
            "",
            "# full",
            "# part",
            "# over",
            "# ice",
            "# sum",
            "# prf",
            "Ibg",
            "I/sigI\n (sum)",
            "I/sigI\n (prf)",
            "CC prf",
            "RMSD XY",
        ];
        let mut h = headers;
        h[1] = "Image";
        let rows = (0..self.images.len() - 1)
            .map(|i| self.by_image[i].row(self.id, format!("{}", self.images[i] as i64 + 1)))
            .collect();
        log_table("Summary vs image number", &h, rows);
        h[1] = "d min";
        let rows = (0..self.resolution.len() - 1)
            .map(|i| self.by_resolution[i].row(self.id, format!("{:.2}", self.resolution[i])))
            .collect();
        log_table("Summary vs resolution", &h, rows);

        let n = RESOLUTION_BINS;
        let (low, high) = (&self.by_resolution[n - 1], &self.by_resolution[0]);
        let e = &self.resolution;
        let columns = [
            (&self.overall, e[0], e[n], None),
            (low, e[n - 1], e[n], Some(n - 1)),
            (high, e[0], e[1], Some(0)),
        ];
        let correlations = columns.map(|(_, _, _, b)| {
            let (x, y): (Vec<f64>, Vec<f64>) = self
                .pairs
                .iter()
                .zip(&self.pair_bins)
                .filter(|(_, bin)| b.is_none_or(|b| **bin as usize == b))
                .map(|(p, _)| (p[0], p[1]))
                .unzip();
            (pearson(&x, &y), spearman(&x, &y))
        });
        let count = |name: &str, f: fn(&Bin) -> usize| {
            let mut row = vec![name.to_string()];
            row.extend(columns.iter().map(|c| f(c.0).to_string()));
            row
        };
        let value = |name: &str, v: [f64; 3]| {
            let mut row = vec![name.to_string()];
            row.extend(v.iter().map(|v| format!("{v:.2}")));
            row
        };
        let each = |f: fn(&Bin) -> f64| columns.map(|c| f(c.0));
        let rows = vec![
            value("dmin", columns.map(|c| c.1)),
            value("dmax", columns.map(|c| c.2)),
            count("number fully recorded", |b| b.full),
            count("number partially recorded", |b| b.partial),
            count("number with invalid background pixels", |b| {
                b.invalid_background
            }),
            count("number with invalid foreground pixels", |b| {
                b.invalid_foreground
            }),
            count("number with overloaded pixels", |b| b.overloaded),
            count("number in powder rings", |_| 0),
            count("number processed with summation", |b| b.summed),
            count("number processed with profile fitting", |b| b.fitted),
            count("number failed in background modelling", |b| {
                b.failed_background
            }),
            count("number failed in summation", |b| b.failed_summation),
            count("number failed in profile fitting", |b| b.failed_fitting),
            value("ibg", each(Bin::background)),
            value("i/sigi (summation)", each(Bin::ios_sum)),
            value("i/sigi (profile fitting)", each(Bin::ios_prf)),
            value("cc prf", each(Bin::cc_prf)),
            value("cc_pearson sum/prf", correlations.map(|c| c.0)),
            value("cc_spearman sum/prf", correlations.map(|c| c.1)),
        ];
        log_table(
            &format!("Summary for experiment {}", self.id),
            &["Item", "Overall", "Low", "High"],
            rows,
        );
    }
}

/// Log DIALS' profile model summary for one experiment.
pub(super) fn log_profiles(
    id: usize,
    sampler: &quicken_integrate::rotation_reference::Sampler,
    profiles: &[(bool, usize)],
) {
    let rows = profiles
        .iter()
        .enumerate()
        .map(|(j, &(created, n))| {
            let [x, y, z] = sampler.coord(j);
            vec![
                id.to_string(),
                j.to_string(),
                if created { "True" } else { "False" }.into(),
                format!("{x:.2}"),
                format!("{y:.2}"),
                format!("{z:.2}"),
                n.to_string(),
            ]
        })
        .collect();
    log_table(
        "Summary of profile model",
        &[
            "ID",
            "Profile",
            "Created",
            "X (px)",
            "Y (px)",
            "Z (im)",
            "# reflections",
        ],
        rows,
    );
}

/// DIALS `pearson_correlation_coefficient`, or 0 where it would fail.
fn pearson(x: &[f64], y: &[f64]) -> f64 {
    if x.is_empty() {
        return 0.;
    }
    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let (mut sx, mut sy, mut sxy) = (0., 0., 0.);
    for (a, b) in x.iter().zip(y) {
        let (dx, dy) = (a - mx, b - my);
        sx += dx * dx;
        sy += dy * dy;
        sxy += dx * dy;
    }
    if sx > 0. && sy > 0. {
        sxy / (sx.sqrt() * sy.sqrt())
    } else {
        0.
    }
}

/// Ranks from 1 with ties averaged (DIALS `rank`).
fn rank(data: &[f64]) -> Vec<f64> {
    use rayon::prelude::*;
    // Sort (total-order key, index) pairs: the order of a stable sort by
    // `total_cmp`, since the index breaks every tie.
    let key = |x: f64| {
        let b = x.to_bits() as i64;
        b ^ (((b >> 63) as u64) >> 1) as i64
    };
    let mut pairs: Vec<(i64, usize)> = data.iter().map(|&x| key(x)).zip(0..).collect();
    pairs.par_sort_unstable();
    let index: Vec<usize> = pairs.into_iter().map(|(_, i)| i).collect();
    let mut result = vec![0.; data.len()];
    let mut i = 0;
    while i < index.len() {
        let mut j = i + 1;
        let mut value = i as f64 + 1.;
        while j < index.len() && data[index[j]] <= data[index[i]] {
            value += j as f64 + 1.;
            j += 1;
        }
        value /= (j - i) as f64;
        for &k in &index[i..j] {
            result[k] = value;
        }
        i = j;
    }
    result
}

/// DIALS `spearman_correlation_coefficient`, or 0 where it would fail.
fn spearman(x: &[f64], y: &[f64]) -> f64 {
    let n = x.len() as f64;
    let den = n * (n * n - 1.);
    if den <= 0. {
        return 0.;
    }
    let (rx, ry) = rayon::join(|| rank(x), || rank(y));
    let num: f64 = rx.iter().zip(&ry).map(|(a, b)| (a - b) * (a - b)).sum();
    1. - 6. * num / den
}

/// Log a table in the psql layout DIALS prints. Numeric columns are right
/// aligned; headers may span two lines.
fn log_table(title: &str, headers: &[&str], rows: Vec<Vec<String>>) {
    let lines: Vec<Vec<&str>> = headers.iter().map(|h| h.split('\n').collect()).collect();
    let depth = lines.iter().map(Vec::len).max().unwrap_or(1);
    let numeric: Vec<bool> = (0..headers.len())
        .map(|c| rows.iter().all(|r| r[c].parse::<f64>().is_ok()))
        .collect();
    let width: Vec<usize> = (0..headers.len())
        .map(|c| {
            rows.iter()
                .map(|r| r[c].len())
                .chain(lines[c].iter().map(|l| l.len()))
                .max()
                .unwrap_or(0)
        })
        .collect();
    let cell = |c: usize, text: &str| {
        if numeric[c] {
            format!(" {text:>w$} ", w = width[c])
        } else {
            format!(" {text:<w$} ", w = width[c])
        }
    };
    let rule = |edge: char, join: char| {
        let parts: Vec<String> = width.iter().map(|w| "-".repeat(w + 2)).collect();
        format!("{edge}{}{edge}", parts.join(&join.to_string()))
    };
    let mut out = vec![String::new(), format!(" {title}"), rule('+', '+')];
    for k in 0..depth {
        let cells: Vec<String> = (0..headers.len())
            .map(|c| cell(c, lines[c].get(k).copied().unwrap_or("")))
            .collect();
        out.push(format!("|{}|", cells.join("|")));
    }
    out.push(rule('|', '+'));
    for r in &rows {
        let cells: Vec<String> = r.iter().enumerate().map(|(c, t)| cell(c, t)).collect();
        out.push(format!("|{}|", cells.join("|")));
    }
    out.push(rule('+', '+'));
    for line in out {
        tracing::info!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranks_average_ties_and_correlations_match_dials() {
        assert_eq!(rank(&[3., 1., 3., 2.]), [3.5, 1., 3.5, 2.]);
        let x = [1., 2., 3., 4., 5.];
        assert!((spearman(&x, &[5., 6., 7., 8., 7.]) - 0.825).abs() < 1e-12);
        assert!((pearson(&x, &[2., 4., 6., 8., 10.]) - 1.).abs() < 1e-12);
        assert_eq!(pearson(&[1., 1.], &[2., 3.]), 0.);
        assert_eq!(spearman(&[1.], &[1.]), 0.);
    }

    #[test]
    fn bins_take_the_last_edge_at_or_below() {
        let edges = [1., 2., 3.];
        assert_eq!(
            [0.5, 1., 1.5, 2., 3., 9.].map(|x| bin(&edges, x)),
            [0, 0, 0, 1, 2, 2]
        );
    }

    #[test]
    fn resolution_edges_have_equal_volume() {
        let (lo, hi) = (1. / 100f64.powi(2), 1. / 1.2f64.powi(2));
        let e = resolution_edges(lo, hi);
        assert_eq!(e.len(), RESOLUTION_BINS + 1);
        assert!(e.windows(2).all(|w| w[0] < w[1]));
        assert!(e[0] < 1.2 && e[0] > 1.2 * (1. - 1e-5));
        let r3 = |d: f64| d.powi(-3);
        let first = r3(e[0]) - r3(e[1]);
        let last = r3(e[RESOLUTION_BINS - 1]) - r3(e[RESOLUTION_BINS]);
        assert!((first / last - 1.).abs() < 1e-9);
    }
}
