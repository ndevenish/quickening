//! Native rotation integration of scan-varying sweeps: the schedule
//! (`rotation_schedule.rs`) per sweep, then DIALS' corrections and the
//! `integrated.refl` / `integrated.expt` output.
use super::report::{self, Report};
use super::schedule::{self, Context, flag, integrated};
use super::{Images, RAY_BYTES, Ray, Sweep, read_at};
use dx2rs::ExperimentList;
use dx2rs::image::Source;
use quicken_index::linalg::{V3, angle, cross, dot, mat_vec, norm, normalize};
use quicken_integrate::rotation_reference::{Fit, Sampler, Spec};
use quicken_integrate::shoebox::RotationBackground;
use quicken_reflection::table::{Column, ReflectionTable};
use std::collections::HashMap;

/// One sweep's profile widths and reference flags, as spool() appends
/// them after the rays.
struct Trailer {
    sigma_b: f64,
    sigma_m: f64,
    flags: HashMap<u32, u64>,
    /// Spool offset of the next sweep.
    end: u64,
}

fn read_trailer(file: &std::fs::File, offset: u64, count: u64) -> Result<Trailer, String> {
    let at = offset + count * RAY_BYTES as u64;
    let mut head = [0u8; 32];
    read_at(file, &mut head, at)?;
    let word = |i: usize| <[u8; 8]>::try_from(&head[8 * i..8 * i + 8]).unwrap();
    let n = u64::from_le_bytes(word(2));
    let mut raw = vec![0u8; usize::try_from(n * 16).map_err(|e| e.to_string())?];
    read_at(file, &mut raw, at + 32)?;
    let flags = raw
        .as_chunks::<16>()
        .0
        .iter()
        .map(|pair| {
            let index = u64::from_le_bytes(pair[..8].try_into().unwrap());
            let f = u64::from_le_bytes(pair[8..].try_into().unwrap());
            (index as u32, f)
        })
        .collect();
    Ok(Trailer {
        sigma_b: f64::from_le_bytes(word(0)),
        sigma_m: f64::from_le_bytes(word(1)),
        flags,
        end: at + 32 + n * 16,
    })
}

/// The smallest and largest d*² over a sweep's spooled predictions.
fn d_star_sq_range(
    spool: &std::fs::File,
    offset: u64,
    count: u64,
    a: &quicken_index::linalg::M3,
) -> Result<[f64; 2], String> {
    let mut range = [f64::INFINITY, 0f64];
    let mut buf = vec![0u8; 8192 * RAY_BYTES];
    for base in (0..count).step_by(8192) {
        let n = (count - base).min(8192) as usize;
        let raw = &mut buf[..n * RAY_BYTES];
        read_at(spool, raw, offset + base * RAY_BYTES as u64)?;
        for ray in raw.as_chunks::<RAY_BYTES>().0 {
            let q = quicken_index::linalg::norm_sq(mat_vec(a, Ray::parse(ray).hkl.map(f64::from)));
            range = [range[0].min(q), range[1].max(q)];
        }
    }
    Ok(range)
}

/// The columns of `integrated.refl`, in DIALS' layout.
#[derive(Default)]
struct Columns {
    background_mean: Vec<f64>,
    /// `background.mse` and `background.dispersion`, written by `simple` only.
    background_simple: Option<[Vec<f64>; 2]>,
    background_sum: [Vec<f64>; 2],
    bbox: Vec<[i32; 6]>,
    d: Vec<f64>,
    entering: Vec<bool>,
    flags: Vec<u64>,
    id: Vec<i32>,
    prf: [Vec<f64>; 2],
    sum: [Vec<f64>; 2],
    lp: Vec<f64>,
    miller_index: Vec<[i32; 3]>,
    num_pixels: [Vec<i32>; 4],
    partial_id: Vec<u64>,
    partiality: Vec<f64>,
    correlation: Vec<f64>,
    /// Written only if the last experiment's first panel has μ > 0, as in
    /// DIALS' `compute_corrections`, whose test reads its loop variable after the loop.
    qe: Option<Vec<f64>>,
    s1: Vec<V3>,
    xyzcal_mm: Vec<V3>,
    xyzcal_px: Vec<V3>,
    xyzobs_mm: [Vec<V3>; 2],
    xyzobs_px: [Vec<V3>; 2],
    zeta: Vec<f64>,
}

impl Columns {
    fn into_table(self, identifiers: Vec<String>) -> Result<ReflectionTable, String> {
        let n = self.id.len();
        let mut t = ReflectionTable::new();
        t.identifiers = identifiers
            .into_iter()
            .enumerate()
            .map(|(i, id)| (i as u64, id))
            .collect();
        let [bsv, bsvar] = self.background_sum;
        let [prf, prf_var] = self.prf;
        let [sum, sum_var] = self.sum;
        let [valid, foreground, background, used] = self.num_pixels;
        let [mm, mm_var] = self.xyzobs_mm;
        let [px, px_var] = self.xyzobs_px;
        if let Some(qe) = self.qe {
            t.insert("qe", Column::Double(qe))?;
        }
        if let Some([mse, dispersion]) = self.background_simple {
            t.insert("background.dispersion", Column::Double(dispersion))?;
            t.insert("background.mse", Column::Double(mse))?;
        }
        for (name, column) in [
            ("background.mean", Column::Double(self.background_mean)),
            ("background.sum.value", Column::Double(bsv)),
            ("background.sum.variance", Column::Double(bsvar)),
            ("bbox", Column::Int6(self.bbox)),
            ("d", Column::Double(self.d)),
            ("entering", Column::Bool(self.entering)),
            ("flags", Column::SizeT(self.flags)),
            ("imageset_id", Column::Int(self.id.clone())),
            ("id", Column::Int(self.id)),
            ("intensity.prf.value", Column::Double(prf)),
            ("intensity.prf.variance", Column::Double(prf_var)),
            ("intensity.sum.value", Column::Double(sum)),
            ("intensity.sum.variance", Column::Double(sum_var)),
            ("lp", Column::Double(self.lp)),
            ("miller_index", Column::MillerIndex(self.miller_index)),
            ("num_pixels.background", Column::Int(background)),
            ("num_pixels.background_used", Column::Int(used)),
            ("num_pixels.foreground", Column::Int(foreground)),
            ("num_pixels.valid", Column::Int(valid)),
            ("panel", Column::SizeT(vec![0; n])),
            ("partial_id", Column::SizeT(self.partial_id)),
            ("partiality", Column::Double(self.partiality)),
            ("profile.correlation", Column::Double(self.correlation)),
            ("s1", Column::Vec3Double(self.s1)),
            ("xyzcal.mm", Column::Vec3Double(self.xyzcal_mm)),
            ("xyzcal.px", Column::Vec3Double(self.xyzcal_px)),
            ("xyzobs.mm.value", Column::Vec3Double(mm)),
            ("xyzobs.mm.variance", Column::Vec3Double(mm_var)),
            ("xyzobs.px.value", Column::Vec3Double(px)),
            ("xyzobs.px.variance", Column::Vec3Double(px_var)),
            ("zeta", Column::Double(self.zeta)),
        ] {
            t.insert(name, column)?;
        }
        Ok(t)
    }
}

/// Integrated rows per table appended to `integrated.refl`.
const ROWS_PER_APPEND: usize = 8192;

/// What turning a row into output columns needs from its sweep.
struct RowOutput<'a> {
    id: usize,
    sweep: &'a Sweep<'a>,
    corrections: &'a Corrections,
    first_frame: i32,
    ordinal: u64,
    background: RotationBackground,
    write_qe: bool,
}

impl RowOutput<'_> {
    fn d(&self, r: &schedule::Row) -> f64 {
        1. / norm(mat_vec(&self.corrections.a, r.ray.hkl.map(f64::from)))
    }

    fn push(&self, c: &mut Columns, r: &schedule::Row, d: f64) {
        c.background_mean.push(r.background.mean);
        if self.background == RotationBackground::Simple {
            let [mse, dispersion] = c.background_simple.get_or_insert_default();
            mse.push(r.background.mse);
            dispersion.push(r.background.dispersion);
        }
        c.background_sum[0].push(r.sum.background);
        c.background_sum[1].push(r.sum.background_variance);
        c.bbox.push(r.geometry.bbox);
        c.d.push(d);
        c.entering.push(r.ray.entering);
        c.flags.push(r.flags);
        c.id.push(self.id as i32);
        let fit = r.fit.unwrap_or(Fit {
            intensity: 0.,
            variance: -1.,
            correlation: 0.,
        });
        c.prf[0].push(fit.intensity);
        c.prf[1].push(fit.variance);
        c.correlation.push(fit.correlation);
        c.sum[0].push(r.sum.intensity);
        c.sum[1].push(r.sum.variance);
        c.lp.push(self.corrections.lp(r.ray.s1));
        if self.write_qe {
            c.qe.get_or_insert_default()
                .push(self.corrections.qe(r.ray.s1));
        }
        c.miller_index.push(r.ray.hkl);
        let n = r.counts;
        for (col, v) in
            c.num_pixels
                .iter_mut()
                .zip([n.valid, n.foreground, n.background, n.background_used])
        {
            col.push(v as i32);
        }
        c.partial_id.push(self.ordinal + u64::from(r.index));
        c.partiality.push(r.geometry.partiality);
        c.s1.push(r.ray.s1);
        c.xyzcal_mm.push(r.ray.xyz_mm);
        c.xyzcal_px.push(r.ray.xyz_px);
        let (pixel, osc) = (self.sweep.panel.pixel_size, self.sweep.width);
        let [x, y, z] = r.centroid.px;
        let mm = self.sweep.panel.px_to_mm([x, y]);
        let phi = self.sweep.start + (z - self.first_frame as f64) * osc;
        let [vx, vy, vz] = r.centroid.variance;
        c.xyzobs_mm[0].push([mm[0], mm[1], phi]);
        c.xyzobs_mm[1].push([
            vx * pixel[0] * pixel[0],
            vy * pixel[1] * pixel[1],
            vz * osc * osc,
        ]);
        c.xyzobs_px[0].push(r.centroid.px);
        c.xyzobs_px[1].push(r.centroid.variance);
        c.zeta.push(r.geometry.zeta);
    }
}

/// Per-sweep constants for the corrections and centroid conversion.
struct Corrections {
    s0: V3,
    axis: V3,
    polarization_normal: V3,
    polarization_fraction: f64,
    mu: f64,
    thickness: f64,
    normal: V3,
    a: quicken_index::linalg::M3,
}

impl Corrections {
    /// DIALS `lp_correction`: Lorentz over polarisation.
    fn lp(&self, s1: V3) -> f64 {
        let (s0, pn, pf) = (
            self.s0,
            self.polarization_normal,
            self.polarization_fraction,
        );
        let (s1l, s0l) = (norm(s1), norm(s0));
        let lorentz = dot(s1, cross(self.axis, s0)).abs() / (s0l * s1l);
        let p1 = dot(pn, s1) / s1l;
        let p2 = (1.0 - 2.0 * pf) * (1.0 - p1 * p1);
        let p3 = dot(s1, s0) / (s1l * s0l);
        let p4 = pf * (1.0 + p3 * p3);
        lorentz / (p2 + p4)
    }

    /// DIALS `qe_correction`.
    fn qe(&self, s1: V3) -> f64 {
        let c = angle(self.normal, s1).cos().abs();
        1.0 - (-self.mu * (self.thickness / c)).exp()
    }
}

/// Integrate every sweep natively and write the outputs. All sweeps must
/// be scan-varying, so their rays and reference flags are in the spool.
pub(super) fn run(
    list: &ExperimentList,
    sweeps: &[Sweep<'_>],
    spool: &std::fs::File,
    counts: &[u64],
    needs: &[super::Need],
    threads: usize,
    limit: u64,
) -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    // Strips run where the limit binds, through output writing.
    let _trim = needs
        .iter()
        .any(|n| n.strips.is_some())
        .then(super::Trimmer::start);
    let background = super::background_algorithm(list);
    let write_qe = list
        .experiments
        .last()
        .and_then(|e| list.detector(e))
        .is_some_and(|d| d.panels[0].mu > 0.0);
    tracing::info!(
        "Background: {}",
        match background {
            RotationBackground::Glm => "glm (counting detector)",
            RotationBackground::Simple => "simple (constant3d, no outlier rejection)",
        }
    );
    let mut results = Vec::new();
    let mut n = 0;
    let mut out = list.clone();
    let mut offset = 0u64;
    let mut ordinal = 0u64;
    for (id, (sweep, &count)) in sweeps.iter().zip(counts).enumerate() {
        let trailer = read_trailer(spool, offset, count)?;
        let e = &list.experiments[id];
        let det = list.detector(e).ok_or("missing detector")?;
        let panel = &det.panels[0];
        let beam = list.beam(e).ok_or("missing beam")?;
        let (source, mask) =
            Source::open(list, e.imageset.ok_or("missing imageset")?).map_err(|e| e.to_string())?;
        let source = source.boxed();
        let mask = panel.static_mask(mask).map_err(|e| e.to_string())?;
        let model = sweep.box_geometry(trailer.sigma_b, trailer.sigma_m);
        let [w, h] = panel.image_size;
        let images = Images {
            source: source.as_ref(),
            mask: mask.as_deref(),
            trusted: panel.trusted_range,
            correction: panel.pixel_correction(),
            size: (w, h),
            first: model.frames[0],
            background,
        };
        let spec = Spec {
            sigma_b: trailer.sigma_b,
            sigma_m: trailer.sigma_m,
            n_sigma: 4.5,
            first_frame: model.frames[0],
            first_angle: sweep.start,
            oscillation: sweep.width,
        };
        let cx = Context {
            spec,
            model,
            sampler: Sampler::new(sweep.panel.image_size, model.frames, sweep.degrees())?,
        };
        let need = &needs[id];
        let ledger = usize::try_from(limit.saturating_sub(need.outside)).unwrap_or(usize::MAX);
        let clock = std::time::Instant::now();
        let outcome = schedule::integrate(
            &cx,
            spool,
            offset,
            count,
            &images,
            &trailer.flags,
            ledger,
            &pool,
            need.policy,
            &need.deferred,
            need.strips.as_ref(),
        )?;
        let mut rows = outcome.rows;
        rows.sort_unstable_by_key(|r| r.index);
        let (len, summed, fitted) = if let Some(disk) = &outcome.disk {
            (disk.len, disk.summed, disk.fitted)
        } else {
            (
                rows.iter().filter(|r| integrated(r.flags)).count(),
                rows.iter()
                    .filter(|r| r.flags & flag::INTEGRATED_SUM != 0)
                    .count(),
                rows.iter()
                    .filter(|r| r.flags & flag::INTEGRATED_PRF != 0)
                    .count(),
            )
        };
        n += len;
        tracing::info!(
            "Sweep {id}: {} profiles from {} reference spots; integrated {} of {count} reflections ({summed} sum, {fitted} prf) in {:.1?}",
            outcome.profiles.iter().filter(|p| p.0).count(),
            outcome.modelled,
            len,
            clock.elapsed()
        );

        report::log_profiles(id, &cx.sampler, &outcome.profiles);
        let corrections = Corrections {
            s0: beam.s0(),
            axis: model.axis,
            polarization_normal: beam.polarization_normal,
            polarization_fraction: beam.polarization_fraction,
            mu: panel.mu,
            thickness: panel.thickness,
            normal: normalize(cross(sweep.panel.fast, sweep.panel.slow)),
            a: sweep.crystal.basis.a_matrix(),
        };
        rows.shrink_to_fit();
        let scan = sweep.scan.image_range;
        let report = Report::new(
            id,
            d_star_sq_range(spool, offset, count, &corrections.a)?,
            [scan[0] - 1, scan[1]],
        );
        results.push((
            rows,
            outcome.disk,
            corrections,
            model,
            ordinal,
            offset,
            report,
        ));
        out.profiles.push(serde_json::json!({
            "__id__": "gaussian_rs",
            "n_sigma": 3.0,
            "sigma_b": trailer.sigma_b.to_degrees(),
            "sigma_m": trailer.sigma_m.to_degrees(),
        }));
        out.experiments[id].profile = Some(out.profiles.len() - 1);
        ordinal += count;
        offset = trailer.end;
    }

    if n == 0 {
        return Err("no integrated reflections".into());
    }
    let identifiers: Vec<String> = list
        .experiments
        .iter()
        .map(|e| e.identifier.clone())
        .collect();

    let refl = std::path::Path::new("integrated.refl");
    let expt = std::path::Path::new("integrated.expt");
    let partial =
        |p: &std::path::Path| std::path::PathBuf::from(format!("{}.partial", p.display()));
    let ids = identifiers
        .iter()
        .enumerate()
        .map(|(i, id)| (i as u64, id.clone()))
        .collect();
    // The writer compresses columns in parallel: keep it on the sized pool.
    pool.install(|| -> Result<(), String> {
        let mut writer = quicken_reflection::refl::TableWriter::create(&partial(refl), n, &ids)
            .map_err(|e| e.to_string())?;
        let mut columns = Columns::default();
        for (id, (rows, disk, corrections, model, ordinal, offset, mut report)) in
            results.into_iter().enumerate()
        {
            let out = RowOutput {
                id,
                sweep: &sweeps[id],
                corrections: &corrections,
                first_frame: model.frames[0],
                ordinal,
                background,
                write_qe,
            };
            if let Some(disk) = disk {
                disk.replay(
                    spool,
                    offset,
                    model,
                    |r: schedule::Row| -> Result<(), String> {
                        let d = out.d(&r);
                        report.add(&r, d);
                        if integrated(r.flags) {
                            out.push(&mut columns, &r, d);
                            if columns.id.len() == ROWS_PER_APPEND {
                                writer
                                    .append(
                                        &std::mem::take(&mut columns)
                                            .into_table(identifiers.clone())?,
                                    )
                                    .map_err(|e| e.to_string())?;
                            }
                        }
                        Ok(())
                    },
                )?;
            } else {
                // The report sums in row order; the columns are built in parallel
                // tables of ROWS_PER_APPEND rows, appended in order.
                for r in &rows {
                    report.add(r, out.d(r));
                }
                if !columns.id.is_empty() {
                    writer
                        .append(&std::mem::take(&mut columns).into_table(identifiers.clone())?)
                        .map_err(|e| e.to_string())?;
                }
                let kept: Vec<&schedule::Row> =
                    rows.iter().filter(|r| integrated(r.flags)).collect();
                for group in kept.chunks(ROWS_PER_APPEND * 64) {
                    use rayon::prelude::*;
                    let tables = group
                        .par_chunks(ROWS_PER_APPEND)
                        .map(|chunk| {
                            let mut c = Columns::default();
                            for r in chunk {
                                out.push(&mut c, r, out.d(r));
                            }
                            c.into_table(identifiers.clone())
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    for t in &tables {
                        writer.append(t).map_err(|e| e.to_string())?;
                    }
                }
            }
            report.log();
        }
        if !columns.id.is_empty() {
            writer
                .append(&columns.into_table(identifiers)?)
                .map_err(|e| e.to_string())?;
        }
        writer.finish().map_err(|e| e.to_string())?;
        Ok(())
    })?;

    dx2rs::serialize::history::append_with_flags(
        &mut out.history,
        "quicken.integrate",
        crate::VERSION,
        &["integrated"],
    );
    let file = std::fs::File::create(partial(expt)).map_err(|e| e.to_string())?;
    dx2rs::serialize::to_writer(&out, std::io::BufWriter::new(file)).map_err(|e| e.to_string())?;
    std::fs::rename(partial(refl), refl).map_err(|e| e.to_string())?;
    std::fs::rename(partial(expt), expt).map_err(|e| e.to_string())?;
    tracing::info!(
        "Saved {n} reflections to integrated.refl and the experiments to integrated.expt"
    );
    Ok(())
}
