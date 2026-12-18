//! Native rotation integration of scan-varying sweeps: two streamed passes
//! (reference profiles, then summation and profile fitting), DIALS'
//! corrections and the `integrated.refl` / `integrated.expt` output.
use super::{Images, RAY_BYTES, Ray, Started, Sweep, read_at, stream_sweep};
use dx2rs::ExperimentList;
use dx2rs::image::Source;
use quicken_index::linalg::{V3, angle, cross, dot, mat_vec, norm, normalize};
use quicken_integrate::rotation_box::BoxGeometry;
use quicken_integrate::rotation_pixels::{Counts, Measurement};
use quicken_integrate::rotation_reference::{
    Fit, Kabsch, Profiles, Sampler, Spec, fit_reflection, reference_profile,
};
use quicken_integrate::shoebox::{Centroid, Summed, mean_background};
use quicken_reflection::table::{Column, ReflectionTable};
use std::collections::HashMap;

/// DIALS reflection flags set by rotation integration.
mod flag {
    pub const PREDICTED: u64 = 1 << 0;
    pub const REFERENCE_SPOT: u64 = 1 << 6;
    pub const INTEGRATED_SUM: u64 = 1 << 8;
    pub const INTEGRATED_PRF: u64 = 1 << 9;
    pub const OVERLOADED: u64 = 1 << 10;
    pub const FOREGROUND_INCLUDES_BAD_PIXELS: u64 = 1 << 14;
    pub const BACKGROUND_INCLUDES_BAD_PIXELS: u64 = 1 << 15;
    pub const FAILED_DURING_BACKGROUND_MODELLING: u64 = 1 << 18;
    pub const FAILED_DURING_SUMMATION: u64 = 1 << 19;
    pub const FAILED_DURING_PROFILE_FITTING: u64 = 1 << 20;
}

/// DIALS' `filter.min_zeta`: reflections nearer the spindle are not integrated.
const MIN_ZETA: f64 = 0.05;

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

/// One integrated reflection, before rows are put in prediction order.
struct Row {
    index: u32,
    ray: Ray,
    geometry: BoxGeometry,
    flags: u64,
    counts: Counts,
    sum: Summed,
    background_mean: f64,
    centroid: Centroid,
    fit: Option<Fit>,
}

/// DIALS pass 2 for one measured box: flags, summation and the profile
/// fit. None for reflections DIALS drops as unintegrated.
fn finish_row(
    key: &Started,
    m: Measurement,
    inherited: u64,
    fit: impl FnOnce(&Measurement) -> Option<Fit>,
) -> Option<Row> {
    let dont_integrate = m.dont_integrate || key.geometry.zeta.abs() < MIN_ZETA;
    let summed = m.sum.success && !dont_integrate;
    let fit = if dont_integrate { None } else { fit(&m) };
    if !summed && fit.is_none() {
        return None;
    }
    let mut flags = flag::PREDICTED | inherited;
    flags |= if summed {
        flag::INTEGRATED_SUM
    } else {
        flag::FAILED_DURING_SUMMATION
    };
    flags |= if fit.is_some() {
        flag::INTEGRATED_PRF
    } else {
        flag::FAILED_DURING_PROFILE_FITTING
    };
    if m.overloaded {
        flags |= flag::OVERLOADED;
    }
    if m.counts.invalid_foreground > 0 {
        flags |= flag::FOREGROUND_INCLUDES_BAD_PIXELS;
    }
    if m.counts.invalid_background > 0 {
        flags |= flag::BACKGROUND_INCLUDES_BAD_PIXELS;
    }
    if !m.background_ok {
        flags |= flag::FAILED_DURING_BACKGROUND_MODELLING;
    }
    Some(Row {
        index: key.index,
        ray: key.ray,
        geometry: key.geometry,
        flags,
        counts: m.counts,
        sum: m.sum,
        background_mean: mean_background(&m.pixels),
        centroid: m.centroid,
        fit,
    })
}

/// The columns of `integrated.refl`, in DIALS' layout.
#[derive(Default)]
struct Columns {
    background_mean: Vec<f64>,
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
    qe: Vec<f64>,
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
            ("qe", Column::Double(self.qe)),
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
    counts: &[i64],
    threads: usize,
    plane_bytes: usize,
) -> Result<(), String> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let mut columns = Columns::default();
    let mut out = list.clone();
    let mut offset = 0u64;
    let mut ordinal = 0u64;
    for (id, (sweep, &count)) in sweeps.iter().zip(counts).enumerate() {
        let count = u64::try_from(count).map_err(|_| "static sweeps need the DIALS backend")?;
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
        };
        let spec = Spec {
            sigma_b: trailer.sigma_b,
            sigma_m: trailer.sigma_m,
            n_sigma: 4.5,
            first_frame: model.frames[0],
            first_angle: sweep.start,
            oscillation: sweep.width,
        };
        let sampler = Sampler::new(sweep.panel.image_size, model.frames, sweep.degrees())?;
        let kabsch = |ray: &Ray| Kabsch::new(model.axis, model.beam, ray.s1, ray.xyz_mm[2]);
        let is_reference = |i: u32| {
            trailer
                .flags
                .get(&i)
                .is_some_and(|f| f & flag::REFERENCE_SPOT != 0)
        };

        // Pass 1: model the reference profiles from the reference boxes only.
        let clock = std::time::Instant::now();
        let mut profiles = Profiles::new(sampler.len());
        let mut modelled = 0usize;
        let mut failure = None;
        stream_sweep(
            model,
            spool,
            offset,
            count,
            &images,
            plane_bytes,
            &pool,
            is_reference,
            |key, m| {
                reference_profile(
                    &spec,
                    &sweep.panel,
                    &kabsch(&key.ray),
                    key.geometry.partiality,
                    &m,
                )
                .and_then(|spot| {
                    spot.map(|spot| {
                        let targets = sampler
                            .targets(key.ray.xyz_px)
                            .ok_or("reference outside the scan or image")?;
                        Ok((targets, spot))
                    })
                    .transpose()
                })
            },
            |_, spot| match spot {
                Ok(Some((targets, spot))) => {
                    profiles.add(&targets, &spot);
                    modelled += 1;
                }
                Ok(None) => {}
                Err(e) => {
                    failure.get_or_insert(e);
                }
            },
        )?;
        if let Some(e) = failure {
            return Err(format!("reference profile modelling failed: {e}"));
        }
        profiles.finalize()?;
        tracing::info!(
            "Sweep {id}: modelled {} profiles from {modelled} reference spots in {:.1?}",
            profiles.data.iter().flatten().count(),
            clock.elapsed()
        );

        // Pass 2: measure, sum and fit every reflection.
        let clock = std::time::Instant::now();
        let mut rows = Vec::new();
        let peak = stream_sweep(
            model,
            spool,
            offset,
            count,
            &images,
            plane_bytes,
            &pool,
            |_| true,
            |key, m| {
                let inherited = trailer.flags.get(&key.index).copied().unwrap_or(0);
                finish_row(key, m, inherited, |m| {
                    fit_reflection(
                        &spec,
                        &sweep.panel,
                        &kabsch(&key.ray),
                        &sampler,
                        &profiles,
                        key.ray.xyz_px,
                        m,
                    )
                })
            },
            |_, row| rows.extend(row),
        )?;
        rows.sort_unstable_by_key(|r| r.index);
        let summed = rows
            .iter()
            .filter(|r| r.flags & flag::INTEGRATED_SUM != 0)
            .count();
        let fitted = rows.iter().filter(|r| r.fit.is_some()).count();
        tracing::info!(
            "Sweep {id}: integrated {} of {count} reflections ({summed} sum, {fitted} prf) in {:.1?}, peak {peak} shoebox bytes",
            rows.len(),
            clock.elapsed()
        );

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
        let pixel = sweep.panel.pixel_size;
        let osc = sweep.width;
        for r in rows {
            let c = &mut columns;
            c.background_mean.push(r.background_mean);
            c.background_sum[0].push(r.sum.background);
            c.background_sum[1].push(r.sum.background_variance);
            c.bbox.push(r.geometry.bbox);
            c.d.push(1. / norm(mat_vec(&corrections.a, r.ray.hkl.map(f64::from))));
            c.entering.push(r.ray.entering);
            c.flags.push(r.flags);
            c.id.push(id as i32);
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
            c.lp.push(corrections.lp(r.ray.s1));
            c.qe.push(corrections.qe(r.ray.s1));
            c.miller_index.push(r.ray.hkl);
            let n = r.counts;
            for (col, v) in c.num_pixels.iter_mut().zip([
                n.valid,
                n.foreground,
                n.background,
                n.background_used,
            ]) {
                col.push(v as i32);
            }
            c.partial_id.push(ordinal + u64::from(r.index));
            c.partiality.push(r.geometry.partiality);
            c.s1.push(r.ray.s1);
            c.xyzcal_mm.push(r.ray.xyz_mm);
            c.xyzcal_px.push(r.ray.xyz_px);
            let [x, y, z] = r.centroid.px;
            let mm = sweep.panel.px_to_mm([x, y]);
            let phi = sweep.start + (z - model.frames[0] as f64) * osc;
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
    let n = columns.id.len();
    if n == 0 {
        return Err("no integrated reflections".into());
    }
    let identifiers = list
        .experiments
        .iter()
        .map(|e| e.identifier.clone())
        .collect();
    let table = columns.into_table(identifiers)?;
    let refl = std::path::Path::new("integrated.refl");
    let expt = std::path::Path::new("integrated.expt");
    let partial =
        |p: &std::path::Path| std::path::PathBuf::from(format!("{}.partial", p.display()));
    quicken_reflection::refl::write(&partial(refl), &[table]).map_err(|e| e.to_string())?;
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
