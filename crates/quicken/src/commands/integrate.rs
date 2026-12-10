//! `quicken integrate`: integrate indexed stills with the ellipsoid model, as
//! `dials.ssx_integrate` does for xia2.ssx (docs/integration.md, M13).
//!
//! Each crystal is integrated on its own; crystals on the same image share one read of
//! it. Output is DIALS': `integrated_N.{expt,refl}` for each batch of
//! `output.batch_size` input crystals, the experiments keeping the input's still
//! sequence shape with refined crystals and an `ellipsoid` profile.

use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};

use dx2rs::image::{ImageBuf, ImageSource, NexusImageSource, RawChunk, ValueMap};
use dx2rs::{ExperimentKind, ExperimentList};
use quicken_index::crystal::Crystal;
use quicken_index::known::KnownSymmetry;
use quicken_index::linalg::M3;
use quicken_index::symmetry::SpaceGroup;
use quicken_integrate::geometry::{PanelModel, Setup};
use quicken_integrate::integrator::{self, Integrated, Strong, Symmetry};
use quicken_integrate::model::{Kind, Mosaicity};
use quicken_integrate::shoebox::{BackgroundModel, PanelImage};
use quicken_reflection::refl;
use quicken_reflection::table::{Column, ReflectionTable};
use rayon::prelude::*;
use tracing::{debug, info, warn};

use super::CommandResult;
use crate::params::integrate::{BackgroundAlgorithm, FixedMode, Params};
use phil_rs::Auto;

/// The experiments and, unless `optional_refl` allows leaving it out, the reflections.
fn inputs_of(inputs: &[PathBuf], optional_refl: bool) -> Result<(&Path, Option<&Path>), String> {
    let ext = |p: &PathBuf, e: &str| p.extension().is_some_and(|x| x.eq_ignore_ascii_case(e));
    let expts: Vec<_> = inputs.iter().filter(|p| ext(p, "expt")).collect();
    let refls: Vec<_> = inputs.iter().filter(|p| ext(p, "refl")).collect();
    match (&expts[..], &refls[..]) {
        ([e], [r]) if inputs.len() == 2 => Ok((e, Some(r))),
        ([e], []) if inputs.len() == 1 && optional_refl => Ok((e, None)),
        _ if optional_refl => Err("integrate needs one .expt and at most one .refl file".into()),
        _ => Err("integrate needs one .expt and one .refl file".into()),
    }
}

/// Mean covariance of ellipsoid profiles (`sigma`, `n_obs` as DIALS writes them) as one
/// model of `kind`, with the median `n_obs`.
fn mean_profile(
    kind: Kind,
    profiles: impl IntoIterator<Item = (M3, usize)>,
) -> Result<Mosaicity, String> {
    let mut sum = [[0.0; 3]; 3];
    let mut n_obs = Vec::new();
    for (sigma, n) in profiles {
        for i in 0..3 {
            for j in 0..3 {
                sum[i][j] += sigma[i][j];
            }
        }
        n_obs.push(n);
    }
    if n_obs.is_empty() {
        return Err("no ellipsoid profiles to average for the fixed profile".into());
    }
    let mean = sum.map(|row| row.map(|v| v / n_obs.len() as f64));
    n_obs.sort_unstable();
    Mosaicity::from_sigma(kind, &mean, n_obs[n_obs.len() / 2].max(1))
        .ok_or_else(|| "the mean profile covariance is not positive definite".into())
}

/// The ellipsoid profiles in an experiment list file.
fn profiles_in(path: &Path) -> Result<Vec<(M3, usize)>, String> {
    let list = dx2rs::serialize::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let out: Vec<_> = list
        .profiles
        .iter()
        .filter_map(|p| {
            let sigma: M3 = serde_json::from_value(p.get("sigma")?.clone()).ok()?;
            let n = p.get("n_obs").and_then(|v| v.as_u64()).unwrap_or(1) as usize;
            Some((sigma, n))
        })
        .collect();
    if out.is_empty() {
        return Err(format!("{}: no ellipsoid profiles", path.display()));
    }
    Ok(out)
}

fn integrator_params(p: &Params) -> Result<integrator::Params, String> {
    if p.algorithm != "ellipsoid" {
        return Err(format!(
            "algorithm={}: quicken implements the ellipsoid algorithm only",
            p.algorithm
        ));
    }
    let e = &p.profile.ellipsoid;
    let model = match e.rlp_mosaicity.model.as_str() {
        "simple1" => Kind::Simple1,
        "simple6" => Kind::Simple6,
        other => {
            return Err(format!(
                "profile.ellipsoid.rlp_mosaicity.model={other}: quicken implements simple1 \
                 and simple6"
            ));
        }
    };
    let r = &e.refinement;
    Ok(integrator::Params {
        background: BackgroundModel::Glm,
        model,
        n_macro_cycles: r.n_macro_cycles,
        n_cycles: r.n_cycles,
        min_n_reflections: r.min_n_reflections,
        max_iter: r.max_iter,
        ll_tolerance: r.LL_tolerance,
        mosaicity_max_limit: r.mosaicity_max_limit,
        max_cell_volume_change_fraction: r.max_cell_volume_change_fraction,
        max_separation: r.max_separation,
        outlier_probability: r.outlier_probability,
        fail_on_bad_index: e.indexing.fail_on_bad_index,
        d_min: p.prediction.d_min,
        prediction_probability: e.prediction.probability,
        fixed_orientation_min_n: e
            .fixed
            .refine_orientation
            .then_some(e.fixed.min_n_reflections),
    })
}

/// The beam and detector of experiment `e`.
fn setup_of(list: &ExperimentList, e: &dx2rs::Experiment) -> Result<Setup, String> {
    let beam = list.beam(e).ok_or("an experiment has no beam")?;
    let det = list.detector(e).ok_or("an experiment has no detector")?;
    let geom = super::index::detector_geometry(det, beam.s0())?;
    Ok(Setup {
        s0: beam.s0(),
        polarization_normal: beam.polarization_normal,
        polarization_fraction: beam.polarization_fraction,
        panels: geom
            .panels
            .into_iter()
            .zip(&det.panels)
            .map(|(g, p)| PanelModel {
                geom: g,
                trusted_range: p.trusted_range,
                mu: p.mu,
                thickness: p.thickness,
            })
            .collect(),
    })
}

/// A crystal's `A` matrix, space group and refinement constraints.
fn crystal_of(
    c: &serde_json::Value,
    cache: &mut HashMap<String, std::sync::Arc<Symmetry>>,
) -> Result<(M3, std::sync::Arc<Symmetry>), String> {
    let v = |k: &str| -> Result<[f64; 3], String> {
        let a = c
            .get(k)
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("crystal has no {k}"))?;
        let f = |i: usize| a.get(i).and_then(|x| x.as_f64()).ok_or(format!("bad {k}"));
        Ok([f(0)?, f(1)?, f(2)?])
    };
    let crystal = Crystal::new(v("real_space_a")?, v("real_space_b")?, v("real_space_c")?);
    let hall = c
        .get("space_group_hall_symbol")
        .and_then(|x| x.as_str())
        .unwrap_or(" P 1")
        .to_string();
    let sym = match cache.get(&hall) {
        Some(s) => s.clone(),
        None => {
            let group = SpaceGroup::from_name(&format!("hall:{}", hall.trim()))?;
            let ks = KnownSymmetry::new(None, group.clone())?;
            let s = std::sync::Arc::new(Symmetry {
                group,
                metric_basis: ks.metric_basis().to_vec(),
            });
            cache.insert(hall, s.clone());
            s
        }
    };
    Ok((crystal.a_matrix(), sym))
}

/// One crystal to integrate.
struct Job {
    expt: usize,
    /// (imageset, frame index in the file).
    image: (usize, usize),
    a: M3,
    sym: std::sync::Arc<Symmetry>,
    setup: std::sync::Arc<Setup>,
    correction: (f64, f64),
    background: BackgroundModel,
    spots: Vec<Strong>,
}

fn background_model(algorithm: BackgroundAlgorithm, panel: &dx2rs::Panel) -> BackgroundModel {
    match algorithm {
        BackgroundAlgorithm::Simple => BackgroundModel::Simple,
        BackgroundAlgorithm::Glm => BackgroundModel::Glm,
        BackgroundAlgorithm::Auto if panel.gain == 1.0 && panel.kind.contains("PAD") => {
            BackgroundModel::Glm
        }
        BackgroundAlgorithm::Auto => BackgroundModel::Simple,
    }
}

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let profile = std::env::var_os("QUICKEN_INTEGRATE_PROFILE").is_some();
    let started = profile.then(std::time::Instant::now);
    let ip = integrator_params(params)?;
    let fixed = &params.profile.ellipsoid.fixed;
    if fixed.mode == FixedMode::Always && fixed.profile.is_none() {
        return Err("profile.ellipsoid.fixed.mode=always needs fixed.profile".into());
    }
    let (expt_path, refl_path) = inputs_of(inputs, fixed.mode != FixedMode::Off)?;
    let list =
        dx2rs::serialize::read(expt_path).map_err(|e| format!("{}: {e}", expt_path.display()))?;
    if list
        .experiments
        .iter()
        .any(|e| list.kind(e) == ExperimentKind::Rotation)
    {
        return Err("integrate handles still sequences only".into());
    }
    let mut spots_of: Vec<Vec<Strong>> = vec![Vec::new(); list.len()];
    if let Some(refl_path) = refl_path {
        read_spots(refl_path, &mut spots_of)?;
    }
    let mut sym_cache = HashMap::new();
    let mut setups: HashMap<(Option<usize>, Option<usize>), std::sync::Arc<Setup>> = HashMap::new();
    let mut jobs = Vec::new();
    for (i, e) in list.experiments.iter().enumerate() {
        let Some(c) = e.crystal.and_then(|c| list.crystals.get(c)) else {
            continue;
        };
        if spots_of[i].is_empty() && fixed.mode == FixedMode::Off {
            continue;
        }
        let (a, sym) = crystal_of(c, &mut sym_cache)?;
        let setup = match setups.get(&(e.beam, e.detector)) {
            Some(s) => s.clone(),
            None => {
                let s = std::sync::Arc::new(setup_of(&list, e)?);
                setups.insert((e.beam, e.detector), s.clone());
                s
            }
        };
        let spots = std::mem::take(&mut spots_of[i]);
        let panel = list
            .detector(e)
            .expect("detector checked in setup")
            .panel(0);
        let iset = e.imageset.ok_or("an experiment has no imageset")?;
        let scan = list.scan(e).ok_or("an experiment has no scan")?;
        let frame = usize::try_from(scan.image_range[0] - 1).map_err(|_| "bad image range")?;
        jobs.push(Job {
            expt: i,
            image: (iset, frame),
            a,
            sym,
            setup,
            correction: panel.pixel_correction(),
            background: background_model(params.integration.background.algorithm, panel),
            spots,
        });
    }
    info!("{} crystals to integrate", jobs.len());
    let n_simple = jobs
        .iter()
        .filter(|j| j.background == BackgroundModel::Simple)
        .count();
    info!(
        "Integration background: {n_simple} crystals simple, {} GLM",
        jobs.len() - n_simple
    );

    let mut sources = Vec::new();
    for iset in &list.imagesets {
        if iset.gain.as_ref().is_some_and(|p| !p.is_empty())
            || iset.pedestal.as_ref().is_some_and(|p| !p.is_empty())
        {
            return Err("integrate supports scalar panel gain and pedestal only. The imageset specifies a per-pixel gain or pedestal map.".into());
        }
        let path = Path::new(&iset.template);
        let source = NexusImageSource::open(path).map_err(|e| e.to_string())?;
        let nx = dx2rs::format::nxmx::Nxmx::open(path).map_err(|e| e.to_string())?;
        let pixel_mask = nx
            .static_mask()
            .map_err(|e| e.to_string())?
            .and_then(|mut m| (!m.is_empty()).then(|| m.swap_remove(0)));
        let det = list
            .detectors
            .first()
            .ok_or("the experiments have no detector")?;
        let [panel] = &det.panels[..] else {
            return Err("integrate supports single-panel detectors for now".into());
        };
        let (h, w) = source.shape();
        if panel.image_size != [w, h] {
            return Err(format!(
                "the panel is {:?} pixels but the images are {w}×{h}",
                panel.image_size
            ));
        }
        let external: Vec<&Path> = iset.mask.as_deref().map(Path::new).into_iter().collect();
        let mask = super::with_external_masks(panel.static_mask(pixel_mask)?, &external, (w, h))?;
        sources.push((source, mask));
    }

    let nproc = nproc.or(match params.nproc {
        Some(Auto::Value(n)) => Some(n),
        _ => None,
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(nproc.unwrap_or(0))
        .build()
        .map_err(|e| e.to_string())?;
    info!(
        "Integrating {} crystals on {} images with {} threads",
        jobs.len(),
        jobs.iter()
            .map(|j| j.image)
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
        pool.current_num_threads()
    );
    if let Some(t) = started {
        info!("integrate profile setup_s={:.6}", t.elapsed().as_secs_f64());
    }
    let t0 = std::time::Instant::now();
    let refine = |j: &Job, image: &[&dyn PanelImage], t: Option<&mut integrator::Profile>| {
        let mut ip = ip.clone();
        ip.background = j.background;
        integrator::integrate_profiled(&j.setup, image, j.a, &j.sym, &j.spots, &ip, t)
    };
    let fixed_with = |model: &Mosaicity| {
        let model = model.clone();
        let ip = ip.clone();
        move |j: &Job, image: &[&dyn PanelImage], t: Option<&mut integrator::Profile>| {
            let mut ip = ip.clone();
            ip.background = j.background;
            integrator::integrate_fixed(&j.setup, image, j.a, &j.sym, &j.spots, &model, &ip, t)
        }
    };
    let all: Vec<usize> = (0..jobs.len()).collect();
    let mut fixed_model = match &fixed.profile {
        Some(path) => Some(mean_profile(ip.model, profiles_in(path)?)?),
        None => None,
    };
    let results = if fixed.mode == FixedMode::Always {
        let model = fixed_model
            .as_ref()
            .expect("checked: always needs a profile");
        integrate_pass(&pool, &jobs, &all, &sources, profile, fixed_with(model))
    } else {
        integrate_pass(&pool, &jobs, &all, &sources, profile, refine)
    };
    let mut by_job: Vec<Option<Result<Integrated, String>>> =
        (0..jobs.len()).map(|_| None).collect();
    for (k, r) in results {
        by_job[k] = Some(r);
    }
    // Crystals integrated without refinement, with why refinement failed.
    let mut unrefined: HashMap<usize, String> = HashMap::new();
    if fixed.mode == FixedMode::Always {
        unrefined.extend(all.iter().map(|&k| (k, String::new())));
    } else if fixed.mode == FixedMode::Fallback {
        let failed: Vec<usize> = all
            .iter()
            .copied()
            .filter(|&k| matches!(by_job[k], Some(Err(_))))
            .collect();
        if !failed.is_empty() {
            if fixed_model.is_none() {
                let refined = by_job
                    .iter()
                    .flatten()
                    .flatten()
                    .map(|r| (r.model.sigma(), r.model.n_obs));
                fixed_model = Some(mean_profile(ip.model, refined).map_err(|e| {
                    format!("{e}: no crystal refined; give profile.ellipsoid.fixed.profile")
                })?);
            }
            let model = fixed_model.as_ref().expect("set above");
            info!(
                "Integrating {} crystals that failed refinement with a fixed profile, mosaicity {:?}",
                failed.len(),
                model.mosaicity()
            );
            for (k, r) in
                integrate_pass(&pool, &jobs, &failed, &sources, profile, fixed_with(model))
            {
                if let Some(Err(e)) = by_job[k].replace(r) {
                    unrefined.insert(k, e);
                }
            }
        }
    }
    let elapsed = t0.elapsed().as_secs_f64();

    let output_started = profile.then(std::time::Instant::now);
    // Report and write, in batches of input experiments.
    let batch = params.output.batch_size.max(1);
    let mut n_refl = 0;
    let mut n_cryst = 0;
    let mut written = 0;
    let n_batches = list.len().div_ceil(batch);
    for b in 0..n_batches {
        let range = b * batch..((b + 1) * batch).min(list.len());
        let mut out = Output::new(&list);
        for (k, j) in jobs.iter().enumerate() {
            if !range.contains(&j.expt) {
                continue;
            }
            let crystalno = j.expt + 1;
            match by_job[k].as_ref().expect("every job ran") {
                Err(e) => info!("Processing crystal {crystalno} failed due to error: {e}"),
                Ok(r) => {
                    match unrefined.get(&k) {
                        Some(e) if !e.is_empty() => debug!(
                            "Crystal {crystalno} integrated with the fixed profile (refinement failed: {e})"
                        ),
                        _ => {}
                    }
                    debug!(
                        "{} crystal {crystalno}: {} indexed, {} integrated, mean I/σ {:.3}, \
                         mosaicity {:?}, RMSD {:.3?} → {:.3?} px",
                        image_name(&list, j.expt),
                        j.spots.len(),
                        r.n_integrated(),
                        r.i_over_sigma(),
                        r.model.mosaicity(),
                        r.rmsd.0,
                        r.rmsd.1
                    );
                    out.add(&list, j.expt, r)?;
                }
            }
        }
        if out.n_rows == 0 {
            continue;
        }
        n_refl += out.n_rows;
        n_cryst += out.list.len();
        let (refl_name, expt_name) = (
            format!("integrated_{}.refl", b + 1),
            format!("integrated_{}.expt", b + 1),
        );
        refl::write(Path::new(&refl_name), &[out.finish()?]).map_err(|e| e.to_string())?;
        dx2rs::serialize::write(
            &mut out.list,
            Path::new(&expt_name),
            "quicken.integrate",
            crate::VERSION,
        )
        .map_err(|e| format!("{expt_name}: {e}"))?;
        info!("Saved {} reflections to {refl_name}", out.n_rows);
        written += 1;
    }
    if let Some(t) = output_started {
        info!(
            "integrate profile output_s={:.6}",
            t.elapsed().as_secs_f64()
        );
    }
    let failed = by_job.iter().filter(|r| matches!(r, Some(Err(_)))).count();
    let n_fixed = unrefined
        .keys()
        .filter(|&&k| matches!(by_job[k], Some(Ok(_))))
        .count();
    info!(
        "{n_refl} reflections integrated from {n_cryst} crystals ({failed} failed, {:.2} s)",
        elapsed
    );
    if fixed.mode != FixedMode::Off {
        let n_oriented = unrefined
            .keys()
            .filter(|&&k| matches!(&by_job[k], Some(Ok(r)) if r.orientation_refined))
            .count();
        info!(
            "{n_fixed} of the integrated crystals have the fixed profile, {n_oriented} of them \
             with a refined orientation"
        );
    }
    if written == 0 {
        warn!("No reflections integrated");
    }
    Ok(())
}

/// The indexed strong spots of each experiment (unindexed ones, id −1, are ignored).
fn read_spots(refl_path: &Path, spots_of: &mut [Vec<Strong>]) -> Result<(), String> {
    let tables = refl::read(refl_path).map_err(|e| e.to_string())?;
    let [table] = &tables[..] else {
        return Err(format!(
            "{}: expected one reflection table, found {}",
            refl_path.display(),
            tables.len()
        ));
    };
    let col = |name: &str| {
        table
            .get(name)
            .ok_or_else(|| format!("the reflections have no {name} column"))
    };
    let Some(Column::Shoebox(shoeboxes)) = table.get("shoebox") else {
        return Err(
            "the reflections have no shoebox column: find spots with output.shoeboxes=True".into(),
        );
    };
    let (
        Column::Int(ids),
        Column::SizeT(panels),
        Column::Vec3Double(xyz),
        Column::MillerIndex(hkls),
        Column::SizeT(flag_col),
    ) = (
        col("id")?,
        col("panel")?,
        col("xyzobs.px.value")?,
        col("miller_index")?,
        col("flags")?,
    )
    else {
        return Err("unexpected column types in the reflections".into());
    };

    for (row, &id) in ids.iter().enumerate() {
        if id < 0 {
            continue;
        }
        spots_of
            .get_mut(id as usize)
            .ok_or_else(|| format!("reflection {row} has experiment id {id}"))?
            .push(Strong {
                panel: panels[row] as usize,
                xyzobs_px: xyz[row],
                hkl: hkls[row],
                flags: flag_col[row],
                shoebox: shoeboxes[row].clone(),
            });
    }
    Ok(())
}

type Sources = [(NexusImageSource, Option<Vec<bool>>)];

/// Integrate the jobs `ks` with `f`, reading each image once.
fn integrate_pass<F>(
    pool: &rayon::ThreadPool,
    jobs: &[Job],
    ks: &[usize],
    sources: &Sources,
    profile: bool,
    f: F,
) -> Vec<(usize, Result<Integrated, String>)>
where
    F: Fn(&Job, &[&dyn PanelImage], Option<&mut integrator::Profile>) -> Result<Integrated, String>
        + Sync,
{
    let mut by_image: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
    for &k in ks {
        by_image.entry(jobs[k].image).or_default().push(k);
    }
    let groups: Vec<((usize, usize), Vec<usize>)> = by_image.into_iter().collect();
    let results: Vec<Vec<(usize, Result<Integrated, String>)>> = pool.install(|| {
        groups
            .par_iter()
            .map(|((iset, frame), members)| {
                let (source, mask) = &sources[*iset];
                let mut decode = None;
                let load = profile.then(std::time::Instant::now);
                let buf = read_image(source, *frame, profile.then_some(&mut decode));
                if let Some(t) = load {
                    let elapsed = t.elapsed();
                    let decode = decode.unwrap_or_default();
                    info!(
                        "integration image frame={} crystals={} read_s={:.6} decode_s={:.6}",
                        frame + 1, members.len(), elapsed.saturating_sub(decode).as_secs_f64(),
                        decode.as_secs_f64(),
                    );
                }
                let buf = match buf {
                    Ok(buf) => buf,
                    Err(e) => {
                        return members
                            .iter()
                            .map(|&k| (k, Err(format!("image {}: {e}", frame + 1))))
                            .collect();
                    }
                };
                let (h, w) = source.shape();
                let map = source.value_map();
                members
                    .par_iter()
                    .map(|&k| {
                        let j = &jobs[k];
                        let image = Frame {
                            buf: &buf,
                            map,
                            mask: mask.as_deref(),
                            trusted: j.setup.panels[0].trusted_range,
                            correction: j.correction,
                            size: (w, h),
                        };
                        let mut timing = integrator::Profile::default();
                        let result = f(j, &[&image], profile.then_some(&mut timing));
                        if profile {
                            info!(
                                "integration crystal frame={} crystal={} success={} integrated={} mean_ios={:.6} preprocess_s={:.6} refinement_s={:.6} prediction_s={:.6} summation_s={:.6}",
                                frame + 1, j.expt + 1, result.is_ok(),
                                result.as_ref().map_or(0, Integrated::n_integrated),
                                result.as_ref().map_or(0.0, Integrated::i_over_sigma),
                                timing.preprocess.as_secs_f64(), timing.refinement.as_secs_f64(),
                                timing.prediction.as_secs_f64(), timing.summation.as_secs_f64(),
                            );
                        }
                        (k, result)
                    })
                    .collect()
            })
            .collect()
    });
    results.into_iter().flatten().collect()
}

/// A decoded frame, converted to dxtbx values pixel by pixel as shoeboxes need them.
struct Frame<'a> {
    buf: &'a ImageBuf,
    map: ValueMap,
    mask: Option<&'a [bool]>,
    trusted: [f64; 2],
    correction: (f64, f64),
    size: (usize, usize),
}

impl PanelImage for Frame<'_> {
    fn size(&self) -> (usize, usize) {
        self.size
    }

    fn pixel(&self, i: usize) -> (f32, bool) {
        let raw = f64::from(self.map.value(self.buf.get(i)));
        let ok = self.mask.is_none_or(|m| m[i]) && self.trusted[0] <= raw && raw <= self.trusted[1];
        let (gain, pedestal) = self.correction;
        (((raw - pedestal) / gain) as f32, ok)
    }
}

fn read_image(
    source: &NexusImageSource,
    frame: usize,
    decode: Option<&mut Option<std::time::Duration>>,
) -> Result<ImageBuf, String> {
    let mut raw = RawChunk::default();
    source
        .read_raw(frame, &mut raw)
        .map_err(|e| e.to_string())?;
    let mut buf = ImageBuf::U16(Vec::new());
    let start = decode.is_some().then(std::time::Instant::now);
    let result = source
        .decode_into(&raw, &mut buf)
        .map_err(|e| e.to_string());
    if let Some((slot, start)) = decode.zip(start) {
        *slot = Some(start.elapsed());
    }
    result?;
    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;
    use dx2rs::image::DeclaredType;

    #[test]
    fn integration_pixels_are_corrected_but_trusted_range_uses_raw_values() {
        let image = Frame {
            buf: &ImageBuf::U16(vec![9, 24, 26, 18]),
            map: ValueMap {
                declared: DeclaredType::Unsigned(2),
                bit_depth: None,
            },
            mask: Some(&[true, true, true, false]),
            trusted: [9.0, 25.0],
            correction: (0.5, 10.0),
            size: (4, 1),
        };
        assert_eq!(image.pixel(0), (-2.0, true));
        assert_eq!(image.pixel(1), (28.0, true));
        assert_eq!(image.pixel(2), (32.0, false));
        assert_eq!(image.pixel(3), (16.0, false));
    }
}

/// `template-N`, as DIALS names images.
fn image_name(list: &ExperimentList, expt: usize) -> String {
    let e = &list.experiments[expt];
    let template = list
        .imageset(e)
        .map(|s| {
            Path::new(&s.template)
                .file_name()
                .map_or(s.template.clone(), |n| n.to_string_lossy().into_owned())
        })
        .unwrap_or_default();
    let image = list.scan(e).map_or(expt as i64 + 1, |s| s.image_range[0]);
    format!("{template}-{image}")
}

/// An output batch: its experiments (with only the models they use) and reflections.
struct Output {
    list: ExperimentList,
    remap: [HashMap<usize, usize>; 5],
    identifiers: BTreeMap<u64, String>,
    cols: Cols,
    n_rows: usize,
}

#[derive(Default)]
struct Cols {
    background_mean: Vec<f64>,
    background_sum_value: Vec<f64>,
    background_sum_variance: Vec<f64>,
    bbox: Vec<[i32; 6]>,
    d: Vec<f64>,
    flags: Vec<u64>,
    id: Vec<i32>,
    imageset_id: Vec<i32>,
    intensity_sum_value: Vec<f64>,
    intensity_sum_variance: Vec<f64>,
    lp: Vec<f64>,
    miller_index: Vec<[i32; 3]>,
    panel: Vec<u64>,
    partiality: Vec<f64>,
    partiality_inv_variance: Vec<f64>,
    qe: Vec<f64>,
    s1: Vec<[f64; 3]>,
    s2: Vec<[f64; 3]>,
    xyzcal_mm: Vec<[f64; 3]>,
    xyzcal_px: Vec<[f64; 3]>,
    xyzobs_mm_value: Vec<[f64; 3]>,
    xyzobs_mm_variance: Vec<[f64; 3]>,
    xyzobs_px_value: Vec<[f64; 3]>,
    xyzobs_px_variance: Vec<[f64; 3]>,
}

impl Output {
    fn new(input: &ExperimentList) -> Output {
        Output {
            list: ExperimentList {
                history: input.history.clone(),
                ..Default::default()
            },
            remap: Default::default(),
            identifiers: BTreeMap::new(),
            cols: Cols::default(),
            n_rows: 0,
        }
    }

    fn intern<T: Clone>(
        map: &mut HashMap<usize, usize>,
        dst: &mut Vec<T>,
        src: &[T],
        i: Option<usize>,
    ) -> Option<usize> {
        let i = i?;
        Some(*map.entry(i).or_insert_with(|| {
            dst.push(src[i].clone());
            dst.len() - 1
        }))
    }

    fn add(&mut self, input: &ExperimentList, expt: usize, r: &Integrated) -> Result<(), String> {
        let e = &input.experiments[expt];
        let id = self.list.experiments.len();
        let [mi, mb, md, mg, ms] = &mut self.remap;
        let mut ne = e.clone();
        ne.imageset = Self::intern(mi, &mut self.list.imagesets, &input.imagesets, e.imageset);
        ne.beam = Self::intern(mb, &mut self.list.beams, &input.beams, e.beam);
        ne.detector = Self::intern(md, &mut self.list.detectors, &input.detectors, e.detector);
        ne.goniometer = Self::intern(
            mg,
            &mut self.list.goniometers,
            &input.goniometers,
            e.goniometer,
        );
        ne.scan = Self::intern(ms, &mut self.list.scans, &input.scans, e.scan);
        let mut crystal = e
            .crystal
            .and_then(|c| input.crystals.get(c))
            .cloned()
            .ok_or("no crystal")?;
        let refined = Crystal::from_a_matrix(&r.a).ok_or("singular refined crystal")?;
        crystal["real_space_a"] = refined.a.to_vec().into();
        crystal["real_space_b"] = refined.b.to_vec().into();
        crystal["real_space_c"] = refined.c.to_vec().into();
        self.list.crystals.push(crystal);
        ne.crystal = Some(self.list.crystals.len() - 1);
        self.list.profiles.push(r.model.to_json());
        ne.profile = Some(self.list.profiles.len() - 1);
        ne.scaling_model = None;
        let iset_id = ne.imageset.unwrap_or(0) as i32;
        self.identifiers.insert(id as u64, ne.identifier.clone());
        self.list.experiments.push(ne);
        let c = &mut self.cols;
        for row in &r.rows {
            c.background_mean.push(row.background_mean);
            c.background_sum_value.push(row.background.0);
            c.background_sum_variance.push(row.background.1);
            c.bbox.push(row.bbox);
            c.d.push(row.d);
            c.flags.push(row.flags);
            c.id.push(id as i32);
            c.imageset_id.push(iset_id);
            c.intensity_sum_value.push(row.intensity.0);
            c.intensity_sum_variance.push(row.intensity.1);
            c.lp.push(row.lp);
            c.miller_index.push(row.pred.hkl);
            c.panel.push(row.pred.panel as u64);
            c.partiality.push(row.partiality.0);
            c.partiality_inv_variance.push(row.partiality.1);
            if let Some(q) = row.qe {
                c.qe.push(q);
            }
            c.s1.push(row.pred.s1);
            c.s2.push(row.pred.s2);
            c.xyzcal_mm.push(row.pred.xyzcal_mm);
            c.xyzcal_px.push(row.pred.xyzcal_px);
            c.xyzobs_mm_value.push(row.xyzobs_mm.0);
            c.xyzobs_mm_variance.push(row.xyzobs_mm.1);
            c.xyzobs_px_value.push(row.xyzobs_px.0);
            c.xyzobs_px_variance.push(row.xyzobs_px.1);
        }
        self.n_rows += r.rows.len();
        Ok(())
    }

    fn finish(&mut self) -> Result<ReflectionTable, String> {
        let c = std::mem::take(&mut self.cols);
        let n = c.id.len();
        let mut t = ReflectionTable::new();
        t.identifiers = std::mem::take(&mut self.identifiers);
        let mut put = |name: &str, col: Column| t.insert(name, col);
        put("background.mean", Column::Double(c.background_mean))?;
        put(
            "background.sum.value",
            Column::Double(c.background_sum_value),
        )?;
        put(
            "background.sum.variance",
            Column::Double(c.background_sum_variance),
        )?;
        put("bbox", Column::Int6(c.bbox))?;
        put("d", Column::Double(c.d))?;
        put("entering", Column::Bool(vec![false; n]))?;
        put("flags", Column::SizeT(c.flags))?;
        put("id", Column::Int(c.id))?;
        put("imageset_id", Column::Int(c.imageset_id))?;
        put("intensity.sum.value", Column::Double(c.intensity_sum_value))?;
        put(
            "intensity.sum.variance",
            Column::Double(c.intensity_sum_variance),
        )?;
        put("lp", Column::Double(c.lp))?;
        put("miller_index", Column::MillerIndex(c.miller_index))?;
        put("panel", Column::SizeT(c.panel))?;
        put("partiality", Column::Double(c.partiality))?;
        put(
            "partiality.inv.variance",
            Column::Double(c.partiality_inv_variance),
        )?;
        if c.qe.len() == n {
            put("qe", Column::Double(c.qe))?;
        }
        put("s1", Column::Vec3Double(c.s1))?;
        put("s2", Column::Vec3Double(c.s2))?;
        put("xyzcal.mm", Column::Vec3Double(c.xyzcal_mm))?;
        put("xyzcal.px", Column::Vec3Double(c.xyzcal_px))?;
        put("xyzobs.mm.value", Column::Vec3Double(c.xyzobs_mm_value))?;
        put(
            "xyzobs.mm.variance",
            Column::Vec3Double(c.xyzobs_mm_variance),
        )?;
        put("xyzobs.px.value", Column::Vec3Double(c.xyzobs_px_value))?;
        put(
            "xyzobs.px.variance",
            Column::Vec3Double(c.xyzobs_px_variance),
        )?;
        Ok(t)
    }
}
