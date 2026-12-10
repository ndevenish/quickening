//! EMC reconstruction and crystallographic outputs for a still sequence.

use std::{io::BufWriter, path::PathBuf};

use quicken_emc::template::{Form, Template};
use quicken_emc::{
    candidates::{CandidateParams, Matcher},
    extract::{self, ExtractParams},
    model::{Radius, Storage},
    oriented,
    output::{self, MapOptions, Window},
    prior::{PriorMode, Priors, indexed_orientations_for},
    sampling::Sampling,
    schedule::{Candidates, Reconstruction, Schedule, Stage},
    seed,
    store::FrameStore,
    symmetry::{b_matrix, laue_rotations},
};
use quicken_index::{cell::UnitCell, symmetry::SpaceGroup};
use quicken_reflection::refl;
use quicken_reflection::table::{Column, ReflectionTable};
use rayon::prelude::*;

use crate::params::emc::Params;

use super::CommandResult;

/// The positional inputs: an imported still sequence (`.expt` or Nexus), or integrated
/// `.expt` files (their imageset rebuilt into the full sequence, their crystals the
/// priors) with an optional strong `.refl`.
struct Inputs {
    /// A name for the store's record of its source.
    name: String,
    source: dx2rs::ExperimentList,
    /// Integrated experiment files and their lists.
    integrated: Vec<(PathBuf, dx2rs::ExperimentList)>,
    /// Strong spots, in the imported experiments' order (one per image).
    strong: Option<ReflectionTable>,
}

impl Inputs {
    fn read(inputs: &[PathBuf]) -> Result<Inputs, String> {
        let is = |p: &PathBuf, e: &str| p.extension().is_some_and(|x| x.eq_ignore_ascii_case(e));
        let usage = "emc needs one imported still .expt or Nexus file, or integrated .expt \
                     files with an optional strong .refl";
        let (refls, rest): (Vec<&PathBuf>, Vec<&PathBuf>) =
            inputs.iter().partition(|p| is(p, "refl"));
        let Some(first) = rest.first() else {
            return Err(usage.into());
        };
        let lists = rest
            .iter()
            .map(|p| extract::load_experiments(p))
            .collect::<Result<Vec<_>, _>>()?;
        if lists.iter().all(|l| l.crystals.is_empty()) {
            let [_] = rest.as_slice() else {
                return Err(usage.into());
            };
            if !refls.is_empty() {
                return Err(
                    "a strong .refl input needs integrated .expt inputs (with crystals); \
                            for imported experiments use input.strong"
                        .into(),
                );
            }
            return Ok(Inputs {
                name: first.display().to_string(),
                source: lists.into_iter().next().expect("one list"),
                integrated: Vec::new(),
                strong: None,
            });
        }
        if rest
            .iter()
            .zip(&lists)
            .any(|(p, l)| !is(p, "expt") || l.crystals.is_empty())
        {
            return Err(
                "give integrated .expt files only (each with crystals), or one imported list"
                    .into(),
            );
        }
        let data = |l: &dx2rs::ExperimentList| -> Result<PathBuf, String> {
            let [imageset] = l.imagesets.as_slice() else {
                return Err("each integrated list needs one imageset".to_string());
            };
            std::fs::canonicalize(&imageset.template)
                .map_err(|e| format!("{}: {e}", imageset.template))
        };
        let file = data(&lists[0])?;
        for l in &lists[1..] {
            if data(l)? != file {
                return Err("the integrated lists read different image files".into());
            }
        }
        let strong = match refls.as_slice() {
            [] => None,
            [path] => {
                let mut tables =
                    refl::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
                let (Some(table), None) = (tables.pop(), tables.pop()) else {
                    return Err(format!("{}: expected one reflection table", path.display()));
                };
                Some(table)
            }
            _ => return Err("give at most one strong .refl".into()),
        };
        // The strong spots' experiments are the imported ones, one per image in order:
        // the rebuilt sequence takes their identifiers so that ids and identifiers match.
        let identifiers = strong
            .as_ref()
            .map(|t| {
                (0..t.identifiers.len() as u64)
                    .map(|k| {
                        t.identifiers.get(&k).cloned().ok_or_else(|| {
                            "the strong reflections' experiment ids are not 0..n".to_string()
                        })
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()?;
        let source = extract::still_sequence(&lists[0], identifiers.as_deref())?;
        Ok(Inputs {
            name: file.display().to_string(),
            source,
            integrated: rest.iter().map(|p| p.to_path_buf()).zip(lists).collect(),
            strong,
        })
    }

    fn crystals(&self) -> impl Iterator<Item = &serde_json::Value> {
        self.integrated.iter().flat_map(|(_, l)| &l.crystals)
    }

    /// The crystals' median cell.
    fn cell(&self) -> Result<Option<[f64; 6]>, String> {
        let mut cells: Vec<[f64; 6]> = Vec::new();
        for c in self.crystals() {
            let v = |k: &str| -> Result<[f64; 3], String> {
                serde_json::from_value(c[k].clone()).map_err(|e| format!("crystal {k}: {e}"))
            };
            let crystal = quicken_index::crystal::Crystal::new(
                v("real_space_a")?,
                v("real_space_b")?,
                v("real_space_c")?,
            );
            cells.push(crystal.unit_cell());
        }
        if cells.is_empty() {
            return Ok(None);
        }
        Ok(Some(std::array::from_fn(|k| {
            let mut v: Vec<f64> = cells.iter().map(|c| c[k]).collect();
            v.sort_unstable_by(f64::total_cmp);
            v[v.len() / 2]
        })))
    }

    /// The crystals' space group, which must be the same for all.
    fn group(&self) -> Result<Option<SpaceGroup>, String> {
        let mut found: Option<SpaceGroup> = None;
        for c in self.crystals() {
            let hall = c["space_group_hall_symbol"]
                .as_str()
                .ok_or("a crystal has no space group")?;
            let g = SpaceGroup::from_name(&format!("hall:{}", hall.trim()))?;
            match &found {
                Some(f) if f.ops != g.ops => {
                    return Err(
                        "the integrated crystals' space groups differ: set space_group".into(),
                    );
                }
                Some(_) => {}
                None => found = Some(g),
            }
        }
        Ok(found)
    }
}

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let inputs = Inputs::read(inputs)?;
    let strong_out = params.output.refl.clone().or_else(|| {
        (inputs.strong.is_some() && params.output.expt.is_some())
            .then(|| PathBuf::from("emc_oriented.refl"))
    });
    if inputs.strong.is_some() && params.input.strong.is_some() {
        return Err("give the strong spots as an input file or input.strong, not both".into());
    }
    if strong_out.is_some() != (params.input.strong.is_some() || inputs.strong.is_some())
        || (strong_out.is_some() && params.output.expt.is_none())
    {
        return Err("provide input.strong, output.refl and output.expt together".into());
    }
    let cell = match (&params.unit_cell, inputs.cell()?) {
        (Some(c), _) => UnitCell::parse(c)?.params,
        (None, Some(c)) => {
            tracing::info!(?c, "EMC unit cell: the integrated crystals' median");
            c
        }
        (None, None) => return Err("set unit_cell".into()),
    };
    let group = match (&params.space_group, inputs.group()?) {
        (Some(g), _) => SpaceGroup::from_name(g)?,
        (None, Some(g)) => g,
        (None, None) => return Err("set space_group".into()),
    };
    let longest = cell[..3].iter().copied().fold(0., f64::max);
    if !params.d_min.is_finite() || params.d_min <= 0. {
        return Err("d_min must be positive and finite".into());
    }
    let threads =
        nproc.unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| e.to_string())?;
    let strong = match (&inputs.strong, &params.input.strong) {
        (Some(t), _) => Some(std::borrow::Cow::Borrowed(t)),
        (None, Some(path)) => {
            let mut tables = refl::read(path).map_err(|e| e.to_string())?;
            let (Some(t), None) = (tables.pop(), tables.pop()) else {
                return Err("input.strong needs one reflection table".into());
            };
            Some(std::borrow::Cow::Owned(t))
        }
        (None, None) => None,
    };
    let strong = strong.as_deref().zip(strong_out.as_deref());
    pool.install(|| reconstruct(params, &inputs, strong, cell, &group, longest, threads))
}

/// Images (0-based positions) with at most `max` strong spots, from strong spots with
/// one experiment per image.
fn blank_images(
    strong: &ReflectionTable,
    n_images: usize,
    max: usize,
) -> Result<Vec<usize>, String> {
    let Some(Column::Int(ids)) = strong.get("id") else {
        return Err("the strong reflections have no id column".into());
    };
    let mut count = vec![0usize; n_images];
    for &id in ids {
        if let Some(c) = usize::try_from(id).ok().and_then(|i| count.get_mut(i)) {
            *c += 1;
        }
    }
    Ok((0..n_images).filter(|&i| count[i] <= max).collect())
}

#[allow(clippy::too_many_arguments)]
fn reconstruct(
    params: &Params,
    inputs: &Inputs,
    strong: Option<(&ReflectionTable, &std::path::Path)>,
    cell: [f64; 6],
    group: &SpaceGroup,
    longest: f64,
    threads: usize,
) -> CommandResult {
    #[cfg(feature = "cuda")]
    let cuda = (params.backend == "cuda")
        .then(|| quicken_emc::cuda::Cuda::new(0))
        .transpose()?;
    #[cfg(not(feature = "cuda"))]
    if params.backend == "cuda" {
        return Err("backend=cuda requires building with --features cuda".into());
    }
    let source = &inputs.source;
    if source
        .experiments
        .iter()
        .any(|e| source.kind(e) == dx2rs::ExperimentKind::Rotation)
    {
        return Err("rotation data: EMC is for still sequences".into());
    }
    let images = params
        .frames
        .as_ref()
        .map(|p| {
            let text = std::fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()))?;
            let mut indices = quicken_screen::frames::parse_ranges(&text)?;
            indices.sort_unstable();
            indices.dedup();
            if indices.is_empty() || indices[0] == 0 {
                return Err("frames must contain 1-based image numbers".to_string());
            }
            Ok(indices
                .into_iter()
                .map(|n| (n - 1) as usize)
                .collect::<Vec<_>>())
        })
        .transpose()?;
    // With strong spots and integrated inputs: blanks give the template, the rest run.
    let blanks = match (strong, inputs.integrated.is_empty()) {
        (Some((table, _)), false) => {
            let blanks = blank_images(table, source.len(), params.blanks.max_spots)?;
            tracing::info!(
                blanks = blanks.len(),
                images = source.len(),
                max_spots = params.blanks.max_spots,
                "EMC blank images"
            );
            blanks
        }
        _ => Vec::new(),
    };
    let images = images.or_else(|| {
        (!blanks.is_empty()).then(|| {
            (0..source.len())
                .filter(|i| blanks.binary_search(i).is_err())
                .collect()
        })
    });
    let mut store = if let Some(path) = &params.input.store {
        let mut store = FrameStore::read(path)?;
        let [imageset] = source.imagesets.as_slice() else {
            return Err("EMC requires one source imageset".into());
        };
        if std::fs::canonicalize(&store.info.data).map_err(|e| e.to_string())?
            != std::fs::canonicalize(&imageset.template).map_err(|e| e.to_string())?
        {
            return Err("sparse store and source image data differ".into());
        }
        if let Some(images) = &images {
            store
                .frames
                .retain(|f| images.binary_search(&(f.image as usize)).is_ok());
            if store.frames.len() != images.len() {
                return Err("some selected images are missing from the sparse store".into());
            }
        }
        store
    } else {
        extract::extract(
            source,
            &inputs.name,
            &ExtractParams {
                d_min: Some(params.d_min),
                images,
                threads,
                ..ExtractParams::default()
            },
        )?
    };
    if let Some(path) = &params.output.store {
        store.write(path)?;
    }
    if let Some(path) = &params.background.template {
        store.shape = Some(Template::read(path, &store)?);
        tracing::info!(path = %path.display(), "EMC background template");
    } else if params.background.shape && !blanks.is_empty() {
        let started = std::time::Instant::now();
        let n = params.blanks.template_frames.min(blanks.len());
        let chosen: Vec<usize> = (0..n).map(|k| blanks[k * blanks.len() / n]).collect();
        let blank_store = extract::extract(
            source,
            &inputs.name,
            &ExtractParams {
                d_min: store.info.d_min,
                images: Some(chosen),
                threads,
                ..ExtractParams::default()
            },
        )?;
        if blank_store.table != store.table {
            return Err("the blanks' detector table differs from the store's: give \
                        background.template"
                .into());
        }
        let form: Form = params.background.form.parse()?;
        store.shape = Some(Template::fit(
            &blank_store,
            form,
            params.background.shape_prior,
        ));
        tracing::info!(
            ?form,
            frames = n,
            seconds = started.elapsed().as_secs_f64(),
            "EMC background template fitted to blank images"
        );
    } else if params.background.shape {
        let started = std::time::Instant::now();
        let form: Form = params.background.form.parse()?;
        store.shape = Some(Template::fit(&store, form, params.background.shape_prior));
        tracing::info!(
            ?form,
            seconds = started.elapsed().as_secs_f64(),
            "EMC background template fitted to the frames"
        );
    }
    let b = b_matrix(cell)?;
    let rotations = laue_rotations(group, &b)?;
    let mut run = if let Some(path) = &params.input.state {
        if params.prior.expt.is_some() || params.seed.mtz.is_some() || params.schedule.is_some() {
            return Err(
                "a resume uses the prior, seed and schedule saved in the checkpoint".into(),
            );
        }
        if params.voxel.is_some()
            || params.storage != "dense"
            || params.radius_growth.is_some()
            || params.profile.is_some()
        {
            return Err(
                "a resume uses the voxel, storage and patch radius saved in the checkpoint".into(),
            );
        }
        let run = Reconstruction::load(path, &store)?;
        if run.model.cell() != cell || run.model.rotations() != rotations {
            return Err("cell or Laue group differs from the checkpoint".into());
        }
        run
    } else {
        let mut schedule: Schedule = if let Some(path) = &params.schedule {
            let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
            serde_json::from_reader(file).map_err(|e| format!("{}: {e}", path.display()))?
        } else {
            default_schedule(params.d_min, longest, params.screen)
        };
        schedule.cap = params.cap.or(schedule.cap);
        schedule.screen_clip = params.screen_clip.or(schedule.screen_clip);
        // The spot size from the hits' profiles sets the base radius: 3σ of the widest axis.
        let spot = match &params.profile {
            Some(path) => Some(profile_sigma(path)?),
            None if !inputs.integrated.is_empty() => Some(widest_median(
                inputs.integrated.iter().flat_map(|(_, l)| &l.profiles),
                "the integrated inputs",
            )?),
            None => None,
        };
        let radius = params
            .radius
            .or(spot.map(|sigma| 3. * sigma))
            .unwrap_or(0.35 / longest);
        let sigma = params
            .sigma
            .or(spot.filter(|_| params.radius.is_none()))
            .unwrap_or(radius / 2.);
        // Patches also cover half the finest orientation spacing, δθ·|q| / 2.
        let finest = schedule
            .stages
            .iter()
            .filter_map(|stage| stage.orders.last().copied())
            .max()
            .ok_or("the schedule has no stages")?;
        let storage = if params.storage == "patches" {
            Storage::Patches
        } else {
            Storage::Dense
        };
        // A patch-stored model resolves the patch: a voxel of r_p/4, whose stencil margin
        // (√3·voxel) adds little to the patch (docs/quicken-emc-plan.md, Budgets).
        let voxel = params
            .voxel
            .or((storage == Storage::Patches).then_some(radius / 4.));
        let growth = params.radius_growth.unwrap_or_else(|| {
            let wanted = 0.5 * 0.944 / f64::from(finest);
            // Keep the widest patch (with its stencil margin) within 0.45 of half the
            // lattice spacing at the resolution limit, so patches stay separate.
            let step = voxel.unwrap_or_else(|| quicken_emc::model::Model::default_step(cell));
            let spacing = quicken_emc::quaternion::inverse(&b)
                .map(|inverse| inverse.map(|row| row.iter().map(|x| x * x).sum::<f64>().sqrt()))
                .map_or(f64::INFINITY, |l| l[0].max(l[1]).max(l[2]));
            let half = 0.5 / spacing;
            let q = 1. / params.d_min + half;
            let cap = ((0.9 * half - 3f64.sqrt() * step - radius) / q).max(0.);
            if wanted > cap {
                tracing::warn!(
                    wanted,
                    cap,
                    finest,
                    "EMC radius growth capped: patches covering half the orientation \
                     spacing would overlap at this order"
                );
            }
            wanted.min(cap)
        });
        tracing::info!(radius, growth, sigma, voxel, ?storage, "EMC model");
        let model = seed::from_cell_with_step(
            cell,
            group,
            params.d_min,
            Radius {
                base: radius,
                growth,
            },
            sigma,
            voxel,
            storage,
            params.seed.random,
            params
                .seed
                .mtz
                .as_deref()
                .map(|path| (path, params.seed.label.as_str())),
        )?;
        let candidates = params
            .candidate_order
            .map(|order| {
                let sampling = Sampling::zone(order, &rotations);
                let matcher = Matcher::new(&sampling, b, group)?;
                let settings = CandidateParams::default();
                let indices = store
                    .frames
                    .par_iter()
                    .map(|frame| {
                        let peaks: Vec<_> = frame.peaks.iter().map(|peak| peak.q).collect();
                        matcher.candidates(&peaks, &settings)
                    })
                    .collect();
                Ok::<_, String>(Candidates { order, indices })
            })
            .transpose()?;
        let mut run = Reconstruction::new(model, &store, schedule, candidates)?;
        let prior_paths: Vec<&std::path::Path> = match &params.prior.expt {
            Some(path) => vec![path.as_path()],
            None => inputs.integrated.iter().map(|(p, _)| p.as_path()).collect(),
        };
        if !prior_paths.is_empty() {
            let fixed = params.prior.fixed.unwrap_or(params.prior.expt.is_none());
            let mode = if fixed {
                PriorMode::Fixed
            } else {
                PriorMode::VonMisesFisher {
                    concentration: params.prior.concentration,
                }
            };
            let mut orientations = std::collections::BTreeMap::new();
            let mut conflicting = std::collections::BTreeSet::new();
            for path in &prior_paths {
                for (image, q) in indexed_orientations_for(path, source)? {
                    if let Some(old) = orientations.insert(image, q)
                        && quicken_emc::quaternion::angle(old, q) > 1e-8
                    {
                        conflicting.insert(image);
                    }
                }
            }
            for image in &conflicting {
                orientations.remove(image);
            }
            tracing::info!(
                frames = orientations.len(),
                fixed,
                conflicting = conflicting.len(),
                "EMC orientation priors"
            );
            if !store
                .frames
                .iter()
                .any(|f| orientations.contains_key(&f.image))
            {
                return Err("no unique indexed orientations matched the selected frames".into());
            }
            run = run.with_priors(Priors { mode, orientations })?;
        }
        run
    };
    loop {
        let started = std::time::Instant::now();
        #[cfg(feature = "cuda")]
        let advanced = if let Some(cuda) = &cuda {
            run.step_cuda(&store, cuda)?
        } else {
            run.step(&store)?
        };
        #[cfg(not(feature = "cuda"))]
        let advanced = run.step(&store)?;
        if !advanced {
            break;
        }
        let stepped = started.elapsed().as_secs_f64();
        if let Some(path) = &params.output.state {
            run.save(path)?;
        }
        tracing::debug!(
            step = stepped,
            save = started.elapsed().as_secs_f64() - stepped,
            "EMC iteration seconds"
        );
        let last = run.history().last().unwrap();
        tracing::info!(
            stage = last.stage + 1,
            iteration = last.iteration + 1,
            beta = last.beta,
            delta_w = last.diagnostics.relative_change,
            likelihood = last.diagnostics.log_likelihood,
            "EMC iteration"
        );
    }
    if let Some(path) = &params.output.state {
        run.save(path)?;
    }
    let started = std::time::Instant::now();
    let result = write_outputs(
        params,
        &run,
        source,
        strong,
        &store,
        group,
        #[cfg(feature = "cuda")]
        cuda.as_ref(),
    );
    tracing::debug!(seconds = started.elapsed().as_secs_f64(), "EMC outputs");
    result
}

/// The median reciprocal-lattice-point σ (Å⁻¹) along the widest axis of the ellipsoid
/// profiles (DIALS `simple6`/`simple1`, each with a `sigma` covariance) in an
/// integrated experiment list.
fn profile_sigma(path: &std::path::Path) -> Result<f64, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let json: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    widest_median(
        json["profile"].as_array().into_iter().flatten(),
        &path.display().to_string(),
    )
}

/// The median σ along the widest axis of ellipsoid profiles; `what` names their source.
fn widest_median<'a>(
    profiles: impl Iterator<Item = &'a serde_json::Value>,
    what: &str,
) -> Result<f64, String> {
    let mut widest: Vec<f64> = profiles
        .filter_map(|profile| {
            let rows = profile["sigma"].as_array()?;
            let m: Vec<Vec<f64>> = rows
                .iter()
                .map(|row| {
                    row.as_array()
                        .map(|r| r.iter().filter_map(|x| x.as_f64()).collect())
                })
                .collect::<Option<_>>()?;
            if m.len() != 3 || m.iter().any(|r| r.len() != 3) {
                return None;
            }
            let m = std::array::from_fn(|i| std::array::from_fn(|j| m[i][j]));
            Some(largest_eigenvalue(m).max(0.).sqrt())
        })
        .filter(|s| s.is_finite() && *s > 0.)
        .collect();
    if widest.is_empty() {
        return Err(format!("{what}: no ellipsoid profiles with a sigma matrix"));
    }
    widest.sort_unstable_by(f64::total_cmp);
    Ok(widest[widest.len() / 2])
}

/// The largest eigenvalue of a symmetric 3×3 matrix (trigonometric closed form).
fn largest_eigenvalue(m: [[f64; 3]; 3]) -> f64 {
    let p1 = m[0][1].powi(2) + m[0][2].powi(2) + m[1][2].powi(2);
    let trace = m[0][0] + m[1][1] + m[2][2];
    if p1 == 0. {
        return m[0][0].max(m[1][1]).max(m[2][2]);
    }
    let q = trace / 3.;
    let p2 = (0..3).map(|i| (m[i][i] - q).powi(2)).sum::<f64>() + 2. * p1;
    let p = (p2 / 6.).sqrt();
    let b: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (m[i][j] - if i == j { q } else { 0. }) / p)
    });
    let det = b[0][0] * (b[1][1] * b[2][2] - b[1][2] * b[2][1])
        - b[0][1] * (b[1][0] * b[2][2] - b[1][2] * b[2][0])
        + b[0][2] * (b[1][0] * b[2][1] - b[1][1] * b[2][0]);
    let phi = (det / 2.).clamp(-1., 1.).acos() / 3.;
    q + 2. * p * phi.cos()
}

fn default_schedule(d_min: f64, longest: f64, screen: usize) -> Schedule {
    let coarse_d = d_min.max(4.);
    let coarse = ((1.5 * longest / coarse_d).ceil() as u32).max(1);
    let stage = |d_min, orders, fixed_posterior_step, betas| Stage {
        d_min,
        orders,
        betas,
        fixed_posterior_step,
        min_iterations: 2,
        max_iterations: 8,
        hold_scale: 1,
        monte_carlo_weights: 0,
        screen,
        rescan_every: 4,
        map_tolerance: 0.002,
        information_tolerance: 0.005,
        likelihood_tolerance: 0.01,
    };
    let mut stages = vec![stage(coarse_d, vec![coarse], false, vec![0.05, 0.25, 1.])];
    if coarse_d > d_min {
        let fine = (3.8 * longest / d_min).ceil() as u32;
        stages.push(stage(d_min, vec![coarse, fine], true, vec![1.]));
    }
    // The cap and clip from the held-out tests on galileo (docs/quicken-emc-parity.md):
    // a still's brightest spot must not outweigh its pattern.
    Schedule {
        epsilon: 0.001,
        cap: Some(5.),
        screen_clip: Some(10.),
        stages,
    }
}

fn write_outputs(
    params: &Params,
    run: &Reconstruction,
    source: &dx2rs::ExperimentList,
    strong: Option<(&ReflectionTable, &std::path::Path)>,
    store: &FrameStore,
    group: &SpaceGroup,
    #[cfg(feature = "cuda")] cuda: Option<&quicken_emc::cuda::Cuda>,
) -> CommandResult {
    if params.output.mtz.is_none()
        && params.output.expt.is_none()
        && params.output.diagnostics.is_none()
    {
        return Ok(());
    }
    let sampling = run
        .posterior_sampling()
        .ok_or("no EMC posterior to export")?;
    let d_min = run
        .posterior_resolution()
        .ok_or("no EMC resolution to export")?;
    let frames = oriented::orientations(store, &sampling, run.fits())?;
    if let Some(path) = &params.output.expt {
        // Only frames without a fixed prior, unless all are asked for.
        let fixed = run
            .priors()
            .filter(|p| matches!(p.mode, PriorMode::Fixed))
            .map(|p| &p.orientations);
        let free_only = match params.output.frames.as_str() {
            "free" => true,
            "all" => false,
            _ => fixed.is_some(),
        };
        let exported: Vec<_> = frames
            .iter()
            .filter(|f| !free_only || fixed.is_none_or(|o| !o.contains_key(&f.image)))
            .cloned()
            .collect();
        tracing::info!(
            frames = exported.len(),
            free_only,
            "EMC frames considered for output.expt"
        );
        let mut experiments = oriented::experiments(
            source,
            &exported,
            run.model.cell(),
            group,
            params.output.min_probability,
        )?;
        if let Some((table, out)) = strong {
            let indexed = oriented::assign_strong(
                source,
                &experiments,
                table,
                group,
                params.output.hkl_tolerance,
            )?;
            refl::write(out, &[indexed]).map_err(|e| e.to_string())?;
        }
        dx2rs::serialize::write(&mut experiments, path, "quicken.emc", crate::VERSION)
            .map_err(|e| e.to_string())?;
    }

    let map = if params.output.mtz.is_some() || params.output.diagnostics.is_some() {
        let mut window = Window::for_model(&run.model);
        if let Some(axes) = params.output.axes {
            window.axes = axes;
        }
        // Exclude zero-scale and competing lattices from all exported maps.
        let mut fits = run.fits().to_vec();
        for (fit, frame) in fits.iter_mut().zip(&frames) {
            if frame.multi_crystal {
                fit.posterior.clear();
            }
        }
        let options = MapOptions {
            d_min,
            window,
            shells: params.output.shells,
        };
        #[cfg(feature = "cuda")]
        if let Some(cuda) = cuda {
            Some(output::integrate_fixed_cuda(
                &run.model, store, &sampling, &fits, group, options, cuda,
            )?)
        } else {
            Some(output::integrate_fixed(
                &run.model, store, &sampling, &fits, group, options,
            )?)
        }
        #[cfg(not(feature = "cuda"))]
        Some(output::integrate_fixed(
            &run.model, store, &sampling, &fits, group, options,
        )?)
    } else {
        None
    };
    if let Some(path) = &params.output.diagnostics {
        let map = map.as_ref().unwrap();
        let diagnostics = serde_json::json!({
            "d_min": d_min,
            "iterations": run.history(),
            "frames": frames,
            "integrated_reflections": map.reflections.len(),
            "half_map_cc": map.half_shells,
        });
        let file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut writer = BufWriter::new(file);
        serde_json::to_writer_pretty(&mut writer, &diagnostics).map_err(|e| e.to_string())?;
        std::io::Write::flush(&mut writer).map_err(|e| e.to_string())?;
    }
    if let (Some(path), Some(map)) = (&params.output.mtz, &map) {
        let wavelength = source
            .experiments
            .first()
            .and_then(|e| source.beam(e))
            .ok_or("source experiments have no beam")?
            .wavelength;
        output::write_mtz(path, &run.model, group, wavelength, &map.reflections)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn largest_eigenvalue_of_rotated_diagonal() {
        // diag(1, 4, 9) rotated by 30° about z, then about x.
        let (c, s) = (30f64.to_radians().cos(), 30f64.to_radians().sin());
        let r = [[c, -s, 0.], [s * c, c * c, -s], [s * s, c * s, c]];
        let d = [1., 4., 9.];
        let m = std::array::from_fn(|i| {
            std::array::from_fn(|j| (0..3).map(|k| r[i][k] * d[k] * r[j][k]).sum())
        });
        assert!((largest_eigenvalue(m) - 9.).abs() < 1e-12);
        assert_eq!(
            largest_eigenvalue([[2., 0., 0.], [0., 5., 0.], [0., 0., 3.]]),
            5.
        );
    }
}
