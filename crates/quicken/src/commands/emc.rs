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
use rayon::prelude::*;

use crate::params::emc::Params;

use super::CommandResult;

pub fn run(params: &Params, inputs: &[PathBuf], nproc: Option<usize>) -> CommandResult {
    let [input] = inputs else {
        return Err("emc needs one imported still .expt or Nexus file".into());
    };
    if params.output.refl.is_some() != params.input.strong.is_some()
        || (params.output.refl.is_some() && params.output.expt.is_none())
    {
        return Err("provide input.strong, output.refl and output.expt together".into());
    }
    let cell = UnitCell::parse(params.unit_cell.as_deref().ok_or("set unit_cell")?)?.params;
    let group = SpaceGroup::from_name(params.space_group.as_deref().ok_or("set space_group")?)?;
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
    pool.install(|| reconstruct(params, input, cell, &group, longest, threads))
}

fn reconstruct(
    params: &Params,
    input: &std::path::Path,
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
    let source = extract::load_experiments(input)?;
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
            &source,
            &input.display().to_string(),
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
        let spot = params.profile.as_deref().map(profile_sigma).transpose()?;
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
        if let Some(path) = &params.prior.expt {
            let mode = if params.prior.fixed {
                PriorMode::Fixed
            } else {
                PriorMode::VonMisesFisher {
                    concentration: params.prior.concentration,
                }
            };
            let orientations = indexed_orientations_for(path, &source)?;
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
        &source,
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
    let mut widest: Vec<f64> = json["profile"]
        .as_array()
        .into_iter()
        .flatten()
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
        return Err(format!(
            "{}: no ellipsoid profiles with a sigma matrix",
            path.display()
        ));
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
        let mut experiments = oriented::experiments(
            source,
            &frames,
            run.model.cell(),
            group,
            params.output.min_probability,
        )?;
        if let (Some(strong), Some(out)) = (&params.input.strong, &params.output.refl) {
            let tables = refl::read(strong).map_err(|e| e.to_string())?;
            let [table] = tables.as_slice() else {
                return Err("input.strong needs one reflection table".into());
            };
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
