//! Rotation scaling sequence, including the two expansion-only outlier passes.
use super::{
    Model,
    fit::{self, Parameters},
    input::Sweep,
    rounds, selection,
};
use crate::{
    merging::{
        cell::{Cell, median_cell},
        resolution::{Shell, resolution_cc_half},
        statistics::{Binning, linear_correlation},
    },
    scaling::{
        Prepared,
        groups::{self, Groups},
        pipeline::Layout,
    },
};
use quicken_reflection::flags;
use serde_json::{Value, json};

#[derive(Debug)]
pub struct ResultData {
    pub models: Vec<Value>,
    pub variances: Vec<f64>,
    pub error: [f64; 2],
    pub imid: f64,
    pub limit: Option<f64>,
}

fn estimate(
    data: &Prepared,
    l: &Layout,
    groups: &Groups,
    cell: &Cell,
    error: [f64; 2],
) -> Option<f64> {
    let valid = |o: &crate::scaling::Observation| !o.outlier && o.inverse_scale >= 0.001;
    let (lo, hi) = l
        .suitable
        .iter()
        .map(|&f| l.obs(data, f))
        .filter(|o| valid(o))
        .map(|o| cell.d_star_sq(o.hkl))
        .fold((f64::INFINITY, 0_f64), |(lo, hi), x| (lo.min(x), hi.max(x)));
    let bins = Binning::new(20, lo, hi).ok()?;
    let mut pairs = vec![(vec![], vec![]); bins.n_bins() + 2];
    let mut rows = vec![];
    let mut rng = 42_u64;
    for (g, &h) in groups.group_asu.iter().enumerate() {
        rows.clear();
        for &f in groups.members(g) {
            let o = l.obs(data, f as usize);
            if valid(o) {
                let w = o.inverse_scale.powi(2) / (o.variance + (error[1] * o.intensity).powi(2));
                rows.push((o.intensity / o.inverse_scale, w));
            }
        }
        if rows.len() < 2 {
            continue;
        }
        for j in (1..rows.len()).rev() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rows.swap(j, rng as usize % (j + 1));
        }
        let (a, b) = rows.split_at(rows.len() / 2);
        let mean = |v: &[(f64, f64)]| {
            v.iter().map(|(i, w)| i * w).sum::<f64>() / v.iter().map(|v| v.1).sum::<f64>()
        };
        let (x, y) = &mut pairs[bins.bin(cell.d_star_sq(h))];
        x.push(mean(a));
        y.push(mean(b));
    }
    let shells: Vec<_> = (1..=bins.n_bins())
        .rev()
        .filter_map(|i| {
            let (x, y) = &pairs[i];
            if x.len() < 4 {
                return None;
            }
            let (cc, ok) = linear_correlation(x, y);
            ok.then(|| Shell {
                d_min: bins.bin_d_range(i).1,
                cc_one_half: cc,
                n_refl: x.len() as u64,
            })
        })
        .collect();
    resolution_cc_half(&shells, 0.3).ok()?.d_min
}

fn model_json(s: &Sweep, p: &Parameters, j: usize, error: [f64; 2], imid: f64) -> Value {
    let mut result = json!({});
    let mut config =
        json!({"error_model_type":"BasicErrorModel","error_model_parameters":error,"Imid":imid});
    match s.model {
        Model::Kb => result["__id__"] = json!("KB"),
        Model::Physical {
            scale,
            decay,
            absorption,
        } => {
            result["__id__"] = json!("physical");
            let [start, width] = s.osc;
            config["valid_image_range"] = json!(s.images);
            config["valid_osc_range"] = json!([
                start,
                start + width * (s.images[1] - s.images[0] + 1) as f64
            ]);
            config["s_norm_fac"] = json!(scale.norm);
            config["scale_rot_interval"] = json!(scale.interval);
            config["d_norm_fac"] = json!(decay.norm);
            config["decay_rot_interval"] = json!(decay.interval);
            if absorption {
                config["lmax"] = json!(4);
                config["abs_surface_weight"] = json!(500000.);
            }
        }
    }
    let mut corrections = vec![];
    let mut first = p.offsets[j];
    let esd = p.esds();
    for (name, count) in ["scale", "decay", "absorption"]
        .into_iter()
        .zip(s.model.counts())
    {
        if count == 0 {
            continue;
        }
        corrections.push(name);
        result[name] = json!({"n_parameters":count,"parameters":p.x[first..first+count],"est_standard_devs":esd[first..first+count],"null_parameter_value":if name=="scale"{1.}else{0.}});
        first += count;
    }
    config["corrections"] = json!(corrections);
    result["configuration_parameters"] = config;
    result
}

pub fn scale(
    data: &mut Prepared,
    sweeps: &[Sweep],
    l: &Layout,
    auto: bool,
    best: Option<&str>,
    stage: &mut dyn FnMut(&str),
) -> Result<ResultData, String> {
    let groups = groups::build(data, false)?;
    stage("groups");
    if sweeps.len() == 1 {
        selection::select(data, &groups, 42)?;
    } else {
        selection::multi(data, &groups, l, 42)?;
    }
    stage("selection");
    let mut p = Parameters::new(sweeps.iter().map(|s| s.model));
    let mut error = [1., 0.02];
    rounds::reject(data, &groups, l, error, sweeps.len() > 1)?;
    stage("initial outliers");
    let mut imid = 0.;
    for pass in 0..2 {
        fit::refine(&mut p, data, sweeps, &groups, l, error, false)?;
        stage(&format!("refine {}", pass + 1));
        tracing::debug!(
            "LBFGS pass {pass} first scales {:?}",
            p.offsets.iter().map(|&i| p.x[i]).collect::<Vec<_>>()
        );
        fit::expand(&p, data, sweeps);
        stage(&format!("expand {}", pass + 1));
        // The newly built joint Ih table has inverse-variance weights
        // until the combination round updates it with the error model.
        let rejection = if pass == 0 && sweeps.len() > 1 {
            [1., 0.]
        } else {
            error
        };
        rounds::reject(data, &groups, l, rejection, false)?;
        stage(&format!("outliers {}", pass + 1));
        if pass == 0 {
            imid = rounds::combine(data, sweeps, &groups, l);
            stage("combine");
            rounds::reject(data, &groups, l, error, false)?;
            stage("combine outliers");
        }
    }
    error = rounds::error_fit(data, &groups, l, error);
    stage("error model 1");
    tracing::debug!("Initial rotation error model {error:?}");
    fit::refine(&mut p, data, sweeps, &groups, l, error, true)?;
    stage("full-matrix refine");
    let variances = fit::expand(&p, data, sweeps);
    stage("expand with variances");
    rounds::reject(data, &groups, l, error, false)?;
    stage("final outliers");
    error = rounds::error_fit(data, &groups, l, error);
    stage("error model 2");
    tracing::debug!("Final rotation error model {error:?}");
    let mut limit = None;
    if auto {
        let cell = match best {
            Some(text) => Cell::parse(text)?,
            None => Cell::new(median_cell(
                &data
                    .datasets
                    .iter()
                    .map(|d| d.unit_cell)
                    .collect::<Vec<_>>(),
            ))?,
        };
        limit = estimate(data, l, &groups, &cell, error);
        if let Some(cut) = limit {
            for o in data.datasets.iter_mut().flat_map(|d| &mut d.observations) {
                o.d = cell.d(o.hkl);
                if o.d < cut {
                    o.flags |= flags::USER_EXCLUDED_IN_SCALING;
                }
            }
        }
    }
    stage("resolution");
    let models = sweeps
        .iter()
        .enumerate()
        .map(|(j, s)| model_json(s, &p, j, error, imid))
        .collect();
    Ok(ResultData {
        models,
        variances,
        error,
        imid,
        limit,
    })
}
