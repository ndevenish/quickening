use super::*;

/// Resolved PHIL values with optional per-call overrides (indexing fits change
/// a few refinement settings without copying the tree).
pub(crate) struct Options<'a> {
    value: &'a Value,
    overrides: Vec<(&'static str, Value)>,
}

/// Refinement paths the native solver implements, relative to the
/// `dials.refine` scope (also valid inside `dials.index`).
pub(crate) fn supported_refinement_path(path: &str) -> bool {
    matches!(
        path,
        "refinement.mp.nproc"
            | "refinement.parameterisation.scan_varying"
            | "refinement.parameterisation.treat_single_image_as_still"
            | "refinement.parameterisation.auto_reduction.min_nref_per_parameter"
            | "refinement.parameterisation.auto_reduction.ignore"
            | "refinement.refinery.max_iterations"
            | "refinement.target.rmsd_cutoff"
            | "refinement.target.absolute_cutoffs"
            | "refinement.target.bin_size_fraction"
            | "refinement.reflections.close_to_spindle_cutoff"
            | "refinement.reflections.scan_margin"
            | "refinement.reflections.random_seed"
            | "refinement.reflections.reflections_per_degree"
            | "refinement.reflections.minimum_sample_size"
            | "refinement.reflections.maximum_sample_size"
            | "refinement.reflections.weighting_strategy.override"
            | "refinement.reflections.weighting_strategy.constants"
            | "refinement.reflections.weighting_strategy.delpsi_constant"
            | "refinement.reflections.outlier.algorithm"
            | "refinement.reflections.outlier.nproc"
            | "refinement.reflections.outlier.minimum_number_of_reflections"
            | "refinement.reflections.outlier.separate_blocks"
            | "refinement.reflections.outlier.block_width"
            | "refinement.reflections.outlier.mcd.n_trials"
            | "refinement.reflections.outlier.tukey.iqr_multiplier"
            | "refinement.parameterisation.interval_width_degrees"
            | "refinement.parameterisation.compose_model_per"
            | "refinement.parameterisation.block_width"
            | "refinement.parameterisation.set_scan_varying_errors"
            | "refinement.parameterisation.trim_scan_to_observations"
    ) || (path.starts_with("refinement.parameterisation.")
        && (path.ends_with(".fix")
            || path.ends_with(".fix_list")
            || path.ends_with(".force_static")
            || path.ends_with(".smoother.interval_width_degrees")
            || path.ends_with(".smoother.absolute_num_intervals")))
}

/// The first path where `value` differs from `base` and `allowed` rejects it.
pub(crate) fn unsupported_path(
    value: &Value,
    base: &Value,
    allowed: &dyn Fn(&str) -> bool,
) -> Option<String> {
    fn check(
        v: &Value,
        base: &Value,
        path: &str,
        allowed: &dyn Fn(&str) -> bool,
    ) -> Option<String> {
        if v == base {
            return None;
        }
        if let Value::Scope(members) = v {
            for (k, x) in members {
                let full = if path.is_empty() {
                    k.clone()
                } else {
                    format!("{path}.{k}")
                };
                if let Some(p) = check(x, base.get(k).unwrap_or(&Value::None), &full, allowed) {
                    return Some(p);
                }
            }
            return None;
        }
        (!allowed(path)).then(|| path.to_string())
    }
    check(value, base, "", allowed)
}

impl<'a> Options<'a> {
    pub fn new(value: &'a Value) -> Self {
        Self {
            value,
            overrides: Vec::new(),
        }
    }
    /// Replace `key` for this caller only.
    pub fn with(mut self, key: &'static str, v: Value) -> Self {
        self.overrides.retain(|(k, _)| *k != key);
        self.overrides.push((key, v));
        self
    }
    pub fn get(&self, k: &str) -> &Value {
        if let Some((_, v)) = self.overrides.iter().find(|(o, _)| *o == k) {
            return v;
        }
        self.value.get(k).unwrap_or(&Value::None)
    }
    pub fn boolean(&self, k: &str) -> bool {
        self.get(k) == &Value::Bool(true)
    }
    pub fn int(&self, k: &str, default: usize) -> usize {
        if let Value::Int(x) = self.get(k) {
            *x as usize
        } else {
            default
        }
    }
    pub fn number(&self, k: &str, default: f64) -> f64 {
        match self.get(k) {
            Value::Float(x) => *x,
            Value::Int(x) => *x as f64,
            _ => default,
        }
    }
    /// A number, or `None` for Auto and None.
    pub fn optional(&self, k: &str) -> Option<f64> {
        match self.get(k) {
            Value::Float(x) => Some(*x),
            Value::Int(x) => Some(*x as f64),
            _ => None,
        }
    }
    pub fn text(&self, k: &str) -> Option<&str> {
        match self.get(k) {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn words(&self, key: &str) -> Vec<&str> {
        let list = match self.get(key) {
            Value::List(v) => v.as_slice(),
            x => std::slice::from_ref(x),
        };
        list.iter()
            .filter_map(|x| if let Value::Str(s) = x { Some(s) } else { None })
            .flat_map(|s| s.split(','))
            .map(|s| s.trim_matches(['[', ']', '(', ')', '{', '}']))
            .filter(|x| !x.is_empty())
            .collect()
    }
    pub fn triple(&self, key: &str) -> Option<V3> {
        let Value::List(v) = self.get(key) else {
            return None;
        };
        if let [Value::Float(x), Value::Float(y), Value::Float(z)] = v[..] {
            Some([x, y, z])
        } else {
            None
        }
    }
    pub fn validate(&self) -> Result<(), String> {
        let base = super::super::refinement::MASTER
            .resolve(&[], &[])
            .map_err(|e| e.to_string())?
            .value;
        let allowed = |path: &str| {
            supported_refinement_path(path)
                || matches!(
                    path,
                    "n_static_macrocycles"
                        | "separate_independent_sets"
                        | "output.experiments"
                        | "output.reflections"
                        | "output.log"
                        | "output.history"
                        | "output.include_unused_reflections"
                )
        };
        match unsupported_path(self.value, &base, &allowed) {
            Some(path) => Err(format!(
                "unsupported native static refinement option {path}"
            )),
            None => Ok(()),
        }
    }

    pub fn free(&self, range: std::ops::Range<usize>, prefix: &str) -> Vec<usize> {
        let (scope, group) = match range.start {
            0 => ("beam", "beam"),
            3 => ("detector", "detector"),
            9 => ("goniometer", "goniometer"),
            11 => ("crystal.orientation", "crystal"),
            _ => ("crystal.unit_cell", "crystal"),
        };
        let fix = self.words(&format!("refinement.parameterisation.{group}.fix"));
        let list = self.words(&format!("refinement.parameterisation.{scope}.fix_list"));
        let all = fix.contains(&"all")
            || (range.start == 11 && fix.contains(&"orientation"))
            || (range.start == 14 && fix.contains(&"cell"));
        let start = range.start;
        range
            .filter(|&i| {
                let named = fix.iter().any(|name| {
                    matches!(
                        (*name, i),
                        ("in_spindle_plane", 0)
                            | ("out_spindle_plane", 1)
                            | ("wavelength", 2)
                            | ("position", 3..=5)
                            | ("distance", 3 | 7 | 8)
                            | ("orientation", 6..=8)
                            | ("in_beam_plane", 9)
                            | ("out_beam_plane", 10)
                    )
                });
                let full = format!("{prefix}{}", NAMES[i]);
                let selected = list.iter().any(|name| {
                    name.parse::<usize>()
                        .map_or_else(|_| full.contains(name), |k| k == i - start)
                });
                !(named || selected || (all && list.is_empty()))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::commands::refinement::MASTER;

    #[test]
    fn default_and_partial_freezes() {
        let defaults = MASTER.resolve(&[], &[]).unwrap();
        let opt = Options::new(&defaults.value);
        assert_eq!(opt.free(0..3, "Beam1"), [1]);
        assert!(opt.free(9..11, "Goniometer1").is_empty());
        assert_eq!(opt.free(3..9, "Detector1"), [3, 4, 5, 6, 7, 8]);
        let partial = MASTER
            .resolve(
                &[],
                &[
                    "detector.fix=distance".into(),
                    "crystal.fix=cell".into(),
                    "crystal.orientation.fix_list=Phi2".into(),
                ],
            )
            .unwrap();
        let opt = Options::new(&partial.value);
        opt.validate().unwrap();
        assert_eq!(opt.free(3..9, "Detector1"), [4, 5, 6]);
        assert!(opt.free(14..20, "Crystal1").is_empty());
        assert_eq!(opt.free(11..14, "Crystal1"), [11, 13]);
        let overridden = Options::new(&partial.value).with(
            "refinement.reflections.reflections_per_degree",
            Value::Int(20),
        );
        assert_eq!(
            overridden.int("refinement.reflections.reflections_per_degree", 0),
            20
        );
    }
}
