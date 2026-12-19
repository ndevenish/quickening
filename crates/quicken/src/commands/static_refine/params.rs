use super::*;

pub(super) struct Options<'a>(pub &'a Value);

impl Options<'_> {
    pub fn get(&self, k: &str) -> &Value {
        self.0.get(k).unwrap_or(&Value::None)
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
        fn check(v: &Value, base: &Value, path: &str) -> Result<(), String> {
            if v == base {
                return Ok(());
            }
            if let Value::Scope(members) = v {
                for (k, x) in members {
                    let full = if path.is_empty() {
                        k.clone()
                    } else {
                        format!("{path}.{k}")
                    };
                    check(x, base.get(k).unwrap_or(&Value::None), &full)?;
                }
                return Ok(());
            }
            let supported = matches!(
                path,
                "n_static_macrocycles"
                    | "separate_independent_sets"
                    | "output.experiments"
                    | "output.reflections"
                    | "output.log"
                    | "output.history"
                    | "output.include_unused_reflections"
                    | "refinement.mp.nproc"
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
            ) || path.ends_with(".fix")
                || path.ends_with(".fix_list")
                || path.ends_with(".force_static");
            if !supported {
                return Err(format!(
                    "unsupported native static refinement option {path}"
                ));
            }
            Ok(())
        }
        check(
            self.0,
            &super::super::refinement::MASTER
                .resolve(&[], &[])
                .map_err(|e| e.to_string())?
                .value,
            "",
        )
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
        let opt = Options(&defaults.value);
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
        let opt = Options(&partial.value);
        opt.validate().unwrap();
        assert_eq!(opt.free(3..9, "Detector1"), [4, 5, 6]);
        assert!(opt.free(14..20, "Crystal1").is_empty());
        assert_eq!(opt.free(11..14, "Crystal1"), [11, 13]);
    }
}
