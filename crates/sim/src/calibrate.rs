//! The scale `k` at which ideal processing reaches a target CC½ at a target resolution
//! (docs/sim.md §3).

/// One observation in the target shell.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ShellObs {
    /// The unique reflection (non-anomalous ASU index, packed).
    pub group: u64,
    /// True intensity of the reflection.
    pub intensity: f64,
    /// Expected photons per unit `k·I`.
    pub g: f64,
    /// Expected background photons in the summation region.
    pub background: f64,
}

/// The predicted CC½ of the shell at scale `k`.
pub fn cc_half(obs: &[ShellObs], k: f64, relative_error: f64) -> f64 {
    let mut xs = Vec::new();
    let mut half_var = Vec::new();
    let mut i = 0;
    while i < obs.len() {
        let mut j = i;
        while j < obs.len() && obs[j].group == obs[i].group {
            j += 1;
        }
        if j - i >= 2 {
            let x = k * obs[i].intensity;
            let mut inv = 0.0;
            for o in &obs[i..j] {
                if o.g <= 0.0 {
                    continue;
                }
                let e = relative_error * x;
                let v = (o.g * x + 1.1 * o.background) / (o.g * o.g) + e * e;
                if v > 0.0 {
                    inv += 1.0 / v;
                }
            }
            if inv > 0.0 {
                xs.push(x);
                half_var.push(2.0 / inv);
            }
        }
        i = j;
    }
    if xs.len() < 2 {
        return 0.0;
    }
    let n = xs.len() as f64;
    let mean = xs.iter().sum::<f64>() / n;
    let var = xs.iter().map(|x| (x - mean) * (x - mean)).sum::<f64>() / (n - 1.0);
    let err = half_var.iter().sum::<f64>() / n;
    var / (var + err)
}

/// The number of unique reflections with at least two observations.
pub fn n_groups(obs: &[ShellObs]) -> usize {
    let mut n = 0;
    let mut i = 0;
    while i < obs.len() {
        let mut j = i;
        while j < obs.len() && obs[j].group == obs[i].group {
            j += 1;
        }
        n += usize::from(j - i >= 2);
        i = j;
    }
    n
}

/// Bisect `ln k` for CC½ = `target`. `obs` must be sorted by group.
pub fn solve(obs: &[ShellObs], target: f64, relative_error: f64) -> Result<f64, String> {
    if n_groups(obs) < 10 {
        return Err(format!(
            "too few repeated reflections ({}) at the calibration resolution to set the \
             scale; collect more images, or give intensity.scale",
            n_groups(obs)
        ));
    }
    let (mut lo, mut hi) = (-80.0f64, 80.0f64);
    let at = |lk: f64| cc_half(obs, libm::exp(lk), relative_error);
    if at(hi) < target {
        return Err(format!(
            "CC½ = {target} cannot be reached at the calibration resolution (at most {:.3}); \
             lower intensity.cc_half, or reduce intensity.relative_error",
            at(hi)
        ));
    }
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if at(mid) < target {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    Ok(libm::exp(0.5 * (lo + hi)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_for_the_target() {
        // 200 reflections with Wilson-like intensities, 4 observations each.
        let mut obs = Vec::new();
        for j in 0..200u64 {
            let i = 1.0 + (j % 17) as f64 * 3.0;
            for m in 0..4 {
                obs.push(ShellObs {
                    group: j,
                    intensity: i,
                    g: 0.5 + 0.1 * f64::from(m),
                    background: 20.0,
                });
            }
        }
        let k = solve(&obs, 0.3, 0.0).unwrap();
        assert!((cc_half(&obs, k, 0.0) - 0.3).abs() < 1e-9);
        // Monotonic.
        assert!(cc_half(&obs, 2.0 * k, 0.0) > 0.3 && cc_half(&obs, 0.5 * k, 0.0) < 0.3);
    }
}
