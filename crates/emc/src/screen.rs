//! The matrix screen (docs/quicken-emc-plan.md, Decision 9, packet 13). It ranks every
//! orientation of a global search with a second-order expansion of the score, so that
//! only each frame's best few are scored exactly.
//!
//! With log(1 + x) ≈ x − x²/2, frame k's background-free score at orientation j,
//! Σ K·log(1 + φW/b) − φS, becomes φA − ½φ²B − φS, where:
//! - A = Σ K·W/b and B = Σ K·W²/b² run over the frame's photons;
//! - S = Σ c·W runs over its unmasked pixels.
//!
//! Over φ ≥ 0 the optimum is (A − S)²/(2B), at φ = (A − S)/B when A > S, and otherwise 0.
//! The screen adds log w_j and ranks by that. Each W value serves every frame, so on the
//! GPU A, B and S are matrix products (packet 13's tensor-core kernel). This module is
//! the scalar reference: f32 terms summed in f64. With `Options::screen_clip`, counts
//! above it are clipped in A and B, so one bright pixel cannot decide the ranking.

use crate::quaternion::{M3, mat_vec};
use crate::reference::{FrameData, Problem};
use rayon::prelude::*;

/// The screen's score from its sums: log w_j plus the best quadratic gain over φ ≥ 0.
pub(crate) fn screen_score(a: f64, b: f64, s: f64, log_weight: f64) -> f64 {
    if a > s && b > 0. {
        log_weight + (a - s) * (a - s) / (2. * b)
    } else {
        log_weight
    }
}

/// A, B and S of every frame at one orientation: W is interpolated once per pixel and
/// read by every frame.
pub(crate) fn screen_sums(
    problem: &Problem<'_>,
    rotation: &M3,
    frames: &[&FrameData],
) -> Vec<[f64; 3]> {
    let pixels = problem.pixels;
    let table = &problem.store.table;
    let mut w = vec![0f32; pixels];
    let mut signal = 0f64;
    for (i, w) in w.iter_mut().enumerate() {
        *w = problem.model.sample(mat_vec(rotation, table.q[i]));
        signal += f64::from(table.correction[i] as f32 * *w);
    }
    frames
        .iter()
        .map(|data| {
            let (mut a, mut b) = (0f64, 0f64);
            for &(i, count, bg) in &data.photons {
                let count = count.min(problem.options.screen_clip);
                let w = w[i];
                a += f64::from(count * w / bg);
                b += f64::from(count * w * w / (bg * bg));
            }
            let masked: f64 = data
                .masked
                .iter()
                .map(|&i| f64::from(table.correction[i] as f32 * w[i]))
                .sum();
            [a, b, (signal - masked).max(0.)]
        })
        .collect()
}

/// Frames screened together on the CPU: their scores, one f32 per orientation each, are
/// held at once, and each interpolated W serves all of them.
const CHUNK: usize = 1024;

/// Each frame's `top` best orientations among `0..len` of `rotations`, by the screen
/// score, in ascending order. Ties go to the lower index.
pub(crate) fn screen(
    problem: &Problem<'_>,
    weights: &[f64],
    len: usize,
    frames: &[&FrameData],
    top: usize,
) -> Vec<Vec<u32>> {
    let mut out = Vec::with_capacity(frames.len());
    for chunk in frames.chunks(CHUNK) {
        let columns: Vec<Vec<f32>> = (0..len)
            .into_par_iter()
            .map(|j| {
                let log_weight = weights[j].ln();
                screen_sums(problem, &problem.rotations[j], chunk)
                    .into_iter()
                    .map(|[a, b, s]| screen_score(a, b, s, log_weight) as f32)
                    .collect()
            })
            .collect();
        out.par_extend(
            (0..chunk.len())
                .into_par_iter()
                .map(|k| best(len, |j| columns[j][k], top)),
        );
    }
    out
}

/// Each frame's `top` best orientations of `sampling` by the screen (on the CPU), in
/// ascending order: the screen alone, for checks against the exact search.
pub fn top_orientations(
    model: &crate::model::Model,
    store: &crate::store::FrameStore,
    sampling: &crate::sampling::Sampling,
    d_min: f64,
    top: usize,
    screen_clip: f32,
) -> Result<Vec<Vec<u32>>, String> {
    let mut searches = vec![Some(Vec::new()); store.frames.len()];
    crate::reference::screen_searches(
        model,
        store,
        sampling,
        sampling.len(),
        &mut searches,
        d_min,
        top,
        screen_clip,
        #[cfg(feature = "cuda")]
        None,
    )?;
    Ok(searches
        .into_iter()
        .map(Option::unwrap_or_default)
        .collect())
}

/// The `top` highest of `len` scores (ties to the lower index, NaN lowest), ascending by
/// index.
pub(crate) fn best(len: usize, score: impl Fn(usize) -> f32, top: usize) -> Vec<u32> {
    let mut order: Vec<u32> = (0..len as u32).collect();
    let value = |j: u32| {
        let x = score(j as usize);
        if x.is_nan() { f32::NEG_INFINITY } else { x }
    };
    if top < len {
        order.select_nth_unstable_by(top, |&a, &b| value(b).total_cmp(&value(a)).then(a.cmp(&b)));
        order.truncate(top);
    }
    order.sort_unstable();
    order
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn best_keeps_the_highest_scores() {
        let scores = [0.5f32, -1., 3., 3., f32::NAN, 2., -0.];
        assert_eq!(best(scores.len(), |j| scores[j], 3), vec![2, 3, 5]);
        assert_eq!(best(scores.len(), |j| scores[j], 1), vec![2]);
        assert_eq!(best(3, |j| scores[j], 10), vec![0, 1, 2]);
    }

    #[test]
    fn score_is_the_quadratic_optimum() {
        // φA − ½φ²B − φS at φ = (A − S)/B.
        let (a, b, s) = (5., 2., 1.);
        let phi = (a - s) / b;
        let direct = phi * a - 0.5 * phi * phi * b - phi * s;
        assert!((screen_score(a, b, s, 0.) - direct).abs() < 1e-12);
        assert_eq!(screen_score(1., 2., 3., -1.), -1.);
    }
}
