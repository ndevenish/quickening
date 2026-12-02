//! Fast estimates for ranking basis vectors. The caller resolves close
//! comparisons using the original scalar cosine sum.

use crate::linalg::V3;
use std::arch::x86_64::*;

pub(super) fn estimate(rlps: &[V3], vectors: &[V3]) -> Option<Vec<f64>> {
    if !quicken_accel::avx2() || rlps.len() > 100_000 {
        return None;
    }
    let bounded = |values: &[V3], limit: f64| values.iter().flatten().all(|v| v.abs() <= limit);
    // Dot products are bounded by 3 * 8 * 128 = 3072 turns.
    if !bounded(rlps, 8.0) || !bounded(vectors, 128.0) {
        return None;
    }
    // SAFETY: quicken_accel::avx2 also checks FMA support.
    Some(unsafe { estimate_avx2(rlps, vectors) })
}

#[target_feature(enable = "avx2,fma")]
fn estimate_avx2(rlps: &[V3], vectors: &[V3]) -> Vec<f64> {
    let mut scores = Vec::with_capacity(vectors.len());
    for chunk in vectors.chunks(4) {
        let lane = |axis| {
            let mut x = [0.0; 4];
            for (x, v) in x.iter_mut().zip(chunk) {
                *x = v[axis];
            }
            _mm256_setr_pd(x[0], x[1], x[2], x[3])
        };
        let (x, y, z) = (lane(0), lane(1), lane(2));
        let mut sum = _mm256_setzero_pd();
        for r in rlps {
            let dot = _mm256_add_pd(
                _mm256_add_pd(
                    _mm256_mul_pd(_mm256_set1_pd(r[0]), x),
                    _mm256_mul_pd(_mm256_set1_pd(r[1]), y),
                ),
                _mm256_mul_pd(_mm256_set1_pd(r[2]), z),
            );
            sum = _mm256_add_pd(sum, cosine_turns(dot));
        }
        let mut lanes = [0.0; 4];
        // SAFETY: lanes has four writable doubles and the unaligned store
        // does not require any additional alignment.
        unsafe { _mm256_storeu_pd(lanes.as_mut_ptr(), sum) };
        scores.extend_from_slice(&lanes[..chunk.len()]);
    }
    scores
}

#[target_feature(enable = "avx2,fma")]
fn cosine_turns(turns: __m256d) -> __m256d {
    let half = _mm256_set1_pd(0.5);
    // Reduce to [0, 1/4] turns using cos symmetry. The 16th degree Taylor
    // polynomial has truncation error below 6e-13 for |angle| <= pi/2.
    let nearest = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(turns);
    let abs = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(turns, nearest));
    let folded = _mm256_sub_pd(half, abs);
    let angle = _mm256_mul_pd(
        _mm256_min_pd(abs, folded),
        _mm256_set1_pd(std::f64::consts::TAU),
    );
    let t = _mm256_mul_pd(angle, angle);
    let mut result = _mm256_set1_pd(1.0 / 20_922_789_888_000.0);
    for c in [
        -1.0 / 87_178_291_200.0,
        1.0 / 479_001_600.0,
        -1.0 / 3_628_800.0,
        1.0 / 40_320.0,
        -1.0 / 720.0,
        1.0 / 24.0,
        -0.5,
        1.0,
    ] {
        result = _mm256_fmadd_pd(result, t, _mm256_set1_pd(c));
    }
    let negative = _mm256_cmp_pd::<_CMP_GT_OQ>(abs, folded);
    _mm256_xor_pd(result, _mm256_and_pd(negative, _mm256_set1_pd(-0.0)))
}
