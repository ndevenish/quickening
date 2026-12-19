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
    if quicken_accel::avx512() {
        // SAFETY: the AVX-512 level includes F and DQ.
        return Some(unsafe { estimate_avx512(rlps, vectors) });
    }
    // SAFETY: quicken_accel::avx2 also checks FMA support.
    Some(unsafe { estimate_avx2(rlps, vectors) })
}

/// [`estimate_avx2`] for eight vectors at a time; each lane computes exactly as there.
#[target_feature(enable = "avx512f,avx512dq")]
fn estimate_avx512(rlps: &[V3], vectors: &[V3]) -> Vec<f64> {
    let mut scores = Vec::with_capacity(vectors.len());
    for chunk in vectors.chunks(8) {
        let lane = |axis| {
            let mut x = [0.0; 8];
            for (x, v) in x.iter_mut().zip(chunk) {
                *x = v[axis];
            }
            _mm512_setr_pd(x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7])
        };
        let (x, y, z) = (lane(0), lane(1), lane(2));
        let mut sum = _mm512_setzero_pd();
        for r in rlps {
            let dot = _mm512_add_pd(
                _mm512_add_pd(
                    _mm512_mul_pd(_mm512_set1_pd(r[0]), x),
                    _mm512_mul_pd(_mm512_set1_pd(r[1]), y),
                ),
                _mm512_mul_pd(_mm512_set1_pd(r[2]), z),
            );
            sum = _mm512_add_pd(sum, cosine_turns_avx512(dot));
        }
        let mut lanes = [0.0; 8];
        // SAFETY: lanes has eight writable doubles; the store is unaligned.
        unsafe { _mm512_storeu_pd(lanes.as_mut_ptr(), sum) };
        scores.extend_from_slice(&lanes[..chunk.len()]);
    }
    scores
}

/// [`cosine_turns`] on eight lanes.
#[target_feature(enable = "avx512f,avx512dq")]
fn cosine_turns_avx512(turns: __m512d) -> __m512d {
    let half = _mm512_set1_pd(0.5);
    let sign = _mm512_set1_pd(-0.0);
    let nearest = _mm512_roundscale_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(turns);
    let abs = _mm512_andnot_pd(sign, _mm512_sub_pd(turns, nearest));
    let folded = _mm512_sub_pd(half, abs);
    let angle = _mm512_mul_pd(
        _mm512_min_pd(abs, folded),
        _mm512_set1_pd(std::f64::consts::TAU),
    );
    let t = _mm512_mul_pd(angle, angle);
    let mut result = _mm512_set1_pd(1.0 / 20_922_789_888_000.0);
    for c in COEFFICIENTS {
        result = _mm512_fmadd_pd(result, t, _mm512_set1_pd(c));
    }
    let negative = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(abs, folded);
    _mm512_mask_xor_pd(result, negative, result, sign)
}

/// The Taylor coefficients after the leading `1/16!`, highest degree first.
const COEFFICIENTS: [f64; 8] = [
    -1.0 / 87_178_291_200.0,
    1.0 / 479_001_600.0,
    -1.0 / 3_628_800.0,
    1.0 / 40_320.0,
    -1.0 / 720.0,
    1.0 / 24.0,
    -0.5,
    1.0,
];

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
    for c in COEFFICIENTS {
        result = _mm256_fmadd_pd(result, t, _mm256_set1_pd(c));
    }
    let negative = _mm256_cmp_pd::<_CMP_GT_OQ>(abs, folded);
    _mm256_xor_pd(result, _mm256_and_pd(negative, _mm256_set1_pd(-0.0)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs() -> (Vec<V3>, Vec<V3>) {
        let rlps = (0..301)
            .map(|i| {
                let t = f64::from(i) + 0.17;
                [0.4 * t.sin(), 0.3 * (1.7 * t).cos(), 0.2 * (0.9 * t).sin()]
            })
            .collect();
        // 21 vectors: two full groups of eight and a partial one, at both widths.
        let vectors = (0..21)
            .map(|i| {
                let t = f64::from(i) * 0.61 + 0.05;
                [
                    40.0 * t.cos(),
                    55.0 * (1.3 * t).sin(),
                    70.0 * (0.4 * t).cos(),
                ]
            })
            .collect();
        (rlps, vectors)
    }

    #[test]
    fn avx2_estimate_is_close_to_the_cosine_sum() {
        if !(std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma"))
        {
            return;
        }
        let (rlps, vectors) = inputs();
        // SAFETY: AVX2 and FMA were checked above.
        let got = unsafe { estimate_avx2(&rlps, &vectors) };
        for (v, g) in vectors.iter().zip(got) {
            let exact: f64 = rlps
                .iter()
                .map(|r| (std::f64::consts::TAU * (r[0] * v[0] + r[1] * v[1] + r[2] * v[2])).cos())
                .sum();
            assert!((g - exact).abs() < 1e-9, "{g} {exact}");
        }
    }

    #[test]
    fn avx512_estimate_matches_avx2() {
        let has = |f: &[bool]| f.iter().all(|&b| b);
        if !has(&[
            std::arch::is_x86_feature_detected!("avx2"),
            std::arch::is_x86_feature_detected!("fma"),
            std::arch::is_x86_feature_detected!("avx512f"),
            std::arch::is_x86_feature_detected!("avx512dq"),
        ]) {
            return;
        }
        let (rlps, vectors) = inputs();
        // SAFETY: the features were checked above.
        let (a, b) = unsafe {
            (
                estimate_avx2(&rlps, &vectors),
                estimate_avx512(&rlps, &vectors),
            )
        };
        let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&a), bits(&b));
    }
}
