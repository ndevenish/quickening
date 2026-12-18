//! Project one reciprocal-space point onto four directions in each iteration.

use crate::linalg::V3;
use std::arch::x86_64::*;

/// Return the lane-wise extrema, keeping each point's four projections in
/// the original point order for histogram construction.
///
/// # Safety
///
/// The caller must check AVX2 support.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn project_four(
    rlps: &[V3],
    dirs: &[V3; 4],
    projections: &mut Vec<[f64; 4]>,
) -> ([f64; 4], [f64; 4]) {
    let column = |axis| _mm256_setr_pd(dirs[0][axis], dirs[1][axis], dirs[2][axis], dirs[3][axis]);
    let (x, y, z) = (column(0), column(1), column(2));
    let mut low = _mm256_set1_pd(f64::INFINITY);
    let mut high = _mm256_set1_pd(f64::NEG_INFINITY);
    projections.resize(rlps.len(), [0.0; 4]);
    for (r, out) in rlps.iter().zip(projections) {
        // Match scalar dot-product association and rounding. Fusing a multiply
        // and add can move a projection across a histogram bin boundary.
        let dot = _mm256_add_pd(
            _mm256_add_pd(
                _mm256_mul_pd(_mm256_set1_pd(r[0]), x),
                _mm256_mul_pd(_mm256_set1_pd(r[1]), y),
            ),
            _mm256_mul_pd(_mm256_set1_pd(r[2]), z),
        );
        // Putting the old extrema second retains them when dot is NaN.
        low = _mm256_min_pd(dot, low);
        high = _mm256_max_pd(dot, high);
        // SAFETY: out holds four writable doubles. No alignment is required.
        unsafe { _mm256_storeu_pd(out.as_mut_ptr(), dot) };
    }
    let (mut lows, mut highs) = ([0.0; 4], [0.0; 4]);
    // SAFETY: both arrays hold four writable doubles.
    unsafe {
        _mm256_storeu_pd(lows.as_mut_ptr(), low);
        _mm256_storeu_pd(highs.as_mut_ptr(), high);
    }
    (lows, highs)
}

/// [`project_four`] for eight directions.
///
/// # Safety
///
/// The caller must check AVX-512F support.
#[target_feature(enable = "avx512f")]
pub(super) unsafe fn project_eight(
    rlps: &[V3],
    dirs: &[V3; 8],
    projections: &mut Vec<[f64; 8]>,
) -> ([f64; 8], [f64; 8]) {
    let column = |axis: usize| {
        let d = dirs.map(|d| d[axis]);
        _mm512_setr_pd(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7])
    };
    let (x, y, z) = (column(0), column(1), column(2));
    let mut low = _mm512_set1_pd(f64::INFINITY);
    let mut high = _mm512_set1_pd(f64::NEG_INFINITY);
    projections.resize(rlps.len(), [0.0; 8]);
    for (r, out) in rlps.iter().zip(projections) {
        // The scalar association and rounding, as in project_four.
        let dot = _mm512_add_pd(
            _mm512_add_pd(
                _mm512_mul_pd(_mm512_set1_pd(r[0]), x),
                _mm512_mul_pd(_mm512_set1_pd(r[1]), y),
            ),
            _mm512_mul_pd(_mm512_set1_pd(r[2]), z),
        );
        // Old extrema second, as in project_four, to keep them when dot is NaN.
        low = _mm512_min_pd(dot, low);
        high = _mm512_max_pd(dot, high);
        // SAFETY: out holds eight writable doubles. No alignment is required.
        unsafe { _mm512_storeu_pd(out.as_mut_ptr(), dot) };
    }
    let (mut lows, mut highs) = ([0.0; 8], [0.0; 8]);
    // SAFETY: both arrays hold eight writable doubles.
    unsafe {
        _mm512_storeu_pd(lows.as_mut_ptr(), low);
        _mm512_storeu_pd(highs.as_mut_ptr(), high);
    }
    (lows, highs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dot;

    fn points() -> Vec<V3> {
        (0..97)
            .map(|i| {
                let t = f64::from(i) + 0.3;
                [t.sin(), (2.1 * t).cos(), (0.7 * t).sin()]
            })
            .collect()
    }

    const DIRS: [V3; 8] = [
        [0.125, -0.513, 0.883],
        [0.391, 0.612, -0.854],
        [0.213, -0.623, -0.684],
        [0.835, 0.908, -0.393],
        [-0.731, 0.052, 0.680],
        [0.004, 0.999, -0.031],
        [-0.577, -0.577, 0.577],
        [0.902, -0.301, 0.310],
    ];

    #[test]
    fn projections_and_extrema_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let rlps = points();
        let dirs: [V3; 4] = DIRS[..4].try_into().unwrap();
        let mut projections = Vec::new();
        // SAFETY: AVX2 was checked above.
        let (low, high) = unsafe { project_four(&rlps, &dirs, &mut projections) };
        check(&rlps, &dirs, &projections, &low, &high);
    }

    #[test]
    fn eight_projections_and_extrema_match_scalar() {
        if !std::arch::is_x86_feature_detected!("avx512f") {
            return;
        }
        let rlps = points();
        let mut projections = Vec::new();
        // SAFETY: AVX-512F was checked above.
        let (low, high) = unsafe { project_eight(&rlps, &DIRS, &mut projections) };
        check(&rlps, &DIRS, &projections, &low, &high);
    }

    fn check<const N: usize>(
        rlps: &[V3],
        dirs: &[V3; N],
        projections: &[[f64; N]],
        low: &[f64; N],
        high: &[f64; N],
    ) {
        for (lane, &dir) in dirs.iter().enumerate() {
            let expected: Vec<_> = rlps.iter().map(|&r| dot(r, dir)).collect();
            for (row, value) in projections.iter().zip(&expected) {
                assert_eq!(row[lane].to_bits(), value.to_bits());
            }
            assert_eq!(
                low[lane],
                expected.iter().copied().fold(f64::INFINITY, f64::min)
            );
            assert_eq!(
                high[lane],
                expected.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            );
        }
    }
}
