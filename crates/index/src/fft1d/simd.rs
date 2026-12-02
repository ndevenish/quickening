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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::linalg::dot;

    #[test]
    fn projections_and_extrema_match_scalar() {
        if !quicken_accel::avx2() {
            return;
        }
        let rlps: Vec<_> = (0..97)
            .map(|i| {
                let t = f64::from(i) + 0.3;
                [t.sin(), (2.1 * t).cos(), (0.7 * t).sin()]
            })
            .collect();
        let dirs = [
            [0.125, -0.513, 0.883],
            [0.391, 0.612, -0.854],
            [0.213, -0.623, -0.684],
            [0.835, 0.908, -0.393],
        ];
        let mut projections = Vec::new();
        // SAFETY: AVX2 was checked above.
        let (low, high) = unsafe { project_four(&rlps, &dirs, &mut projections) };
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
