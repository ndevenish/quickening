//! FFT3D indexing uses the squared real part of a forward transform.
//! Keep only the non-redundant half of the last axis.
use realfft::{RealFftPlanner, num_complex::Complex};
use rustfft::FftPlanner;

pub fn transform(grid: &mut [f64], n: usize) {
    assert!(n > 1 && grid.len() == n * n * n);
    let h = n / 2 + 1;
    let real = RealFftPlanner::new().plan_fft_forward(n);
    let complex = FftPlanner::new().plan_fft_forward(n);
    let mut scratch = vec![
        Complex::default();
        real.get_scratch_len()
            .max(complex.get_inplace_scratch_len())
    ];
    let mut half = vec![Complex::default(); n * n * h];
    for (src, dst) in grid.chunks_exact_mut(n).zip(half.chunks_exact_mut(h)) {
        real.process_with_scratch(src, dst, &mut scratch)
            .expect("FFT dimensions");
    }
    // Gather a short tile of neighbouring columns at once to reuse cache lines.
    const TILE: usize = 8;
    let mut lines = vec![Complex::default(); TILE * n];
    for stride in [h, n * h] {
        for slab in half.chunks_exact_mut(stride * n) {
            for start in (0..stride).step_by(TILE) {
                let width = TILE.min(stride - start);
                let work = &mut lines[..width * n];
                for (i, row) in slab.chunks_exact(stride).enumerate() {
                    for (line, &v) in work.chunks_exact_mut(n).zip(&row[start..]) {
                        line[i] = v;
                    }
                }
                complex.process_with_scratch(work, &mut scratch);
                for (i, row) in slab.chunks_exact_mut(stride).enumerate() {
                    for (line, v) in work.chunks_exact(n).zip(&mut row[start..]) {
                        *v = line[i];
                    }
                }
            }
        }
    }
    for (i, row) in grid.chunks_exact_mut(n).enumerate() {
        let opposite = ((n - i / n) % n * n + (n - i % n) % n) * h;
        for (v, x) in row[..h].iter_mut().zip(&half[i * h..]) {
            *v = x.re * x.re;
        }
        for (z, v) in row.iter_mut().enumerate().skip(h) {
            let x = half[opposite + n - z].re;
            *v = x * x;
        }
    }
}

/// # Safety
/// grid must point to an exclusive contiguous n³ array of doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quicken_fft3d_v1(grid: *mut f64, n: usize) {
    // SAFETY: the caller passes a writable cubic NumPy buffer.
    transform(
        unsafe { std::slice::from_raw_parts_mut(grid, n * n * n) },
        n,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shifted_delta_matches_direct_transform() {
        for n in [3, 4, 5, 8, 16, 25] {
            let mut data = vec![0.; n * n * n];
            data[n * n + 2 * n + 1] = 2.;
            data[0] = 0.5;
            transform(&mut data, n);
            for (i, x) in data.into_iter().enumerate() {
                let k = i / n / n + 2 * (i / n % n) + i % n;
                let expected =
                    (0.5 + 2. * (std::f64::consts::TAU * k as f64 / n as f64).cos()).powi(2);
                assert!((x - expected).abs() < 1e-11);
            }
        }
    }
}
