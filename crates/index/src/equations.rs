//! Weighted least squares for refinement blocks. Match scitbx's packed
//! upper triangle and row order so vector width cannot affect rejection tests.
quicken_accel::multiversion! {
    pub(crate) fn update(sparse:bool,jacobian: &[f64], residual: &[f64], weight: &[f64], matrix: &mut [f64], rhs: &mut [f64]) {
        let n = rhs.len();
        assert_eq!(jacobian.len(), n * residual.len());
        assert_eq!(weight.len(), residual.len());
        assert_eq!(matrix.len(), n * (n + 1) / 2);
        for ((row, &r), &w) in jacobian.chunks_exact(n).zip(residual).zip(weight) {
            let mut tail = &mut *matrix;
            for (i, b) in rhs.iter_mut().enumerate() {
                let a = w * row[i];
                // Sparse scitbx computes Jᵀ(Wr), dense computes (JᵀW)r.
                *b += if sparse { row[i] * -(w*r) } else { a * -r };
                let (dst, next) = tail.split_at_mut(n-i);
                tail = next;
                // A dense scan-varying row has many samples outside the
                // local smoother support. Skip their entire triangular row.
                if a != 0.0 {
                    for (v,&x) in dst.iter_mut().zip(&row[i..]) {
                        *v += a * x;
                    }
                }
            }
        }
    }
}

/// Vector width that [`accumulate`] pads rows to.
pub(crate) const LANES: usize = 8;

/// Add rows of `k` columns, stored with a row stride of `stride` (a multiple
/// of [`LANES`], zero past `k`), to a square block matrix with the same
/// stride, like `update(false, ..)` on its upper triangle.
///
/// Row `i` of the matrix is updated from column `i` rounded down to
/// [`LANES`], so every update is whole aligned vectors; entries left of the
/// diagonal are scratch. Each entry adds `a * x` (multiply, then add, no
/// fused multiply-add) in row order, so the AVX2 and AVX-512 paths are
/// identical to the scalar reference, whose upper triangle equals `update`.
pub(crate) fn accumulate(
    k: usize,
    stride: usize,
    jacobian: &[f64],
    residual: &[f64],
    weight: &[f64],
    matrix: &mut [f64],
    rhs: &mut [f64],
) {
    assert!(stride.is_multiple_of(LANES) && stride >= k);
    assert_eq!(jacobian.len(), stride * residual.len());
    assert_eq!(weight.len(), residual.len());
    assert_eq!(matrix.len(), k * stride);
    assert_eq!(rhs.len(), k);
    #[cfg(target_arch = "x86_64")]
    {
        if quicken_accel::avx512() {
            // SAFETY: the AVX-512 level includes F.
            return unsafe { accumulate_avx512(stride, jacobian, residual, weight, matrix, rhs) };
        }
        if quicken_accel::avx2() {
            // SAFETY: AVX2 is supported.
            return unsafe { accumulate_avx2(stride, jacobian, residual, weight, matrix, rhs) };
        }
    }
    accumulate_scalar(stride, jacobian, residual, weight, matrix, rhs);
}

/// Rows added together in one pass over a matrix row: one observation's.
const GROUP: usize = 3;

/// The reference for [`accumulate`].
pub(crate) fn accumulate_scalar(
    stride: usize,
    jacobian: &[f64],
    residual: &[f64],
    weight: &[f64],
    matrix: &mut [f64],
    rhs: &mut [f64],
) {
    accumulate_with(
        stride,
        jacobian,
        residual,
        weight,
        matrix,
        rhs,
        |dst, a, x, from| {
            for (j, v) in dst.iter_mut().enumerate() {
                let mut s = *v;
                for (r, &a) in a.iter().enumerate() {
                    s += a * x[r * stride + from + j];
                }
                *v = s;
            }
        },
    );
}

/// Calls `row_update(dst, a, rows, from)` for each matrix row with a
/// non-zero weight, where `dst` is the row from column `from` and
/// entry `j` must add `a[r] * rows[r * stride + from + j]` for each `r` in order.
#[inline(always)]
fn accumulate_with(
    stride: usize,
    jacobian: &[f64],
    residual: &[f64],
    weight: &[f64],
    matrix: &mut [f64],
    rhs: &mut [f64],
    row_update: impl Fn(&mut [f64], &[f64], &[f64], usize),
) {
    for ((rows, res), wts) in jacobian
        .chunks(GROUP * stride)
        .zip(residual.chunks(GROUP))
        .zip(weight.chunks(GROUP))
    {
        let m = res.len();
        for (i, (dst, b)) in matrix
            .chunks_exact_mut(stride)
            .zip(rhs.iter_mut())
            .enumerate()
        {
            let mut a = [0.; GROUP];
            for r in 0..m {
                a[r] = wts[r] * rows[r * stride + i];
                *b += a[r] * -res[r];
            }
            if a[..m].iter().any(|&a| a != 0.0) {
                let from = i / LANES * LANES;
                row_update(&mut dst[from..], &a[..m], rows, from);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
fn accumulate_avx512(
    stride: usize,
    jacobian: &[f64],
    residual: &[f64],
    weight: &[f64],
    matrix: &mut [f64],
    rhs: &mut [f64],
) {
    use std::arch::x86_64::*;
    accumulate_with(
        stride,
        jacobian,
        residual,
        weight,
        matrix,
        rhs,
        |dst, a, x, from| {
            for (c, v) in dst.as_chunks_mut::<8>().0.iter_mut().enumerate() {
                let j = from + 8 * c;
                // SAFETY: `v` and each row slice hold eight doubles; loads and
                // stores are unaligned.
                unsafe {
                    let mut sum = _mm512_loadu_pd(v.as_ptr());
                    for (r, &a) in a.iter().enumerate() {
                        let x = _mm512_loadu_pd(x[r * stride + j..][..8].as_ptr());
                        sum = _mm512_add_pd(sum, _mm512_mul_pd(_mm512_set1_pd(a), x));
                    }
                    _mm512_storeu_pd(v.as_mut_ptr(), sum);
                }
            }
        },
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn accumulate_avx2(
    stride: usize,
    jacobian: &[f64],
    residual: &[f64],
    weight: &[f64],
    matrix: &mut [f64],
    rhs: &mut [f64],
) {
    use std::arch::x86_64::*;
    accumulate_with(
        stride,
        jacobian,
        residual,
        weight,
        matrix,
        rhs,
        |dst, a, x, from| {
            for (c, v) in dst.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let j = from + 4 * c;
                // SAFETY: `v` and each row slice hold four doubles; loads and
                // stores are unaligned.
                unsafe {
                    let mut sum = _mm256_loadu_pd(v.as_ptr());
                    for (r, &a) in a.iter().enumerate() {
                        let x = _mm256_loadu_pd(x[r * stride + j..][..4].as_ptr());
                        sum = _mm256_add_pd(sum, _mm256_mul_pd(_mm256_set1_pd(a), x));
                    }
                    _mm256_storeu_pd(v.as_mut_ptr(), sum);
                }
            }
        },
    );
}

/// Add a DIALS block to existing equations from contiguous buffers.
///
/// # Safety
/// Pointers must be aligned and valid for row-major f64 arrays of lengths
/// rows*cols, rows, rows, cols*(cols+1)/2 and cols respectively. Outputs
/// must be exclusively borrowed and disjoint from all other buffers.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn quicken_equations_v2(
    sparse: bool,
    rows: usize,
    cols: usize,
    j: *const f64,
    r: *const f64,
    w: *const f64,
    m: *mut f64,
    b: *mut f64,
) {
    use std::slice::{from_raw_parts as read, from_raw_parts_mut as write};
    if rows == 0 || cols == 0 {
        return;
    }
    // SAFETY: The Python binding checks shapes, type, contiguity and
    // writability and retains each owning array until this call returns.
    unsafe {
        update(
            sparse,
            read(j, rows * cols),
            read(r, rows),
            read(w, rows),
            write(m, cols * (cols + 1) / 2),
            write(b, cols),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn varying_blocks_weight_residuals_first() {
        let mut a = [0.; 6];
        let mut b = [0.; 3];
        let j = [1., 0., 0.1, 0., 0.2, 0.3];
        update(true, &j, &[0.3, 0.7], &[0.2, 0.1], &mut a, &mut b);
        assert_eq!(
            b,
            [
                -(0.2 * 0.3),
                -0.2 * (0.1 * 0.7),
                -0.1 * (0.2 * 0.3) - 0.3 * (0.1 * 0.7)
            ]
        );
        assert_eq!(
            a,
            [
                0.2,
                0.,
                0.2 * 0.1,
                0.1 * 0.2 * 0.2,
                0.1 * 0.2 * 0.3,
                0.2 * 0.1 * 0.1 + 0.1 * 0.3 * 0.3
            ]
        );
    }

    #[test]
    fn packed_updates_preserve_order_and_prior_blocks() {
        for n in 1..=65 {
            let j: Vec<_> = (0..7 * n).map(|i| ((i % 13) as f64 - 6.) / 3.).collect();
            let mut a = vec![0.1; n * (n + 1) / 2];
            let mut b = vec![1.; n];
            let mut expected = a.clone();
            let mut rhs = b.clone();
            let w = [1., 2., 0., 3., 0.1, 1., 2.];
            let r = [-1., 2., 3., 0., 4., 5., 6.];
            for k in 0..7 {
                let mut p = 0;
                for i in 0..n {
                    rhs[i] += w[k] * j[k * n + i] * -r[k];
                    for l in i..n {
                        expected[p] += w[k] * j[k * n + i] * j[k * n + l];
                        p += 1;
                    }
                }
            }
            update(false, &j, &r, &w, &mut a, &mut b);
            assert_eq!(a, expected);
            assert_eq!(b, rhs);
        }
    }

    #[test]
    fn padded_accumulation_matches_row_updates() {
        for k in [1usize, 2, 3, 7, 8, 9, 31, 70] {
            let stride = k.div_ceil(LANES) * LANES;
            for rows in [1, 3, 7, 8, 9, 24, 25] {
                let j: Vec<_> = (0..rows * k)
                    .map(|i| ((i * 7919 % 23) as f64 - 11.) / 7. * (i % 5 != 2) as u8 as f64)
                    .collect();
                let r: Vec<_> = (0..rows).map(|i| (i as f64 - 4.) / 3.).collect();
                let w: Vec<_> = (0..rows).map(|i| [0.5, 2., 0., 1.25][i % 4]).collect();
                let mut ea = vec![0.25; k * (k + 1) / 2];
                let mut eb = vec![-1.; k];
                let mut b = eb.clone();
                update(false, &j, &r, &w, &mut ea, &mut eb);
                let mut padded = vec![0.; rows * stride];
                for (dst, src) in padded.chunks_exact_mut(stride).zip(j.chunks_exact(k)) {
                    dst[..k].copy_from_slice(src);
                }
                let mut a = vec![0.25; k * stride];
                let (mut sa, mut sb) = (a.clone(), b.clone());
                accumulate(k, stride, &padded, &r, &w, &mut a, &mut b);
                accumulate_scalar(stride, &padded, &r, &w, &mut sa, &mut sb);
                assert_eq!((&a, &b), (&sa, &sb), "SIMD k={k} rows={rows}");
                let upper: Vec<_> = (0..k)
                    .flat_map(|i| a[i * stride + i..i * stride + k].to_vec())
                    .collect();
                assert_eq!(upper, ea, "k={k} rows={rows}");
                assert_eq!(b, eb, "k={k} rows={rows}");
            }
        }
    }
}
