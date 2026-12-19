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
}
