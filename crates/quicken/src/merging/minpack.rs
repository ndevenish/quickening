//! MINPACK's `lmdif`, as scipy 1.18 runs it (`scipy/optimize/src/minpack.c`,
//! a C translation of the 1980 Fortran by Garbow, Hillstrom and Moré), for
//! `scipy.optimize.curve_fit(method="lm")` without a Jacobian: Levenberg–
//! Marquardt with a forward-difference Jacobian and internal scaling
//! (`mode = 1`, no `diag`).
//!
//! DIALS' CC½ resolution fit stops at scipy's default tolerances
//! (`ftol = xtol = 1.49012e-8`), 1e-7 to 1e-5 relative from the converged
//! optimum on the parity fixtures, so matching its limit means taking the
//! same steps: every routine here follows the C line for line, in the same
//! order of operations, with column-major matrices as in the C.

/// `np.finfo(np.float64).eps`.
const EPSMCH: f64 = 2.220446049250313e-16;
/// `np.finfo(np.float64).tiny`.
const DWARF: f64 = 2.2250738585072014e-308;

/// The result of [`lmdif`].
#[derive(Debug, Clone, PartialEq)]
pub struct Lmdif {
    /// The final estimate.
    pub x: Vec<f64>,
    /// The functions at `x`.
    pub fvec: Vec<f64>,
    /// MINPACK's termination code: 0 improper input; 1 to 4 converged
    /// (relative reduction, relative step, both, gradient); 5 `maxfev`
    /// reached; 6 to 8 a tolerance too small.
    pub info: i32,
    /// The number of function evaluations.
    pub nfev: usize,
}

/// The tolerances and limits of [`lmdif`], with scipy `leastsq`'s defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Settings {
    pub ftol: f64,
    pub xtol: f64,
    pub gtol: f64,
    /// 0 for scipy's default, 200 × (n + 1).
    pub maxfev: usize,
    pub epsfcn: f64,
    pub factor: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            ftol: 1.49012e-8,
            xtol: 1.49012e-8,
            gtol: 0.0,
            maxfev: 0,
            // leastsq passes finfo(dtype).eps when epsfcn is None.
            epsfcn: EPSMCH,
            factor: 100.0,
        }
    }
}

/// Minimise Σ fᵢ(x)² over x, from `x0`, for `m` functions that `fcn` writes
/// into its second argument.
pub fn lmdif(
    mut fcn: impl FnMut(&[f64], &mut [f64]),
    m: usize,
    x0: &[f64],
    settings: Settings,
) -> Lmdif {
    let n = x0.len();
    let Settings {
        ftol,
        xtol,
        gtol,
        maxfev,
        epsfcn,
        factor,
    } = settings;
    let maxfev = if maxfev == 0 { 200 * (n + 1) } else { maxfev };
    let mut x = x0.to_vec();
    let mut fvec = vec![0.0; m];
    let ldfjac = m;
    let mut fjac = vec![0.0; m * n];
    let mut ipvt = vec![0usize; n];
    let mut qtf = vec![0.0; n];
    let mut diag = vec![0.0; n];
    let (mut wa1, mut wa2, mut wa3, mut wa4) =
        (vec![0.0; n], vec![0.0; n], vec![0.0; n], vec![0.0; m]);
    let mut info = 0;
    let mut nfev = 0;
    let done = |x: Vec<f64>, fvec: Vec<f64>, info: i32, nfev: usize| Lmdif {
        x,
        fvec,
        info,
        nfev,
    };

    if n == 0 || m < n || ftol < 0.0 || xtol < 0.0 || gtol < 0.0 || factor <= 0.0 {
        return done(x, fvec, info, nfev);
    }
    // Evaluate the function at the starting point and calculate its norm.
    fcn(&x, &mut fvec);
    nfev = 1;
    let mut fnorm = enorm(&fvec);
    // Initialize the Levenberg–Marquardt parameter and iteration counter.
    let mut par = 0.0;
    let mut iter = 1;
    let mut delta = 0.0;
    let mut xnorm = 0.0;
    loop {
        // Calculate the Jacobian matrix.
        fdjac2(
            &mut fcn, m, n, &mut x, &fvec, &mut fjac, ldfjac, epsfcn, &mut wa4,
        );
        nfev += n;
        // Compute the QR factorization of the Jacobian.
        qrfac(
            m, n, &mut fjac, ldfjac, true, &mut ipvt, &mut wa1, &mut wa2, &mut wa3,
        );
        // On the first iteration, scale according to the norms of the
        // columns of the initial Jacobian (mode 1).
        if iter == 1 {
            for j in 0..n {
                diag[j] = wa2[j];
                if wa2[j] == 0.0 {
                    diag[j] = 1.0;
                }
            }
            // Calculate the norm of the scaled x and initialize the step bound.
            for j in 0..n {
                wa3[j] = diag[j] * x[j];
            }
            xnorm = enorm(&wa3[..n]);
            delta = factor * xnorm;
            if delta == 0.0 {
                delta = factor;
            }
        }
        // Form (q.T)*fvec and store the first n components in qtf.
        wa4[..m].copy_from_slice(&fvec[..m]);
        for j in 0..n {
            if fjac[j + ldfjac * j] != 0.0 {
                let mut ssum = 0.0;
                for i in j..m {
                    ssum += fjac[i + ldfjac * j] * wa4[i];
                }
                let temp = -ssum / fjac[j + ldfjac * j];
                for i in j..m {
                    wa4[i] += fjac[i + ldfjac * j] * temp;
                }
            }
            fjac[j + ldfjac * j] = wa1[j];
            qtf[j] = wa4[j];
        }
        // Compute the norm of the scaled gradient.
        let mut gnorm: f64 = 0.0;
        if fnorm != 0.0 {
            for j in 0..n {
                let l = ipvt[j];
                if wa2[l] != 0.0 {
                    let mut ssum = 0.0;
                    for i in 0..=j {
                        ssum += fjac[i + ldfjac * j] * (qtf[i] / fnorm);
                    }
                    gnorm = gnorm.max((ssum / wa2[l]).abs());
                }
            }
        }
        // Test for convergence of the gradient norm.
        if gnorm <= gtol {
            info = 4;
        }
        if info != 0 {
            return done(x, fvec, info, nfev);
        }
        // Rescale if necessary.
        for j in 0..n {
            diag[j] = diag[j].max(wa2[j]);
        }
        // The inner loop.
        loop {
            // Determine the Levenberg–Marquardt parameter.
            lmpar(
                n, &mut fjac, ldfjac, &ipvt, &diag, &qtf, delta, &mut par, &mut wa1, &mut wa2,
                &mut wa3, &mut wa4,
            );
            // Store the direction p and x + p. Calculate the norm of p.
            for j in 0..n {
                wa1[j] = -wa1[j];
                wa2[j] = x[j] + wa1[j];
                wa3[j] = diag[j] * wa1[j];
            }
            let pnorm = enorm(&wa3[..n]);
            // On the first iteration, adjust the initial step bound.
            if iter == 1 {
                delta = delta.min(pnorm);
            }
            // Evaluate the function at x + p and calculate its norm.
            fcn(&wa2[..n], &mut wa4[..m]);
            nfev += 1;
            let fnorm1 = enorm(&wa4[..m]);
            // Compute the scaled actual reduction.
            let actred = if 0.1 * fnorm1 < fnorm {
                1.0 - square(fnorm1 / fnorm)
            } else {
                -1.0
            };
            // Compute the scaled predicted reduction and the scaled
            // directional derivative.
            for j in 0..n {
                wa3[j] = 0.0;
                let l = ipvt[j];
                let temp = wa1[l];
                for i in 0..=j {
                    wa3[i] += fjac[i + ldfjac * j] * temp;
                }
            }
            let temp1 = enorm(&wa3[..n]) / fnorm;
            let temp2 = (par.sqrt() * pnorm) / fnorm;
            let prered = temp1 * temp1 + temp2 * temp2 / 0.5;
            let dirder = -(temp1 * temp1 + temp2 * temp2);
            // Compute the ratio of the actual to the predicted reduction.
            let ratio = if prered != 0.0 { actred / prered } else { 0.0 };
            // Update the step bound.
            if ratio <= 0.25 {
                let mut temp = if actred < 0.0 {
                    (0.5 * dirder) / (dirder + 0.5 * actred)
                } else {
                    0.5
                };
                if 0.1 * fnorm1 >= fnorm || temp < 0.1 {
                    temp = 0.1;
                }
                delta = temp * delta.min(pnorm / 0.1);
                par /= temp;
            } else if par == 0.0 || ratio >= 0.75 {
                delta = pnorm / 0.5;
                par *= 0.5;
            }
            // Test for a successful iteration.
            if ratio >= 0.0001 {
                // Update x, fvec, and their norms.
                for j in 0..n {
                    x[j] = wa2[j];
                    wa2[j] = diag[j] * x[j];
                }
                fvec[..m].copy_from_slice(&wa4[..m]);
                xnorm = enorm(&wa2[..n]);
                fnorm = fnorm1;
                iter += 1;
            }
            // Tests for convergence.
            let reduced = actred.abs() <= ftol && prered <= ftol && 0.5 * ratio <= 1.0;
            if reduced {
                info = 1;
            }
            if delta <= xtol * xnorm {
                info = 2;
            }
            if reduced && info == 2 {
                info = 3;
            }
            if info != 0 {
                return done(x, fvec, info, nfev);
            }
            // Tests for termination and stringent tolerances.
            if nfev >= maxfev {
                info = 5;
            }
            if actred.abs() <= EPSMCH && prered <= EPSMCH && 0.5 * ratio <= 1.0 {
                info = 6;
            }
            if delta <= EPSMCH * xnorm {
                info = 7;
            }
            if gnorm <= EPSMCH {
                info = 8;
            }
            if info != 0 {
                return done(x, fvec, info, nfev);
            }
            // Repeat if the iteration was unsuccessful.
            if ratio >= 0.0001 {
                break;
            }
        }
    }
}

/// `pow(x, 2.0)`: glibc's pow is correctly rounded, as is x·x.
#[inline]
fn square(x: f64) -> f64 {
    x * x
}

/// The Euclidean norm, guarding against overflow and underflow (MINPACK's
/// `enorm`, with scipy's constants).
pub fn enorm(x: &[f64]) -> f64 {
    let n = x.len();
    let rgiant = 2f64.powf(63.5);
    let rdwarf = 0.5 / rgiant;
    let (mut s1, mut s2, mut s3) = (0.0, 0.0, 0.0);
    let (mut x1max, mut x3max) = (0.0, 0.0);
    let agiant = rgiant / n as f64;
    for &xi in x {
        let xabs = xi.abs();
        if xabs <= rdwarf || xabs >= agiant {
            if xabs > rdwarf {
                if xabs > x1max {
                    s1 = 1.0 + s1 * square(x1max / xabs);
                    x1max = xabs;
                } else {
                    s1 += square(xabs / x1max);
                }
            } else if xabs > x3max {
                s3 = 1.0 + s3 * square(x3max / xabs);
                x3max = xabs;
            } else if xabs != 0.0 {
                s3 += square(xabs / x3max);
            }
        } else {
            s2 += xabs * xabs;
        }
    }
    if s1 != 0.0 {
        return x1max * (s1 + (s2 / x1max) / x1max).sqrt();
    }
    if s2 != 0.0 {
        return if s2 >= x3max {
            (s2 * (1.0 + (x3max / s2) * (x3max * s3))).sqrt()
        } else {
            (x3max * ((s2 / x3max) + (x3max * s3))).sqrt()
        };
    }
    x3max * s3.sqrt()
}

/// The forward-difference Jacobian (`fdjac2`).
#[allow(clippy::too_many_arguments)]
fn fdjac2(
    fcn: &mut impl FnMut(&[f64], &mut [f64]),
    m: usize,
    n: usize,
    x: &mut [f64],
    fvec: &[f64],
    fjac: &mut [f64],
    ldfjac: usize,
    epsfcn: f64,
    wa: &mut [f64],
) {
    let eps = epsfcn.max(EPSMCH).sqrt();
    for j in 0..n {
        let temp = x[j];
        let mut h = eps * temp.abs();
        if h == 0.0 {
            h = eps;
        }
        x[j] = temp + h;
        fcn(x, &mut wa[..m]);
        x[j] = temp;
        for i in 0..m {
            fjac[i + ldfjac * j] = (wa[i] - fvec[i]) / h;
        }
    }
}

/// The Levenberg–Marquardt parameter for the step bound `delta` (`lmpar`).
#[allow(clippy::too_many_arguments)]
fn lmpar(
    n: usize,
    r: &mut [f64],
    ldr: usize,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    delta: f64,
    par: &mut f64,
    x: &mut [f64],
    sdiag: &mut [f64],
    wa1: &mut [f64],
    wa2: &mut [f64],
) {
    // Compute and store in x the Gauss–Newton direction. If the Jacobian is
    // rank-deficient, obtain a least-squares solution.
    let mut nsing = n;
    for j in 0..n {
        wa1[j] = qtb[j];
        if r[j + j * ldr] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa1[j] = 0.0;
        }
    }
    for k in 1..=nsing {
        let j = nsing - k;
        wa1[j] /= r[j + j * ldr];
        let temp = wa1[j];
        for i in 0..j {
            wa1[i] -= r[i + j * ldr] * temp;
        }
    }
    for j in 0..n {
        x[ipvt[j]] = wa1[j];
    }
    // Evaluate the function at the origin, and test for acceptance of the
    // Gauss–Newton direction.
    let mut iter = 0;
    for j in 0..n {
        wa2[j] = diag[j] * x[j];
    }
    let mut dxnorm = enorm(&wa2[..n]);
    let mut fp = dxnorm - delta;
    if fp <= 0.1 * delta {
        *par = 0.0;
        return;
    }
    // If the Jacobian is not rank deficient, the Newton step provides a
    // lower bound, parl, for the zero of the function.
    let mut parl = 0.0;
    if nsing == n {
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            let mut ssum = 0.0;
            for i in 0..j {
                ssum += r[i + j * ldr] * wa1[i];
            }
            wa1[j] = (wa1[j] - ssum) / r[j + j * ldr];
        }
        let temp = enorm(&wa1[..n]);
        parl = ((fp / delta) / temp) / temp;
    }
    // Calculate an upper bound, paru, for the zero of the function.
    for j in 0..n {
        let mut ssum = 0.0;
        for i in 0..=j {
            ssum += r[i + j * ldr] * qtb[i];
        }
        wa1[j] = ssum / diag[ipvt[j]];
    }
    let gnorm = enorm(&wa1[..n]);
    let mut paru = gnorm / delta;
    if paru == 0.0 {
        paru = DWARF / delta.min(0.1);
    }
    // If the input par lies outside of the interval (parl, paru), set par to
    // the closer endpoint.
    *par = par.max(parl).min(paru);
    if *par == 0.0 {
        *par = gnorm / dxnorm;
    }
    loop {
        iter += 1;
        // Evaluate the function at the current value of par.
        if *par == 0.0 {
            *par = DWARF.max(paru * 0.001);
        }
        let temp = par.sqrt();
        for j in 0..n {
            wa1[j] = temp * diag[j];
        }
        qrsolv(n, r, ldr, ipvt, wa1, qtb, x, sdiag, wa2);
        for j in 0..n {
            wa2[j] = diag[j] * x[j];
        }
        dxnorm = enorm(&wa2[..n]);
        let temp = fp;
        fp = dxnorm - delta;
        // If the function is small enough, accept the current value of par.
        // Also test for the exceptional cases where parl is zero or the
        // number of iterations has reached 10.
        if fp.abs() <= 0.1 * delta || (parl == 0.0 && fp <= temp && temp < 0.0) || iter == 10 {
            return;
        }
        // Compute the Newton correction.
        for j in 0..n {
            let l = ipvt[j];
            wa1[j] = diag[l] * (wa2[l] / dxnorm);
        }
        for j in 0..n {
            wa1[j] /= sdiag[j];
            let temp = wa1[j];
            for i in j + 1..n {
                wa1[i] -= r[i + j * ldr] * temp;
            }
        }
        let temp = enorm(&wa1[..n]);
        let parc = ((fp / delta) / temp) / temp;
        // Depending on the sign of the function, update parl or paru.
        if fp > 0.0 {
            parl = parl.max(*par);
        }
        if fp < 0.0 {
            paru = paru.min(*par);
        }
        // Compute an improved estimate for par.
        *par = parl.max(*par + parc);
    }
}

/// The QR factorization with column pivoting by Householder
/// transformations (`qrfac`).
#[allow(clippy::too_many_arguments)]
fn qrfac(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    pivot: bool,
    ipvt: &mut [usize],
    rdiag: &mut [f64],
    acnorm: &mut [f64],
    wa: &mut [f64],
) {
    // Compute the initial column norms and initialize several arrays.
    for j in 0..n {
        acnorm[j] = enorm(&a[j * lda..j * lda + m]);
        rdiag[j] = acnorm[j];
        wa[j] = rdiag[j];
        if pivot {
            ipvt[j] = j;
        }
    }
    // Reduce a to r with Householder transformations.
    let minmn = m.min(n);
    for j in 0..minmn {
        if pivot {
            // Bring the column of largest norm into the pivot position.
            let mut kmax = j;
            for k in j..n {
                if rdiag[k] > rdiag[kmax] {
                    kmax = k;
                }
            }
            if kmax != j {
                for i in 0..m {
                    a.swap(i + lda * j, i + lda * kmax);
                }
                rdiag[kmax] = rdiag[j];
                wa[kmax] = wa[j];
                ipvt.swap(j, kmax);
            }
        }
        // Compute the Householder transformation to reduce the j-th column of
        // a to a multiple of the j-th unit vector.
        let mut ajnorm = enorm(&a[lda * j + j..lda * j + m]);
        if ajnorm == 0.0 {
            rdiag[j] = -ajnorm;
            continue;
        }
        if a[lda * j + j] < 0.0 {
            ajnorm = -ajnorm;
        }
        for i in j..m {
            a[i + lda * j] /= ajnorm;
        }
        a[j + lda * j] += 1.0;
        // Apply the transformation to the remaining columns and update the
        // norms.
        if j == n - 1 {
            rdiag[j] = -ajnorm;
            continue;
        }
        for k in j + 1..n {
            let mut ssum = 0.0;
            for i in j..m {
                ssum += a[i + lda * j] * a[i + lda * k];
            }
            let temp = ssum / a[j + lda * j];
            for i in j..m {
                a[i + lda * k] -= temp * a[i + lda * j];
            }
            if pivot && rdiag[k] != 0.0 {
                let temp = a[j + lda * k] / rdiag[k];
                rdiag[k] *= 0.0f64.max(1.0 - temp * temp).sqrt();
                if 0.05 * square(rdiag[k] / wa[k]) <= EPSMCH {
                    rdiag[k] = enorm(&a[(j + 1) + lda * k..lda * k + m]);
                    wa[k] = rdiag[k];
                }
            }
        }
        rdiag[j] = -ajnorm;
    }
}

/// Solve the least-squares system a·x = b, d·x = 0 given the QR
/// factorization of a with pivoting (`qrsolv`).
#[allow(clippy::too_many_arguments)]
fn qrsolv(
    n: usize,
    r: &mut [f64],
    ldr: usize,
    ipvt: &[usize],
    diag: &[f64],
    qtb: &[f64],
    x: &mut [f64],
    sdiag: &mut [f64],
    wa: &mut [f64],
) {
    // Copy r and (q transpose)*b to preserve input and initialize s. In
    // particular, save the diagonal elements of r in x.
    for j in 0..n {
        for i in j..n {
            r[i + j * ldr] = r[j + i * ldr];
        }
        x[j] = r[j + j * ldr];
        wa[j] = qtb[j];
    }
    // Eliminate the diagonal matrix d using a Givens rotation.
    for j in 0..n {
        let l = ipvt[j];
        if diag[l] != 0.0 {
            for s in sdiag.iter_mut().take(n).skip(j) {
                *s = 0.0;
            }
            sdiag[j] = diag[l];
            let mut qtbpj = 0.0;
            for k in j..n {
                if sdiag[k] != 0.0 {
                    let (ccos, ssin);
                    if r[ldr * k + k].abs() < sdiag[k].abs() {
                        let ccotan = r[ldr * k + k] / sdiag[k];
                        ssin = 0.5 / (0.25 + 0.25 * square(ccotan)).sqrt();
                        ccos = ssin * ccotan;
                    } else {
                        let ttan = sdiag[k] / r[ldr * k + k];
                        ccos = 0.5 / (0.25 + 0.25 * square(ttan)).sqrt();
                        ssin = ccos * ttan;
                    }
                    r[ldr * k + k] *= ccos;
                    r[ldr * k + k] += ssin * sdiag[k];
                    let temp = ccos * wa[k] + ssin * qtbpj;
                    qtbpj = -ssin * wa[k] + ccos * qtbpj;
                    wa[k] = temp;
                    for i in k + 1..n {
                        let temp = ccos * r[i + ldr * k] + ssin * sdiag[i];
                        sdiag[i] = -ssin * r[i + ldr * k] + ccos * sdiag[i];
                        r[i + ldr * k] = temp;
                    }
                }
            }
        }
        sdiag[j] = r[ldr * j + j];
        r[ldr * j + j] = x[j];
    }
    // Solve the triangular system for z. If the system is singular, obtain a
    // least-squares solution.
    let mut nsing = n;
    for j in 0..n {
        if sdiag[j] == 0.0 && nsing == n {
            nsing = j;
        }
        if nsing < n {
            wa[j] = 0.0;
        }
    }
    for k in 1..=nsing {
        let j = nsing - k;
        let mut ssum = 0.0;
        for i in j + 1..nsing {
            ssum += r[i + j * ldr] * wa[i];
        }
        wa[j] = (wa[j] - ssum) / sdiag[j];
    }
    for j in 0..n {
        x[ipvt[j]] = wa[j];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enorm_is_the_euclidean_norm() {
        assert_eq!(enorm(&[3.0, 4.0]), 5.0);
        assert_eq!(enorm(&[0.0, 0.0]), 0.0);
        // Beyond the giant and dwarf limits, without overflow or underflow.
        assert!((enorm(&[3e200, 4e200]) / 5e200 - 1.0).abs() < 1e-15);
        assert!((enorm(&[3e-200, 4e-200]) / 5e-200 - 1.0).abs() < 1e-15);
    }

    #[test]
    fn fits_a_straight_line_exactly() {
        let x = [0.0, 1.0, 2.0, 3.0, 4.0];
        let y: Vec<f64> = x.iter().map(|t| 2.0 * t - 1.0).collect();
        let fit = lmdif(
            |p, f| {
                for i in 0..x.len() {
                    f[i] = p[0] * x[i] + p[1] - y[i];
                }
            },
            x.len(),
            &[0.5, 0.5],
            Settings::default(),
        );
        assert!((1..=4).contains(&fit.info), "{fit:?}");
        assert!(
            (fit.x[0] - 2.0).abs() < 1e-7 && (fit.x[1] + 1.0).abs() < 1e-7,
            "{fit:?}"
        );
    }

    #[test]
    fn rosenbrock_converges() {
        // MINPACK's test problem 4 (Rosenbrock) as residuals.
        let fit = lmdif(
            |p, f| {
                f[0] = 10.0 * (p[1] - p[0] * p[0]);
                f[1] = 1.0 - p[0];
            },
            2,
            &[-1.2, 1.0],
            Settings::default(),
        );
        assert!((1..=4).contains(&fit.info), "{fit:?}");
        assert!((fit.x[0] - 1.0).abs() < 1e-7 && (fit.x[1] - 1.0).abs() < 1e-7);
    }

    #[test]
    fn improper_input_is_info_0() {
        let fit = lmdif(|_, _| {}, 1, &[1.0, 2.0], Settings::default());
        assert_eq!(fit.info, 0);
    }
}
