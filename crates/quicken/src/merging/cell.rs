//! The merge's unit cell: d-spacings as cctbx computes them, and the median
//! cell DIALS uses when no `best_unit_cell` is given.

/// A unit cell with the reciprocal metrical matrix cctbx's `uctbx.unit_cell`
/// builds, so `d` agrees with `unit_cell.d(miller_index)` to rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    /// `a, b, c` (Å) and `α, β, γ` (degrees).
    pub params: [f64; 6],
    /// `(a*², b*², c*², a*b*cos γ*, a*c*cos β*, b*c*cos α*)`.
    reciprocal_metric: [f64; 6],
}

impl Cell {
    /// As cctbx's `unit_cell::initialize`: the volume from the cosines, the
    /// reciprocal lengths and angles after Kleber, then the metrical matrix.
    pub fn new(params: [f64; 6]) -> Result<Self, String> {
        if params.iter().any(|p| !(p.is_finite() && *p > 0.0))
            || params[3..].iter().any(|a| *a >= 180.0)
        {
            return Err(format!("invalid unit cell {params:?}"));
        }
        let pi_180 = f64::atan(1.0) / 45.0;
        let mut sin = [0.0; 3];
        let mut cos = [0.0; 3];
        for i in 0..3 {
            let rad = params[i + 3] * pi_180;
            sin[i] = rad.sin();
            cos[i] = rad.cos();
        }
        let mut d = 1.0;
        for c in cos {
            d -= c * c;
        }
        d += 2.0 * cos[0] * cos[1] * cos[2];
        if d.is_nan() || d <= 0.0 {
            return Err(format!("unit cell {params:?} has no volume"));
        }
        let volume = params[0] * params[1] * params[2] * d.sqrt();
        let mut r_len = [0.0; 3];
        let mut r_cos = [0.0; 3];
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            r_len[i] = params[j] * params[k] * sin[i] / volume;
            // Through the angle and back, as cctbx stores it.
            r_cos[i] = ((cos[j] * cos[k] - cos[i]) / (sin[j] * sin[k]))
                .acos()
                .cos();
        }
        Ok(Self {
            params,
            reciprocal_metric: [
                r_len[0] * r_len[0],
                r_len[1] * r_len[1],
                r_len[2] * r_len[2],
                r_len[0] * r_len[1] * r_cos[2],
                r_len[0] * r_len[2] * r_cos[1],
                r_len[1] * r_len[2] * r_cos[0],
            ],
        })
    }

    /// Parse `a b c α β γ` (spaces or commas), as a PHIL `unit_cell` value.
    pub fn parse(text: &str) -> Result<Self, String> {
        let values: Vec<f64> = text
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|w| !w.is_empty())
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| format!("unit cell '{text}': expected 6 numbers"))?;
        let params: [f64; 6] = values
            .try_into()
            .map_err(|_| format!("unit cell '{text}': expected 6 numbers"))?;
        Self::new(params)
    }

    /// `1/d²` of `hkl`, in cctbx's order of operations.
    pub fn d_star_sq(&self, [h, k, l]: [i32; 3]) -> f64 {
        let g = &self.reciprocal_metric;
        f64::from(h * h) * g[0]
            + f64::from(k * k) * g[1]
            + f64::from(l * l) * g[2]
            + f64::from(2 * h * k) * g[3]
            + f64::from(2 * h * l) * g[4]
            + f64::from(2 * k * l) * g[5]
    }

    /// The d-spacing of `hkl` (Å); −1 for (0, 0, 0), as cctbx.
    pub fn d(&self, hkl: [i32; 3]) -> f64 {
        let q = self.d_star_sq(hkl);
        if q == 0.0 { -1.0 } else { 1.0 / q.sqrt() }
    }
}

/// The median as scitbx's `flex.median`: the central value, or the mean of
/// the two central values for an even count. Reorders `values`.
pub fn median(values: &mut [f64]) -> f64 {
    assert!(!values.is_empty(), "median of no values");
    let n = values.len();
    let (below, upper, _) = values.select_nth_unstable_by(n / 2, f64::total_cmp);
    if n % 2 == 1 {
        return *upper;
    }
    let lower = below.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    (*upper + lower) / 2.0
}

/// The parameter-wise median of `cells` (DIALS' `determine_best_unit_cell`).
pub fn median_cell(cells: &[[f64; 6]]) -> [f64; 6] {
    std::array::from_fn(|i| {
        let mut values: Vec<f64> = cells.iter().map(|c| c[i]).collect();
        median(&mut values)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Values from cctbx 2026.11 (`uctbx.unit_cell(...)`).
    #[test]
    fn matches_cctbx() {
        let cell = Cell::new([50.1, 60.2, 70.3, 85.5, 95.25, 101.125]).unwrap();
        let want = [
            0.0004163482142550833,
            0.00028771958345675337,
            0.0002048452397912209,
            6.476755863214918e-05,
            2.2798347999541724e-05,
            -1.5107517608957196e-05,
        ];
        for (got, want) in cell.reciprocal_metric.iter().zip(want) {
            assert!(
                (got - want).abs() <= 4.0 * f64::EPSILON * want.abs(),
                "{got} {want}"
            );
        }
        let close = |got: f64, want: f64| (got - want).abs() <= 4.0 * f64::EPSILON * want;
        assert!(close(cell.d([3, -5, 7]), 6.8925255090542485));
        assert!(close(cell.d([1, 0, 0]), 49.00852669568473));
        assert_eq!(cell.d([0, 0, 0]), -1.0);
        // The ccp fixture's median cell.
        let cell = Cell::new([
            51.573058457031365,
            76.86901839967052,
            107.64736620416326,
            90.0,
            90.0,
            90.0,
        ])
        .unwrap();
        assert!(close(cell.d([-29, 3, -38]), 1.503586331646729));
        assert!(close(cell.d([15, -21, -38]), 1.876997153115688));
    }

    #[test]
    fn rejects_bad_cells() {
        assert!(Cell::new([10.0, 10.0, 10.0, 90.0, 90.0, 180.0]).is_err());
        assert!(Cell::new([10.0, 0.0, 10.0, 90.0, 90.0, 90.0]).is_err());
        assert!(Cell::new([10.0, 10.0, 10.0, 60.0, 60.0, 170.0]).is_err());
        assert!(Cell::parse("10 10 10 90 90").is_err());
        assert_eq!(
            Cell::parse("10, 20 30,90 90 90").unwrap().params,
            [10.0, 20.0, 30.0, 90.0, 90.0, 90.0]
        );
    }

    #[test]
    fn median_is_scitbx() {
        assert_eq!(median(&mut [3.0]), 3.0);
        assert_eq!(median(&mut [3.0, 1.0]), 2.0);
        assert_eq!(median(&mut [5.0, 1.0, 3.0]), 3.0);
        assert_eq!(median(&mut [5.0, 1.0, 3.0, 4.0]), 3.5);
        assert_eq!(
            median_cell(&[
                [1.0, 9.0, 5.0, 90.0, 91.0, 120.0],
                [3.0, 7.0, 5.0, 90.0, 89.0, 120.0],
                [2.0, 8.0, 6.0, 90.0, 90.0, 119.0],
            ]),
            [2.0, 8.0, 5.0, 90.0, 90.0, 120.0]
        );
    }
}
