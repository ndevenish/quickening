//! The merge's unit cell: d-spacings as cctbx computes them, and the median
//! cell DIALS uses when no `best_unit_cell` is given.

use quicken_index::symmetry::SpaceGroup;

/// A unit cell with the reciprocal metrical matrix cctbx's `uctbx.unit_cell`
/// builds, so `d` agrees with `unit_cell.d(miller_index)` to rounding.
#[derive(Debug, Clone, PartialEq)]
pub struct Cell {
    /// `a, b, c` (Å) and `α, β, γ` (degrees).
    pub params: [f64; 6],
    /// `(a*², b*², c*², a*b*cos γ*, a*c*cos β*, b*c*cos α*)`.
    pub(super) reciprocal_metric: [f64; 6],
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

    /// The cell made compatible with `group`, bit for bit as cctbx's
    /// `space_group.average_unit_cell`, which `crystal.symmetry` applies by
    /// default (`force_compatible_unit_cell=True`): DIALS' merge arrays get
    /// their cell that way. The metrical matrix `G` is averaged over the
    /// representative rotations in cctbx's order, `Σ Rᵀ G R / n` (scitbx's
    /// `tensor_transpose_transform`; the rotations' entries are 0 or ±1, so
    /// every product is exact), and the cell read back as `√Gᵢᵢ` and
    /// `acos(Gᵢⱼ / (aᵢ aⱼ))` in degrees. A median cell is compatible only to
    /// rounding (`a` and `b` an ulp apart in a trigonal group), and that ulp
    /// moves the shell limits.
    pub fn symmetrized(&self, group: &SpaceGroup) -> Result<Self, String> {
        let p = &self.params;
        let pi_180 = f64::atan(1.0) / 45.0;
        let cos = [3, 4, 5].map(|i| (p[i] * pi_180).cos());
        let t = [
            p[0] * p[0],
            p[1] * p[1],
            p[2] * p[2],
            p[0] * p[1] * cos[2],
            p[0] * p[2] * cos[1],
            p[1] * p[2] * cos[0],
        ];
        let rotations = group.cctbx_smx_rotations()?;
        let mut sum = [0.0; 6];
        for r in &rotations {
            let c: [f64; 9] = std::array::from_fn(|k| f64::from(r[k / 3][k % 3]));
            // c.transpose() * t, then * c.
            let ctt = [
                c[0] * t[0] + c[3] * t[3] + c[6] * t[4],
                c[3] * t[1] + c[0] * t[3] + c[6] * t[5],
                c[6] * t[2] + c[0] * t[4] + c[3] * t[5],
                c[1] * t[0] + c[4] * t[3] + c[7] * t[4],
                c[4] * t[1] + c[1] * t[3] + c[7] * t[5],
                c[7] * t[2] + c[1] * t[4] + c[4] * t[5],
                c[2] * t[0] + c[5] * t[3] + c[8] * t[4],
                c[5] * t[1] + c[2] * t[3] + c[8] * t[5],
                c[8] * t[2] + c[2] * t[4] + c[5] * t[5],
            ];
            let g = [
                ctt[0] * c[0] + ctt[1] * c[3] + ctt[2] * c[6],
                ctt[3] * c[1] + ctt[4] * c[4] + ctt[5] * c[7],
                ctt[6] * c[2] + ctt[7] * c[5] + ctt[8] * c[8],
                ctt[0] * c[1] + ctt[1] * c[4] + ctt[2] * c[7],
                ctt[0] * c[2] + ctt[1] * c[5] + ctt[2] * c[8],
                ctt[3] * c[2] + ctt[4] * c[5] + ctt[5] * c[8],
            ];
            for (s, g) in sum.iter_mut().zip(g) {
                *s += g;
            }
        }
        let m = sum.map(|s| s / rotations.len() as f64);
        if m[..3].iter().any(|x| x.is_nan() || *x <= 0.0) {
            return Err(format!("unit cell {p:?}: corrupt averaged metrical matrix"));
        }
        let [a, b, c] = [m[0].sqrt(), m[1].sqrt(), m[2].sqrt()];
        let acos_deg = |x: f64| x.acos() / pi_180;
        Self::new([
            a,
            b,
            c,
            acos_deg(m[5] / b / c),
            acos_deg(m[4] / c / a),
            acos_deg(m[3] / a / b),
        ])
    }

    /// `1/d²` of `hkl`, bit for bit as the platform's cctbx computes it.
    ///
    /// cctbx's `unit_cell::d_star_sq` is the sum `h²g₀ + k²g₁ + l²g₂ + 2hkg₃ +
    /// 2hlg₄ + 2klg₅` (exact integer products), and GCC contracts it into fused
    /// multiply-adds wherever the target has them. conda-forge's linux-aarch64
    /// build computes `fma(2kl, g₅, fma(2hl, g₄, fma(2hk, g₃, fma(l², g₂,
    /// fma(h², g₀, k²·g₁)))))` (checked on 200,000 indices of two cells); its
    /// x86-64 build (baseline ISA, no FMA) the plain left-to-right sum. The
    /// last bit decides ties at a `complete_set()` limit, where distinct
    /// reflections share a d-spacing, so quicken follows the platform: one
    /// reflection of the helsinki-error-fit fixture's bin 19 turns on it.
    pub fn d_star_sq(&self, [h, k, l]: [i32; 3]) -> f64 {
        let g = &self.reciprocal_metric;
        let a = [h * h, k * k, l * l, 2 * h * k, 2 * h * l, 2 * k * l].map(f64::from);
        if cfg!(target_arch = "aarch64") {
            let mut t = a[0].mul_add(g[0], a[1] * g[1]);
            for i in 2..6 {
                t = a[i].mul_add(g[i], t);
            }
            t
        } else {
            a[0] * g[0] + a[1] * g[1] + a[2] * g[2] + a[3] * g[3] + a[4] * g[4] + a[5] * g[5]
        }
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

    /// Reflections of one d-spacing whose d*² differ in the last bit, from
    /// the helsinki-error-fit fixture (cctbx 2026.11's `unit_cell.d_star_sq`).
    #[test]
    fn d_star_sq_bit_for_bit() {
        let cell = Cell::new([
            115.33440327624844,
            115.33440327624844,
            97.81453002292989,
            90.0,
            90.0,
            120.00000000000001,
        ])
        .unwrap();
        let want: [([i32; 3], f64, f64); 4] = [
            // (hkl, linux-aarch64, linux-64 (the plain sum; PAL's x86-64 cctbx 2026.10))
            ([22, 51, -20], 0.463497602930015, 0.463497602930015),
            ([27, 47, 20], 0.4634976029300149, 0.4634976029300149),
            ([51, 22, -20], 0.4634976029300151, 0.463497602930015),
            ([51, 22, 20], 0.46349760293001496, 0.4634976029300149),
        ];
        for (hkl, fused, plain) in want {
            let want = if cfg!(target_arch = "aarch64") {
                fused
            } else {
                plain
            };
            assert_eq!(cell.d_star_sq(hkl), want, "{hkl:?}");
        }
    }

    /// cctbx 2026.11: (group, cell, average_unit_cell).
    #[allow(clippy::type_complexity)]
    const SYMMETRIZED: [(&str, [f64; 6], [f64; 6]); 30] = [
        (
            "P 1 21 1",
            [
                60.28678353978049,
                78.37281860171478,
                102.48753201762675,
                90.0,
                109.00000000000004,
                89.99999999999983,
            ],
            [
                60.28678353978049,
                78.37281860171478,
                102.48753201762675,
                90.0,
                109.00000000000004,
                90.0,
            ],
        ),
        (
            "P 1 21 1",
            [
                62.76975913153026,
                81.6006868709894,
                106.70859052360109,
                89.99999999999989,
                108.99999999999973,
                90.00000000000016,
            ],
            [
                62.76975913153026,
                81.6006868709894,
                106.70859052360109,
                90.0,
                108.99999999999973,
                90.0,
            ],
        ),
        (
            "C 1 2 1",
            [
                69.33520100445341,
                90.13576130578996,
                117.86984170757147,
                90.00000000000009,
                109.00000000000007,
                89.99999999999982,
            ],
            [
                69.33520100445341,
                90.13576130578996,
                117.86984170757147,
                90.0,
                109.00000000000007,
                90.0,
            ],
        ),
        (
            "C 1 2 1",
            [
                22.825778651896325,
                29.67351224746514,
                38.803823708223675,
                89.99999999999986,
                108.9999999999997,
                89.99999999999999,
            ],
            [
                22.825778651896325,
                29.67351224746514,
                38.803823708223675,
                90.0,
                108.9999999999997,
                90.0,
            ],
        ),
        (
            "P 21 21 21",
            [
                58.66175122538759,
                76.26027659300374,
                99.72497708315879,
                90.0,
                90.00000000000009,
                89.99999999999999,
            ],
            [
                58.66175122538759,
                76.26027659300374,
                99.72497708315879,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 21 21 21",
            [
                50.54494533850626,
                65.70842894005813,
                85.92640707546056,
                90.00000000000011,
                89.9999999999999,
                89.99999999999984,
            ],
            [
                50.54494533850626,
                65.70842894005813,
                85.92640707546056,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "I 4",
            [
                55.849683653573415,
                55.84968365357364,
                94.94446221107499,
                90.00000000000018,
                89.99999999999994,
                90.00000000000024,
            ],
            [
                55.84968365357353,
                55.84968365357353,
                94.94446221107499,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "I 4",
            [
                79.3338269999135,
                79.3338269999136,
                134.86750589985368,
                89.99999999999999,
                90.00000000000026,
                89.99999999999994,
            ],
            [
                79.33382699991355,
                79.33382699991355,
                134.86750589985368,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 41 21 2",
            [
                36.447211434845876,
                36.44721143484592,
                61.960259439237866,
                89.99999999999979,
                89.99999999999991,
                90.00000000000026,
            ],
            [
                36.4472114348459,
                36.4472114348459,
                61.960259439237866,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 41 21 2",
            [
                76.47905374630888,
                76.47905374630895,
                130.0143913687251,
                89.99999999999976,
                90.00000000000016,
                89.99999999999983,
            ],
            [
                76.47905374630892,
                76.47905374630892,
                130.0143913687251,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 31",
            [
                72.61450642388154,
                72.61450642388142,
                123.44466092059882,
                89.9999999999998,
                90.00000000000009,
                119.9999999999997,
            ],
            [
                72.61450642388158,
                72.61450642388158,
                123.44466092059882,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "P 31",
            [
                66.17025470685083,
                66.17025470685086,
                112.48943300164692,
                90.00000000000016,
                89.99999999999989,
                120.00000000000026,
            ],
            [
                66.17025470685076,
                66.17025470685077,
                112.48943300164692,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "P 32 2 1",
            [
                52.95320697363186,
                52.953206973632014,
                90.0204518551743,
                89.99999999999979,
                90.00000000000026,
                119.99999999999979,
            ],
            [
                52.95320697363199,
                52.95320697363199,
                90.0204518551743,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "P 32 2 1",
            [
                56.51119497626708,
                56.511194976266935,
                96.06903145965377,
                89.99999999999977,
                89.99999999999979,
                120.00000000000004,
            ],
            [
                56.511194976267,
                56.511194976267,
                96.06903145965379,
                90.0,
                90.0,
                119.99999999999999,
            ],
        ),
        (
            "P 61 2 2",
            [
                55.41881429257621,
                55.41881429257613,
                94.21198429737946,
                90.00000000000024,
                89.99999999999999,
                120.00000000000004,
            ],
            [
                55.418814292576165,
                55.41881429257616,
                94.21198429737944,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "P 61 2 2",
            [
                83.84749807599877,
                83.84749807599876,
                142.5407467291985,
                90.00000000000018,
                89.99999999999986,
                119.99999999999976,
            ],
            [
                83.84749807599887,
                83.84749807599886,
                142.5407467291985,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "R 3 :H",
            [
                79.58184413969164,
                79.58184413969128,
                135.2891350374758,
                90.0000000000002,
                90.00000000000006,
                119.99999999999993,
            ],
            [
                79.58184413969148,
                79.58184413969148,
                135.2891350374758,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "R 3 :H",
            [
                42.472859148826835,
                42.47285914882708,
                72.20386055300571,
                90.00000000000011,
                89.99999999999987,
                120.00000000000023,
            ],
            [
                42.47285914882691,
                42.47285914882691,
                72.20386055300571,
                90.0,
                90.0,
                119.99999999999999,
            ],
        ),
        (
            "R 3 2 :H",
            [
                74.16145055205507,
                74.16145055205502,
                126.07446593849393,
                89.99999999999977,
                89.99999999999984,
                120.00000000000004,
            ],
            [
                74.16145055205503,
                74.16145055205503,
                126.07446593849392,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "R 3 2 :H",
            [
                83.39468969363078,
                83.39468969363061,
                141.77097247917257,
                89.99999999999984,
                89.99999999999974,
                119.99999999999983,
            ],
            [
                83.39468969363077,
                83.39468969363077,
                141.77097247917257,
                90.0,
                90.0,
                119.99999999999999,
            ],
        ),
        (
            "F 2 3",
            [
                76.70174523527719,
                76.70174523527724,
                76.70174523527733,
                90.00000000000004,
                89.9999999999998,
                89.99999999999993,
            ],
            [
                76.70174523527724,
                76.70174523527724,
                76.70174523527724,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "F 2 3",
            [
                96.26312463453738,
                96.26312463453718,
                96.2631246345372,
                90.00000000000004,
                89.99999999999982,
                89.99999999999974,
            ],
            [
                96.26312463453725,
                96.26312463453725,
                96.26312463453726,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 4 3 2",
            [
                30.262603894455314,
                30.26260389445527,
                30.262603894455328,
                89.99999999999974,
                90.00000000000009,
                89.99999999999999,
            ],
            [
                30.262603894455303,
                30.262603894455303,
                30.262603894455303,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 4 3 2",
            [
                90.17222171774723,
                90.17222171774759,
                90.1722217177471,
                90.00000000000001,
                90.00000000000011,
                90.00000000000021,
            ],
            [
                90.1722217177473,
                90.17222171774729,
                90.17222171774729,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "I 41/a :2",
            [
                75.7772677732911,
                75.77726777329113,
                128.821355214595,
                89.99999999999991,
                90.0000000000001,
                90.00000000000021,
            ],
            [
                75.77726777329111,
                75.77726777329111,
                128.821355214595,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "I 41/a :2",
            [
                80.0609292737956,
                80.06092927379578,
                136.10357976545288,
                90.00000000000004,
                90.00000000000006,
                89.99999999999994,
            ],
            [
                80.06092927379568,
                80.06092927379568,
                136.10357976545288,
                90.0,
                90.0,
                90.0,
            ],
        ),
        (
            "P 6/m m m",
            [
                73.59523629206298,
                73.59523629206275,
                125.1119016965071,
                90.00000000000026,
                90.0000000000002,
                120.00000000000014,
            ],
            [
                73.59523629206282,
                73.59523629206281,
                125.11190169650709,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "P 6/m m m",
            [
                64.47255586611465,
                64.47255586611459,
                109.60334497239471,
                90.00000000000018,
                89.99999999999979,
                120.00000000000017,
            ],
            [
                64.47255586611458,
                64.47255586611456,
                109.6033449723947,
                90.0,
                90.0,
                120.00000000000001,
            ],
        ),
        (
            "R 3 :R",
            [
                34.92634068066026,
                34.92634068066024,
                34.92634068066018,
                76.34982374241476,
                76.34982374241469,
                76.34982374241476,
            ],
            [
                34.926340680660225,
                34.926340680660225,
                34.926340680660225,
                76.34982374241473,
                76.34982374241473,
                76.34982374241473,
            ],
        ),
        (
            "R 3 :R",
            [
                99.7955034711198,
                99.79550347111967,
                99.79550347111982,
                76.34982374241476,
                76.34982374241454,
                76.34982374241454,
            ],
            [
                99.79550347111977,
                99.79550347111977,
                99.79550347111976,
                76.34982374241463,
                76.34982374241463,
                76.34982374241463,
            ],
        ),
    ];

    /// cctbx 2026.11's `space_group_info(g).group().average_unit_cell(...)`.
    #[test]
    fn symmetrized_as_cctbx() {
        let group = |name: &str| SpaceGroup::from_name(name).unwrap();
        // The xia2 median cell of the helsinki-error-fit fixture, P 31.
        let cell = Cell::new([
            115.33440327624844,
            115.33440327624845,
            97.81453002292989,
            90.0,
            90.0,
            120.00000000000001,
        ])
        .unwrap();
        assert_eq!(
            cell.symmetrized(&group("P 31")).unwrap().params,
            [
                115.33440327624844,
                115.33440327624844,
                97.81453002292989,
                90.0,
                90.0,
                119.99999999999999
            ]
        );
        for (name, params, want) in SYMMETRIZED {
            let got = Cell::new(params)
                .unwrap()
                .symmetrized(&group(name))
                .unwrap();
            assert_eq!(got.params, want, "{name}");
        }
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
