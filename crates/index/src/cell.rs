//! Unit cells and their reflection lists.

use crate::symmetry::SpaceGroup;

/// A unit cell: `a, b, c` (Å) and `α, β, γ` (degrees).
#[derive(Debug, Clone, PartialEq)]
pub struct UnitCell {
    pub params: [f64; 6],
    /// Reciprocal metric tensor G* (Å⁻²): `q² = hᵀ·G*·h`.
    g_star: [[f64; 3]; 3],
    volume: f64,
}

fn inverse(m: [[f64; 3]; 3]) -> Option<([[f64; 3]; 3], f64)> {
    let c = |i: usize, j: usize| {
        let (i1, i2, j1, j2) = ((i + 1) % 3, (i + 2) % 3, (j + 1) % 3, (j + 2) % 3);
        m[i1][j1] * m[i2][j2] - m[i1][j2] * m[i2][j1]
    };
    let det = (0..3).map(|j| m[0][j] * c(0, j)).sum::<f64>();
    if det.abs() < 1e-12 {
        return None;
    }
    let mut inv = [[0.0; 3]; 3];
    for (i, row) in inv.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = c(j, i) / det;
        }
    }
    Some((inv, det))
}

impl UnitCell {
    pub fn new(params: [f64; 6]) -> Result<UnitCell, String> {
        let [a, b, c, al, be, ga] = params;
        if [a, b, c].iter().any(|v| !(v.is_finite() && *v > 0.0))
            || [al, be, ga]
                .iter()
                .any(|v| !(v.is_finite() && *v > 0.0 && *v < 180.0))
        {
            return Err(format!("invalid unit cell {params:?}"));
        }
        let (ca, cb, cg) = (
            al.to_radians().cos(),
            be.to_radians().cos(),
            ga.to_radians().cos(),
        );
        let g = [
            [a * a, a * b * cg, a * c * cb],
            [a * b * cg, b * b, b * c * ca],
            [a * c * cb, b * c * ca, c * c],
        ];
        let (g_star, det) = inverse(g)
            .filter(|(_, d)| *d > 0.0)
            .ok_or_else(|| format!("unit cell {params:?} has no volume"))?;
        Ok(UnitCell {
            params,
            g_star,
            volume: det.sqrt(),
        })
    }

    /// Parse `a b c α β γ`.
    pub fn parse(s: &str) -> Result<UnitCell, String> {
        let v: Vec<f64> = s
            .split(|c: char| c.is_whitespace() || c == ',')
            .filter(|w| !w.is_empty())
            .map(str::parse)
            .collect::<Result<_, _>>()
            .map_err(|_| format!("unit cell '{s}': expected 6 numbers"))?;
        let p: [f64; 6] = v
            .try_into()
            .map_err(|_| format!("unit cell '{s}': expected 6 numbers"))?;
        UnitCell::new(p)
    }

    pub fn volume(&self) -> f64 {
        self.volume
    }

    /// `q² = 1/d²` (Å⁻²) of reflection `h`.
    pub fn q2(&self, h: [i32; 3]) -> f64 {
        let h = h.map(f64::from);
        (0..3)
            .map(|i| (0..3).map(|j| h[i] * self.g_star[i][j] * h[j]).sum::<f64>())
            .sum()
    }

    /// A Cartesian reciprocal basis `B` (columns a*, b*, c*): `q = B·h`, with
    /// `Bᵀ·B = G*` (the Cholesky factor).
    pub fn b_matrix(&self) -> [[f64; 3]; 3] {
        let g = self.g_star;
        // G* = L·Lᵀ (L lower triangular); B = Lᵀ.
        let l00 = g[0][0].sqrt();
        let l10 = g[1][0] / l00;
        let l20 = g[2][0] / l00;
        let l11 = (g[1][1] - l10 * l10).sqrt();
        let l21 = (g[2][1] - l20 * l10) / l11;
        let l22 = (g[2][2] - l20 * l20 - l21 * l21).sqrt();
        [[l00, l10, l20], [0.0, l11, l21], [0.0, 0.0, l22]]
    }
}

/// The powder lines of a cell: the distinct `q = 1/d` of its present reflections, with
/// how many reflections (all of reciprocal space, Friedel mates included) fall on each.
#[derive(Debug, Clone, PartialEq)]
pub struct Lines {
    /// Ascending (Å⁻¹).
    pub q: Vec<f64>,
    pub multiplicity: Vec<u32>,
    /// Present reflections over all lattice points, up to `q_max`.
    pub present_fraction: f64,
    pub volume: f64,
    pub q_max: f64,
}

impl Lines {
    /// All lines up to `q_max` (Å⁻¹).
    pub fn new(cell: &UnitCell, group: &SpaceGroup, q_max: f64) -> Lines {
        let absence = group.absence_ops();
        let q2_max = q_max * q_max;
        let lim = |i: usize| (q_max * cell.params[i]).floor() as i32;
        let mut q2 = Vec::new();
        let mut total = 0usize;
        for h in -lim(0)..=lim(0) {
            for k in -lim(1)..=lim(1) {
                for l in -lim(2)..=lim(2) {
                    let r = [h, k, l];
                    let v = cell.q2(r);
                    if r == [0; 3] || v > q2_max {
                        continue;
                    }
                    total += 1;
                    if !absence.is_absent(r) {
                        q2.push(v);
                    }
                }
            }
        }
        q2.sort_by(f64::total_cmp);
        let mut q = Vec::new();
        let mut multiplicity: Vec<u32> = Vec::new();
        for v in q2 {
            match (q.last(), multiplicity.last_mut()) {
                (Some(&last), Some(m)) if v - last * last <= 1e-9 * v => *m += 1,
                _ => {
                    q.push(v.sqrt());
                    multiplicity.push(1);
                }
            }
        }
        let present: u32 = multiplicity.iter().sum();
        Lines {
            q,
            multiplicity,
            present_fraction: if total > 0 {
                f64::from(present) / total as f64
            } else {
                1.0
            },
            volume: cell.volume(),
            q_max,
        }
    }

    /// Mean number of present reflections per unit q at `q` (the lines' smoothed
    /// density): `4π·q²·V·f`.
    pub fn density(&self, q: f64) -> f64 {
        4.0 * std::f64::consts::PI * q * q * self.volume * self.present_fraction
    }
}

/// A candidate: a name, cell and space group, written
/// `[name:] a b c α β γ space_group`.
#[derive(Debug, Clone, PartialEq)]
pub struct Candidate {
    pub name: String,
    pub cell: UnitCell,
    pub group: SpaceGroup,
}

impl Candidate {
    pub fn parse(s: &str, default_name: &str) -> Result<Candidate, String> {
        let mut words: Vec<&str> = s.split_whitespace().collect();
        let name = match words.first() {
            Some(w) if w.ends_with(':') && w.len() > 1 => {
                let n = w.trim_end_matches(':').to_string();
                words.remove(0);
                n
            }
            _ => default_name.to_string(),
        };
        if words.len() < 7 {
            return Err(format!(
                "candidate '{s}': expected [name:] a b c alpha beta gamma space_group"
            ));
        }
        let cell = UnitCell::parse(&words[..6].join(" "))?;
        let group = SpaceGroup::from_name(&words[6..].join(" "))?;
        Ok(Candidate { name, cell, group })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cubic_lines() {
        let cell = UnitCell::new([10.0, 10.0, 10.0, 90.0, 90.0, 90.0]).unwrap();
        assert!((cell.volume() - 1000.0).abs() < 1e-9);
        let p = SpaceGroup::from_name("P23").unwrap();
        let l = Lines::new(&cell, &p, 0.19);
        // 100 (6), 110 (12), 111 (8); 0.19 Å⁻¹ excludes 200.
        assert_eq!(l.multiplicity, vec![6, 12, 8]);
        assert!((l.q[0] - 0.1).abs() < 1e-12);
        assert_eq!(l.present_fraction, 1.0);
        let i = SpaceGroup::from_name("I23").unwrap();
        let l = Lines::new(&cell, &i, 0.19);
        assert_eq!(l.multiplicity, vec![12]);
        assert!((l.present_fraction - 12.0 / 26.0).abs() < 1e-12);
    }

    #[test]
    fn b_matrix_matches_metric() {
        let cell = UnitCell::new([114.3, 114.3, 98.2, 90.0, 90.0, 120.0]).unwrap();
        let b = cell.b_matrix();
        for h in [[1, 0, 0], [1, 2, 3], [-2, 1, 5]] {
            let q: Vec<f64> = (0..3)
                .map(|i| (0..3).map(|j| b[i][j] * f64::from(h[j])).sum())
                .collect();
            let q2: f64 = q.iter().map(|v| v * v).sum();
            assert!((q2 - cell.q2(h)).abs() < 1e-12 * q2.max(1.0));
        }
    }

    #[test]
    fn candidate() {
        let c = Candidate::parse("TDO_31: 114.3 114.3 98.2 90 90 120 P 31 2 1", "x").unwrap();
        assert_eq!(c.name, "TDO_31");
        assert_eq!(c.group.number, 152);
        let c = Candidate::parse("51.7 76.6 107.4 90 90 90 P212121", "cell 1").unwrap();
        assert_eq!(c.name, "cell 1");
        assert!(Candidate::parse("51.7 76.6 107.4 90 90 P212121", "x").is_err());
    }
}
