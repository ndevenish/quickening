//! A PDB model as `iotbx.pdb.hierarchy.input(file).xray_structure_simple()`
//! builds it: the crystal symmetry from `CRYST1`, every `ATOM`/`HETATM` of every
//! model as a scatterer (fractional site, `u_iso` from B or `u_star` from
//! `ANISOU`, occupancy, the standard scattering label from the element and
//! charge columns), then `xray.structure`'s special-position handling.
//!
//! Follows `iotbx/pdb/__init__.py` (`xray_structures_simple`, the `SCALEn` rule),
//! `iotbx/pdb/xray_structure.h` (the scatterer loop), `iotbx/pdb/hierarchy.cpp`
//! (`determine_chemical_element_simple`, `charge_tidy`) and
//! `cctbx/sgtbx/site_symmetry.cpp`. Not handled: atoms named `PEAK`/`SITE`
//! (cctbx's `const` scattering type) and the `IS` element (refused), and the
//! `u_star` constraint of anisotropic atoms on special positions (kept as read).

use quicken_index::symmetry::{DEN, Op, SpaceGroup};

use super::eltbx;
use super::structure::{Scatterer, Structure, UnitCell, b_as_u, mat_vec};

/// cctbx `chemical_elements::proper_and_isotopes_upper_set()`.
const ELEMENTS: &str = "AC AG AL AM AR AS AT AU B BA BE BH BI BK BR C CA CD CE CF CL CM CO CR \
CS CU D DB DS DY ER ES EU F FE FM FR GA GD GE H HE HF HG HO HS I IN IR K KR LA LI LR LU MD MG MN \
MO MT N NA NB ND NE NI NO NP O OS P PA PB PD PM PO PR PT PU RA RB RE RF RG RH RN RU S SB SC SE SG \
SI SM SN SR T TA TB TC TE TH TI TL TM U V W XE Y YB ZN ZR";

/// `xray.structure`'s default `min_distance_sym_equiv` (Å).
const MIN_DISTANCE_SYM_EQUIV: f64 = 0.5;

/// One atom record as read.
#[derive(Debug, Clone)]
struct Atom {
    label: String,
    /// The atom name, columns 13–16, as written.
    name: String,
    xyz: [f64; 3],
    occupancy: f64,
    b: f64,
    /// `ANISOU` as u_cart (Å²), if present.
    uij: Option<[f64; 6]>,
    element: String,
    charge: String,
}

/// Read a PDB file into a structure.
pub fn read(text: &str) -> Result<Structure, String> {
    let mut cryst1 = None;
    let mut scale = [[0.0f64; 4]; 3];
    let mut scale_seen = [false; 3];
    let mut atoms: Vec<Atom> = Vec::new();
    for (n, line) in text.lines().enumerate() {
        let record = field(line, 0, 6);
        match record.trim_end() {
            "CRYST1" => cryst1 = Some(line.to_owned()),
            "SCALE1" | "SCALE2" | "SCALE3" => {
                let i = (record.as_bytes()[5] - b'1') as usize;
                for (j, (a, b)) in [(10, 20), (20, 30), (30, 40), (45, 55)]
                    .into_iter()
                    .enumerate()
                {
                    scale[i][j] = number(line, a, b, n)?;
                }
                scale_seen[i] = true;
            }
            "ATOM" | "HETATM" => atoms.push(atom(line, n)?),
            "ANISOU" => {
                let Some(last) = atoms.last_mut() else {
                    return Err(format!("line {}: ANISOU before any atom", n + 1));
                };
                let mut u = [0.0; 6];
                // u11 u22 u33 u12 u13 u23, ×10⁻⁴ Å², columns 29–70.
                for (i, v) in u.iter_mut().enumerate() {
                    let a = 28 + 7 * i;
                    *v = number(line, a, a + 7, n)? * 1e-4;
                }
                last.uij = Some(u);
            }
            _ => {}
        }
    }
    let cryst1 = cryst1.ok_or("the PDB file has no CRYST1 record (crystal symmetry)")?;
    let mut params = [0.0; 6];
    for (i, (a, b)) in [(6, 15), (15, 24), (24, 33), (33, 40), (40, 47), (47, 54)]
        .into_iter()
        .enumerate()
    {
        params[i] = number(&cryst1, a, b, 0)?;
    }
    let cell = UnitCell::new(params)?;
    let symbol = field(&cryst1, 55, 66).trim().to_owned();
    let group = space_group_from_cryst1(&symbol)?;
    if atoms.is_empty() {
        return Err("the PDB file has no ATOM or HETATM records".into());
    }

    // The SCALEn rule: a matrix within 1e-6 of the cell's fractionalization
    // matrix is replaced by it, and dropped when it has no translation.
    let mut scale_matrix: Option<([f64; 9], [f64; 3])> = None;
    if scale_seen.iter().all(|&s| s) {
        let r: [f64; 9] = std::array::from_fn(|k| scale[k / 3][k % 3]);
        let t = [scale[0][3], scale[1][3], scale[2][3]];
        let close = r
            .iter()
            .zip(&cell.frac)
            .map(|(s, f)| (s - f).abs())
            .fold(0.0f64, f64::max)
            < 1e-6;
        scale_matrix = match (close, t == [0.0; 3]) {
            (true, true) => None,
            (true, false) => Some((cell.frac, t)),
            (false, _) => Some((r, t)),
        };
        if scale_matrix.is_some_and(|(r, _)| det(&r) == 0.0) {
            scale_matrix = None;
        }
    }

    let ops = group.ops.clone();
    let mut scatterers = Vec::with_capacity(atoms.len());
    for a in atoms {
        if matches!(a.name.trim(), "PEAK" | "SITE") {
            return Err(format!(
                "{}: atoms named PEAK/SITE (constant scatterers) are not supported",
                a.label
            ));
        }
        let site = match scale_matrix {
            None => cell.fractionalize(a.xyz),
            Some((r, t)) => {
                let s = mat_vec(&r, a.xyz);
                [s[0] + t[0], s[1] + t[1], s[2] + t[2]]
            }
        };
        let scattering_type = scattering_type(&a)?;
        let (u_iso, u_star) = match a.uij {
            None => (b_as_u(a.b), None),
            Some(u) => (0.0, Some(u_cart_as_u_star(&cell, u))),
        };
        // non_unit_occupancy_implies_min_distance_sym_equiv_zero
        let min_distance = if a.occupancy != 1.0 {
            0.0
        } else {
            MIN_DISTANCE_SYM_EQUIV
        };
        let (site, multiplicity) = site_symmetry(&cell, &ops, site, min_distance)
            .map_err(|e| format!("{}: {e}", a.label))?;
        scatterers.push(Scatterer {
            label: a.label,
            scattering_type,
            site,
            occupancy: a.occupancy,
            u_iso,
            u_star,
            fp: 0.0,
            fdp: 0.0,
            multiplicity,
        });
    }
    Ok(Structure {
        cell,
        hall: group.hall,
        scatterers,
    })
}

/// Set `f'`/`f''` from the Sasaki tables, as
/// `xray_structure.set_inelastic_form_factors(photon=wavelength, table="sasaki")`.
pub fn set_inelastic_form_factors(
    structure: &mut Structure,
    wavelength: f64,
) -> Result<(), String> {
    for s in &mut structure.scatterers {
        if let Some((fp, fdp)) = eltbx::sasaki_fp_fdp(&s.scattering_type, wavelength)
            .map_err(|e| format!("{}: {e}", s.label))?
        {
            s.fp = fp;
            s.fdp = fdp;
        }
    }
    Ok(())
}

/// Columns `[a, b)` (0-based) of a line, padded with nothing past its end.
fn field(line: &str, a: usize, b: usize) -> &str {
    let n = line.len();
    line.get(a.min(n)..b.min(n)).unwrap_or("")
}

fn number(line: &str, a: usize, b: usize, n: usize) -> Result<f64, String> {
    let f = field(line, a, b).trim();
    f.parse()
        .map_err(|_| format!("line {}: bad number {f:?} in columns {}-{b}", n + 1, a + 1))
}

fn atom(line: &str, n: usize) -> Result<Atom, String> {
    let name = field(line, 12, 16).to_owned();
    // iotbx's `atom.id_str()`: columns 13–27 (name, altloc, residue, chain, number).
    let label = format!("pdb=\"{:<15}\"", field(line, 12, 27));
    let xyz = [
        number(line, 30, 38, n)?,
        number(line, 38, 46, n)?,
        number(line, 46, 54, n)?,
    ];
    // iotbx reads a blank occupancy or B as 0.
    let optional = |a, b| -> Result<f64, String> {
        if field(line, a, b).trim().is_empty() {
            Ok(0.0)
        } else {
            number(line, a, b, n)
        }
    };
    Ok(Atom {
        label,
        name,
        xyz,
        occupancy: optional(54, 60)?,
        b: optional(60, 66)?,
        uij: None,
        element: field(line, 76, 78).to_owned(),
        charge: field(line, 78, 80).to_owned(),
    })
}

/// The scattering type of an atom: `determine_chemical_element_simple`, then
/// `charge_tidy`, then `get_standard_label(element + charge, exact=False)`.
fn scattering_type(a: &Atom) -> Result<String, String> {
    if a.element.trim() == "IS" {
        return Err(format!("{}: the IS element type is not supported", a.label));
    }
    let element = chemical_element(a).ok_or_else(|| {
        format!(
            "{}: unknown chemical element type; give it in columns 77-78, right justified",
            a.label
        )
    })?;
    let charge = charge_tidy(&a.charge)
        .ok_or_else(|| format!("{}: unknown charge {:?}", a.label, a.charge))?;
    eltbx::standard_label(&format!("{element}{charge}"), false)
        .ok_or_else(|| format!("{}: unknown scattering type {element}{charge}", a.label))
}

fn is_element(s: &str) -> bool {
    ELEMENTS.split_whitespace().any(|e| e == s)
}

/// `atom::determine_chemical_element_simple`: the right-justified element
/// columns, else (when blank) the first two characters of the atom name.
fn chemical_element(a: &Atom) -> Option<String> {
    let stripped = a.element.trim();
    let mut e: Vec<char> = format!("{stripped:>2}").chars().collect();
    if e.len() > 2 {
        return None;
    }
    let l: String = if e[0] == ' ' {
        e[1].to_string()
    } else {
        e[1] = e[1].to_ascii_uppercase();
        e.iter().collect()
    };
    if is_element(&l) {
        return Some(e.iter().collect());
    }
    if stripped.is_empty() {
        let raw: Vec<char> = a.name.chars().take(2).collect();
        if raw.len() == 2 {
            let mut n = raw;
            if n[0].is_ascii_digit() {
                n[0] = ' ';
            }
            let l: String = if n[0] == ' ' {
                n[1].to_string()
            } else {
                n.iter().collect()
            };
            if is_element(&l) {
                return Some(n.iter().collect());
            }
        }
    }
    None
}

/// `atom::charge_tidy(strip=false)`: two characters (`"  "`, `"2+"`, `"1-"`), or
/// `None` for a charge it cannot read.
fn charge_tidy(raw: &str) -> Option<String> {
    let mut c: Vec<char> = raw.chars().chain(std::iter::repeat('\0')).take(2).collect();
    if c[0] == '\0' {
        return Some("  ".into());
    }
    if c[1] == '\0' {
        c[1] = ' ';
    }
    let blank = |x: char| x == ' ' || x == '0';
    if blank(c[0]) && blank(c[1]) {
        return Some("  ".into());
    }
    if c[0] == '+' || c[0] == '-' {
        if c[1] == c[0] {
            c[0] = '2';
            return Some(c.iter().collect());
        }
        c.swap(0, 1);
    }
    if c[1] == '+' || c[1] == '-' {
        if c[0] == ' ' {
            c[0] = '1';
            return Some(c.iter().collect());
        }
        if c[0].is_ascii_digit() {
            return Some(c.iter().collect());
        }
    }
    None
}

/// The CRYST1 space group symbol as a space group: PDB writes the
/// Hermann–Mauguin symbol (`P 21 21 21`, `P 1 21 1`, `H 3`, `R 3 2`).
fn space_group_from_cryst1(symbol: &str) -> Result<SpaceGroup, String> {
    if symbol.is_empty() {
        return Err("the CRYST1 record has no space group".into());
    }
    let trimmed = symbol.trim();
    let name = match trimmed.strip_prefix("H ") {
        // PDB's H lattice is the hexagonal setting of R.
        Some(rest) => format!("R {rest}:H"),
        None if trimmed.starts_with('R') && !trimmed.contains(':') => format!("{trimmed}:H"),
        None => trimmed.to_owned(),
    };
    SpaceGroup::from_name(&name)
        .or_else(|_| SpaceGroup::from_name(trimmed))
        .map_err(|e| format!("CRYST1 space group {symbol:?}: {e}"))
}

fn det(m: &[f64; 9]) -> f64 {
    m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
        + m[2] * (m[3] * m[7] - m[4] * m[6])
}

/// `adptbx::u_cart_as_u_star`: `F · U · Fᵀ` with `F` the fractionalization
/// matrix, in `(11, 22, 33, 12, 13, 23)` order.
fn u_cart_as_u_star(cell: &UnitCell, u: [f64; 6]) -> [f64; 6] {
    let full = [[u[0], u[3], u[4]], [u[3], u[1], u[5]], [u[4], u[5], u[2]]];
    let f = &cell.frac;
    let fm = |i: usize, j: usize| f[3 * i + j];
    let fu: [[f64; 3]; 3] = std::array::from_fn(|i| {
        std::array::from_fn(|j| (0..3).map(|k| fm(i, k) * full[k][j]).sum())
    });
    let r = |i: usize, j: usize| -> f64 { (0..3).map(|k| fu[i][k] * fm(j, k)).sum() };
    [r(0, 0), r(1, 1), r(2, 2), r(0, 1), r(0, 2), r(1, 2)]
}

/// A symmetry operation with an unreduced integer translation (1/[`DEN`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct RtMx {
    r: [[i32; 3]; 3],
    t: [i32; 3],
}

impl RtMx {
    /// `self * other`: apply `other` first; translations are not reduced.
    fn mul(&self, other: &RtMx) -> RtMx {
        let mut r = [[0; 3]; 3];
        let mut t = self.t;
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| self.r[i][k] * other.r[k][j]).sum();
                t[i] += self.r[i][j] * other.t[j];
            }
        }
        RtMx { r, t }
    }

    fn apply(&self, x: [f64; 3]) -> [f64; 3] {
        std::array::from_fn(|i| {
            (0..3).map(|j| f64::from(self.r[i][j]) * x[j]).sum::<f64>()
                + f64::from(self.t[i]) / f64::from(DEN)
        })
    }
}

/// `rot_mx::accumulate`: `I + R + R² + …` up to the rotation's order.
fn accumulate(r: &[[i32; 3]; 3]) -> [[i32; 3]; 3] {
    const I: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    let mut sum = I;
    let mut power = *r;
    let mut n = 0;
    while power != I {
        for i in 0..3 {
            for j in 0..3 {
                sum[i][j] += power[i][j];
            }
        }
        let next = RtMx {
            r: power,
            t: [0; 3],
        }
        .mul(&RtMx { r: *r, t: [0; 3] });
        power = next.r;
        n += 1;
        assert!(n <= 6, "rotation of order > 6");
    }
    sum
}

/// cctbx `fractional::mod_short`: each component into (−½, ½].
fn mod_short(x: f64) -> f64 {
    let mut v = x % 1.0;
    if v <= -0.5 {
        v += 1.0;
    } else if v > 0.5 {
        v -= 1.0;
    }
    v
}

/// `sgtbx::site_symmetry` with `min_distance_sym_equiv`: the exact special
/// position near `site` and its multiplicity. Operations (with lattice
/// translations) moving the site by at most the distance join its point group,
/// and the site becomes the average of its images under that group, repeated
/// until the group is stable.
fn site_symmetry(
    cell: &UnitCell,
    ops: &[Op],
    original: [f64; 3],
    min_distance: f64,
) -> Result<([f64; 3], usize), String> {
    let order_z = ops.len();
    let min_sq = min_distance * min_distance;
    if min_sq == 0.0 {
        return Ok((original, order_z));
    }
    let length_sq = |d: [f64; 3]| {
        let g = &cell.metr_mx;
        d[0] * d[0] * g[0]
            + d[1] * d[1] * g[1]
            + d[2] * d[2] * g[2]
            + 2.0 * (d[0] * d[1] * g[3] + d[0] * d[2] * g[4] + d[1] * d[2] * g[5])
    };
    let identity = RtMx {
        r: [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        t: [0; 3],
    };
    let mut exact = original;
    let mut last: Option<Vec<RtMx>> = None;
    loop {
        let mut close: Vec<(RtMx, f64)> = vec![(identity, 0.0)];
        for op in ops {
            let s = RtMx { r: op.r, t: op.t };
            let cum_r = accumulate(&op.r);
            let mate = s.apply(exact);
            let delta0: [f64; 3] = std::array::from_fn(|i| mod_short(mate[i] - exact[i]));
            let u0: [i32; 3] =
                std::array::from_fn(|i| ((exact[i] + delta0[i]) - mate[i]).round() as i32);
            for du in -1..=1 {
                for dv in -1..=1 {
                    for dw in -1..=1 {
                        let u = [du, dv, dw];
                        let delta: [f64; 3] = std::array::from_fn(|i| delta0[i] + f64::from(u[i]));
                        let d2 = length_sq(delta);
                        if d2 <= min_sq {
                            let stu: [i32; 3] =
                                std::array::from_fn(|i| s.t[i] + DEN * (u0[i] + u[i]));
                            let intrinsic: [i32; 3] =
                                std::array::from_fn(|i| (0..3).map(|j| cum_r[i][j] * stu[j]).sum());
                            if intrinsic == [0; 3] {
                                close.push((RtMx { r: op.r, t: stu }, d2));
                            }
                        }
                    }
                }
            }
        }
        close[1..].sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut group: Vec<RtMx> = vec![close[0].0];
        for &(m, _) in &close[1..] {
            try_expand(&mut group, m);
        }
        if !order_z.is_multiple_of(group.len()) {
            return Err("inconsistent site symmetry".into());
        }
        if last.as_ref() == Some(&group) {
            return Ok((exact, order_z / group.len()));
        }
        // special_op = Σ ops / n; exact = special_op · original.
        let n = group.len() as f64;
        let mut sum = [0.0f64; 3];
        for m in &group {
            let x = m.apply(original);
            for i in 0..3 {
                sum[i] += x[i];
            }
        }
        exact = sum.map(|v| v / n);
        last = Some(group);
    }
}

/// `rt_point_group::try_expand`: add `s` and close the group under products;
/// undo if two operations share a rotation with different translations.
fn try_expand(group: &mut Vec<RtMx>, s: RtMx) {
    /// `rt_point_group::add`: false if the rotation is present with another translation.
    fn add(group: &mut Vec<RtMx>, m: RtMx) -> bool {
        match group.iter().find(|g| g.r == m.r) {
            Some(g) => g.t == m.t,
            None => {
                group.push(m);
                true
            }
        }
    }
    let before = group.len();
    let mut trial = s;
    let mut i = group.len();
    let mut j = 1;
    loop {
        if !add(group, trial) {
            group.truncate(before);
            return;
        }
        if j > i {
            i += 1;
            j = 1;
        }
        if i == group.len() {
            break;
        }
        trial = group[j].mul(&group[i]);
        j += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tidies_charges_as_iotbx() {
        for (raw, want) in [
            ("", Some("  ")),
            ("  ", Some("  ")),
            ("00", Some("  ")),
            ("2+", Some("2+")),
            ("+2", Some("2+")),
            (" +", Some("1+")),
            ("+ ", Some("1+")),
            ("--", Some("2-")),
            ("x+", None),
        ] {
            assert_eq!(charge_tidy(raw).as_deref(), want, "{raw:?}");
        }
    }

    #[test]
    fn reads_atoms_and_snaps_special_positions() {
        let pdb = "\
CRYST1   10.000   10.000   10.000  90.00  90.00  90.00 P 1 2 1
ATOM      1  O   HOH A   1       0.010   2.000   0.020  1.00 20.00           O
ATOM      2  O   HOH A   2       1.000   2.000   3.000  0.50 20.00           O
HETATM    3 FE   HEM A   3       4.000   5.000   6.000  1.00 30.00          FE2+
ATOM      4  CA  ALA A   4       1.000   1.000   1.000  1.00 10.00
";
        let s = read(pdb).unwrap();
        assert_eq!(s.scatterers.len(), 4);
        // On the 2-fold (0, y, 0): snapped, multiplicity 1 of 2.
        let w = &s.scatterers[0];
        assert_eq!(w.site, [0.0, 0.2, 0.0]);
        assert_eq!(w.multiplicity, 1);
        assert_eq!(s.scatterers[1].multiplicity, 2);
        assert_eq!(s.scatterers[2].scattering_type, "Fe2+");
        // Blank element: from the atom name " CA " → C (not Ca).
        assert_eq!(s.scatterers[3].scattering_type, "C");
        assert!(
            (s.scatterers[3].u_iso - 10.0 / super::super::structure::EIGHT_PI_SQ).abs() < 1e-15
        );
    }
}
