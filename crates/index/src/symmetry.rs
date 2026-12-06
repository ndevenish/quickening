//! Space groups: the symmetry operations of a setting, from its Hall symbol, and
//! systematic absences.
//!
//! The settings table (`data/spacegroups.txt`) is generated from gemmi by
//! `tools/gen_spacegroups.py`; the tests compare every setting's operations, absences
//! and CCP4 description ([`SpaceGroup::ccp4_symmetry`]) with gemmi's.

/// Translations are in units of 1/[`DEN`].
pub const DEN: i32 = 24;

/// A symmetry operation `x' = R·x + t` on fractional coordinates (column vectors),
/// `t` in units of 1/[`DEN`], reduced to `[0, DEN)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Op {
    pub r: [[i32; 3]; 3],
    pub t: [i32; 3],
}

const IDENTITY: [[i32; 3]; 3] = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];

impl Op {
    pub const IDENTITY: Op = Op {
        r: IDENTITY,
        t: [0; 3],
    };

    fn new(r: [[i32; 3]; 3], t: [i32; 3]) -> Op {
        Op {
            r,
            t: t.map(|v| v.rem_euclid(DEN)),
        }
    }

    /// `self · other`: apply `other` first.
    pub fn then_after(&self, other: &Op) -> Op {
        let mut r = [[0; 3]; 3];
        let mut t = self.t;
        for i in 0..3 {
            for j in 0..3 {
                r[i][j] = (0..3).map(|k| self.r[i][k] * other.r[k][j]).sum();
                t[i] += self.r[i][j] * other.t[j];
            }
        }
        Op::new(r, t)
    }

    /// The operation as a coordinate triplet in gemmi's format (`-x+1/2,-y,z+1/2`):
    /// `Op::triplet()` with its default (lower-case `xyz`) style.
    pub fn triplet(&self) -> String {
        (0..3)
            .map(|i| triplet_part(self.r[i].map(|v| v * DEN), self.t[i]))
            .collect::<Vec<_>>()
            .join(",")
    }
}

/// `w`/[`DEN`] in lowest terms, as gemmi's `get_op_fraction`.
fn op_fraction(mut w: i32) -> (i32, i32) {
    let mut denom = 1;
    for _ in 0..3 {
        if w % 2 == 0 {
            w /= 2;
        } else {
            denom *= 2;
        }
    }
    if w % 3 == 0 {
        w /= 3;
    } else {
        denom *= 3;
    }
    (w, denom)
}

/// One row of an operation in gemmi's `make_triplet_part` format: `xyz` and `w` in
/// 1/[`DEN`].
fn triplet_part(xyz: [i32; 3], w: i32) -> String {
    let mut s = String::new();
    let sign = |s: &mut String, v: i32| {
        if v < 0 {
            s.push('-');
        } else if !s.is_empty() {
            s.push('+');
        }
    };
    let fraction = |s: &mut String, (n, d): (i32, i32)| {
        s.push_str(&n.to_string());
        if d != 1 {
            s.push_str(&format!("/{d}"));
        }
    };
    for (i, letter) in ['x', 'y', 'z'].into_iter().enumerate() {
        if xyz[i] == 0 {
            continue;
        }
        sign(&mut s, xyz[i]);
        let a = xyz[i].abs();
        if a == DEN {
            s.push(letter);
        } else {
            let (n, d) = op_fraction(a);
            if n == 1 {
                s.push_str(&format!("{letter}/{d}"));
            } else {
                fraction(&mut s, (n, d));
                s.push('*');
                s.push(letter);
            }
        }
    }
    if w != 0 {
        sign(&mut s, w);
        fraction(&mut s, op_fraction(w.abs()));
    }
    s
}

/// A setting as CCP4 programs describe it, and as gemmi writes it to an MTZ file
/// (`SYMINF` and `SYMM` records). From gemmi's settings table.
#[derive(Debug, Clone, PartialEq)]
pub struct Ccp4Symmetry {
    /// gemmi's CCP4 number: the space-group number for the standard setting, 1000+ or
    /// 3000+ for some others, 0 for settings CCP4 does not number.
    pub number: u32,
    /// Hermann–Mauguin symbol without the extension (`P 21 21 21`, `R 3`).
    pub hm: String,
    /// CCP4's lattice type: `H` for the hexagonal setting of an R group, else the
    /// first letter of [`Ccp4Symmetry::hm`].
    pub lattice_type: char,
    /// Point group (`222`, `4/mmm`).
    pub point_group: String,
    /// The number of primitive operations (operations per centring vector).
    pub n_primitive: usize,
    /// Every operation in gemmi's order: each centring vector (outer, zero first), and
    /// for each the primitive operations in the order gemmi generates them.
    pub ops: Vec<Op>,
}

/// A space group in one setting.
#[derive(Debug, Clone, PartialEq)]
pub struct SpaceGroup {
    pub number: u32,
    /// Extended Hermann–Mauguin symbol (`P 1 21 1`, `R 3:H`).
    pub xhm: String,
    pub hall: String,
    /// All operations, centring included, sorted.
    pub ops: Vec<Op>,
}

/// One row of the settings table.
#[derive(Debug, Clone, Copy)]
struct Setting {
    number: u32,
    xhm: &'static str,
    short: &'static str,
    hall: &'static str,
    ccp4: u32,
    point_group: &'static str,
    /// gemmi's primitive operations, as indices into the setting's sorted operations.
    symop_order: &'static str,
}

fn settings() -> impl Iterator<Item = Setting> {
    include_str!("data/spacegroups.txt")
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
        .map(|l| {
            let mut f = l.split('|');
            let mut next = || f.next().expect("7 fields");
            Setting {
                number: next().parse().expect("number"),
                xhm: next(),
                short: next(),
                hall: next(),
                ccp4: next().parse().expect("ccp4 number"),
                point_group: next(),
                symop_order: next(),
            }
        })
}

fn squash(s: &str) -> String {
    s.chars()
        .filter(|c| !c.is_whitespace() && *c != '_')
        .flat_map(char::to_lowercase)
        .collect()
}

impl SpaceGroup {
    /// Look up a space group by number (its first setting: origin choice 1, hexagonal
    /// axes for R), Hermann–Mauguin symbol with or without spaces (`P 21 21 21`,
    /// `P212121`, `C2`, `R3:H`, `H3`, `P n n n:2`), or Hall symbol (`hall:-P 2ac 2n`).
    pub fn from_name(name: &str) -> Result<SpaceGroup, String> {
        let name = name.trim();
        let found = if let Some(h) = name.strip_prefix("hall:").or(name.strip_prefix("Hall:")) {
            return SpaceGroup::from_hall(0, h.trim(), h.trim());
        } else if let Ok(n) = name.parse::<u32>() {
            settings().find(|s| s.number == n)
        } else {
            let want = squash(name);
            // "H 3" is "R 3:H".
            let alt = want
                .strip_prefix('h')
                .filter(|_| !want.contains(':'))
                .map(|rest| format!("r{rest}:h"));
            settings()
                .find(|s| {
                    squash(s.xhm) == want || alt.as_ref().is_some_and(|a| squash(s.xhm) == *a)
                })
                .or_else(|| {
                    settings().find(|s| squash(s.xhm.split(':').next().unwrap_or("")) == want)
                })
                .or_else(|| settings().find(|s| squash(s.short) == want))
        };
        let s = found.ok_or_else(|| format!("unknown space group '{name}'"))?;
        SpaceGroup::from_hall(s.number, s.xhm, s.hall)
    }

    fn from_hall(number: u32, xhm: &str, hall: &str) -> Result<SpaceGroup, String> {
        let gens = parse_hall(hall)?;
        Ok(SpaceGroup {
            number,
            xhm: xhm.to_string(),
            hall: hall.to_string(),
            ops: close(&gens)?,
        })
    }

    /// The rotation parts of cctbx's representative operations (`smx()`) of
    /// the tidied group, in cctbx's order. That is the group `crystal.symmetry`
    /// works with (`space_group_info` tidies it), and the order matters to
    /// floating-point sums over the group, such as `average_unit_cell`.
    ///
    /// As cctbx: its Hall parser hands each matrix symbol to
    /// `space_group::expand_smx`, which closes the group by the products
    /// `smx[j] · smx[i]` in a fixed (i, j) sweep, keeping one of each ±R
    /// (centring and inversion are held apart). `make_tidy` then makes every
    /// rotation of a centric group proper and sorts all but the identity by
    /// `rot_mx_info`: |type| and type descending, then the axis by
    /// `cmp_i_vec`, then the sense descending. Checked against cctbx 2026.11
    /// for every setting in the table.
    pub fn cctbx_smx_rotations(&self) -> Result<Vec<[[i32; 3]; 3]>, String> {
        let gens = parse_hall(&self.hall)?;
        let negate = |r: [[i32; 3]; 3]| r.map(|row| row.map(|v| -v));
        let mut smx = vec![IDENTITY];
        let add = |smx: &mut Vec<[[i32; 3]; 3]>, r: [[i32; 3]; 3]| {
            if !smx.iter().any(|s| *s == r || *s == negate(r)) {
                smx.push(r);
            }
        };
        for g in &gens {
            // As expand_smx(new_smx).
            let mut trial = g.r;
            let mut i = smx.len();
            let mut j = 1;
            loop {
                add(&mut smx, trial);
                if smx.len() > 48 {
                    return Err(format!("Hall symbol '{}': too many rotations", self.hall));
                }
                if j > i {
                    i += 1;
                    j = 1;
                }
                if i == smx.len() {
                    break;
                }
                trial = mat_mul(&smx[j], &smx[i]);
                j += 1;
            }
        }
        // make_tidy.
        if self.is_centric() {
            for r in &mut smx {
                if det(r) < 0 {
                    *r = negate(*r);
                }
            }
        }
        smx[1..].sort_by_key(tidy_key);
        Ok(smx)
    }

    /// The lattice (centring) symbol of the Hall symbol: `P`, `A`, `B`, `C`,
    /// `I`, `R`, `S`, `T` or `F`.
    pub fn lattice_symbol(&self) -> char {
        self.hall
            .trim()
            .trim_start_matches('-')
            .chars()
            .next()
            .unwrap_or('P')
            .to_ascii_uppercase()
    }

    /// Whether the group contains the inversion (cctbx's `is_centric`).
    pub fn is_centric(&self) -> bool {
        let inversion = IDENTITY.map(|row| row.map(|v| -v));
        self.ops.iter().any(|op| op.r == inversion)
    }

    /// Whether reflection `h` is systematically absent: some operation fixes it
    /// (`h·R = h`) with a phase shift (`h·t` not an integer).
    pub fn is_absent(&self, h: [i32; 3]) -> bool {
        self.ops.iter().any(|op| {
            (0..3).all(|j| (0..3).map(|i| h[i] * op.r[i][j]).sum::<i32>() == h[j])
                && (0..3).map(|i| h[i] * op.t[i]).sum::<i32>().rem_euclid(DEN) != 0
        })
    }

    /// The setting's CCP4 description, from the first entry of gemmi's settings table
    /// with the same operations (gemmi's `find_spacegroup_by_ops`, which DIALS uses
    /// for the MTZ). `None` for a group the table does not hold.
    pub fn ccp4_symmetry(&self) -> Option<Ccp4Symmetry> {
        // Close only the settings with the same number of operations.
        let s = settings().find(|s| {
            s.symop_order.split(',').count() * (centring_of(s.hall).len() + 1) == self.ops.len()
                && SpaceGroup::from_hall(s.number, s.xhm, s.hall).is_ok_and(|g| g.ops == self.ops)
        })?;
        let primitive: Vec<Op> = s
            .symop_order
            .split(',')
            .map(|i| self.ops[i.parse::<usize>().expect("symop index")])
            .collect();
        let ops = std::iter::once([0; 3])
            .chain(centring_of(s.hall))
            .flat_map(|c| {
                primitive
                    .iter()
                    .map(move |p| Op::new(p.r, [p.t[0] + c[0], p.t[1] + c[1], p.t[2] + c[2]]))
            })
            .collect();
        let (hm, ext) = s.xhm.split_once(':').unwrap_or((s.xhm, ""));
        Some(Ccp4Symmetry {
            number: s.ccp4,
            hm: hm.to_string(),
            lattice_type: if ext == "H" {
                'H'
            } else {
                hm.chars().next().unwrap_or('P')
            },
            point_group: s.point_group.to_string(),
            n_primitive: primitive.len(),
            ops,
        })
    }

    /// The operations with a translation part, which alone can make a reflection
    /// absent; a cheaper group for [`SpaceGroup::is_absent`].
    pub fn absence_ops(&self) -> SpaceGroup {
        SpaceGroup {
            ops: self.ops.iter().copied().filter(|o| o.t != [0; 3]).collect(),
            ..self.clone()
        }
    }
}

/// Close a set of generators into a group (translations modulo 1).
fn close(gens: &[Op]) -> Result<Vec<Op>, String> {
    let mut ops = vec![Op::IDENTITY];
    let mut i = 0;
    while i < ops.len() {
        for g in gens {
            let p = g.then_after(&ops[i]);
            if !ops.contains(&p) {
                ops.push(p);
                if ops.len() > 192 {
                    return Err("Hall symbol generates more than 192 operations".into());
                }
            }
        }
        i += 1;
    }
    ops.sort();
    Ok(ops)
}

/// Rotation matrix of order `n` about a principal axis (0 = x, 1 = y, 2 = z), in the
/// Hall convention (hexagonal axes for 3- and 6-folds).
fn principal(n: u32, axis: usize) -> Option<[[i32; 3]; 3]> {
    Some(match (axis, n) {
        (_, 1) => IDENTITY,
        (0, 2) => [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
        (0, 3) => [[1, 0, 0], [0, 0, -1], [0, 1, -1]],
        (0, 4) => [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        (0, 6) => [[1, 0, 0], [0, 1, -1], [0, 1, 0]],
        (1, 2) => [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
        (1, 3) => [[-1, 0, 1], [0, 1, 0], [-1, 0, 0]],
        (1, 4) => [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        (1, 6) => [[0, 0, 1], [0, 1, 0], [-1, 0, 1]],
        (2, 2) => [[-1, 0, 0], [0, -1, 0], [0, 0, 1]],
        (2, 3) => [[0, -1, 0], [1, -1, 0], [0, 0, 1]],
        (2, 4) => [[0, -1, 0], [1, 0, 0], [0, 0, 1]],
        (2, 6) => [[1, -1, 0], [1, 0, 0], [0, 0, 1]],
        _ => return None,
    })
}

/// Two-fold about a face diagonal: `'` (`primed`) or `"`, relative to the preceding
/// principal axis.
fn diagonal_two(preceding: usize, primed: bool) -> [[i32; 3]; 3] {
    match (preceding, primed) {
        (0, true) => [[-1, 0, 0], [0, 0, -1], [0, -1, 0]],
        (0, false) => [[-1, 0, 0], [0, 0, 1], [0, 1, 0]],
        (1, true) => [[0, 0, -1], [0, -1, 0], [-1, 0, 0]],
        (1, false) => [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
        (_, true) => [[0, -1, 0], [-1, 0, 0], [0, 0, -1]],
        (_, false) => [[0, 1, 0], [1, 0, 0], [0, 0, -1]],
    }
}

const BODY_DIAGONAL_THREE: [[i32; 3]; 3] = [[0, 0, 1], [1, 0, 0], [0, 1, 0]];

/// Centring translations of a lattice symbol, in 1/[`DEN`].
fn centring(l: char) -> Option<Vec<[i32; 3]>> {
    let (h, t, tt) = (DEN / 2, DEN / 3, 2 * DEN / 3);
    Some(match l {
        'P' => vec![],
        'A' => vec![[0, h, h]],
        'B' => vec![[h, 0, h]],
        'C' => vec![[h, h, 0]],
        'I' => vec![[h, h, h]],
        'R' => vec![[tt, t, t], [t, tt, tt]],
        'S' => vec![[t, t, tt], [tt, tt, t]],
        'T' => vec![[t, tt, t], [tt, t, tt]],
        'F' => vec![[0, h, h], [h, 0, h], [h, h, 0]],
        _ => return None,
    })
}

/// The centring vectors (after the zero vector) of a table Hall symbol's lattice.
fn centring_of(hall: &str) -> Vec<[i32; 3]> {
    let l = hall
        .trim()
        .trim_start_matches('-')
        .chars()
        .next()
        .unwrap_or('P');
    centring(l.to_ascii_uppercase()).unwrap_or_default()
}

/// The generators of a Hall symbol (Hall 1981; as in sgtbx and gemmi).
fn parse_hall(hall: &str) -> Result<Vec<Op>, String> {
    let bad = |why: &str| format!("Hall symbol '{hall}': {why}");
    let (body, shift) = match hall.split_once('(') {
        Some((b, s)) => {
            let s = s
                .trim_end()
                .strip_suffix(')')
                .ok_or_else(|| bad("unclosed '('"))?;
            let v: Vec<i32> = s
                .split_whitespace()
                .map(|w| w.parse::<i32>().map(|v| v * DEN / 12))
                .collect::<Result<_, _>>()
                .map_err(|_| bad("origin shift"))?;
            let v: [i32; 3] = v
                .try_into()
                .map_err(|_| bad("origin shift needs 3 numbers"))?;
            (b, Some(v))
        }
        None => (hall, None),
    };
    let mut words = body.split_whitespace();
    let lattice = words.next().ok_or_else(|| bad("empty"))?;
    let (centro, l) = match lattice.strip_prefix('-') {
        Some(l) => (true, l),
        None => (false, lattice),
    };
    let mut chars = l.chars();
    let (Some(l), None) = (chars.next(), chars.next()) else {
        return Err(bad("lattice symbol"));
    };
    let mut gens: Vec<Op> = centring(l.to_ascii_uppercase())
        .ok_or_else(|| bad("lattice symbol"))?
        .into_iter()
        .map(|t| Op::new(IDENTITY, t))
        .collect();
    if centro {
        gens.push(Op::new(IDENTITY.map(|r| r.map(|v| -v)), [0; 3]));
    }
    // The previous matrix symbol's order and axis, for the default axes.
    let mut prev: Option<(u32, usize)> = None;
    for (i, w) in words.enumerate() {
        let mut c = w.chars().peekable();
        let improper = c.next_if_eq(&'-').is_some();
        let n = c
            .next()
            .and_then(|d| d.to_digit(10))
            .filter(|n| [1, 2, 3, 4, 6].contains(n))
            .ok_or_else(|| bad("rotation order"))?;
        // Axis: explicit, or the default for this position.
        let mut axis_sym = c.next_if(|ch| matches!(ch, 'x' | 'y' | 'z' | '\'' | '"' | '*'));
        if axis_sym.is_none() {
            axis_sym = match (i, n, prev) {
                (0, _, _) => Some('z'),
                (1, 2, Some((2 | 4, _))) => Some('x'),
                (1, 2, Some((3 | 6, _))) => Some('\''),
                (2, 3, _) => Some('*'),
                (_, 1, _) => Some('z'),
                _ => return Err(bad("matrix symbol without an axis")),
            };
        }
        let prev_axis = prev.map_or(2, |p| p.1);
        let (mut r, axis) = match axis_sym.unwrap_or('z') {
            'x' => (principal(n, 0), Some(0)),
            'y' => (principal(n, 1), Some(1)),
            'z' => (principal(n, 2), Some(2)),
            '\'' if n == 2 => (Some(diagonal_two(prev_axis, true)), None),
            '"' if n == 2 => (Some(diagonal_two(prev_axis, false)), None),
            '*' if n == 3 => (Some(BODY_DIAGONAL_THREE), None),
            _ => (None, None),
        };
        let mut rm = r.take().ok_or_else(|| bad("rotation and axis"))?;
        if improper {
            rm = rm.map(|row| row.map(|v| -v));
        }
        // Translations.
        let mut t = [0i32; 3];
        let (h, q) = (DEN / 2, DEN / 4);
        for ch in c {
            match ch {
                'a' => t[0] += h,
                'b' => t[1] += h,
                'c' => t[2] += h,
                'n' => t = [t[0] + h, t[1] + h, t[2] + h],
                'u' => t[0] += q,
                'v' => t[1] += q,
                'w' => t[2] += q,
                'd' => t = [t[0] + q, t[1] + q, t[2] + q],
                '1'..='5' => {
                    let k = ch.to_digit(10).unwrap_or(0) as i32;
                    let ax = axis.ok_or_else(|| bad("screw on a diagonal axis"))?;
                    t[ax] += k * DEN / n as i32;
                }
                _ => return Err(bad("translation symbol")),
            }
        }
        gens.push(Op::new(rm, t));
        prev = Some((n, axis.unwrap_or(prev_axis)));
    }
    if let Some(v) = shift {
        // Change of origin: (I, v)·(R, t)·(I, −v) = (R, t + v − R·v).
        gens = gens
            .into_iter()
            .map(|g| {
                let mut t = g.t;
                for i in 0..3 {
                    t[i] += v[i] - (0..3).map(|j| g.r[i][j] * v[j]).sum::<i32>();
                }
                Op::new(g.r, t)
            })
            .collect();
    }
    Ok(gens)
}

fn det(r: &[[i32; 3]; 3]) -> i32 {
    r[0][0] * (r[1][1] * r[2][2] - r[1][2] * r[2][1])
        - r[0][1] * (r[1][0] * r[2][2] - r[1][2] * r[2][0])
        + r[0][2] * (r[1][0] * r[2][1] - r[1][1] * r[2][0])
}

/// cctbx's `cmp_smx` order of a rotation (`rot_mx_info`), as a sort key: its
/// type (`rot_mx::type`), the axis of its proper part (the primitive integer
/// solution of `(R − I) x = 0`, last nonzero component positive, compared by
/// `cmp_i_vec`), and the sense of rotation (Boisen & Gibbs).
#[allow(clippy::type_complexity)]
fn tidy_key(r: &[[i32; 3]; 3]) -> (i32, i32, (i32, [u8; 3], [i32; 3], [i32; 3]), i32) {
    let d = det(r);
    let trace = r[0][0] + r[1][1] + r[2][2];
    let kind: i32 = match (trace, d) {
        (-3, _) => -1,
        (-2, _) => -6,
        (-1, -1) => -4,
        (-1, _) => 2,
        (0, -1) => -3,
        (0, _) => 3,
        (1, -1) => -2,
        (1, _) => 4,
        (2, _) => 6,
        _ => 1,
    };
    let (axis, sense) = if kind.abs() <= 1 {
        ([0; 3], 0)
    } else {
        let f = kind.signum();
        let m: [[i32; 3]; 3] =
            std::array::from_fn(|i| std::array::from_fn(|j| f * r[i][j] - i32::from(i == j)));
        let mut e = [0_i32; 3];
        'rows: for a in 0..3 {
            for b in a + 1..3 {
                let (x, y) = (m[a], m[b]);
                let c = [
                    x[1] * y[2] - x[2] * y[1],
                    x[2] * y[0] - x[0] * y[2],
                    x[0] * y[1] - x[1] * y[0],
                ];
                if c != [0; 3] {
                    e = c;
                    break 'rows;
                }
            }
        }
        let g = gcd(gcd(e[0].abs(), e[1].abs()), e[2].abs());
        let last = *e.iter().rev().find(|&&v| v != 0).expect("an axis");
        let e = e.map(|v| v / g * last.signum());
        let flat: [i32; 9] = std::array::from_fn(|k| r[k / 3][k % 3]);
        let t = f * trace;
        let sense = if t == 3 || t == -1 {
            0
        } else if e[1] == 0 && e[2] == 0 {
            if e[0] * f * flat[7] > 0 { 1 } else { -1 }
        } else if f * (flat[3] * e[2] - flat[6] * e[1]) > 0 {
            1
        } else {
            -1
        };
        (e, sense)
    };
    // cmp_i_vec: more zeros first, then nonzero components earlier, then the
    // smaller magnitudes, then the larger values.
    let zeros = axis.iter().filter(|&&v| v == 0).count() as i32;
    (
        -kind.abs(),
        -kind,
        (
            -zeros,
            axis.map(|v| u8::from(v == 0)),
            axis.map(i32::abs),
            axis.map(|v| -v),
        ),
        -sense,
    )
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 { a } else { gcd(b, a % b) }
}

/// `a · b`.
fn mat_mul(a: &[[i32; 3]; 3], b: &[[i32; 3]; 3]) -> [[i32; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fnv(values: impl Iterator<Item = i32>) -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for v in values {
            h ^= u64::from(v as i8 as u8);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    }

    /// Every setting's operations and absences match gemmi's
    /// (`tests/data/spacegroups_gemmi.txt`, from `tools/gen_spacegroups.py`).
    #[test]
    fn all_settings_match_gemmi() {
        let fixture = include_str!("../tests/data/spacegroups_gemmi.txt");
        let mut n = 0;
        for line in fixture.lines().filter(|l| !l.starts_with('#')) {
            let f: Vec<&str> = line.split('|').collect();
            let g = SpaceGroup::from_hall(0, f[0], f[0]).unwrap();
            assert_eq!(g.ops.len(), f[1].parse::<usize>().unwrap(), "{}", f[0]);
            let ops = fnv(g
                .ops
                .iter()
                .flat_map(|o| o.r.iter().flatten().copied().chain(o.t).collect::<Vec<_>>()));
            assert_eq!(format!("{ops:016x}"), f[2], "operations of {}", f[0]);
            let r = -6..=6;
            let absent: Vec<[i32; 3]> = r
                .clone()
                .flat_map(|h| {
                    r.clone()
                        .flat_map(move |k| (-6..=6).map(move |l| [h, k, l]))
                })
                .filter(|&h| h != [0; 3] && g.is_absent(h))
                .collect();
            assert_eq!(absent.len(), f[3].parse::<usize>().unwrap(), "{}", f[0]);
            assert_eq!(
                format!("{:016x}", fnv(absent.iter().flatten().copied())),
                f[4],
                "absences of {}",
                f[0]
            );
            // The CCP4 description, from the setting's own Hall symbol.
            let c = g.ccp4_symmetry().unwrap();
            assert_eq!(c.number.to_string(), f[5], "ccp4 number of {}", f[0]);
            assert_eq!(c.point_group, f[6], "point group of {}", f[0]);
            assert_eq!(c.n_primitive.to_string(), f[7], "primitive ops of {}", f[0]);
            let triplets: Vec<String> = c.ops.iter().map(Op::triplet).collect();
            let bytes = triplets.join("\n").into_bytes();
            assert_eq!(
                format!("{:016x}", fnv(bytes.iter().map(|&b| i32::from(b)))),
                f[8],
                "gemmi's operation order of {}",
                f[0]
            );
            n += 1;
        }
        assert_eq!(n, 564);
    }

    #[test]
    fn ccp4_symmetry() {
        let c = SpaceGroup::from_name("hall: P 2ac 2ab")
            .unwrap()
            .ccp4_symmetry()
            .unwrap();
        assert_eq!(
            (c.number, c.hm.as_str(), c.lattice_type),
            (19, "P 21 21 21", 'P')
        );
        assert_eq!(c.point_group, "222");
        let t: Vec<String> = c.ops.iter().map(Op::triplet).collect();
        assert_eq!(
            t,
            [
                "x,y,z",
                "-x+1/2,-y,z+1/2",
                "x+1/2,-y+1/2,-z",
                "-x,y+1/2,-z+1/2"
            ]
        );
        let r = SpaceGroup::from_name("R3")
            .unwrap()
            .ccp4_symmetry()
            .unwrap();
        assert_eq!((r.number, r.hm.as_str(), r.lattice_type), (146, "R 3", 'H'));
        assert_eq!((r.n_primitive, r.ops.len()), (3, 9));
        assert_eq!(r.ops[3].triplet(), "x+2/3,y+1/3,z+1/3");
        assert_eq!(
            SpaceGroup::from_name("R 3:R")
                .unwrap()
                .ccp4_symmetry()
                .unwrap()
                .lattice_type,
            'R'
        );
        assert!(
            SpaceGroup::from_name("hall:P 2 2 (1 2 3)")
                .unwrap()
                .ccp4_symmetry()
                .is_none()
        );
    }

    #[test]
    fn triplets() {
        let op = |r, t| Op::new(r, t);
        assert_eq!(op(IDENTITY, [0; 3]).triplet(), "x,y,z");
        assert_eq!(
            op([[0, -1, 0], [1, -1, 0], [0, 0, 1]], [0, 0, 8]).triplet(),
            "-y,x-y,z+1/3"
        );
        assert_eq!(
            op([[2, 0, 0], [0, 0, 0], [0, 0, 1]], [3, 0, 18]).triplet(),
            "2*x+1/8,,z+3/4"
        );
    }

    #[test]
    fn names() {
        let sg = |s: &str| SpaceGroup::from_name(s).unwrap();
        assert_eq!(sg("P212121").number, 19);
        assert_eq!(sg("P 21 21 21").xhm, "P 21 21 21");
        assert_eq!(sg("19").xhm, "P 21 21 21");
        assert_eq!(sg("C2").xhm, "C 1 2 1");
        assert_eq!(sg("P21").xhm, "P 1 21 1");
        assert_eq!(sg("R3").xhm, "R 3:H");
        assert_eq!(sg("H3").xhm, "R 3:H");
        assert_eq!(sg("R 3:R").xhm, "R 3:R");
        assert_eq!(sg("P3121").xhm, "P 31 2 1");
        assert_eq!(sg("P43212").number, 96);
        assert_eq!(sg("Fm-3m").number, 225);
        assert_eq!(sg("I23").number, 197);
        assert_eq!(sg("hall:-P 2ac 2n").ops.len(), 8);
        assert!(SpaceGroup::from_name("Q 2").is_err());
    }

    #[test]
    fn centric_groups() {
        let sg = |s: &str| SpaceGroup::from_name(s).unwrap();
        assert!(sg("Pmmm").is_centric());
        assert!(sg("Fm-3m").is_centric());
        assert!(sg("hall:-P 2ac 2n").is_centric());
        assert!(!sg("P212121").is_centric());
        assert!(!sg("P3121").is_centric());
        assert!(!sg("P-4").is_centric());
    }

    #[test]
    fn absences() {
        let p212121 = SpaceGroup::from_name("P212121").unwrap();
        assert!(p212121.is_absent([1, 0, 0]));
        assert!(!p212121.is_absent([2, 0, 0]));
        assert!(!p212121.is_absent([1, 1, 0]));
        let i23 = SpaceGroup::from_name("I23").unwrap();
        assert!(i23.is_absent([1, 0, 0]));
        assert!(!i23.is_absent([1, 1, 0]));
        let f = SpaceGroup::from_name("Fm-3m").unwrap();
        assert!(f.is_absent([1, 1, 0]));
        assert!(!f.is_absent([1, 1, 1]));
        assert!(!f.is_absent([2, 0, 0]));
    }
}
