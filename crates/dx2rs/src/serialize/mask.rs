//! DIALS external masks (docs/formats.md §5): a pickled tuple of `flex.bool`, one per
//! panel, each `(slow, fast)` with `true` = usable. This is what `dials.generate_mask`
//! writes and `dials.import lookup.mask=` and an `.expt` imageset's `"mask"` load; DIALS
//! has no other external mask format.
//!
//! Written with pickle protocol 3 (no memo); read ([`read_dials_mask_pickle`]) from the
//! pickle subset these files use, whatever the protocol (DIALS 2026.10 writes protocol 5
//! with memo and framing; Python 2 DIALS wrote protocol 2 with byte strings). A `flex.bool` pickles as
//! `bool()` then `__setstate__((grid, state))`, where `grid` is
//! `flex.grid((0, 0), (slow, fast), True)` with `__setstate__((slow, fast))`, and `state`
//! is the element count in scitbx's base-256 integer encoding followed by one ASCII
//! `'0'`/`'1'` per element (`scitbx/array_family/boost_python/flex_pickle_single_buffered.h`).

const MODULE: &str = "scitbx_array_family_flex_ext";

/// The pickle bytes of a DIALS mask: per panel, `(mask, fast, slow)` with `mask`
/// row-major `slow × fast`, `true` = usable.
pub fn dials_mask_pickle(panels: &[(&[bool], usize, usize)]) -> Vec<u8> {
    let mut b = vec![0x80, 3]; // PROTO 3
    b.push(b'('); // MARK
    for &(mask, fast, slow) in panels {
        assert_eq!(mask.len(), fast * slow, "mask size");
        global(&mut b, "bool");
        b.extend(b")R"); // bool()
        global(&mut b, "grid");
        int(&mut b, 0);
        int(&mut b, 0);
        b.push(0x86); // TUPLE2
        int(&mut b, slow);
        int(&mut b, fast);
        b.push(0x86);
        b.push(0x88); // NEWTRUE
        b.extend([0x87, b'R']); // TUPLE3, REDUCE: grid((0, 0), (slow, fast), True)
        int(&mut b, slow);
        int(&mut b, fast);
        b.extend([0x86, b'b']); // BUILD: grid.__setstate__((slow, fast))
        let mut state = base256(mask.len());
        state.extend(mask.iter().map(|&m| if m { b'1' } else { b'0' }));
        b.push(b'B'); // BINBYTES
        b.extend((state.len() as u32).to_le_bytes());
        b.extend(state);
        b.extend([0x86, b'b']); // BUILD: bool.__setstate__((grid, state))
    }
    b.extend(b"t."); // TUPLE, STOP
    b
}

fn global(b: &mut Vec<u8>, name: &str) {
    b.push(b'c');
    b.extend(format!("{MODULE}\n{name}\n").bytes());
}

/// BININT: a 4-byte signed little-endian integer.
fn int(b: &mut Vec<u8>, v: usize) {
    b.push(b'J');
    b.extend(i32::try_from(v).expect("pickle int").to_le_bytes());
}

/// scitbx `serialization::base_256::integer::signed_::to_string` for `n ≥ 0`: a byte
/// `1 + len` (0 for zero), then `len` little-endian bytes.
fn base256(n: usize) -> Vec<u8> {
    let bytes: Vec<u8> = n
        .to_le_bytes()
        .into_iter()
        .rev()
        .skip_while(|&x| x == 0)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut out = vec![if bytes.is_empty() {
        0
    } else {
        1 + bytes.len() as u8
    }];
    out.extend(bytes);
    out
}

/// One panel of a DIALS mask: row-major `slow × fast`, `true` = usable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PanelMask {
    pub mask: Vec<bool>,
    pub fast: usize,
    pub slow: usize,
}

/// Read a DIALS mask file (a pickled tuple of `flex.bool`, one per panel).
pub fn read_dials_mask(path: &std::path::Path) -> Result<Vec<PanelMask>, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    read_dials_mask_pickle(&bytes).map_err(|e| format!("{}: not a DIALS mask: {e}", path.display()))
}

/// A value on the pickle machine's stack (only the kinds DIALS masks use).
#[derive(Debug, Clone, PartialEq)]
enum V {
    Mark,
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    Bytes(Vec<u8>),
    Seq(Vec<V>),
    Global(String, String),
    /// `class(*args)`, then `__setstate__(state)` if built.
    Object {
        class: String,
        args: Vec<V>,
        state: Option<Box<V>>,
    },
}

/// Parse the pickle bytes of a DIALS mask.
pub fn read_dials_mask_pickle(b: &[u8]) -> Result<Vec<PanelMask>, String> {
    match unpickle(b)? {
        V::Seq(panels) => panels.iter().map(flex_bool).collect(),
        v => Err(format!("expected a tuple of flex.bool, found {}", kind(&v))),
    }
}

fn kind(v: &V) -> String {
    match v {
        V::Object { class, .. } => class.clone(),
        V::Seq(_) => "a tuple".into(),
        V::Bytes(_) => "bytes".into(),
        V::Str(_) => "a string".into(),
        V::Int(_) => "an int".into(),
        v => format!("{v:?}"),
    }
}

fn flex_bool(v: &V) -> Result<PanelMask, String> {
    let class = |v: &V, want: &str| match v {
        V::Object { class, args, state } if *class == format!("{MODULE}.{want}") => {
            Ok((args.clone(), state.as_deref().cloned()))
        }
        v => Err(format!("expected flex.{want}, found {}", kind(v))),
    };
    let (_, state) = class(v, "bool")?;
    let Some(V::Seq(state)) = state else {
        return Err("flex.bool without (grid, data) state".into());
    };
    let [grid, data] = &state[..] else {
        return Err("flex.bool state is not (grid, data)".into());
    };
    let (args, _) = class(grid, "grid")?;
    let ints = |v: &V| match v {
        V::Seq(x) => x
            .iter()
            .map(|i| match i {
                V::Int(i) => usize::try_from(*i).map_err(|_| "negative grid size".to_string()),
                _ => Err("grid bounds are not integers".into()),
            })
            .collect::<Result<Vec<_>, _>>(),
        _ => Err("grid bounds are not a tuple".into()),
    };
    let (origin, focus) = match &args[..] {
        [o, f, ..] => (ints(o)?, ints(f)?),
        _ => return Err("flex.grid without origin and size".into()),
    };
    let [slow, fast] = focus[..] else {
        return Err(format!(
            "a {}-dimensional mask, not 2-dimensional",
            focus.len()
        ));
    };
    if origin.iter().any(|&o| o != 0) {
        return Err("a flex.grid with a non-zero origin".into());
    }
    let V::Bytes(data) = data else {
        return Err("flex.bool data is not a byte string".into());
    };
    // The element count, scitbx base 256 (a byte `1 + len`, then `len` bytes LE).
    let (&head, rest) = data.split_first().ok_or("empty flex.bool data")?;
    let len = usize::from(head.saturating_sub(1));
    if head > 9 || rest.len() < len {
        return Err("bad flex.bool element count".into());
    }
    let n = rest[..len]
        .iter()
        .rev()
        .fold(0usize, |n, &b| (n << 8) | usize::from(b));
    let chars = &rest[len..];
    if n != slow * fast || chars.len() != n {
        return Err(format!(
            "flex.bool of {n} elements ({} given) on a {slow}×{fast} grid",
            chars.len()
        ));
    }
    let mask = chars
        .iter()
        .map(|&c| match c {
            b'1' => Ok(true),
            b'0' => Ok(false),
            _ => Err("flex.bool data is not '0'/'1'".to_string()),
        })
        .collect::<Result<_, _>>()?;
    Ok(PanelMask { mask, fast, slow })
}

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let s = self
            .b
            .get(self.pos..self.pos + n)
            .ok_or("truncated pickle")?;
        self.pos += n;
        Ok(s)
    }

    /// The bytes up to the next newline, which is skipped.
    fn line(&mut self) -> Result<&'a [u8], String> {
        let rest = &self.b[self.pos..];
        let n = rest
            .iter()
            .position(|&c| c == b'\n')
            .ok_or("truncated pickle")?;
        self.pos += n + 1;
        Ok(&rest[..n])
    }
}

/// A minimal pickle machine for the opcodes DIALS mask files use.
fn unpickle(b: &[u8]) -> Result<V, String> {
    let mut r = Reader { b, pos: 0 };
    let le = |s: &[u8]| s.iter().rev().fold(0u64, |n, &b| (n << 8) | u64::from(b));
    let mut stack: Vec<V> = Vec::new();
    let mut memo: std::collections::HashMap<u64, V> = Default::default();
    let pop = |stack: &mut Vec<V>| {
        stack
            .pop()
            .ok_or_else(|| "pickle stack underflow".to_string())
    };
    let pop_mark = |stack: &mut Vec<V>| -> Result<Vec<V>, String> {
        let m = stack
            .iter()
            .rposition(|v| *v == V::Mark)
            .ok_or("pickle MARK missing")?;
        let items = stack.split_off(m + 1);
        stack.pop();
        Ok(items)
    };
    let text =
        |s: &[u8]| String::from_utf8(s.to_vec()).map_err(|_| "bad UTF-8 in pickle".to_string());
    loop {
        let op = r.take(1)?[0];
        match op {
            0x80 => {
                r.take(1)?;
            }
            0x95 => {
                r.take(8)?;
            }
            b'.' => return pop(&mut stack),
            b'(' => stack.push(V::Mark),
            b'N' => stack.push(V::None),
            0x88 => stack.push(V::Bool(true)),
            0x89 => stack.push(V::Bool(false)),
            b'K' => stack.push(V::Int(le(r.take(1)?) as i64)),
            b'M' => stack.push(V::Int(le(r.take(2)?) as i64)),
            b'J' => {
                let s = r.take(4)?;
                stack.push(V::Int(i64::from(i32::from_le_bytes([
                    s[0], s[1], s[2], s[3],
                ]))));
            }
            0x8c | b'X' | 0x8d => {
                let n = le(r.take(match op {
                    0x8c => 1,
                    b'X' => 4,
                    _ => 8,
                })?) as usize;
                let s = r.take(n)?;
                stack.push(V::Str(text(s)?));
            }
            // Byte strings; Python 2 `str` (U, T) loads as bytes with encoding="bytes".
            b'C' | b'B' | 0x8e | b'U' | b'T' => {
                let n = le(r.take(match op {
                    b'C' | b'U' => 1,
                    b'B' | b'T' => 4,
                    _ => 8,
                })?) as usize;
                stack.push(V::Bytes(r.take(n)?.to_vec()));
            }
            b'c' => {
                let (m, n) = (text(r.line()?)?, text(r.line()?)?);
                stack.push(V::Global(m, n));
            }
            0x93 => {
                let (n, m) = (pop(&mut stack)?, pop(&mut stack)?);
                let (V::Str(m), V::Str(n)) = (m, n) else {
                    return Err("STACK_GLOBAL needs two strings".into());
                };
                stack.push(V::Global(m, n));
            }
            b')' => stack.push(V::Seq(Vec::new())),
            0x85..=0x87 => {
                let n = usize::from(op - 0x84);
                if stack.len() < n {
                    return Err("pickle stack underflow".into());
                }
                let items = stack.split_off(stack.len() - n);
                stack.push(V::Seq(items));
            }
            b't' | b'l' => {
                let items = pop_mark(&mut stack)?;
                stack.push(V::Seq(items));
            }
            b']' => stack.push(V::Seq(Vec::new())),
            b'a' => {
                let v = pop(&mut stack)?;
                match stack.last_mut() {
                    Some(V::Seq(l)) => l.push(v),
                    _ => return Err("APPEND to a non-list".into()),
                }
            }
            b'e' => {
                let items = pop_mark(&mut stack)?;
                match stack.last_mut() {
                    Some(V::Seq(l)) => l.extend(items),
                    _ => return Err("APPENDS to a non-list".into()),
                }
            }
            b'R' => {
                let (args, f) = (pop(&mut stack)?, pop(&mut stack)?);
                let (V::Global(m, n), V::Seq(args)) = (f, args) else {
                    return Err("REDUCE of something other than a class".into());
                };
                stack.push(V::Object {
                    class: format!("{m}.{n}"),
                    args,
                    state: None,
                });
            }
            b'b' => {
                let s = pop(&mut stack)?;
                match stack.last_mut() {
                    Some(V::Object { state, .. }) => *state = Some(Box::new(s)),
                    _ => return Err("BUILD of a non-object".into()),
                }
            }
            0x94 => {
                let v = stack.last().ok_or("MEMOIZE of an empty stack")?.clone();
                memo.insert(memo.len() as u64, v);
            }
            b'q' | b'r' => {
                let k = le(r.take(if op == b'q' { 1 } else { 4 })?);
                let v = stack.last().ok_or("PUT of an empty stack")?.clone();
                memo.insert(k, v);
            }
            b'h' | b'j' => {
                let k = le(r.take(if op == b'h' { 1 } else { 4 })?);
                stack.push(memo.get(&k).ok_or("pickle memo key missing")?.clone());
            }
            op => return Err(format!("unsupported pickle opcode 0x{op:02x}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base256_matches_scitbx() {
        // From flex.bool pickles made by DIALS 2026.10 (6 and 1200 elements).
        assert_eq!(base256(6), [2, 6]);
        assert_eq!(base256(1200), [3, 0xb0, 0x04]);
        assert_eq!(base256(0), [0]);
    }

    /// Two panels, checked to load in DIALS 2026.10 as
    /// `(flex.bool 2×3 [1,0,1,1,1,0], flex.bool 1×2 [0,0])`.
    #[test]
    fn two_panels() {
        let a = [true, false, true, true, true, false];
        let b = dials_mask_pickle(&[(&a, 3, 2), (&[false, false], 2, 1)]);
        let want: &[u8] = b"\x80\x03(cscitbx_array_family_flex_ext\nbool\n)R\
cscitbx_array_family_flex_ext\ngrid\nJ\0\0\0\0J\0\0\0\0\x86J\x02\0\0\0J\x03\0\0\0\x86\x88\x87R\
J\x02\0\0\0J\x03\0\0\0\x86bB\x08\0\0\0\x02\x06101110\x86b\
cscitbx_array_family_flex_ext\nbool\n)R\
cscitbx_array_family_flex_ext\ngrid\nJ\0\0\0\0J\0\0\0\0\x86J\x01\0\0\0J\x02\0\0\0\x86\x88\x87R\
J\x01\0\0\0J\x02\0\0\0\x86bB\x04\0\0\0\x02\x0200\x86bt.";
        assert_eq!(b, want);
    }

    #[test]
    fn round_trip() {
        let a = [true, false, true, true, true, false];
        let b = dials_mask_pickle(&[(&a, 3, 2), (&[false, false], 2, 1)]);
        let got = read_dials_mask_pickle(&b).unwrap();
        assert_eq!(
            got,
            [
                PanelMask {
                    mask: a.to_vec(),
                    fast: 3,
                    slow: 2
                },
                PanelMask {
                    mask: vec![false, false],
                    fast: 2,
                    slow: 1
                },
            ]
        );
    }

    /// `pickle.dumps((flex.bool(flex.grid(2, 3), ...),))` from DIALS 2026.10 (protocol 5,
    /// memo, framing), as `dials.generate_mask` writes it.
    #[test]
    fn dials_protocol_5() {
        let b: &[u8] = b"\x80\x05\x95_\0\0\0\0\0\0\0\x8c\x1cscitbx_array_family_flex_ext\x94\
\x8c\x04bool\x94\x93\x94)R\x94h\0\x8c\x04grid\x94\x93\x94K\0K\0\x86\x94K\x02K\x03\x86\x94\
\x88\x87\x94R\x94K\x02K\x03\x86\x94bC\x08\x02\x06110111\x94\x86\x94b\x85\x94.";
        let got = read_dials_mask_pickle(b).unwrap();
        assert_eq!(
            got,
            [PanelMask {
                mask: vec![true, true, false, true, true, true],
                fast: 3,
                slow: 2
            }]
        );
    }

    #[test]
    fn rejects_other_pickles() {
        // `pickle.dumps((1, 2))`.
        let e = read_dials_mask_pickle(b"\x80\x04K\x01K\x02\x86\x94.").unwrap_err();
        assert!(e.contains("expected flex.bool"), "{e}");
        let e = read_dials_mask_pickle(b"\x80\x04").unwrap_err();
        assert!(e.contains("truncated"), "{e}");
    }
}
