//! DIALS external masks (docs/formats.md §5): a pickled tuple of `flex.bool`, one per
//! panel, each `(slow, fast)` with `true` = usable. This is what `dials.generate_mask`
//! writes and `dials.import lookup.mask=` and an `.expt` imageset's `"mask"` load; DIALS
//! has no other external mask format.
//!
//! Written with pickle protocol 3 (no memo). A `flex.bool` pickles as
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
}
