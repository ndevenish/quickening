//! Scalar bitshuffle: the bit transpose within one block, a port of the `_scal` routines
//! of `bitshuffle_core.c` (formats.md §4).
//!
//! A block of `n` elements (`n` a multiple of 8) of `elem_size` bytes is viewed as an
//! `n × (8·elem_size)` bit matrix; shuffling transposes it, so that bit `b` of every
//! element is stored contiguously. These are the staged scalar references that later SIMD
//! variants must match bit for bit.

/// Transpose an 8×8 bit matrix held in a `u64` (`TRANS_BIT_8X8` in bitshuffle).
#[inline]
fn trans_bit_8x8(mut x: u64) -> u64 {
    let mut t = (x ^ (x >> 7)) & 0x00AA_00AA_00AA_00AA;
    x = x ^ t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000_CCCC_0000_CCCC;
    x = x ^ t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x0000_0000_F0F0_F0F0;
    x ^ t ^ (t << 28)
}

fn check(len_in: usize, len_out: usize, n: usize, elem_size: usize) {
    assert!(
        n.is_multiple_of(8),
        "bitshuffle block length {n} not a multiple of 8"
    );
    assert_eq!(len_in, n * elem_size, "bitshuffle input length");
    assert_eq!(len_out, n * elem_size, "bitshuffle output length");
}

/// Bitshuffle `n` elements of `elem_size` bytes (`bshuf_trans_bit_elem_scal`).
pub fn shuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    let nbyte = n * elem_size;
    // 1. Byte transpose: element-major → byte-plane-major.
    let mut planes = vec![0u8; nbyte];
    for i in 0..n {
        for j in 0..elem_size {
            planes[j * n + i] = input[i * elem_size + j];
        }
    }
    // 2. Bit transpose within each group of 8 bytes of a plane.
    let nbyte_bitrow = nbyte / 8;
    let mut bitrows = vec![0u8; nbyte];
    for ii in 0..nbyte_bitrow {
        let mut x = trans_bit_8x8(u64::from_le_bytes(
            planes[ii * 8..ii * 8 + 8].try_into().unwrap(),
        ));
        for kk in 0..8 {
            bitrows[kk * nbyte_bitrow + ii] = x as u8;
            x >>= 8;
        }
    }
    // 3. Reorder rows: (8 × elem_size) rows of n/8 bytes, transposed (trans_bitrow_eight).
    let row = n / 8;
    for ii in 0..8 {
        for jj in 0..elem_size {
            let src = (ii * elem_size + jj) * row;
            let dst = (jj * 8 + ii) * row;
            output[dst..dst + row].copy_from_slice(&bitrows[src..src + row]);
        }
    }
}

/// Undo [`shuffle`] (`bshuf_untrans_bit_elem_scal`).
pub fn unshuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    let mut tmp = vec![0u8; n * elem_size];
    unshuffle_with(input, output, &mut tmp, n, elem_size);
}

/// [`unshuffle`] with a caller-provided scratch buffer of `n·elem_size` bytes.
pub fn unshuffle_with(input: &[u8], output: &mut [u8], tmp: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    assert_eq!(tmp.len(), n * elem_size, "bitshuffle scratch length");
    let nbyte = n * elem_size;
    // bshuf_trans_byte_bitrow_scal
    let nbyte_row = n / 8;
    for jj in 0..elem_size {
        for ii in 0..nbyte_row {
            for kk in 0..8 {
                tmp[ii * 8 * elem_size + jj * 8 + kk] = input[(jj * 8 + kk) * nbyte_row + ii];
            }
        }
    }
    // bshuf_shuffle_bit_eightelem_scal
    for jj in (0..8 * elem_size).step_by(8) {
        for ii in (0..nbyte).step_by(8 * elem_size) {
            let mut x = trans_bit_8x8(u64::from_le_bytes(
                tmp[ii + jj..ii + jj + 8].try_into().unwrap(),
            ));
            for kk in 0..8 {
                output[ii + jj / 8 + kk * elem_size] = x as u8;
                x >>= 8;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pseudo_random(len: usize, seed: u64) -> Vec<u8> {
        let mut s = seed;
        (0..len)
            .map(|_| {
                s = s
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (s >> 33) as u8
            })
            .collect()
    }

    #[test]
    fn round_trip() {
        for elem_size in [1, 2, 4, 8] {
            for n in [8, 16, 128, 2048] {
                let data = pseudo_random(n * elem_size, (n * elem_size) as u64);
                let mut sh = vec![0; data.len()];
                let mut back = vec![0; data.len()];
                shuffle(&data, &mut sh, n, elem_size);
                unshuffle(&sh, &mut back, n, elem_size);
                assert_eq!(data, back, "elem_size {elem_size}, n {n}");
            }
        }
    }

    #[test]
    fn bit_planes() {
        // Element i of a u16 block has only bit (i % 16) set. After shuffling, bit plane b
        // (n/8 bytes) has a 1 exactly at positions i with i % 16 == b.
        let n = 64;
        let vals: Vec<u16> = (0..n).map(|i| 1u16 << (i % 16)).collect();
        let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let mut sh = vec![0; bytes.len()];
        shuffle(&bytes, &mut sh, n, 2);
        for b in 0..16 {
            let plane = &sh[b * n / 8..(b + 1) * n / 8];
            for i in 0..n {
                let bit = (plane[i / 8] >> (i % 8)) & 1;
                assert_eq!(bit == 1, i % 16 == b, "plane {b}, element {i}");
            }
        }
    }
}
