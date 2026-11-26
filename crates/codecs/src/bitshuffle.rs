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

/// [`unshuffle`] with a caller-provided scratch buffer of `n·elem_size` bytes. Uses the
/// NEON kernel ([`neon`]) on aarch64 for 2- and 4-byte elements; it is bit-identical to
/// [`unshuffle_scalar`].
pub fn unshuffle_with(input: &[u8], output: &mut [u8], tmp: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    #[cfg(target_arch = "aarch64")]
    if matches!(elem_size, 2 | 4) && !crate::force_scalar() {
        neon::unshuffle(input, output, n, elem_size);
        return;
    }
    unshuffle_scalar(input, output, tmp, n, elem_size);
}

/// The scalar reference for [`unshuffle_with`] (`bshuf_untrans_bit_elem_scal`).
pub fn unshuffle_scalar(
    input: &[u8],
    output: &mut [u8],
    tmp: &mut [u8],
    n: usize,
    elem_size: usize,
) {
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

/// Unshuffle the 8 elements of group `g` (scalar; for block tails).
#[cfg_attr(not(target_arch = "aarch64"), allow(dead_code))]
fn unshuffle_group(input: &[u8], output: &mut [u8], n: usize, elem_size: usize, g: usize) {
    let row = n / 8;
    for j in 0..elem_size {
        let mut bytes = [0u8; 8];
        for (p, b) in bytes.iter_mut().enumerate() {
            *b = input[(8 * j + p) * row + g];
        }
        let mut x = trans_bit_8x8(u64::from_le_bytes(bytes));
        for k in 0..8 {
            output[(8 * g + k) * elem_size + j] = x as u8;
            x >>= 8;
        }
    }
}

/// NEON unshuffle: 16 groups of 8 elements at a time. For each element byte `j`, the 8
/// bit planes `8j … 8j+7` are loaded as 16-byte vectors (one byte per group), bit-
/// transposed across the 8 registers in three swap stages, then zipped back into
/// elements.
#[cfg(target_arch = "aarch64")]
pub mod neon {
    use core::arch::aarch64::*;

    /// One 3-stage swap: `a` gets `b`'s low bits of each `bits`-wide field, `b` gets
    /// `a`'s high ones.
    #[inline(always)]
    unsafe fn swap(a: &mut uint8x16_t, b: &mut uint8x16_t, shift: i32, mask: u8) {
        unsafe {
            let m = vdupq_n_u8(mask);
            let t = match shift {
                1 => vandq_u8(veorq_u8(vshrq_n_u8::<1>(*a), *b), m),
                2 => vandq_u8(veorq_u8(vshrq_n_u8::<2>(*a), *b), m),
                _ => vandq_u8(veorq_u8(vshrq_n_u8::<4>(*a), *b), m),
            };
            *b = veorq_u8(*b, t);
            *a = match shift {
                1 => veorq_u8(*a, vshlq_n_u8::<1>(t)),
                2 => veorq_u8(*a, vshlq_n_u8::<2>(t)),
                _ => veorq_u8(*a, vshlq_n_u8::<4>(t)),
            };
        }
    }

    /// Transpose the bits of 8 registers lane by lane: afterwards `r[k]` bit `p` is the
    /// old `r[p]` bit `k`.
    #[inline(always)]
    unsafe fn transpose(r: &mut [uint8x16_t; 8]) {
        unsafe {
            for (shift, mask, stride) in [(1, 0x55, 1), (2, 0x33, 2), (4, 0x0F, 4)] {
                for base in 0..8 {
                    if base & stride != 0 {
                        continue;
                    }
                    let (lo, hi) = r.split_at_mut(base + stride);
                    swap(&mut lo[base], &mut hi[0], shift, mask);
                }
            }
        }
    }

    pub fn unshuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        let row = n / 8;
        let full = row / 16 * 16;
        // SAFETY: NEON is always present on aarch64; every load reads 16 bytes at
        // `(8j + p)·row + g0 + 16 ≤ 8·es·row` and every store writes 16 bytes within
        // the `(8·g0 + 128)·es ≤ n·es` bytes of the 16 groups.
        unsafe {
            for g0 in (0..full).step_by(16) {
                if elem_size == 2 {
                    groups::<2>(input, output, row, g0);
                } else {
                    groups::<4>(input, output, row, g0);
                }
            }
        }
        for g in full..row {
            super::unshuffle_group(input, output, n, elem_size, g);
        }
    }

    /// 16 groups (128 elements) from group `g0`.
    #[inline(always)]
    unsafe fn groups<const ES: usize>(input: &[u8], output: &mut [u8], row: usize, g0: usize) {
        unsafe {
            // v[j][k]: lane g = byte j of element 8(g0 + g) + k.
            let mut v = [[vdupq_n_u8(0); 8]; ES];
            for (j, vj) in v.iter_mut().enumerate() {
                for (p, r) in vj.iter_mut().enumerate() {
                    *r = vld1q_u8(input.as_ptr().add((8 * j + p) * row + g0));
                }
                transpose(vj);
            }
            let out = output.as_mut_ptr().add(8 * g0 * ES);
            if ES == 2 {
                // w[k] = u16 of elements 8g + k for g = 0..8 (lo) and 8..16 (hi).
                let mut lo = [vdupq_n_u16(0); 8];
                let mut hi = [vdupq_n_u16(0); 8];
                for k in 0..8 {
                    lo[k] = vreinterpretq_u16_u8(vzip1q_u8(v[0][k], v[1][k]));
                    hi[k] = vreinterpretq_u16_u8(vzip2q_u8(v[0][k], v[1][k]));
                }
                for (half, w) in [lo, hi].iter().enumerate() {
                    let t = transpose_8x8_u16(w);
                    for (g, t) in t.iter().enumerate() {
                        vst1q_u16(out.add((half * 8 + g) * 16).cast(), *t);
                    }
                }
            } else {
                // u32 of elements 8g + k: q[k][m] holds g = 4m … 4m+3.
                let mut q = [[vdupq_n_u32(0); 4]; 8];
                for k in 0..8 {
                    let a_lo = vzip1q_u8(v[0][k], v[1][k]);
                    let a_hi = vzip2q_u8(v[0][k], v[1][k]);
                    let b_lo = vzip1q_u8(v[2][k], v[3][k]);
                    let b_hi = vzip2q_u8(v[2][k], v[3][k]);
                    let (a_lo, a_hi) = (vreinterpretq_u16_u8(a_lo), vreinterpretq_u16_u8(a_hi));
                    let (b_lo, b_hi) = (vreinterpretq_u16_u8(b_lo), vreinterpretq_u16_u8(b_hi));
                    q[k][0] = vreinterpretq_u32_u16(vzip1q_u16(a_lo, b_lo));
                    q[k][1] = vreinterpretq_u32_u16(vzip2q_u16(a_lo, b_lo));
                    q[k][2] = vreinterpretq_u32_u16(vzip1q_u16(a_hi, b_hi));
                    q[k][3] = vreinterpretq_u32_u16(vzip2q_u16(a_hi, b_hi));
                }
                for m in 0..4 {
                    // 4×4 transposes of k 0..4 and 4..8 over g 4m … 4m+3.
                    let a = transpose_4x4_u32([q[0][m], q[1][m], q[2][m], q[3][m]]);
                    let b = transpose_4x4_u32([q[4][m], q[5][m], q[6][m], q[7][m]]);
                    for g in 0..4 {
                        let o = out.add((4 * m + g) * 32);
                        vst1q_u32(o.cast(), a[g]);
                        vst1q_u32(o.add(16).cast(), b[g]);
                    }
                }
            }
        }
    }

    /// Rows `r[k]` (lanes `g`) → rows indexed by `g` (lanes `k`).
    #[inline(always)]
    unsafe fn transpose_4x4_u32(r: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
        unsafe {
            let t0 = vzip1q_u32(r[0], r[1]); // r0g0 r1g0 r0g1 r1g1
            let t1 = vzip2q_u32(r[0], r[1]); // r0g2 r1g2 r0g3 r1g3
            let t2 = vzip1q_u32(r[2], r[3]);
            let t3 = vzip2q_u32(r[2], r[3]);
            let (t0, t1, t2, t3) = (
                vreinterpretq_u64_u32(t0),
                vreinterpretq_u64_u32(t1),
                vreinterpretq_u64_u32(t2),
                vreinterpretq_u64_u32(t3),
            );
            [
                vreinterpretq_u32_u64(vzip1q_u64(t0, t2)),
                vreinterpretq_u32_u64(vzip2q_u64(t0, t2)),
                vreinterpretq_u32_u64(vzip1q_u64(t1, t3)),
                vreinterpretq_u32_u64(vzip2q_u64(t1, t3)),
            ]
        }
    }

    /// Rows `r[k]` (lanes `g`) → rows indexed by `g` (lanes `k`), 8×8 `u16`.
    #[inline(always)]
    unsafe fn transpose_8x8_u16(r: &[uint16x8_t; 8]) -> [uint16x8_t; 8] {
        unsafe {
            // Stage 1: pairs of rows, 16-bit zips.
            let mut a = [vdupq_n_u16(0); 8];
            for i in 0..4 {
                a[2 * i] = vzip1q_u16(r[2 * i], r[2 * i + 1]);
                a[2 * i + 1] = vzip2q_u16(r[2 * i], r[2 * i + 1]);
            }
            // a[2i] = r(2i)g0 r(2i+1)g0 … g3; a[2i+1] = … g4 … g7.
            // Stage 2: 32-bit zips of row pairs (0,1) with (2,3), (4,5) with (6,7).
            let mut b = [vdupq_n_u32(0); 8];
            for (h, base) in [(0, 0), (1, 4)] {
                for half in 0..2 {
                    let x = vreinterpretq_u32_u16(a[base + half]);
                    let y = vreinterpretq_u32_u16(a[base + 2 + half]);
                    b[h * 4 + half * 2] = vzip1q_u32(x, y);
                    b[h * 4 + half * 2 + 1] = vzip2q_u32(x, y);
                }
            }
            // b[h*4 + q]: rows 4h … 4h+3 for g = 2q, 2q+1.
            // Stage 3: 64-bit zips across h.
            let mut o = [vdupq_n_u16(0); 8];
            for q in 0..4 {
                let x = vreinterpretq_u64_u32(b[q]);
                let y = vreinterpretq_u64_u32(b[4 + q]);
                o[2 * q] = vreinterpretq_u16_u64(vzip1q_u64(x, y));
                o[2 * q + 1] = vreinterpretq_u16_u64(vzip2q_u64(x, y));
            }
            o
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

    /// The NEON unshuffle equals the scalar reference, bit for bit, including block
    /// tails of fewer than 16 groups.
    #[test]
    fn unshuffle_matches_scalar() {
        for elem_size in [2, 4] {
            for n in [8, 64, 128, 136, 1024, 2048, 4096, 4104] {
                let data = pseudo_random(n * elem_size, (n * 31 + elem_size) as u64);
                let mut a = vec![0; data.len()];
                let mut b = vec![0; data.len()];
                let mut tmp = vec![0; data.len()];
                unshuffle_scalar(&data, &mut a, &mut tmp, n, elem_size);
                unshuffle_with(&data, &mut b, &mut tmp, n, elem_size);
                assert_eq!(a, b, "elem_size {elem_size}, n {n}");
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
