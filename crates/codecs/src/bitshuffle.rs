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

/// Bitshuffle `n` elements of `elem_size` bytes: the result of
/// `bshuf_trans_bit_elem_scal`, in one pass. For each group of 8 elements and each byte
/// position, the 8 bytes are gathered into a `u64`, bit-transposed, and the 8 result
/// bytes scattered to their bit rows (`output[(8j + k)·n/8 + g]`). Tests check it
/// against the three-stage port. Uses the NEON kernel for 8-byte elements on
/// aarch64, bit-identical to [`shuffle_scalar`].
pub fn shuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    #[cfg(target_arch = "aarch64")]
    if elem_size == 8 && quicken_accel::level() == quicken_accel::Level::Neon {
        return neon::shuffle(input, output, n);
    }
    shuffle_scalar(input, output, n, elem_size);
}

/// The scalar reference for [`shuffle`].
pub fn shuffle_scalar(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    for g in 0..n / 8 {
        shuffle_group(input, output, n, elem_size, g);
    }
}

/// Shuffle the 8 elements of group `g` (scalar).
fn shuffle_group(input: &[u8], output: &mut [u8], n: usize, elem_size: usize, g: usize) {
    let row = n / 8;
    let elems = &input[8 * g * elem_size..8 * (g + 1) * elem_size];
    for j in 0..elem_size {
        let mut bytes = [0u8; 8];
        for (p, b) in bytes.iter_mut().enumerate() {
            *b = elems[p * elem_size + j];
        }
        let mut x = trans_bit_8x8(u64::from_le_bytes(bytes));
        for k in 0..8 {
            output[(8 * j + k) * row + g] = x as u8;
            x >>= 8;
        }
    }
}

/// Undo [`shuffle`] (`bshuf_untrans_bit_elem_scal`).
pub fn unshuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    let mut tmp = vec![0u8; n * elem_size];
    unshuffle_with(input, output, &mut tmp, n, elem_size);
}

/// [`unshuffle`] with a caller-provided scratch buffer of `n·elem_size` bytes. Uses
/// the SIMD kernel of the SIMD level in use ([`quicken_accel::level`]): `neon` on
/// aarch64 for 2-, 4- and 8-byte elements, [`avx2`] on x86-64 for 2- and 4-byte
/// ones. Each is bit-identical to [`unshuffle_scalar`].
pub fn unshuffle_with(input: &[u8], output: &mut [u8], tmp: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    use quicken_accel::Level;
    match quicken_accel::level() {
        #[cfg(target_arch = "aarch64")]
        Level::Neon if matches!(elem_size, 2 | 4 | 8) => {
            return neon::unshuffle(input, output, n, elem_size);
        }
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 if matches!(elem_size, 2 | 4) => {
            return avx2::unshuffle(input, output, n, elem_size);
        }
        _ => {}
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

/// Unshuffle the 8 elements of group `g` (scalar; for the SIMD kernels' block tails).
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
                match elem_size {
                    2 => groups::<2>(input, output, row, g0),
                    4 => groups::<4>(input, output, row, g0),
                    _ => groups::<8>(input, output, row, g0),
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
            } else if ES == 8 {
                // u64 of elements 8g + k: d[k][m] holds g = 2m, 2m + 1. Zip byte
                // pairs to u16, u16 pairs to u32 and u32 pairs to u64.
                let mut d = [[vdupq_n_u64(0); 8]; 8];
                for (k, dk) in d.iter_mut().enumerate() {
                    // h[i][half]: bytes 2i, 2i + 1 of g = 8·half … 8·half + 7.
                    let h: [[uint16x8_t; 2]; 4] = core::array::from_fn(|i| {
                        [
                            vreinterpretq_u16_u8(vzip1q_u8(v[2 * i][k], v[2 * i + 1][k])),
                            vreinterpretq_u16_u8(vzip2q_u8(v[2 * i][k], v[2 * i + 1][k])),
                        ]
                    });
                    for half in 0..2 {
                        // [bytes 0–3, bytes 4–7] of g = 8·half + 4q … 8·half + 4q + 3.
                        let w = [
                            [
                                vreinterpretq_u32_u16(vzip1q_u16(h[0][half], h[1][half])),
                                vreinterpretq_u32_u16(vzip1q_u16(h[2][half], h[3][half])),
                            ],
                            [
                                vreinterpretq_u32_u16(vzip2q_u16(h[0][half], h[1][half])),
                                vreinterpretq_u32_u16(vzip2q_u16(h[2][half], h[3][half])),
                            ],
                        ];
                        for (q, [lo, hi]) in w.into_iter().enumerate() {
                            let m = 4 * half + 2 * q;
                            dk[m] = vreinterpretq_u64_u32(vzip1q_u32(lo, hi));
                            dk[m + 1] = vreinterpretq_u64_u32(vzip2q_u32(lo, hi));
                        }
                    }
                }
                for m in 0..8 {
                    for k in (0..8).step_by(2) {
                        let o = out.add((2 * m * 8 + k) * 8);
                        vst1q_u64(o.cast(), vzip1q_u64(d[k][m], d[k + 1][m]));
                        vst1q_u64(o.add(64).cast(), vzip2q_u64(d[k][m], d[k + 1][m]));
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

    /// NEON shuffle of 8-byte elements, 16 groups at a time: the inverse of
    /// `groups::<8>` (unzip the elements into byte planes, bit-transpose, store rows).
    pub fn shuffle(input: &[u8], output: &mut [u8], n: usize) {
        super::check(input.len(), output.len(), n, 8);
        let row = n / 8;
        let full = row / 16 * 16;
        // SAFETY: NEON is always present on aarch64; every load reads 16 bytes within
        // the 1024 bytes of groups g0 … g0 + 15, at most n·8, and every store writes
        // 16 bytes at `(8j + p)·row + g0 + 16 ≤ 64·row`.
        unsafe {
            for g0 in (0..full).step_by(16) {
                let src = input.as_ptr().add(64 * g0);
                // d[k][m]: u64 of element 8g + k for g = 2m, 2m + 1.
                let mut d = [[vdupq_n_u64(0); 8]; 8];
                for m in 0..8 {
                    for k in (0..8).step_by(2) {
                        let x = vld1q_u64(src.add((2 * m * 8 + k) * 8).cast());
                        let y = vld1q_u64(src.add((2 * m * 8 + k) * 8 + 64).cast());
                        d[k][m] = vzip1q_u64(x, y);
                        d[k + 1][m] = vzip2q_u64(x, y);
                    }
                }
                let mut v = [[vdupq_n_u8(0); 8]; 8];
                for (k, dk) in d.iter().enumerate() {
                    // h[i][half]: bytes 2i, 2i + 1 of g = 8·half … 8·half + 7.
                    let mut h = [[vdupq_n_u16(0); 2]; 4];
                    for half in 0..2 {
                        // [bytes 0–3, bytes 4–7] of g = 8·half + 4q … 8·half + 4q + 3.
                        let w: [[uint16x8_t; 2]; 2] = core::array::from_fn(|q| {
                            let m = 4 * half + 2 * q;
                            let a = vreinterpretq_u32_u64(dk[m]);
                            let b = vreinterpretq_u32_u64(dk[m + 1]);
                            [
                                vreinterpretq_u16_u32(vuzp1q_u32(a, b)),
                                vreinterpretq_u16_u32(vuzp2q_u32(a, b)),
                            ]
                        });
                        for lh in 0..2 {
                            h[2 * lh][half] = vuzp1q_u16(w[0][lh], w[1][lh]);
                            h[2 * lh + 1][half] = vuzp2q_u16(w[0][lh], w[1][lh]);
                        }
                    }
                    for (i, hi) in h.iter().enumerate() {
                        let a = vreinterpretq_u8_u16(hi[0]);
                        let b = vreinterpretq_u8_u16(hi[1]);
                        v[2 * i][k] = vuzp1q_u8(a, b);
                        v[2 * i + 1][k] = vuzp2q_u8(a, b);
                    }
                }
                for (j, vj) in v.iter_mut().enumerate() {
                    let mut r = [vj[0], vj[1], vj[2], vj[3], vj[4], vj[5], vj[6], vj[7]];
                    transpose(&mut r);
                    for (p, r) in r.iter().enumerate() {
                        vst1q_u8(output.as_mut_ptr().add((8 * j + p) * row + g0), *r);
                    }
                }
            }
        }
        for g in full..row {
            super::shuffle_group(input, output, n, 8, g);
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

/// AVX2 unshuffle: 32 groups of 8 elements at a time. The `8·elem_size` bit-plane rows
/// of the 32 groups are byte-transposed (as 16 × 16 blocks, one per 128-bit lane), so
/// that each group's 8 bytes of one plane set are contiguous; then `vpmovmskb` collects
/// the top bit of every byte (bit 7 of each plane byte: the bits of one element), and a
/// left shift brings up the next element, 8 times (`bshuf_shuffle_bit_eightelem` in
/// bitshuffle's AVX2 code works the same way).
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use core::arch::x86_64::*;

    /// # Panics
    /// Unless AVX2 is available ([`quicken_accel::avx2`]).
    pub fn unshuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        assert!(quicken_accel::avx2(), "AVX2 unshuffle without AVX2");
        assert!(matches!(elem_size, 2 | 4));
        super::check(input.len(), output.len(), n, elem_size);
        // SAFETY: AVX2 checked above; bounds as for `run`.
        unsafe { run(input, output, n, elem_size) }
    }

    #[target_feature(enable = "avx2")]
    fn run(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        let row = n / 8;
        let full = row / 32 * 32;
        for g0 in (0..full).step_by(32) {
            // SAFETY: every load reads 32 bytes at `r·row + g0 + 32 ≤ 8·es·row` (r <
            // 8·es); every store writes within the `(8·g0 + 256)·es ≤ n·es` bytes of
            // the 32 groups.
            unsafe {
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

    /// Transpose 16 × 16 bytes in each 128-bit lane: afterwards lane byte `r` of
    /// `x[c]` is the old lane byte `c` of `x[r]`. (Four rounds of interleaving row `i`
    /// with row `i + 8`.)
    #[inline]
    #[target_feature(enable = "avx2")]
    fn transpose16(x: &mut [__m256i; 16]) {
        for _ in 0..4 {
            let mut t = [_mm256_setzero_si256(); 16];
            for i in 0..8 {
                t[2 * i] = _mm256_unpacklo_epi8(x[i], x[i + 8]);
                t[2 * i + 1] = _mm256_unpackhi_epi8(x[i], x[i + 8]);
            }
            *x = t;
        }
    }

    /// 32 groups (256 elements) from group `g0`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn groups<const ES: usize>(input: &[u8], output: &mut [u8], row: usize, g0: usize) {
        // h[b][c], lane l: bytes of group g0 + 16l + c, for element bytes 2b and 2b + 1
        // (8 plane bytes each).
        let mut h = [[_mm256_setzero_si256(); 16]; 2];
        for (b, hb) in h.iter_mut().enumerate().take(ES / 2) {
            for (r, x) in hb.iter_mut().enumerate() {
                // SAFETY: in bounds (caller).
                *x = unsafe {
                    _mm256_loadu_si256(input.as_ptr().add((16 * b + r) * row + g0).cast())
                };
            }
            transpose16(hb);
        }
        // Mask bits 0–15: group g0 + c; bits 16–31: group g0 + 16 + c. Within each 16,
        // bits 0–7 are element byte 2b and 8–15 byte 2b + 1, for element k = 7 − shift.
        for c in 0..16 {
            let (mut lo, mut hi) = ([0u8; 32], [0u8; 32]);
            for b in 0..ES / 2 {
                let mut v = h[b][c];
                for k in (0..8).rev() {
                    let m = _mm256_movemask_epi8(v) as u32;
                    lo[k * ES + 2 * b..k * ES + 2 * b + 2]
                        .copy_from_slice(&(m as u16).to_le_bytes());
                    hi[k * ES + 2 * b..k * ES + 2 * b + 2]
                        .copy_from_slice(&((m >> 16) as u16).to_le_bytes());
                    v = _mm256_slli_epi16::<1>(v);
                }
            }
            let at = |g: usize| 8 * g * ES;
            output[at(g0 + c)..at(g0 + c) + 8 * ES].copy_from_slice(&lo[..8 * ES]);
            output[at(g0 + 16 + c)..at(g0 + 16 + c) + 8 * ES].copy_from_slice(&hi[..8 * ES]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The three-stage port of `bshuf_trans_bit_elem_scal`, for checking [`shuffle`].
    fn shuffle_staged(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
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

    #[test]
    fn shuffle_matches_staged_port() {
        for (n, es) in [(8, 1), (64, 2), (2048, 4), (1024, 2), (24, 8)] {
            let input = pseudo_random(n * es, (n * es) as u64);
            let (mut a, mut b) = (vec![0u8; n * es], vec![0u8; n * es]);
            shuffle(&input, &mut a, n, es);
            shuffle_staged(&input, &mut b, n, es);
            assert_eq!(a, b, "n={n} elem_size={es}");
        }
    }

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

    /// The SIMD unshuffle (NEON, AVX2) equals the scalar reference, bit for bit,
    /// including block tails of fewer than 16 (NEON) or 32 (AVX2) groups.
    /// The SIMD shuffle (NEON, 8-byte elements) equals the scalar reference.
    #[test]
    fn shuffle_matches_scalar() {
        for elem_size in [1, 2, 4, 8] {
            for n in [8, 64, 128, 136, 256, 264, 384, 1024, 4104, 8192] {
                let data = pseudo_random(n * elem_size, (n * 17 + elem_size) as u64);
                let mut a = vec![0; data.len()];
                let mut b = vec![0; data.len()];
                shuffle_scalar(&data, &mut a, n, elem_size);
                shuffle(&data, &mut b, n, elem_size);
                assert_eq!(a, b, "elem_size {elem_size}, n {n}");
            }
        }
    }

    #[test]
    fn unshuffle_matches_scalar() {
        for elem_size in [2, 4, 8] {
            for n in [8, 64, 128, 136, 256, 264, 384, 1024, 2048, 4096, 4104, 8192] {
                let data = pseudo_random(n * elem_size, (n * 31 + elem_size) as u64);
                let mut a = vec![0; data.len()];
                let mut b = vec![0; data.len()];
                let mut tmp = vec![0; data.len()];
                unshuffle_scalar(&data, &mut a, &mut tmp, n, elem_size);
                unshuffle_with(&data, &mut b, &mut tmp, n, elem_size);
                assert_eq!(a, b, "elem_size {elem_size}, n {n}");
                #[cfg(target_arch = "x86_64")]
                if quicken_accel::avx2() && elem_size != 8 {
                    b.fill(0);
                    avx2::unshuffle(&data, &mut b, n, elem_size);
                    assert_eq!(a, b, "AVX2: elem_size {elem_size}, n {n}");
                }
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
