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
/// aarch64, and the AVX2 or AVX-512 kernel for 1-, 2-, 4- and 8-byte elements on
/// x86-64, each bit-identical to [`shuffle_scalar`].
pub fn shuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    use quicken_accel::Level;
    match quicken_accel::level() {
        #[cfg(target_arch = "aarch64")]
        Level::Neon if elem_size == 8 => return neon::shuffle(input, output, n),
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 if matches!(elem_size, 1 | 2 | 4 | 8) => {
            return avx512::shuffle(input, output, n, elem_size);
        }
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 if matches!(elem_size, 1 | 2 | 4 | 8) => {
            return avx2::shuffle(input, output, n, elem_size);
        }
        _ => {}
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
/// aarch64, [`avx2`] or [`avx512`] on x86-64, each for 2-, 4- and 8-byte elements
/// and bit-identical to [`unshuffle_scalar`].
pub fn unshuffle_with(input: &[u8], output: &mut [u8], tmp: &mut [u8], n: usize, elem_size: usize) {
    check(input.len(), output.len(), n, elem_size);
    use quicken_accel::Level;
    match quicken_accel::level() {
        #[cfg(target_arch = "aarch64")]
        Level::Neon if matches!(elem_size, 2 | 4 | 8) => {
            return neon::unshuffle(input, output, n, elem_size);
        }
        #[cfg(target_arch = "x86_64")]
        Level::Avx512 if matches!(elem_size, 2 | 4 | 8) => {
            return avx512::unshuffle(input, output, n, elem_size);
        }
        #[cfg(target_arch = "x86_64")]
        Level::Avx2 if matches!(elem_size, 2 | 4 | 8) => {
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
        assert!(matches!(elem_size, 2 | 4 | 8));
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
        let mut h = [[_mm256_setzero_si256(); 16]; 4];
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
            let (mut lo, mut hi) = ([0u8; 64], [0u8; 64]);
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

    /// AVX2 shuffle, 4 groups (32 elements) at a time: byte-transpose the elements
    /// into byte planes (each 128-bit lane holds 16 consecutive elements), then
    /// `vpmovmskb` collects bit 7 of every element's byte, which is 4 bytes of one bit
    /// row; a left shift brings up the next bit, 8 times.
    ///
    /// # Panics
    /// Unless AVX2 is available ([`quicken_accel::avx2`]).
    pub fn shuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        assert!(quicken_accel::avx2(), "AVX2 shuffle without AVX2");
        assert!(matches!(elem_size, 1 | 2 | 4 | 8));
        super::check(input.len(), output.len(), n, elem_size);
        // SAFETY: AVX2 checked above; bounds as for `shuffle_run`.
        unsafe { shuffle_run(input, output, n, elem_size) }
    }

    #[target_feature(enable = "avx2")]
    fn shuffle_run(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        let row = n / 8;
        let full = row / 4 * 4;
        for g0 in (0..full).step_by(4) {
            // SAFETY: the loads read the 32·es bytes of elements 8·g0 … 8·g0 + 31,
            // within n·es; the stores write 4 bytes at `r·row + g0 + 4 ≤ 8·es·row`.
            unsafe {
                match elem_size {
                    1 => shuffle_groups::<1>(input, output, row, g0),
                    2 => shuffle_groups::<2>(input, output, row, g0),
                    4 => shuffle_groups::<4>(input, output, row, g0),
                    _ => shuffle_groups::<8>(input, output, row, g0),
                }
            }
        }
        for g in full..row {
            super::shuffle_group(input, output, n, elem_size, g);
        }
    }

    /// The byte planes of 32 elements: `p[j]` byte `e` is byte `j` of element `e`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn planes<const ES: usize>(src: *const u8) -> [__m256i; 8] {
        // r[i] lane 0: bytes 16i … 16i + 15 of elements 0–15; lane 1: of 16–31.
        let mut r = [_mm256_setzero_si256(); 8];
        for (i, r) in r.iter_mut().enumerate().take(ES) {
            // SAFETY: within the 32·es bytes (caller).
            *r = unsafe {
                _mm256_loadu2_m128i(src.add(16 * ES + 16 * i).cast(), src.add(16 * i).cast())
            };
        }
        let lane = |pattern: [i8; 16]| {
            // SAFETY: reads the 16 bytes of `pattern`.
            let p = unsafe { _mm_loadu_si128(pattern.as_ptr().cast()) };
            _mm256_broadcastsi128_si256(p)
        };
        let mut p = [_mm256_setzero_si256(); 8];
        match ES {
            1 => p[0] = r[0],
            2 => {
                // Qword j of r[i]: byte j of 8 elements.
                let m = lane([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]);
                let (a, b) = (_mm256_shuffle_epi8(r[0], m), _mm256_shuffle_epi8(r[1], m));
                p[0] = _mm256_unpacklo_epi64(a, b);
                p[1] = _mm256_unpackhi_epi64(a, b);
            }
            4 => {
                // Dword j of r[i]: byte j of 4 elements; then a 4 × 4 dword transpose.
                let m = lane([0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]);
                let s: [__m256i; 4] = core::array::from_fn(|i| _mm256_shuffle_epi8(r[i], m));
                let t0 = _mm256_unpacklo_epi32(s[0], s[1]);
                let t1 = _mm256_unpackhi_epi32(s[0], s[1]);
                let t2 = _mm256_unpacklo_epi32(s[2], s[3]);
                let t3 = _mm256_unpackhi_epi32(s[2], s[3]);
                p[0] = _mm256_unpacklo_epi64(t0, t2);
                p[1] = _mm256_unpackhi_epi64(t0, t2);
                p[2] = _mm256_unpacklo_epi64(t1, t3);
                p[3] = _mm256_unpackhi_epi64(t1, t3);
            }
            _ => {
                // Word j of r[i]: byte j of 2 elements; then an 8 × 8 word transpose.
                let m = lane([0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]);
                let s: [__m256i; 8] = core::array::from_fn(|i| _mm256_shuffle_epi8(r[i], m));
                let a: [__m256i; 8] = core::array::from_fn(|i| {
                    if i % 2 == 0 {
                        _mm256_unpacklo_epi16(s[i], s[i + 1])
                    } else {
                        _mm256_unpackhi_epi16(s[i - 1], s[i])
                    }
                });
                // b[h][q]: words 2q, 2q + 1 of rows 4h … 4h + 3.
                let b: [[__m256i; 4]; 2] = core::array::from_fn(|h| {
                    let (x, y) = (&a[4 * h..4 * h + 2], &a[4 * h + 2..4 * h + 4]);
                    [
                        _mm256_unpacklo_epi32(x[0], y[0]),
                        _mm256_unpackhi_epi32(x[0], y[0]),
                        _mm256_unpacklo_epi32(x[1], y[1]),
                        _mm256_unpackhi_epi32(x[1], y[1]),
                    ]
                });
                for q in 0..4 {
                    p[2 * q] = _mm256_unpacklo_epi64(b[0][q], b[1][q]);
                    p[2 * q + 1] = _mm256_unpackhi_epi64(b[0][q], b[1][q]);
                }
            }
        }
        p
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn shuffle_groups<const ES: usize>(
        input: &[u8],
        output: &mut [u8],
        row: usize,
        g0: usize,
    ) {
        // SAFETY: in bounds (caller).
        let p = unsafe { planes::<ES>(input.as_ptr().add(8 * g0 * ES)) };
        for (j, &v) in p.iter().enumerate().take(ES) {
            let mut v = v;
            for k in (0..8).rev() {
                let m = _mm256_movemask_epi8(v) as u32;
                let at = (8 * j + k) * row + g0;
                output[at..at + 4].copy_from_slice(&m.to_le_bytes());
                v = _mm256_slli_epi16::<1>(v);
            }
        }
    }
}

/// AVX-512 (F and BW) bitshuffle, 8 groups (64 elements) per step. Shuffle is the
/// AVX2 kernel with four 128-bit lanes and `vpmovb2m` in place of `vpmovmskb`;
/// unshuffle loads each 8-byte bit row as a mask register instead (see `groups`).
#[cfg(target_arch = "x86_64")]
pub mod avx512 {
    use core::arch::x86_64::*;

    /// # Panics
    /// Unless AVX-512 is available ([`quicken_accel::avx512`]).
    pub fn unshuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        assert!(quicken_accel::avx512(), "AVX-512 unshuffle without AVX-512");
        assert!(matches!(elem_size, 2 | 4 | 8));
        super::check(input.len(), output.len(), n, elem_size);
        // SAFETY: AVX-512 checked above; bounds as for `run`.
        unsafe { run(input, output, n, elem_size) }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    fn run(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        let row = n / 8;
        let full = row / 8 * 8;
        for g0 in (0..full).step_by(8) {
            // SAFETY: every load reads 8 bytes at `r·row + g0 + 8 ≤ 8·es·row` (r <
            // 8·es); the stores write the `64·es` bytes of elements 8·g0 … 8·g0 + 63,
            // within n·es.
            unsafe {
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

    /// 8 groups (64 elements) from group `g0`. The 8 bytes of bit row `8j + k` at
    /// `g0` are bit `k` of byte `j` of the 64 elements, in element order, so loaded
    /// as a mask they set that bit in byte plane `j` with one masked byte add.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn groups<const ES: usize>(input: &[u8], output: &mut [u8], row: usize, g0: usize) {
        let mut p = [_mm512_setzero_si512(); 8];
        for (j, p) in p.iter_mut().enumerate().take(ES) {
            for k in 0..8 {
                let at = (8 * j + k) * row + g0;
                let mask = u64::from_le_bytes(input[at..at + 8].try_into().unwrap());
                *p = _mm512_mask_add_epi8(*p, mask, *p, _mm512_set1_epi8((1u8 << k) as i8));
            }
        }
        let out = &mut output[8 * g0 * ES..(8 * g0 + 64) * ES];
        let store = |out: &mut [u8], v: &[__m512i]| {
            for (o, &v) in out.as_chunks_mut::<64>().0.iter_mut().zip(v) {
                // SAFETY: `o` is 64 bytes.
                unsafe { _mm512_storeu_si512(o.as_mut_ptr().cast(), v) };
            }
        };
        match ES {
            2 => {
                // Per lane q: elements 16q … 16q + 7 (lo) and 16q + 8 … 16q + 15 (hi).
                let lo = _mm512_unpacklo_epi8(p[0], p[1]);
                let hi = _mm512_unpackhi_epi8(p[0], p[1]);
                let first = _mm512_set_epi64(11, 10, 3, 2, 9, 8, 1, 0);
                let second = _mm512_set_epi64(15, 14, 7, 6, 13, 12, 5, 4);
                store(
                    out,
                    &[
                        _mm512_permutex2var_epi64(lo, first, hi),
                        _mm512_permutex2var_epi64(lo, second, hi),
                    ],
                );
            }
            4 => {
                let a = [
                    _mm512_unpacklo_epi8(p[0], p[1]),
                    _mm512_unpackhi_epi8(p[0], p[1]),
                ];
                let b = [
                    _mm512_unpacklo_epi8(p[2], p[3]),
                    _mm512_unpackhi_epi8(p[2], p[3]),
                ];
                // c[i] lane q: elements 16q + 4i … 16q + 4i + 3.
                let c = [
                    _mm512_unpacklo_epi16(a[0], b[0]),
                    _mm512_unpackhi_epi16(a[0], b[0]),
                    _mm512_unpacklo_epi16(a[1], b[1]),
                    _mm512_unpackhi_epi16(a[1], b[1]),
                ];
                store(out, &transpose4(c));
            }
            _ => {
                let a: [[__m512i; 2]; 4] = core::array::from_fn(|i| {
                    [
                        _mm512_unpacklo_epi8(p[2 * i], p[2 * i + 1]),
                        _mm512_unpackhi_epi8(p[2 * i], p[2 * i + 1]),
                    ]
                });
                // b[h][i] lane q: bytes 4h … 4h + 3 of elements 16q + 4i … + 3.
                let b: [[__m512i; 4]; 2] = core::array::from_fn(|h| {
                    let (x, y) = (a[2 * h], a[2 * h + 1]);
                    [
                        _mm512_unpacklo_epi16(x[0], y[0]),
                        _mm512_unpackhi_epi16(x[0], y[0]),
                        _mm512_unpacklo_epi16(x[1], y[1]),
                        _mm512_unpackhi_epi16(x[1], y[1]),
                    ]
                });
                // e[m] lane q: elements 16q + 2m, 16q + 2m + 1.
                let e: [__m512i; 8] = core::array::from_fn(|m| {
                    if m % 2 == 0 {
                        _mm512_unpacklo_epi32(b[0][m / 2], b[1][m / 2])
                    } else {
                        _mm512_unpackhi_epi32(b[0][m / 2], b[1][m / 2])
                    }
                });
                // Output vector 2q + h holds e[4h … 4h + 3] lane q.
                let t = [
                    transpose4([e[0], e[1], e[2], e[3]]),
                    transpose4([e[4], e[5], e[6], e[7]]),
                ];
                let v: [__m512i; 8] = core::array::from_fn(|r| t[r % 2][r / 2]);
                store(out, &v);
            }
        }
    }

    /// 4 × 4 transpose of 128-bit lanes: result `q` lane `i` is `x[i]` lane `q`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    fn transpose4(x: [__m512i; 4]) -> [__m512i; 4] {
        let t0 = _mm512_shuffle_i64x2::<0x44>(x[0], x[1]);
        let t1 = _mm512_shuffle_i64x2::<0x44>(x[2], x[3]);
        let t2 = _mm512_shuffle_i64x2::<0xEE>(x[0], x[1]);
        let t3 = _mm512_shuffle_i64x2::<0xEE>(x[2], x[3]);
        [
            _mm512_shuffle_i64x2::<0x88>(t0, t1),
            _mm512_shuffle_i64x2::<0xDD>(t0, t1),
            _mm512_shuffle_i64x2::<0x88>(t2, t3),
            _mm512_shuffle_i64x2::<0xDD>(t2, t3),
        ]
    }

    /// AVX-512 shuffle, 8 groups (64 elements) at a time, as `avx2::shuffle`.
    ///
    /// # Panics
    /// Unless AVX-512 is available ([`quicken_accel::avx512`]).
    pub fn shuffle(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        assert!(quicken_accel::avx512(), "AVX-512 shuffle without AVX-512");
        assert!(matches!(elem_size, 1 | 2 | 4 | 8));
        super::check(input.len(), output.len(), n, elem_size);
        // SAFETY: AVX-512 checked above; bounds as for `shuffle_run`.
        unsafe { shuffle_run(input, output, n, elem_size) }
    }

    #[target_feature(enable = "avx512f,avx512bw")]
    fn shuffle_run(input: &[u8], output: &mut [u8], n: usize, elem_size: usize) {
        let row = n / 8;
        let full = row / 8 * 8;
        for g0 in (0..full).step_by(8) {
            // SAFETY: the loads read the 64·es bytes of elements 8·g0 … 8·g0 + 63,
            // within n·es; the stores write 8 bytes at `r·row + g0 + 8 ≤ 8·es·row`.
            unsafe {
                match elem_size {
                    1 => shuffle_groups::<1>(input, output, row, g0),
                    2 => shuffle_groups::<2>(input, output, row, g0),
                    4 => shuffle_groups::<4>(input, output, row, g0),
                    _ => shuffle_groups::<8>(input, output, row, g0),
                }
            }
        }
        for g in full..row {
            super::shuffle_group(input, output, n, elem_size, g);
        }
    }

    /// The byte planes of 64 elements: `p[j]` byte `e` is byte `j` of element `e`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn planes<const ES: usize>(src: *const u8) -> [__m512i; 8] {
        // r[i] lane q: bytes 16i … 16i + 15 of elements 16q … 16q + 15.
        let mut r = [_mm512_setzero_si512(); 8];
        for (i, r) in r.iter_mut().enumerate().take(ES) {
            // SAFETY: within the 64·es bytes (caller).
            *r = unsafe {
                let at = |q: usize| _mm_loadu_si128(src.add(16 * ES * q + 16 * i).cast());
                let v = _mm512_castsi128_si512(at(0));
                let v = _mm512_inserti32x4::<1>(v, at(1));
                let v = _mm512_inserti32x4::<2>(v, at(2));
                _mm512_inserti32x4::<3>(v, at(3))
            };
        }
        let lane = |pattern: [i8; 16]| {
            // SAFETY: reads the 16 bytes of `pattern`.
            let p = unsafe { _mm_loadu_si128(pattern.as_ptr().cast()) };
            _mm512_broadcast_i32x4(p)
        };
        let mut p = [_mm512_setzero_si512(); 8];
        match ES {
            1 => p[0] = r[0],
            2 => {
                let m = lane([0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]);
                let (a, b) = (_mm512_shuffle_epi8(r[0], m), _mm512_shuffle_epi8(r[1], m));
                p[0] = _mm512_unpacklo_epi64(a, b);
                p[1] = _mm512_unpackhi_epi64(a, b);
            }
            4 => {
                let m = lane([0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15]);
                let s: [__m512i; 4] = core::array::from_fn(|i| _mm512_shuffle_epi8(r[i], m));
                let t0 = _mm512_unpacklo_epi32(s[0], s[1]);
                let t1 = _mm512_unpackhi_epi32(s[0], s[1]);
                let t2 = _mm512_unpacklo_epi32(s[2], s[3]);
                let t3 = _mm512_unpackhi_epi32(s[2], s[3]);
                p[0] = _mm512_unpacklo_epi64(t0, t2);
                p[1] = _mm512_unpackhi_epi64(t0, t2);
                p[2] = _mm512_unpacklo_epi64(t1, t3);
                p[3] = _mm512_unpackhi_epi64(t1, t3);
            }
            _ => {
                let m = lane([0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15]);
                let s: [__m512i; 8] = core::array::from_fn(|i| _mm512_shuffle_epi8(r[i], m));
                let a: [__m512i; 8] = core::array::from_fn(|i| {
                    if i % 2 == 0 {
                        _mm512_unpacklo_epi16(s[i], s[i + 1])
                    } else {
                        _mm512_unpackhi_epi16(s[i - 1], s[i])
                    }
                });
                let b: [[__m512i; 4]; 2] = core::array::from_fn(|h| {
                    let (x, y) = (&a[4 * h..4 * h + 2], &a[4 * h + 2..4 * h + 4]);
                    [
                        _mm512_unpacklo_epi32(x[0], y[0]),
                        _mm512_unpackhi_epi32(x[0], y[0]),
                        _mm512_unpacklo_epi32(x[1], y[1]),
                        _mm512_unpackhi_epi32(x[1], y[1]),
                    ]
                });
                for q in 0..4 {
                    p[2 * q] = _mm512_unpacklo_epi64(b[0][q], b[1][q]);
                    p[2 * q + 1] = _mm512_unpackhi_epi64(b[0][q], b[1][q]);
                }
            }
        }
        p
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw")]
    unsafe fn shuffle_groups<const ES: usize>(
        input: &[u8],
        output: &mut [u8],
        row: usize,
        g0: usize,
    ) {
        // SAFETY: in bounds (caller).
        let p = unsafe { planes::<ES>(input.as_ptr().add(8 * g0 * ES)) };
        for (j, &v) in p.iter().enumerate().take(ES) {
            let mut v = v;
            for k in (0..8).rev() {
                let m = _mm512_movepi8_mask(v);
                let at = (8 * j + k) * row + g0;
                output[at..at + 8].copy_from_slice(&m.to_le_bytes());
                v = _mm512_slli_epi16::<1>(v);
            }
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

    /// The SIMD unshuffle (NEON, AVX2, AVX-512) equals the scalar reference, bit for
    /// bit, including block tails of fewer than 16 (NEON), 32 (AVX2) or 64 (AVX-512)
    /// groups. The SIMD shuffle (NEON for 8-byte elements, AVX2 and AVX-512) equals the
    /// scalar reference, including tails of fewer than 4 or 8 groups.
    #[test]
    fn shuffle_matches_scalar() {
        for elem_size in [1, 2, 4, 8] {
            for n in [
                8, 24, 64, 72, 128, 136, 256, 264, 384, 1024, 4104, 4120, 8192,
            ] {
                let data = pseudo_random(n * elem_size, (n * 17 + elem_size) as u64);
                let mut a = vec![0; data.len()];
                let mut b = vec![0; data.len()];
                shuffle_scalar(&data, &mut a, n, elem_size);
                shuffle(&data, &mut b, n, elem_size);
                assert_eq!(a, b, "elem_size {elem_size}, n {n}");
                #[cfg(target_arch = "x86_64")]
                {
                    if quicken_accel::avx2() {
                        b.fill(0);
                        avx2::shuffle(&data, &mut b, n, elem_size);
                        assert_eq!(a, b, "AVX2: elem_size {elem_size}, n {n}");
                    }
                    if quicken_accel::avx512() {
                        b.fill(0);
                        avx512::shuffle(&data, &mut b, n, elem_size);
                        assert_eq!(a, b, "AVX-512: elem_size {elem_size}, n {n}");
                    }
                }
            }
        }
    }

    #[test]
    fn unshuffle_matches_scalar() {
        for elem_size in [2, 4, 8] {
            for n in [
                8, 64, 128, 136, 256, 264, 384, 512, 1024, 2048, 4096, 4104, 4600, 8192,
            ] {
                let data = pseudo_random(n * elem_size, (n * 31 + elem_size) as u64);
                let mut a = vec![0; data.len()];
                let mut b = vec![0; data.len()];
                let mut tmp = vec![0; data.len()];
                unshuffle_scalar(&data, &mut a, &mut tmp, n, elem_size);
                unshuffle_with(&data, &mut b, &mut tmp, n, elem_size);
                assert_eq!(a, b, "elem_size {elem_size}, n {n}");
                #[cfg(target_arch = "x86_64")]
                {
                    if quicken_accel::avx2() {
                        b.fill(0);
                        avx2::unshuffle(&data, &mut b, n, elem_size);
                        assert_eq!(a, b, "AVX2: elem_size {elem_size}, n {n}");
                    }
                    if quicken_accel::avx512() {
                        b.fill(0);
                        avx512::unshuffle(&data, &mut b, n, elem_size);
                        assert_eq!(a, b, "AVX-512: elem_size {elem_size}, n {n}");
                    }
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
