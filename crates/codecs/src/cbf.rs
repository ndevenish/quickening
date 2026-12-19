//! Decode CBF byte-offset payloads into signed 32-bit pixel bit patterns.
//! The minimum signed value escapes to the next wider little-endian delta.

type Result<T> = std::result::Result<T, &'static str>;

/// Decode exactly one delta per output pixel, including the initial delta from
/// zero. The input excludes the binary marker and any trailing CBF padding.
pub fn decode(src: &[u8], dst: &mut [u32]) -> Result<()> {
    #[cfg(target_arch = "x86_64")]
    if quicken_accel::avx512() {
        // SAFETY: the runtime level requires AVX-512 F/BW/VL and OS support for ZMM state.
        return unsafe { avx512(src, dst) };
    }
    #[cfg(target_arch = "x86_64")]
    if quicken_accel::avx2() {
        // SAFETY: the runtime level requires AVX2 and OS support for YMM state.
        return unsafe { avx2(src, dst) };
    }
    decode_scalar(src, dst)
}

/// Portable reference, also used to benchmark dispatch against the same input.
pub fn decode_scalar(mut src: &[u8], dst: &mut [u32]) -> Result<()> {
    scalar_run(&mut src, dst, 0)?;
    finish(src)
}

#[inline]
fn finish(src: &[u8]) -> Result<()> {
    if src.is_empty() {
        Ok(())
    } else {
        Err("extra CBF deltas")
    }
}

#[inline]
fn take<const N: usize>(src: &mut &[u8]) -> Result<[u8; N]> {
    let (v, rest) = src.split_first_chunk().ok_or("truncated CBF delta")?;
    *src = rest;
    Ok(*v)
}

#[inline]
fn scalar_run(src: &mut &[u8], dst: &mut [u32], mut prev: u32) -> Result<u32> {
    for x in dst {
        let mut d = i32::from(i8::from_le_bytes(take(src)?));
        if d == -128 {
            d = i32::from(i16::from_le_bytes(take(src)?));
            if d == -32768 {
                d = i32::from_le_bytes(take(src)?);
                if d == i32::MIN {
                    d = i64::from_le_bytes(take(src)?) as i32;
                }
            }
        }
        prev = prev.wrapping_add(d as u32);
        *x = prev;
    }
    Ok(prev)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2(mut src: &[u8], mut dst: &mut [u32]) -> Result<()> {
    use std::arch::x86_64::*;
    let mut carry = _mm256_setzero_si256();
    let last = _mm256_set1_epi32(7);
    while dst.len() >= 16 && src.len() >= 16 {
        // SAFETY: at least 16 readable bytes, no alignment requirement.
        let bytes = unsafe { _mm_loadu_si128(src.as_ptr().cast()) };
        let escapes = _mm_movemask_epi8(_mm_cmpeq_epi8(bytes, _mm_set1_epi8(i8::MIN)));

        // Two independent eight-element scans. Each partial sum fits in
        // i16 (at most 8 * 127 in magnitude). Widen before adding the carry.
        let mut v = _mm256_cvtepi8_epi16(bytes);
        v = _mm256_add_epi16(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi16(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi16(v, _mm256_slli_si256::<8>(v));
        let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v));
        let hi = _mm256_add_epi32(hi, _mm256_permutevar8x32_epi32(lo, last));
        let (lo, hi) = (_mm256_add_epi32(lo, carry), _mm256_add_epi32(hi, carry));
        if escapes != 0 {
            // The k single-byte deltas before the first escape are already in lo/hi:
            // store those, then decode the escaped delta alone and resume after it
            // (later marker bytes could belong to the wide delta).
            let k = escapes.trailing_zeros() as usize;
            let lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
            let below = |n: usize| _mm256_cmpgt_epi32(_mm256_set1_epi32(n as i32), lane);
            // SAFETY: dst holds at least 16 u32s; the masked stores write the first k.
            unsafe {
                _mm256_maskstore_epi32(dst.as_mut_ptr().cast(), below(k.min(8)), lo);
                _mm256_maskstore_epi32(
                    dst.as_mut_ptr().add(8).cast(),
                    below(k.saturating_sub(8)),
                    hi,
                );
            }
            let prev = match k {
                0 => carry,
                1..=8 => _mm256_permutevar8x32_epi32(lo, _mm256_set1_epi32(k as i32 - 1)),
                _ => _mm256_permutevar8x32_epi32(hi, _mm256_set1_epi32(k as i32 - 9)),
            };
            src = &src[k..];
            let prev = scalar_run(
                &mut src,
                &mut dst[k..=k],
                _mm256_extract_epi32::<0>(prev) as u32,
            )?;
            carry = _mm256_set1_epi32(prev as i32);
            dst = &mut dst[k + 1..];
            continue;
        }
        // SAFETY: dst holds at least 16 u32s. Each unaligned store writes eight.
        unsafe {
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), lo);
            _mm256_storeu_si256(dst.as_mut_ptr().add(8).cast(), hi);
        }
        // Only the carry addition depends on the preceding block's total.
        carry = _mm256_permutevar8x32_epi32(hi, last);
        src = &src[16..];
        dst = &mut dst[16..];
    }
    scalar_run(&mut src, dst, _mm256_extract_epi32::<0>(carry) as u32)?;
    finish(src)
}

/// [`avx2`] with one 16-lane scan a block: the deltas widen straight to `i32`, and
/// `valignd` shifts across the whole register, so the prefix sum needs no
/// cross-lane fix-up. At an escape, the deltas before it come from the vector scan
/// (masked store) and only the escaped delta is decoded by [`scalar_run`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn avx512(mut src: &[u8], mut dst: &mut [u32]) -> Result<()> {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_si512();
    let last = _mm512_set1_epi32(15);
    let mut carry = zero;
    while dst.len() >= 16 && src.len() >= 16 {
        // SAFETY: at least 16 readable bytes, no alignment requirement.
        let bytes = unsafe { _mm_loadu_si128(src.as_ptr().cast()) };
        let escapes = _mm_cmpeq_epi8_mask(bytes, _mm_set1_epi8(i8::MIN));
        let mut v = _mm512_cvtepi8_epi32(bytes);
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<15>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<14>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<12>(v, zero));
        v = _mm512_add_epi32(v, _mm512_alignr_epi32::<8>(v, zero));
        let v = _mm512_add_epi32(v, carry);
        if escapes != 0 {
            // The k single-byte deltas before the first escape are already in v: store
            // those, then decode the escaped delta alone and resume after it (later
            // marker bytes could belong to the wide delta).
            let k = escapes.trailing_zeros() as usize;
            let before = (1u16 << k) - 1;
            // SAFETY: dst holds at least 16 u32s; the masked store writes the first k.
            unsafe { _mm512_mask_storeu_epi32(dst.as_mut_ptr().cast(), before, v) };
            let prev = if k == 0 {
                carry
            } else {
                _mm512_permutexvar_epi32(_mm512_set1_epi32(k as i32 - 1), v)
            };
            src = &src[k..];
            let prev = scalar_run(
                &mut src,
                &mut dst[k..=k],
                _mm_cvtsi128_si32(_mm512_castsi512_si128(prev)) as u32,
            )?;
            carry = _mm512_set1_epi32(prev as i32);
            dst = &mut dst[k + 1..];
            continue;
        }
        // SAFETY: dst holds at least 16 u32s; the unaligned store writes sixteen.
        unsafe { _mm512_storeu_si512(dst.as_mut_ptr().cast(), v) };
        carry = _mm512_permutexvar_epi32(last, v);
        src = &src[16..];
        dst = &mut dst[16..];
    }
    scalar_run(
        &mut src,
        dst,
        _mm_cvtsi128_si32(_mm512_castsi512_si128(carry)) as u32,
    )?;
    finish(src)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escapes_and_truncation() {
        let mut bytes = vec![255, 1, 128, 128, 0, 128, 0, 128];
        bytes.extend((-70000i32).to_le_bytes());
        bytes.extend([128, 0, 128, 0, 0, 0, 128]);
        bytes.extend(70000i64.to_le_bytes());
        let mut dst = [0; 5];
        decode(&bytes, &mut dst).unwrap();
        assert_eq!(dst, [u32::MAX, 0, 128, (-69872i32) as u32, 128]);
        for n in 0..bytes.len() {
            assert!(decode(&bytes[..n], &mut dst).is_err());
        }
    }

    #[test]
    fn every_escape_position_and_tail() {
        // Exercise carries across vector boundaries, adjacent escapes, embedded
        // marker bytes, overflow, unaligned output and all possible tail sizes.
        for lane in 0..16 {
            for tail in 0..16 {
                let mut bytes = vec![127; 16 + lane];
                bytes.extend([128, 128, 0, 128, 0, 128]);
                bytes.extend(i32::MAX.to_le_bytes());
                bytes.extend([128, 0, 128, 0, 0, 0, 128]);
                bytes.extend((-4_294_967_297i64).to_le_bytes());
                bytes.extend(std::iter::repeat_n(129, 32 + tail));
                let n = 16 + lane + 3 + 32 + tail;
                let mut expected = vec![0; n];
                decode_scalar(&bytes, &mut expected).unwrap();
                let mut buf = vec![42; n + 2];
                decode(&bytes, &mut buf[1..=n]).unwrap();
                assert_eq!(&buf[1..=n], expected);
                assert_eq!((buf[0], buf[n + 1]), (42, 42));
                assert!(decode(&bytes, &mut buf[..n - 1]).is_err());
                for end in 16 + lane..16 + lane + 25 {
                    assert!(decode(&bytes[..end], &mut buf[..n]).is_err());
                }
            }
        }
    }

    /// Each x86 kernel the host supports, called directly whatever the dispatch level.
    #[test]
    fn x86_kernels_match_scalar() {
        #[cfg(target_arch = "x86_64")]
        {
            let det = |f: &str| match f {
                "avx2" => std::arch::is_x86_feature_detected!("avx2"),
                _ => {
                    std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vl")
                }
            };
            let run = |level: &str, src: &[u8], dst: &mut [u32]| {
                // SAFETY: only called for levels the host supports (checked below).
                unsafe {
                    if level == "avx2" {
                        avx2(src, dst)
                    } else {
                        avx512(src, dst)
                    }
                }
            };
            let mut inputs: Vec<(Vec<u8>, usize)> = Vec::new();
            for lane in 0..16 {
                for tail in [0, 1, 7, 15, 16, 17, 31] {
                    let mut bytes = vec![127; 16 + lane];
                    bytes.extend([128, 128, 0, 128, 0, 128]);
                    bytes.extend(i32::MAX.to_le_bytes());
                    bytes.extend([128, 0, 128, 0, 0, 0, 128]);
                    bytes.extend((-4_294_967_297i64).to_le_bytes());
                    bytes.extend(std::iter::repeat_n(129, 32 + tail));
                    inputs.push((bytes, 16 + lane + 3 + 32 + tail));
                }
            }
            let mixed: Vec<u8> = (0..4099).map(|i| ((i * 59) % 256) as u8).collect();
            let n = {
                let mut probe = vec![0; mixed.len()];
                // The number of deltas: decode with a too-long output, count until error.
                (0..=mixed.len())
                    .rev()
                    .find(|&n| decode_scalar(&mixed, &mut probe[..n]).is_ok())
            };
            if let Some(n) = n {
                inputs.push((mixed, n));
            }
            for level in ["avx2", "avx512"] {
                if !det(level) {
                    continue;
                }
                for (bytes, n) in &inputs {
                    let mut expected = vec![0; *n];
                    decode_scalar(bytes, &mut expected).unwrap();
                    let mut buf = vec![42; n + 2];
                    run(level, bytes, &mut buf[1..=*n]).unwrap();
                    assert_eq!(&buf[1..=*n], expected, "{level}");
                    assert_eq!((buf[0], buf[n + 1]), (42, 42), "{level}");
                    assert!(run(level, bytes, &mut buf[..n - 1]).is_err(), "{level}");
                    assert!(run(level, &bytes[..bytes.len() - 1], &mut buf[..*n]).is_err());
                }
            }
        }
    }

    #[test]
    fn variable_runs() {
        let bytes: Vec<u8> = (0..4099).map(|i| ((i * 59) % 127) as u8).collect();
        let mut expected = vec![0; bytes.len()];
        decode_scalar(&bytes, &mut expected).unwrap();
        let mut got = vec![0; bytes.len()];
        decode(&bytes, &mut got).unwrap();
        assert_eq!(got, expected);
        assert!(decode(&[], &mut []).is_ok());
        assert!(decode(&[1], &mut []).is_err());
    }
}
