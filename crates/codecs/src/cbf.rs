//! Decode CBF byte-offset payloads into signed 32-bit pixel bit patterns.
//! The minimum signed value escapes to the next wider little-endian delta.

type Result<T> = std::result::Result<T, &'static str>;

/// Decode exactly one delta per output pixel, including the initial delta from
/// zero. The input excludes the binary marker and any trailing CBF padding.
pub fn decode(src: &[u8], dst: &mut [u32]) -> Result<()> {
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
        if escapes != 0 {
            // Consume through the first escape. Later marker bytes could
            // belong to the wide delta, so resume at its actual end.
            let n = escapes.trailing_zeros() as usize + 1;
            let prev = scalar_run(
                &mut src,
                &mut dst[..n],
                _mm256_extract_epi32::<0>(carry) as u32,
            )?;
            carry = _mm256_set1_epi32(prev as i32);
            dst = &mut dst[n..];
            continue;
        }

        // Two independent eight-element scans. Each partial sum fits in
        // i16 (at most 8 * 127 in magnitude). Widen before adding the carry.
        let mut v = _mm256_cvtepi8_epi16(bytes);
        v = _mm256_add_epi16(v, _mm256_slli_si256::<2>(v));
        v = _mm256_add_epi16(v, _mm256_slli_si256::<4>(v));
        v = _mm256_add_epi16(v, _mm256_slli_si256::<8>(v));
        let lo = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v));
        let hi = _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(v));
        let hi = _mm256_add_epi32(hi, _mm256_permutevar8x32_epi32(lo, last));
        // SAFETY: dst holds at least 16 u32s. Each unaligned store writes eight.
        unsafe {
            _mm256_storeu_si256(dst.as_mut_ptr().cast(), _mm256_add_epi32(lo, carry));
            _mm256_storeu_si256(dst.as_mut_ptr().add(8).cast(), _mm256_add_epi32(hi, carry));
        }
        // Only this addition depends on the preceding block's total.
        carry = _mm256_add_epi32(carry, _mm256_permutevar8x32_epi32(hi, last));
        src = &src[16..];
        dst = &mut dst[16..];
    }
    scalar_run(&mut src, dst, _mm256_extract_epi32::<0>(carry) as u32)?;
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
