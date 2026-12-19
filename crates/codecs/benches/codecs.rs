//! `criterion` micro-benchmarks of the codecs (docs/validation.md §4), with each SIMD
//! level of the bit transpose benchmarked separately: one bitshuffle block (cache-
//! resident, as in decode), LZ4 alone, and the whole decode of a band of an Eiger 16M
//! frame. For kernel development; `quicken bench` is the cross-machine benchmark.
//!
//! `cargo bench -p quicken-codecs --bench codecs [-- <filter>]`. Synthetic data, so no files needed.

use std::hint::black_box;

use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use quicken_codecs::{bitshuffle, bslz4, cbf};
use quicken_spotfinder::synthetic;

/// Eiger2 16M width, and the rows of the band.
const WIDTH: usize = 4148;
const BAND: usize = 256;

/// The band's little-endian bytes for `elem_size` 2, 4 or 8 (8: the pixel values as
/// `f64`, like a reflection table column).
fn band(elem_size: usize) -> Vec<u8> {
    let gap = if elem_size == 2 {
        u16::MAX.into()
    } else {
        u32::MAX
    };
    let px = synthetic::eiger_frame(WIDTH, BAND, gap, 200, 1);
    match elem_size {
        2 => px.iter().flat_map(|&v| (v as u16).to_le_bytes()).collect(),
        4 => px.iter().flat_map(|&v| v.to_le_bytes()).collect(),
        _ => px
            .iter()
            .flat_map(|&v| f64::from(v).to_le_bytes())
            .collect(),
    }
}

/// Each SIMD level of the bit transpose, both directions, on one block.
fn transpose_benches(c: &mut Criterion) {
    for es in [2, 4, 8] {
        let name = format!("u{}", 8 * es);
        let data = band(es);
        let n = bslz4::default_block_size(es);
        let mut shuffled = vec![0u8; n * es];
        bitshuffle::shuffle_scalar(&data[..n * es], &mut shuffled, n, es);
        let (mut out, mut tmp) = (vec![0u8; n * es], vec![0u8; n * es]);
        let mut g = c.benchmark_group(format!("unshuffle/{name}"));
        g.throughput(Throughput::Bytes((n * es) as u64));
        g.bench_function("scalar", |b| {
            b.iter(|| bitshuffle::unshuffle_scalar(black_box(&shuffled), &mut out, &mut tmp, n, es))
        });
        #[cfg(target_arch = "aarch64")]
        g.bench_function("neon", |b| {
            b.iter(|| bitshuffle::neon::unshuffle(black_box(&shuffled), &mut out, n, es))
        });
        #[cfg(target_arch = "x86_64")]
        {
            if quicken_accel::avx2() {
                g.bench_function("avx2", |b| {
                    b.iter(|| bitshuffle::avx2::unshuffle(black_box(&shuffled), &mut out, n, es))
                });
            }
            if quicken_accel::avx512() {
                g.bench_function("avx512", |b| {
                    b.iter(|| bitshuffle::avx512::unshuffle(black_box(&shuffled), &mut out, n, es))
                });
            }
        }
        g.finish();

        let block = &data[..n * es];
        let mut g = c.benchmark_group(format!("shuffle/{name}"));
        g.throughput(Throughput::Bytes((n * es) as u64));
        g.bench_function("scalar", |b| {
            b.iter(|| bitshuffle::shuffle_scalar(black_box(block), &mut out, n, es))
        });
        #[cfg(target_arch = "x86_64")]
        {
            if quicken_accel::avx2() {
                g.bench_function("avx2", |b| {
                    b.iter(|| bitshuffle::avx2::shuffle(black_box(block), &mut out, n, es))
                });
            }
            if quicken_accel::avx512() {
                g.bench_function("avx512", |b| {
                    b.iter(|| bitshuffle::avx512::shuffle(black_box(block), &mut out, n, es))
                });
            }
        }
        g.finish();
    }
}

fn benches(c: &mut Criterion) {
    for es in [2, 4] {
        let name = format!("u{}", 8 * es);
        let data = band(es);
        let chunk = bslz4::encode(&data, es, 0);
        let index = bslz4::BlockIndex::build(&chunk, es).unwrap();

        let n = bslz4::default_block_size(es);
        c.bench_function(&format!("bslz4/{name}/block_index"), |b| {
            b.iter(|| bslz4::BlockIndex::build(black_box(&chunk), es))
        });
        let mut g = c.benchmark_group(format!("bslz4/{name}"));
        g.throughput(Throughput::Bytes(data.len() as u64));
        let mut lz = vec![0u8; n * es];
        g.bench_function("lz4_only", |b| {
            b.iter(|| {
                for blk in &index.blocks {
                    let m = blk.elems.len() * es;
                    bslz4::lz4_decompress(black_box(&chunk[blk.bytes.clone()]), &mut lz[..m])
                        .unwrap();
                }
            })
        });
        // The pure-Rust decoder decoding used before, to recheck the choice of the
        // C library on each platform (PLAN.md, key dependencies).
        g.bench_function("lz4_only_flex", |b| {
            b.iter(|| {
                for blk in &index.blocks {
                    let m = blk.elems.len() * es;
                    lz4_flex::block::decompress_into(
                        black_box(&chunk[blk.bytes.clone()]),
                        &mut lz[..m],
                    )
                    .unwrap();
                }
            })
        });
        let mut out = vec![0u8; data.len()];
        let mut scratch = vec![0u8; index.scratch_len()];
        // Verify outside the timed loop, even when Criterion filters this group out.
        bslz4::decode_blocks(
            &chunk,
            &index,
            0..index.blocks.len() + 1,
            &mut out,
            &mut scratch,
        )
        .unwrap();
        assert_eq!(out, data);
        g.bench_function("decode", |b| {
            b.iter(|| {
                bslz4::decode_blocks(
                    black_box(&chunk),
                    &index,
                    0..index.blocks.len() + 1,
                    &mut out,
                    &mut scratch,
                )
            })
        });
        g.finish();
    }
}

/// A PILATUS 6M-sized payload. Separate the common single-byte path
/// from sparse escapes and a stress case with frequent wide deltas.
fn cbf_benches(c: &mut Criterion) {
    const N: usize = 2463 * 2527;
    for (name, period) in [("single_byte", 0), ("sparse", 4093), ("frequent", 31)] {
        let mut src = Vec::with_capacity(N);
        for i in 0..N {
            if period != 0 && i % period == 0 {
                src.push(0x80);
                src.extend(512i16.to_le_bytes());
            } else {
                src.push(((i % 7) as u8).wrapping_sub(3));
            }
        }
        let mut out = vec![0; N];
        let mut reference = vec![0; N];
        cbf::decode_scalar(&src, &mut reference).unwrap();
        cbf::decode(&src, &mut out).unwrap();
        assert_eq!(out, reference);
        let mut g = c.benchmark_group(format!("cbf/{name}"));
        g.throughput(Throughput::Elements(N as u64));
        g.bench_function("scalar", |b| {
            b.iter(|| cbf::decode_scalar(black_box(&src), black_box(&mut out)).unwrap())
        });
        g.bench_function("dispatch", |b| {
            b.iter(|| cbf::decode(black_box(&src), black_box(&mut out)).unwrap())
        });
        g.finish();
    }
}

criterion_group!(codecs, transpose_benches, benches, cbf_benches);
criterion_main!(codecs);
