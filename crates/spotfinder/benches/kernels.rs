//! `criterion` micro-benchmarks of the fused CPU kernels (docs/validation.md §4): each
//! row pass on one Eiger 16M-wide row (rows are cache-resident inside the fused
//! kernels, so this is their working set), the labeller, and whole fused kernels on a
//! band of rows. For kernel development; `quicken bench` is the cross-machine benchmark.
//!
//! `cargo bench -p quicken-spotfinder --bench kernels [-- <filter>]`. A `_pair` bench
//! adds and removes the same row (one call each), leaving the sums unchanged. Synthetic data, so no files needed.

use std::hint::black_box;

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use quicken_spotfinder::cpu::{self, Values, passes};
use quicken_spotfinder::label::RowLabeller;
use quicken_spotfinder::values::{Classifier, Pixel};
use quicken_spotfinder::{Dispersion, PixelMask, PoissonLocal, reference, synthetic};

/// Eiger2 16M width.
const WIDTH: usize = 4148;
/// Band height for the whole-kernel benches.
const BAND: usize = 256;
/// Spots per band (400 per 16M frame in `quicken bench`; denser here so the labeller
/// and the strong tests see work).
const SPOTS: usize = 200;

/// One pixel type's data: the stored band, its value map as a classifier, and the
/// trusted range.
struct Data<T> {
    name: &'static str,
    raw: Vec<T>,
    classifier: Classifier,
    trusted: (f64, f64),
}

/// u16 Eiger: identity map, gaps (65535) untrusted.
fn u16_data() -> Data<u16> {
    let px = synthetic::eiger_frame(WIDTH, BAND, u16::MAX.into(), SPOTS, 1);
    let trusted = (0.0, 46051.0);
    Data {
        name: "u16",
        raw: px.iter().map(|&v| v as u16).collect(),
        classifier: Classifier::new(|r| r as i32, u16::MAX.into(), trusted).unwrap(),
        trusted,
    }
}

/// The u32 Eiger map (albion): 2³¹−1 and 2³²−1 are −1, 2³¹−2 is −2.
fn u32_value(r: u32) -> i32 {
    match r as i32 {
        i32::MAX => -1,
        v if v == i32::MAX - 1 => -2,
        v => v,
    }
}

/// u32 Eiger: gaps (2³²−1) map to −1, which is trusted, as on albion.
fn u32_data() -> Data<u32> {
    let raw = synthetic::eiger_frame(WIDTH, BAND, u32::MAX, SPOTS, 1);
    let trusted = (-1.0, 50649.0);
    Data {
        name: "u32",
        raw,
        classifier: Classifier::new(u32_value, u32::MAX, trusted).unwrap(),
        trusted,
    }
}

/// Ingested rows of a band: values and usability flags.
struct Ingested {
    values: Vec<i32>,
    ok: Vec<u8>,
}

fn ingest<T: Pixel>(d: &Data<T>) -> Ingested {
    let mut values = vec![0; d.raw.len()];
    let mut ok = vec![0; d.raw.len()];
    for ((r, v), o) in d
        .raw
        .chunks(WIDTH)
        .zip(values.chunks_mut(WIDTH))
        .zip(ok.chunks_mut(WIDTH))
    {
        passes::ingest_row(
            r,
            None,
            &Values::<fn(T) -> i32>::Classified(&d.classifier),
            d.trusted,
            v,
            o,
        );
    }
    Ingested { values, ok }
}

/// The row of the band the row benches use (away from the module gaps).
const ROW: usize = 100;
fn row<T>(v: &[T]) -> &[T] {
    &v[ROW * WIDTH..(ROW + 1) * WIDTH]
}

fn ingest_benches<T: Pixel>(c: &mut Criterion, d: &Data<T>, map: fn(T) -> i32) {
    let mut g = c.benchmark_group(format!("ingest/{}", d.name));
    g.throughput(Throughput::Elements(WIDTH as u64));
    let (mut v, mut ok) = (vec![0; WIDTH], vec![0; WIDTH]);
    let raw = row(&d.raw);
    g.bench_function("classified", |b| {
        let values = Values::<fn(T) -> i32>::Classified(&d.classifier);
        b.iter(|| passes::ingest_row(black_box(raw), None, &values, d.trusted, &mut v, &mut ok))
    });
    g.bench_function("map", |b| {
        let values = Values::Map(map);
        b.iter(|| passes::ingest_row(black_box(raw), None, &values, d.trusted, &mut v, &mut ok))
    });
    g.finish();
}

fn poisson_benches(c: &mut Criterion, name: &str, ing: &Ingested) {
    let p = PoissonLocal::default();
    let (kx, ky) = p.kernel_size;
    let mut g = c.benchmark_group(format!("poisson_local/{name}"));
    g.throughput(Throughput::Elements(WIDTH as u64));
    // Column sums over the window rows of ROW, as the fused kernel holds them.
    let (mut col_n, mut col_s) = (vec![0u32; WIDTH + 2 * kx], vec![0i32; WIDTH + 2 * kx]);
    let cols = kx..kx + WIDTH;
    for y in ROW - ky..=ROW + ky {
        let r = y * WIDTH..(y + 1) * WIDTH;
        passes::column_update(
            &ing.values[r.clone()],
            &ing.ok[r],
            &mut col_n[cols.clone()],
            &mut col_s[cols.clone()],
            true,
        );
    }
    let (v, ok) = (row(&ing.values), row(&ing.ok));
    g.bench_function("column_update_pair", |b| {
        b.iter(|| {
            let (n, s) = (&mut col_n[cols.clone()], &mut col_s[cols.clone()]);
            passes::column_update(black_box(v), ok, n, s, true);
            passes::column_update(black_box(v), ok, n, s, false);
        })
    });
    let (mut win_n, mut win_s) = (vec![0u32; WIDTH], vec![0i32; WIDTH]);
    let (mut pow_n, mut pow_s) = Default::default();
    g.bench_function("window_n", |b| {
        b.iter(|| passes::window(black_box(&col_n), kx, &mut pow_n, &mut win_n))
    });
    g.bench_function("window_sum", |b| {
        b.iter(|| passes::window(black_box(&col_s), kx, &mut pow_s, &mut win_s))
    });
    let k2g = p.k2g();
    let mut strong = vec![0u8; WIDTH];
    g.bench_function("strong_row", |b| {
        b.iter(|| passes::strong_row(black_box(v), ok, &win_n, &win_s, &p, k2g, &mut strong))
    });
    g.finish();
}

/// The `dispersion` row passes with Σv sums of type `S` (`i32` or `i64`).
fn dispersion_benches<S: passes::Sum>(c: &mut Criterion, name: &str, ing: &Ingested) {
    let p = Dispersion::default();
    let (kx, ky) = p.kernel_size;
    let mut g = c.benchmark_group(format!("dispersion/{name}/{}", std::any::type_name::<S>()));
    g.throughput(Throughput::Elements(WIDTH as u64));
    let rows = |y: usize| {
        let r = y * WIDTH..(y + 1) * WIDTH;
        (&ing.values[r.clone()], &ing.ok[r])
    };
    let mut m = passes::Moments::<S>::default();
    m.reset(WIDTH, kx, true);
    m.set_roots(p.window_pixels());
    for y in ROW - ky..=ROW + ky {
        m.slide(kx, Some(rows(y)), None, true);
    }
    m.window(kx, true);
    let (v, ok) = (row(&ing.values), row(&ing.ok));
    let mut out = vec![0u8; WIDTH];
    g.bench_function("strong_row", |b| {
        b.iter(|| passes::dispersion_strong_row(black_box(v), ok, &m, &p, &mut out))
    });
    g.bench_function("nonbackground_row", |b| {
        b.iter(|| passes::nonbackground_row(black_box(ok), &m, &p, &mut out))
    });
    // The erosion's input: the row's non-background flags.
    let mut nonbg = vec![0u8; WIDTH];
    passes::nonbackground_row(ok, &m, &p, &mut nonbg);
    let mut and = vec![0u8; WIDTH];
    let r = p.erosion_distance() - 1;
    g.bench_function(BenchmarkId::new("and_along", r), |b| {
        b.iter(|| passes::and_along(black_box(&nonbg), r, &mut and))
    });
    g.bench_function("slide_pair_squares", |b| {
        b.iter(|| m.slide(kx, Some(black_box((v, ok))), Some((v, ok)), true))
    });
    g.bench_function("slide_pair", |b| {
        b.iter(|| m.slide(kx, Some(black_box((v, ok))), Some((v, ok)), false))
    });
    g.bench_function("window_squares", |b| {
        b.iter(|| m.window(black_box(kx), true))
    });
    g.bench_function("window", |b| b.iter(|| m.window(black_box(kx), false)));
    g.finish();
}

fn label_benches(c: &mut Criterion, name: &str, ing: &Ingested) {
    let valid: Vec<bool> = ing.ok.iter().map(|&o| o != 0).collect();
    let p = PoissonLocal::default();
    let (n, s) = reference::window_sums(&ing.values, &valid, WIDTH, p.kernel_size);
    let strong: Vec<u8> = reference::poisson_strong(&ing.values, &valid, &n, &s, &p)
        .into_iter()
        .map(u8::from)
        .collect();
    let mut g = c.benchmark_group(format!("label/{name}"));
    g.throughput(Throughput::Elements(strong.len() as u64));
    let mut labeller = RowLabeller::new(WIDTH);
    g.bench_function("band", |b| {
        b.iter(|| {
            labeller.reset(WIDTH);
            for (f, v) in strong.chunks(WIDTH).zip(ing.values.chunks(WIDTH)) {
                labeller.push_row_flags(black_box(f), |x| v[x]);
            }
            labeller.finish()
        })
    });
    g.finish();
}

fn fused_benches<T: Pixel>(c: &mut Criterion, d: &Data<T>, map: fn(T) -> i32) {
    let mut g = c.benchmark_group(format!("fused/{}", d.name));
    g.throughput(Throughput::Elements(d.raw.len() as u64));
    g.sample_size(30);
    let mask = PixelMask {
        static_mask: None,
        trusted_range: d.trusted,
    };
    let values = Values::<fn(T) -> i32>::Classified(&d.classifier);
    let mut scratch = cpu::Scratch::default();
    let p = PoissonLocal::default();
    g.bench_function("poisson_local", |b| {
        b.iter(|| cpu::poisson_local(black_box(&d.raw), WIDTH, values, &mask, &p, &mut scratch))
    });
    // find_spots' row-streamed threshold, on dxtbx values (gain 1, pedestal 0).
    // Also with 10 counts added to every pixel (rotation-like background), where most
    // pixels pass `min_count` and every window test is evaluated.
    let dxtbx: Vec<i32> = d.raw.iter().map(|&r| map(r)).collect();
    let high: Vec<i32> = dxtbx
        .iter()
        .map(|&v| if v >= 0 { v + 10 } else { v })
        .collect();
    for (name, px) in [
        ("poisson_components", &dxtbx),
        ("poisson_components_bg10", &high),
    ] {
        g.bench_function(name, |b| {
            b.iter(|| {
                let mut px = black_box(px).iter().copied();
                cpu::poisson_components(
                    (BAND, WIDTH),
                    0,
                    || Ok::<_, std::convert::Infallible>(px.next().unwrap_or(0)),
                    &mask,
                    (1.0, 0.0),
                    &p,
                )
            })
        });
    }
    let mut scratch = cpu::dispersion::Scratch::default();
    let mut out = Vec::new();
    let p = Dispersion::default();
    for (name, extended) in [("dispersion", false), ("dispersion_extended", true)] {
        g.bench_function(name, |b| {
            b.iter(|| {
                out.clear();
                cpu::dispersion::dispersion(
                    black_box(&d.raw),
                    WIDTH,
                    0,
                    values,
                    &mask,
                    &p,
                    extended,
                    &mut scratch,
                    &mut out,
                )
            })
        });
    }
    g.finish();
}

fn benches(c: &mut Criterion) {
    let (a, b) = (u16_data(), u32_data());
    ingest_benches(c, &a, i32::from);
    ingest_benches(c, &b, u32_value);
    for (name, ing) in [("u16", ingest(&a)), ("u32", ingest(&b))] {
        poisson_benches(c, name, &ing);
        dispersion_benches::<i32>(c, name, &ing);
        dispersion_benches::<i64>(c, name, &ing);
        label_benches(c, name, &ing);
    }
    fused_benches(c, &a, i32::from);
    fused_benches(c, &b, u32_value);
}

criterion_group!(kernels, benches);
criterion_main!(kernels);
