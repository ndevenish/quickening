//! Streaming merge of scaled intensities, as `dials.merge`
//! (docs/quicken-merge-plan.md).
//!
//! The input is a stream of filtered observations ([`source`]); the merge
//! keeps sums per unique reflection ([`state`]) and nothing per observation.
//! [`accumulate`] is pass 1: it reads every block of every source once, in
//! parallel, and returns the table of sums. [`deviations`] is the optional
//! pass 2 for the R factors: Σ|I − ⟨I⟩| per reflection, from the 12 bytes
//! per observation pass 1 retained, or by reading the input again. The
//! [`statistics`] are computed from the sums.
//!
//! The result does not depend on the thread count. Each block is reduced on
//! its own, in row order, to a small table; one combiner adds the blocks'
//! tables to the result in input order. The block boundaries are fixed by the
//! sources, so every sum is grouped the same way on every run. A different
//! block length groups the sums differently and changes the result by
//! rounding. Pass 2 is grouped the same way, so its retained and re-read
//! forms give identical results.

pub mod cell;
pub mod crystals;
pub mod french_wilson;
mod french_wilson_tables;
pub mod minpack;
pub mod mtz;
pub mod numpy_tanh;
pub mod report;
pub mod resolution;
pub mod rfree;
pub mod source;
pub mod state;
pub mod statistics;
pub mod wilson;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};

use quicken_index::scale_asu::Asu;

use cell::Cell;
use source::{Block, Observation, Origin, Source};
use state::{Balancing, Counts, Table, pair_bit};
use statistics::Deviations;

/// An observation kept for the checkpoints: where it came from and what was
/// merged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kept {
    /// The source's ordinal.
    pub source: u32,
    pub origin: Origin,
    pub observation: Observation,
}

/// What pass 2 needs of one block's observations, so that it need not read
/// the input again: 12 bytes per observation.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Retained {
    /// The table slot of each of the block's own reflections.
    map: Vec<u32>,
    /// Per observation, the block's reflection number and the Friedel sign:
    /// `local << 1 | minus`.
    slots: Vec<u32>,
    intensities: Vec<f64>,
}

impl Retained {
    /// The memory the block's entry takes.
    pub fn bytes(&self) -> usize {
        4 * self.map.len() + 4 * self.slots.len() + 8 * self.intensities.len()
    }
}

/// Pass 1's result.
#[derive(Debug, Default)]
pub struct Accumulated {
    pub table: Table,
    pub counts: Counts,
    /// [`State::observed_d_star_sq`](state::State::observed_d_star_sq).
    pub observed_d_star_sq: Option<[f64; 2]>,
    /// Every merged observation in input order, if asked for.
    pub kept: Vec<Kept>,
    /// Pass 2's input, one entry per block, if asked for and within the
    /// limit; otherwise pass 2 reads the input again.
    pub retained: Option<Vec<Retained>>,
}

/// One block reduced to its sums.
struct Reduced {
    table: Table,
    block: Block,
    /// Per observation, `local slot << 1 | minus`.
    slots: Vec<u32>,
    /// The d*² range of the observations' own indices.
    range: Option<[f64; 2]>,
    /// The balanced split's state, with `merging.split=balanced`.
    balancing: Option<Balancing>,
}

/// The gate that stops workers running far ahead of the combiner: a worker
/// may start item `i` once fewer than `window` items separate it from the
/// last item combined. It bounds the results waiting in memory.
struct Gate {
    /// (items combined, stopped).
    state: Mutex<(usize, bool)>,
    changed: Condvar,
    window: usize,
}

impl Gate {
    /// Wait until item `i` may start. False if the run has stopped.
    fn enter(&self, i: usize) -> bool {
        let mut state = self.state.lock().expect("gate lock");
        while !state.1 && i >= state.0 + self.window {
            state = self.changed.wait(state).expect("gate lock");
        }
        !state.1
    }

    fn combined(&self, n: usize) {
        self.state.lock().expect("gate lock").0 = n;
        self.changed.notify_all();
    }

    fn stop(&self) {
        self.state.lock().expect("gate lock").1 = true;
        self.changed.notify_all();
    }
}

/// Run `produce` on items 0..`n` on `threads` threads and hand each result to
/// `consume` on this thread, in item order, whatever order they finish in.
/// The first error stops the run.
fn in_order<T: Send>(
    n: usize,
    threads: usize,
    produce: impl Fn(usize) -> Result<T, String> + Sync,
    mut consume: impl FnMut(usize, T) -> Result<(), String>,
) -> Result<(), String> {
    let threads = threads.clamp(1, n.max(1));
    let gate = Gate {
        state: Mutex::new((0, false)),
        changed: Condvar::new(),
        window: 2 * threads + 2,
    };
    let next = AtomicUsize::new(0);
    let mut failure = None;
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..threads {
            let tx = tx.clone();
            let (gate, next, produce) = (&gate, &next, &produce);
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= n || !gate.enter(i) {
                        break;
                    }
                    if tx.send((i, produce(i))).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        let mut waiting = BTreeMap::new();
        let mut done = 0;
        'combine: for (i, result) in rx {
            waiting.insert(i, result);
            while let Some(result) = waiting.remove(&done) {
                if let Err(e) = result.and_then(|r| consume(done, r)) {
                    failure = Some(e);
                    gate.stop();
                    break 'combine;
                }
                done += 1;
                gate.combined(done);
            }
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(()),
    }
}

/// Reduce one block to sums per ASU index, in row order; with `cell`, also
/// the d*² range of the observations' own indices.
fn reduce(
    source: &dyn Source,
    block: usize,
    asu: &Asu,
    cell: Option<&Cell>,
    origins: bool,
    balanced: Option<u64>,
) -> Result<Reduced, String> {
    let mut block = source.read(block, origins)?;
    let mut table = Table::default();
    let mut slots = Vec::with_capacity(block.observations.len());
    let mut range: Option<[f64; 2]> = None;
    let mut balancing = balanced.map(|_| Balancing::default());
    for o in &mut block.observations {
        if let Some(cell) = cell {
            range = widen(range, cell.d_star_sq(o.hkl));
        }
        let (index, minus) = asu.map_friedel(o.hkl);
        let slot = table
            .slot(index)
            .map_err(|e| format!("{}: {e}", source.name()))?;
        if let (Some(b), Some(seed)) = (&mut balancing, balanced) {
            // Where the block put it, decoded when the block is absorbed.
            let bit = pair_bit(index, minus, o.intensity, o.sigma, seed);
            o.half = b.add(&mut table, slot, minus, o.intensity, o.sigma, bit);
        } else {
            table.at_mut(slot).add(minus, o.half, o.intensity, o.sigma);
        }
        let local = u32::try_from(slot)
            .ok()
            .filter(|&s| s < 1 << 31)
            .ok_or_else(|| format!("{}: more than 2³¹ reflections in one block", source.name()))?;
        slots.push(local << 1 | u32::from(minus));
    }
    Ok(Reduced {
        table,
        block,
        slots,
        range,
        balancing,
    })
}

/// `range` extended to hold `d_star_sq`.
fn widen(range: Option<[f64; 2]>, d_star_sq: f64) -> Option<[f64; 2]> {
    Some(range.map_or([d_star_sq; 2], |[lo, hi]| {
        [lo.min(d_star_sq), hi.max(d_star_sq)]
    }))
}

/// The blocks of `sources` in input order: (source, block).
fn work(sources: &[Box<dyn Source>]) -> Vec<(usize, usize)> {
    sources
        .iter()
        .enumerate()
        .flat_map(|(s, source)| (0..source.blocks()).map(move |b| (s, b)))
        .collect()
}

/// Pass 1: read every block of `sources` once, on `threads` threads, and sum
/// the observations per unique reflection of `asu`. With `keep`, also return
/// every merged observation (for checkpoints: memory per observation). With
/// `retain`, keep what pass 2 needs while it takes at most that many bytes.
/// With `balanced` (the seed), the halves are the balanced split's
/// ([`Table::absorb_balanced`]); otherwise the sources' crystal halves.
pub fn accumulate(
    sources: &[Box<dyn Source>],
    asu: &Asu,
    cell: &Cell,
    balanced: Option<u64>,
    threads: usize,
    keep: bool,
    retain: Option<usize>,
) -> Result<Accumulated, String> {
    let work = work(sources);
    let mut out = Accumulated {
        retained: retain.map(|_| Vec::with_capacity(work.len())),
        ..Default::default()
    };
    let mut retained_bytes = 0usize;
    // The last crystal of the previous block of the same source.
    let mut last_crystal: Option<(usize, i32)> = None;
    in_order(
        work.len(),
        threads,
        |i| {
            let (s, b) = work[i];
            reduce(sources[s].as_ref(), b, asu, Some(cell), keep, balanced)
        },
        |i, r| {
            let (s, _) = work[i];
            if let Some((first, last)) = r.block.crystals {
                if last_crystal.is_some_and(|(ps, pl)| ps == s && first <= pl) {
                    return Err(format!(
                        "{}: the rows of a crystal are not together (id {first} again after \
                         {}); combine_partials needs them contiguous and in id order",
                        sources[s].name(),
                        last_crystal.map_or(0, |(_, l)| l)
                    ));
                }
                last_crystal = Some((s, last));
            }
            let (map, codes) = match &r.balancing {
                Some(b) => {
                    let (map, codes) = out.table.absorb_balanced(&r.table, b)?;
                    (map, Some(codes))
                }
                None => (out.table.absorb(&r.table)?, None),
            };
            out.counts.add(&r.block.counts);
            if let Some([lo, hi]) = r.range {
                out.observed_d_star_sq = widen(widen(out.observed_d_star_sq, lo), hi);
            }
            if keep {
                out.kept.extend(
                    r.block
                        .observations
                        .iter()
                        .zip(&r.block.origins)
                        .zip(&r.slots)
                        .map(|((&observation, &origin), &slot)| {
                            let mut observation = observation;
                            if let Some(codes) = &codes {
                                // Decode where the block put it (Balancing::add)
                                // with how it was absorbed.
                                let code = codes[(slot >> 1) as usize] >> (2 * (slot & 1));
                                let placed = observation.half;
                                observation.half = if placed & 4 != 0 {
                                    code >> 1 & 1
                                } else if code & 1 != 0 {
                                    placed >> 1 & 1
                                } else {
                                    placed & 1
                                };
                            }
                            Kept {
                                source: s as u32,
                                origin,
                                observation,
                            }
                        }),
                );
            }
            if let Some(retained) = &mut out.retained {
                let block = Retained {
                    map,
                    slots: r.slots,
                    intensities: r.block.observations.iter().map(|o| o.intensity).collect(),
                };
                retained_bytes += block.bytes();
                if retained_bytes > retain.unwrap_or(usize::MAX) {
                    // Over the limit: pass 2 reads the input again.
                    out.retained = None;
                } else {
                    retained.push(block);
                }
            }
            if work.get(i + 1).is_none_or(|&(next, _)| next != s) {
                // Every block of the source is in: it can let go of its file.
                sources[s].close();
            }
            Ok(())
        },
    )?;
    if balanced.is_some() {
        let moved: std::collections::HashSet<[i32; 3]> =
            out.table.settle_balanced().into_iter().collect();
        if !moved.is_empty() {
            // The kept copies of the moved observations: each reflection's
            // last Friedel-minus one.
            let mut left = moved;
            for k in out.kept.iter_mut().rev() {
                let (index, minus) = asu.map_friedel(k.observation.hkl);
                if minus && left.remove(&index) {
                    k.observation.half ^= 1;
                }
            }
        }
    }
    Ok(out)
}

/// Pass 2: per reflection slot of `table`, Σ|I − ⟨I⟩| about the weighted
/// mean of all its observations, of its Friedel-plus and of its Friedel-minus
/// ones (cctbx's Rmerge numerators, normal and anomalous). From `retained`
/// where pass 1 kept it, otherwise by reading `sources` again; the two give
/// identical results, as does any thread count.
pub fn deviations(
    sources: &[Box<dyn Source>],
    asu: &Asu,
    table: &Table,
    retained: Option<&[Retained]>,
    threads: usize,
) -> Result<Vec<Deviations>, String> {
    let means: Vec<[f64; 3]> = table
        .reflections()
        .iter()
        .map(|r| {
            [
                r.all().weighted_mean(),
                r.friedel(false).weighted_mean(),
                r.friedel(true).weighted_mean(),
            ]
        })
        .collect();
    let work = work(sources);
    if let Some(retained) = retained
        && retained.len() != work.len()
    {
        return Err(format!(
            "pass 2: {} retained blocks for {} blocks",
            retained.len(),
            work.len()
        ));
    }
    let mut out = vec![[0.0; 3]; table.len()];
    // One block's deviations per block reflection.
    let block = |map: &[u32], slots: &[u32], intensities: &[f64]| {
        let mut local = vec![[0.0; 3]; map.len()];
        for (&packed, &intensity) in slots.iter().zip(intensities) {
            let l = (packed >> 1) as usize;
            let minus = (packed & 1) as usize;
            let m = &means[map[l] as usize];
            local[l][0] += (intensity - m[0]).abs();
            local[l][1 + minus] += (intensity - m[1 + minus]).abs();
        }
        local
    };
    in_order(
        work.len(),
        threads,
        |i| match retained {
            Some(retained) => {
                let r = &retained[i];
                Ok((block(&r.map, &r.slots, &r.intensities), None))
            }
            None => {
                let (s, b) = work[i];
                let r = reduce(sources[s].as_ref(), b, asu, None, false, None)?;
                let map = r
                    .table
                    .reflections()
                    .iter()
                    .map(|x| {
                        table.find(x.asu).map(|slot| slot as u32).ok_or_else(|| {
                            format!(
                                "{}: reflection {:?} was not in the first pass",
                                sources[s].name(),
                                x.asu
                            )
                        })
                    })
                    .collect::<Result<Vec<u32>, String>>()?;
                let intensities: Vec<f64> =
                    r.block.observations.iter().map(|o| o.intensity).collect();
                let local = block(&map, &r.slots, &intensities);
                Ok((local, Some(map)))
            }
        },
        |i, (local, map)| {
            let map = map
                .as_deref()
                .unwrap_or_else(|| &retained.expect("retained when no map was made")[i].map);
            for (l, d) in local.iter().enumerate() {
                let g = &mut out[map[l] as usize];
                for k in 0..3 {
                    g[k] += d[k];
                }
            }
            let (s, _) = work[i];
            if retained.is_none() && work.get(i + 1).is_none_or(|&(next, _)| next != s) {
                sources[s].close();
            }
            Ok(())
        },
    )?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use state::Sums;

    /// An in-memory source: observations cut into blocks of `block` rows.
    #[derive(Debug)]
    struct Memory {
        observations: Vec<Observation>,
        block: usize,
        /// Fail at this block.
        fail: Option<usize>,
        /// Report these crystal ranges per block.
        crystals: Vec<Option<(i32, i32)>>,
    }

    impl Source for Memory {
        fn name(&self) -> &str {
            "memory"
        }
        fn blocks(&self) -> usize {
            self.observations.len().div_ceil(self.block)
        }
        fn read(&self, block: usize, origins: bool) -> Result<Block, String> {
            if self.fail == Some(block) {
                return Err(format!("block {block} failed"));
            }
            let start = block * self.block;
            let end = (start + self.block).min(self.observations.len());
            let observations = self.observations[start..end].to_vec();
            Ok(Block {
                origins: if origins {
                    (start..end)
                        .map(|row| Origin {
                            row: row as u64,
                            partiality: 1.0,
                        })
                        .collect()
                } else {
                    Vec::new()
                },
                counts: Counts {
                    rows: observations.len() as u64,
                    observations: observations.len() as u64,
                    ..Default::default()
                },
                observations,
                crystals: self.crystals.get(block).copied().flatten(),
            })
        }
    }

    /// Pseudo-random observations over a small set of indices, so every
    /// reflection has many: sums whose grouping matters.
    fn observations(n: usize, seed: u64) -> Vec<Observation> {
        let mut x = seed;
        let mut next = move || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (x >> 33) as u32
        };
        (0..n)
            .map(|_| Observation {
                hkl: [
                    (next() % 9) as i32 - 4,
                    (next() % 9) as i32 - 4,
                    (next() % 9) as i32 - 4,
                ],
                intensity: f64::from(next() % 100_000) / 7.0 - 3000.0,
                sigma: 1.0 + f64::from(next() % 1000) / 13.0,
                half: (next() & 1) as u8,
            })
            .collect()
    }

    fn sources(blocks: &[(usize, u64, usize)]) -> Vec<Box<dyn Source>> {
        blocks
            .iter()
            .map(|&(n, seed, block)| {
                Box::new(Memory {
                    observations: observations(n, seed),
                    block,
                    fail: None,
                    crystals: Vec::new(),
                }) as Box<dyn Source>
            })
            .collect()
    }

    fn asu() -> &'static Asu {
        quicken_index::scale_asu::entry("P 2ac 2ab").unwrap()
    }

    fn cell() -> Cell {
        Cell::new([51.0, 77.0, 108.0, 90.0, 90.0, 90.0]).unwrap()
    }

    #[test]
    fn identical_for_any_thread_count() {
        let sources = sources(&[(20_000, 1, 257), (1, 2, 257), (0, 3, 257), (5_000, 4, 100)]);
        let one = accumulate(&sources, asu(), &cell(), None, 1, true, None).unwrap();
        assert_eq!(one.counts.observations, 25_001);
        assert_eq!(one.kept.len(), 25_001);
        // Kept rows are in input order.
        assert_eq!(one.kept[20_000].source, 1);
        assert_eq!(one.kept[20_001].source, 3);
        assert_eq!(one.kept[20_002].origin.row, 1);
        for threads in [2, 3, 8, 64] {
            let many = accumulate(&sources, asu(), &cell(), None, threads, true, None).unwrap();
            // Bit for bit: the same reflections in the same slots.
            assert_eq!(
                many.table.reflections(),
                one.table.reflections(),
                "{threads}"
            );
            assert_eq!(many.counts, one.counts);
            assert_eq!(many.kept, one.kept);
        }
        assert!(
            accumulate(&sources, asu(), &cell(), None, 4, false, None)
                .unwrap()
                .kept
                .is_empty()
        );
    }

    #[test]
    fn pass_two_retained_and_reread_agree() {
        let sources = sources(&[(20_000, 11, 300), (3_000, 12, 1000)]);
        let one = accumulate(&sources, asu(), &cell(), None, 1, false, Some(usize::MAX)).unwrap();
        let retained = one.retained.as_deref().unwrap();
        assert_eq!(retained.len(), 67 + 3);
        let bytes: usize = retained.iter().map(Retained::bytes).sum();
        assert!(bytes >= 12 * 23_000, "{bytes}");
        let want = deviations(&sources, asu(), &one.table, Some(retained), 1).unwrap();
        for threads in [1, 3, 8] {
            let many = accumulate(
                &sources,
                asu(),
                &cell(),
                None,
                threads,
                false,
                Some(usize::MAX),
            )
            .unwrap();
            assert_eq!(many.retained.as_deref(), Some(retained));
            let got = deviations(
                &sources,
                asu(),
                &many.table,
                many.retained.as_deref(),
                threads,
            );
            assert_eq!(got.unwrap(), want, "retained, {threads} threads");
            let reread = deviations(&sources, asu(), &one.table, None, threads).unwrap();
            assert_eq!(reread, want, "re-read, {threads} threads");
        }
        // Over the limit, nothing is retained.
        let limited =
            accumulate(&sources, asu(), &cell(), None, 4, false, Some(bytes / 2)).unwrap();
        assert!(limited.retained.is_none());
        assert!(
            accumulate(&sources, asu(), &cell(), None, 4, false, None)
                .unwrap()
                .retained
                .is_none()
        );
        // Against a direct sum about the final weighted means.
        let mut direct: std::collections::HashMap<[i32; 3], Vec<(bool, f64)>> = Default::default();
        for o in observations(20_000, 11)
            .into_iter()
            .chain(observations(3_000, 12))
        {
            let (index, minus) = asu().map_friedel(o.hkl);
            direct.entry(index).or_default().push((minus, o.intensity));
        }
        for (r, got) in one.table.reflections().iter().zip(&want) {
            let obs = &direct[&r.asu];
            let mean = [
                r.all().weighted_mean(),
                r.friedel(false).weighted_mean(),
                r.friedel(true).weighted_mean(),
            ];
            let mut d = [0.0; 3];
            for &(minus, i) in obs {
                d[0] += (i - mean[0]).abs();
                d[1 + usize::from(minus)] += (i - mean[1 + usize::from(minus)]).abs();
            }
            for k in 0..3 {
                assert!(
                    (got[k] - d[k]).abs() <= 1e-9 * d[k].max(1.0),
                    "{:?} {k}",
                    r.asu
                );
            }
        }
    }

    #[test]
    fn balanced_split_pairs_in_input_order() {
        let seed = 5;
        let input = |block| sources(&[(20_000, 11, block), (3_000, 12, block)]);
        let reference = accumulate(&input(257), asu(), &cell(), Some(seed), 1, true, None).unwrap();
        // Each reflection and sign's observations pair up in input order; the
        // first of each pair goes to the half its pair bit names.
        let mut seen: std::collections::HashMap<([i32; 3], bool), (u64, u8, usize)> =
            Default::default();
        let mut want = Vec::new();
        for (i, k) in reference.kept.iter().enumerate() {
            let o = k.observation;
            let (index, minus) = asu().map_friedel(o.hkl);
            let (count, first, last) = seen.entry((index, minus)).or_default();
            want.push(if *count % 2 == 0 {
                *first = pair_bit(index, minus, o.intensity, o.sigma, seed);
                *first
            } else {
                1 - *first
            });
            *count += 1;
            *last = i;
        }
        // Both signs ending on an open pair in the same half: the minus one moves.
        for (&(index, minus), &(count, first, last)) in &seen {
            if minus
                && count % 2 == 1
                && let Some(&(n, plus, _)) = seen.get(&(index, false))
                && n % 2 == 1
                && plus == first
            {
                want[last] ^= 1;
            }
        }
        let got: Vec<u8> = reference.kept.iter().map(|k| k.observation.half).collect();
        assert_eq!(got, want);
        for r in reference.table.reflections() {
            let n = |i: usize| r.sums[i].n as i64;
            // Each sign within one observation; the reflection within two, and
            // both halves wherever it has two or more.
            assert!((n(0) - n(1)).abs() <= 1 && (n(2) - n(3)).abs() <= 1);
            assert!((n(0) + n(2) - n(1) - n(3)).abs() <= 2, "{:?}", r.asu);
            if n(0) + n(1) + n(2) + n(3) >= 2 {
                assert!(n(0) + n(2) > 0 && n(1) + n(3) > 0, "{:?}", r.asu);
            }
        }
        // The same halves for any block length and thread count.
        let halves = |a: &Accumulated| {
            a.kept
                .iter()
                .map(|k| k.observation.half)
                .collect::<Vec<_>>()
        };
        for (block, threads) in [(1, 3), (2, 2), (7, 1), (100, 8), (50_000, 2)] {
            let got = accumulate(
                &input(block),
                asu(),
                &cell(),
                Some(seed),
                threads,
                true,
                None,
            )
            .unwrap();
            assert_eq!(halves(&got), halves(&reference), "{block} {threads}");
            for (mine, theirs) in got
                .table
                .reflections()
                .iter()
                .zip(reference.table.reflections())
            {
                assert_eq!(mine.asu, theirs.asu);
                for (a, b) in mine.sums.iter().zip(&theirs.sums) {
                    assert_eq!(a.n, b.n);
                    assert!((a.sum_wi - b.sum_wi).abs() <= 1e-9 * b.sum_wi.abs().max(1.0));
                }
            }
        }
        // Another seed, another split.
        let other = accumulate(&input(257), asu(), &cell(), Some(seed + 1), 1, true, None).unwrap();
        assert_ne!(halves(&other), halves(&reference));
    }

    #[test]
    fn sums_match_a_direct_merge() {
        let sources = sources(&[(30_000, 7, 1000)]);
        let got = accumulate(&sources, asu(), &cell(), None, 4, false, None).unwrap();
        // P 21 21 21: |h|, |k|, |l| is the ASU index; minus where the index
        // maps there by an odd number of sign changes.
        let mut want: std::collections::HashMap<[i32; 3], [Sums; 4]> = Default::default();
        for o in observations(30_000, 7) {
            let (index, minus) = asu().map_friedel(o.hkl);
            assert_eq!(index, o.hkl.map(i32::abs));
            want.entry(index).or_default()[2 * usize::from(minus) + usize::from(o.half)]
                .add(o.intensity, o.sigma);
        }
        assert_eq!(got.table.len(), want.len());
        for r in got.table.reflections() {
            for (mine, theirs) in r.sums.iter().zip(&want[&r.asu]) {
                assert_eq!(mine.n, theirs.n);
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-300);
                assert!(close(mine.sum_w, theirs.sum_w));
                assert!(close(mine.sum_wi, theirs.sum_wi), "{mine:?} {theirs:?}");
                assert!((mine.mean() - theirs.mean()).abs() <= 1e-9);
                assert!(close(mine.m2, theirs.m2) || theirs.n < 2);
            }
        }
    }

    #[test]
    fn a_failed_block_stops_the_run() {
        let failing: Vec<Box<dyn Source>> = vec![Box::new(Memory {
            observations: observations(10_000, 1),
            block: 10,
            fail: Some(123),
            crystals: Vec::new(),
        })];
        for threads in [1, 8] {
            let e = accumulate(&failing, asu(), &cell(), None, threads, false, None).unwrap_err();
            assert_eq!(e, "block 123 failed");
        }
    }

    #[test]
    fn crystals_split_across_blocks_are_refused() {
        let source = |crystals| -> Vec<Box<dyn Source>> {
            vec![Box::new(Memory {
                observations: observations(30, 1),
                block: 10,
                fail: None,
                crystals,
            })]
        };
        let ok = source(vec![Some((0, 3)), None, Some((4, 4))]);
        assert!(accumulate(&ok, asu(), &cell(), None, 2, false, None).is_ok());
        let split = source(vec![Some((0, 3)), Some((3, 5)), None]);
        let e = accumulate(&split, asu(), &cell(), None, 2, false, None).unwrap_err();
        assert!(e.contains("not together"), "{e}");
    }
}
