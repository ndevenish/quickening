//! Streaming merge of scaled intensities, as `dials.merge`
//! (docs/quicken-merge-plan.md).
//!
//! The input is a stream of filtered observations ([`source`]); the merge
//! keeps sums per unique reflection ([`state`]) and nothing per observation.
//! [`accumulate`] is pass 1: it reads every block of every source once, in
//! parallel, and returns the table of sums.
//!
//! The result does not depend on the thread count. Each block is reduced on
//! its own, in row order, to a small table; one combiner adds the blocks'
//! tables to the result in input order. The block boundaries are fixed by the
//! sources, so every sum is grouped the same way on every run. A different
//! block length groups the sums differently and changes the result by
//! rounding.

pub mod cell;
pub mod crystals;
pub mod mtz;
pub mod source;
pub mod state;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, mpsc};

use quicken_index::scale_asu::Asu;

use source::{Block, Observation, Origin, Source};
use state::{Counts, Table};

/// An observation kept for the checkpoints: where it came from and what was
/// merged.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Kept {
    /// The source's ordinal.
    pub source: u32,
    pub origin: Origin,
    pub observation: Observation,
}

/// Pass 1's result.
#[derive(Debug, Default)]
pub struct Accumulated {
    pub table: Table,
    pub counts: Counts,
    /// Every merged observation in input order, if asked for.
    pub kept: Vec<Kept>,
}

/// One block reduced to its sums.
struct Reduced {
    table: Table,
    block: Block,
}

/// The gate that stops workers running far ahead of the combiner: a worker
/// may start block `i` once fewer than `window` blocks separate it from the
/// last block combined. It bounds the reduced blocks waiting in memory.
struct Gate {
    /// (blocks combined, stopped).
    state: Mutex<(usize, bool)>,
    changed: Condvar,
    window: usize,
}

impl Gate {
    /// Wait until block `i` may start. False if the run has stopped.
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

/// Reduce one block to sums per ASU index, in row order.
fn reduce(source: &dyn Source, block: usize, asu: &Asu, origins: bool) -> Result<Reduced, String> {
    let block = source.read(block, origins)?;
    let mut table = Table::default();
    for o in &block.observations {
        let (index, minus) = asu.map_friedel(o.hkl);
        // cctbx weights by 1/σ².
        table
            .entry(index)
            .map_err(|e| format!("{}: {e}", source.name()))?
            .add(minus, o.half, o.intensity, 1.0 / (o.sigma * o.sigma));
    }
    Ok(Reduced { table, block })
}

/// Pass 1: read every block of `sources` once, on `threads` threads, and sum
/// the observations per unique reflection of `asu`. With `keep`, also return
/// every merged observation (for checkpoints: memory per observation).
pub fn accumulate(
    sources: &[Box<dyn Source>],
    asu: &Asu,
    threads: usize,
    keep: bool,
) -> Result<Accumulated, String> {
    let work: Vec<(usize, usize)> = sources
        .iter()
        .enumerate()
        .flat_map(|(s, source)| (0..source.blocks()).map(move |b| (s, b)))
        .collect();
    let threads = threads.clamp(1, work.len().max(1));
    let gate = Gate {
        state: Mutex::new((0, false)),
        changed: Condvar::new(),
        window: 2 * threads + 2,
    };
    let next = AtomicUsize::new(0);
    let mut out = Accumulated::default();
    let mut failure = None;
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        for _ in 0..threads {
            let tx = tx.clone();
            let (work, gate, next) = (&work, &gate, &next);
            scope.spawn(move || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= work.len() || !gate.enter(i) {
                        break;
                    }
                    let (s, b) = work[i];
                    let reduced = reduce(sources[s].as_ref(), b, asu, keep);
                    if tx.send((i, reduced)).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        // The combiner: blocks in input order, whatever order they finish in.
        let mut waiting = BTreeMap::new();
        let mut done = 0;
        // The last crystal of the previous block of the same source.
        let mut last_crystal: Option<(usize, i32)> = None;
        'combine: for (i, reduced) in rx {
            waiting.insert(i, reduced);
            while let Some(reduced) = waiting.remove(&done) {
                let (s, _) = work[done];
                let step = reduced.and_then(|r| {
                    if let Some((first, last)) = r.block.crystals {
                        if last_crystal.is_some_and(|(ps, pl)| ps == s && first <= pl) {
                            return Err(format!(
                                "{}: the rows of a crystal are not together (id {first} \
                                 again after {}); combine_partials needs them contiguous \
                                 and in id order",
                                sources[s].name(),
                                last_crystal.map_or(0, |(_, l)| l)
                            ));
                        }
                        last_crystal = Some((s, last));
                    }
                    out.table.absorb(&r.table)?;
                    out.counts.add(&r.block.counts);
                    if keep {
                        out.kept
                            .extend(r.block.observations.iter().zip(&r.block.origins).map(
                                |(&observation, &origin)| Kept {
                                    source: s as u32,
                                    origin,
                                    observation,
                                },
                            ));
                    }
                    Ok(())
                });
                if let Err(e) = step {
                    failure = Some(e);
                    gate.stop();
                    break 'combine;
                }
                done += 1;
                if work.get(done).is_none_or(|&(next, _)| next != s) {
                    // Every block of the source is in: it can let go of its file.
                    sources[s].close();
                }
                gate.combined(done);
            }
        }
    });
    match failure {
        Some(e) => Err(e),
        None => Ok(out),
    }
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

    #[test]
    fn identical_for_any_thread_count() {
        let sources = sources(&[(20_000, 1, 257), (1, 2, 257), (0, 3, 257), (5_000, 4, 100)]);
        let one = accumulate(&sources, asu(), 1, true).unwrap();
        assert_eq!(one.counts.observations, 25_001);
        assert_eq!(one.kept.len(), 25_001);
        // Kept rows are in input order.
        assert_eq!(one.kept[20_000].source, 1);
        assert_eq!(one.kept[20_001].source, 3);
        assert_eq!(one.kept[20_002].origin.row, 1);
        for threads in [2, 3, 8, 64] {
            let many = accumulate(&sources, asu(), threads, true).unwrap();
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
            accumulate(&sources, asu(), 4, false)
                .unwrap()
                .kept
                .is_empty()
        );
    }

    #[test]
    fn sums_match_a_direct_merge() {
        let sources = sources(&[(30_000, 7, 1000)]);
        let got = accumulate(&sources, asu(), 4, false).unwrap();
        // P 21 21 21: |h|, |k|, |l| is the ASU index; minus where the index
        // maps there by an odd number of sign changes.
        let mut want: std::collections::HashMap<[i32; 3], [Sums; 4]> = Default::default();
        for o in observations(30_000, 7) {
            let (index, minus) = asu().map_friedel(o.hkl);
            assert_eq!(index, o.hkl.map(i32::abs));
            want.entry(index).or_default()[2 * usize::from(minus) + usize::from(o.half)]
                .add(o.intensity, 1.0 / (o.sigma * o.sigma));
        }
        assert_eq!(got.table.len(), want.len());
        for r in got.table.reflections() {
            for (mine, theirs) in r.sums.iter().zip(&want[&r.asu]) {
                assert_eq!(mine.n, theirs.n);
                let close = |a: f64, b: f64| (a - b).abs() <= 1e-12 * b.abs().max(1e-300);
                assert!(close(mine.sum_w, theirs.sum_w));
                assert!(close(mine.sum_wi, theirs.sum_wi), "{mine:?} {theirs:?}");
                assert!((mine.mean - theirs.mean).abs() <= 1e-9);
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
            let e = accumulate(&failing, asu(), threads, false).unwrap_err();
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
        assert!(accumulate(&ok, asu(), 2, false).is_ok());
        let split = source(vec![Some((0, 3)), Some((3, 5)), None]);
        let e = accumulate(&split, asu(), 2, false).unwrap_err();
        assert!(e.contains("not together"), "{e}");
    }
}
