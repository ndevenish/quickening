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
//! Workers read, filter and map the blocks in parallel: each observation to
//! its ASU index, Friedel sign and shard ([`state::shard_of`], a fixed hash
//! of the index). The table is split into [`SHARDS`] parts by the same hash,
//! and each part takes the blocks in input order, the parts of one block in
//! parallel. So every reflection's observations are added one by one, in
//! input order, as a single-threaded merge would add them: the result does
//! not depend on the thread count or on the block length. Pass 2 adds in
//! the same order, so its retained and re-read forms give identical results.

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
pub mod two_theta;
pub mod wilson;

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::Instant;

use quicken_index::scale_asu::Asu;
use rayon::prelude::*;

use cell::Cell;
use source::{Block, Observation, Origin, Source};
use state::{Counts, Reflection, SHARDS, Table, pair_bit};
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

/// What pass 2 needs of the observations, so that it need not read the input
/// again: 12 bytes per observation, per shard in input order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Retained {
    /// Per shard, per observation: its slot in the shard's table and its
    /// Friedel sign, `slot << 1 | minus`.
    slots: Vec<Vec<u32>>,
    /// Per shard, per observation: the intensity.
    intensities: Vec<Vec<f64>>,
}

impl Retained {
    /// The memory the observations take.
    pub fn bytes(&self) -> usize {
        self.slots.iter().map(|s| 4 * s.len()).sum::<usize>()
            + self.intensities.iter().map(|s| 8 * s.len()).sum::<usize>()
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
    /// Pass 2's input, if asked for and within the limit; otherwise pass 2
    /// reads the input again.
    pub retained: Option<Retained>,
    /// Per shard, the table slot of each of the shard's reflections (in the
    /// order the shard added them): how pass 2 finds them.
    pub shard_slots: Vec<Vec<u32>>,
    pub timing: PassTiming,
}

/// Where pass 1's time went. The worker times are summed over the workers,
/// so on n threads they can add up to n times the wall time.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct PassTiming {
    /// Reading and filtering the blocks (worker seconds).
    pub read_s: f64,
    /// Mapping the observations to shards (worker seconds).
    pub map_s: f64,
    /// Adding the observations to the table (worker seconds).
    pub add_s: f64,
    /// Waiting to start a block, or adding other blocks meanwhile (worker
    /// seconds).
    pub wait_s: f64,
    /// Keeping the observations for checkpoints (wall seconds).
    pub keep_s: f64,
    /// Putting the table in order at the end (wall seconds).
    pub finish_s: f64,
}

/// One block's observations, mapped and split by shard. Within a shard they
/// are in input order.
struct Mapped {
    shards: Vec<ShardPart>,
    block: Block,
    /// Each observation's shard, in input order (with checkpoints only).
    order: Vec<u8>,
    /// The d*² range of the observations' own indices.
    range: Option<[f64; 2]>,
    /// Seconds reading the block, and mapping it.
    read_s: f64,
    map_s: f64,
}

/// One shard's part of a block.
#[derive(Debug, Clone, Default)]
struct ShardPart {
    /// The ASU index.
    asu: Vec<[i32; 3]>,
    /// Bit 0: Friedel minus. Bit 1: the half, or the pair bit with the
    /// balanced split.
    flags: Vec<u8>,
    intensity: Vec<f64>,
    sigma: Vec<f64>,
    /// The observation's place in the block.
    index: Vec<u32>,
    /// Each observation's half, once added (checkpoints only).
    halves: std::sync::OnceLock<Vec<u8>>,
}

impl ShardPart {
    fn len(&self) -> usize {
        self.asu.len()
    }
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

    /// [`Self::enter`], but while item `i` may not start, run `help` (which
    /// returns the items now done, if it moved any on) before waiting.
    fn enter_helping(&self, i: usize, help: impl Fn() -> Option<usize>) -> bool {
        loop {
            {
                let state = self.state.lock().expect("gate lock");
                if state.1 {
                    return false;
                }
                if i < state.0 + self.window {
                    return true;
                }
            }
            match help() {
                Some(done) => self.combined(done),
                None => {
                    let state = self.state.lock().expect("gate lock");
                    if !state.1 && i >= state.0 + self.window {
                        // Woken by the next block done; the timeout covers
                        // parts that became ready without one.
                        let _ = self
                            .changed
                            .wait_timeout(state, std::time::Duration::from_millis(1))
                            .expect("gate lock");
                    }
                }
            }
        }
    }

    /// Items 0..`n` are done (never moves back).
    fn combined(&self, n: usize) {
        let mut state = self.state.lock().expect("gate lock");
        if n > state.0 {
            state.0 = n;
            self.changed.notify_all();
        }
    }

    /// Wait until item `i` is done. False if the run has stopped.
    fn wait_combined(&self, i: usize) -> bool {
        let mut state = self.state.lock().expect("gate lock");
        while !state.1 && state.0 <= i {
            state = self.changed.wait(state).expect("gate lock");
        }
        !state.1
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

/// Read block `block` of `source` and map its observations to ASU indices
/// and shards; with `cell`, also the d*² range of their own indices. With
/// `balanced` (the seed), each carries its pair bit, otherwise its half.
fn map_block(
    source: &dyn Source,
    block: usize,
    asu: &Asu,
    cell: Option<&Cell>,
    origins: bool,
    balanced: Option<u64>,
) -> Result<Mapped, String> {
    let clock = Instant::now();
    let block = source.read(block, origins)?;
    let read_s = clock.elapsed().as_secs_f64();
    let n = block.observations.len();
    if n > u32::MAX as usize {
        return Err(format!(
            "{}: more than 2³² rows in one block",
            source.name()
        ));
    }
    let mut range: Option<[f64; 2]> = None;
    let mut mapped = Vec::with_capacity(n);
    let mut counts = [0usize; SHARDS];
    for o in &block.observations {
        if let Some(cell) = cell {
            range = widen(range, cell.d_star_sq(o.hkl));
        }
        let (index, minus) = asu.map_friedel(o.hkl);
        let shard = state::shard_of(index);
        counts[shard] += 1;
        let half = match balanced {
            Some(seed) => pair_bit(index, minus, o.intensity, o.sigma, seed),
            None => o.half & 1,
        };
        mapped.push((index, shard as u8, u8::from(minus) | half << 1));
    }
    let mut shards: Vec<ShardPart> = counts
        .iter()
        .map(|&c| ShardPart {
            asu: Vec::with_capacity(c),
            flags: Vec::with_capacity(c),
            intensity: Vec::with_capacity(c),
            sigma: Vec::with_capacity(c),
            index: Vec::with_capacity(c),
            halves: std::sync::OnceLock::new(),
        })
        .collect();
    for (i, (o, &(index, shard, flags))) in block.observations.iter().zip(&mapped).enumerate() {
        let part = &mut shards[shard as usize];
        part.asu.push(index);
        part.flags.push(flags);
        part.intensity.push(o.intensity);
        part.sigma.push(o.sigma);
        part.index.push(i as u32);
    }
    let order = if origins {
        mapped.iter().map(|&(_, shard, _)| shard).collect()
    } else {
        Vec::new()
    };
    Ok(Mapped {
        shards,
        block,
        order,
        range,
        read_s,
        map_s: clock.elapsed().as_secs_f64() - read_s,
    })
}

/// [`Shards::finish`]'s result: the table, per shard each slot's place in
/// it, and pass 2's input.
type Finished = (Table, Vec<Vec<u32>>, Option<Retained>);

/// One shard of pass 1's table.
#[derive(Default)]
struct Shard {
    table: Table,
    /// Per reflection: `block << 32 | place in the block` of its first
    /// observation.
    keys: Vec<u64>,
    /// The blocks added: the next to add.
    next: u64,
    /// Pass 2's input from this shard: `slot << 1 | minus` and I.
    retained: Option<(Vec<u32>, Vec<f64>)>,
}

/// Pass 1's table while it is filled: one table per shard, each behind its
/// own lock, with a queue of the block parts handed to it. A worker that has
/// mapped a block queues each shard's part and, where the shard is free,
/// adds every queued part whose turn has come; where it is busy, the worker
/// moves on and the shard's holder adds the part before letting go. Each
/// shard takes the blocks strictly in input order, whichever worker adds
/// them. So every reflection's sums are what one table adding the
/// observations one by one would hold, and [`Shards::finish`] puts the
/// reflections in the order one table would hold them: by their first
/// observation.
struct Shards {
    shards: Vec<Mutex<Shard>>,
    /// Per shard, the blocks handed over before their turn.
    queues: Vec<Mutex<BTreeMap<u64, Arc<Mapped>>>>,
    /// Per shard, the blocks added (`Shard::next`), readable without the lock.
    added: Vec<AtomicU64>,
    balanced: bool,
    halves: bool,
    /// The retained bytes allowed, and the observations retained so far.
    retain_limit: usize,
    retained_obs: AtomicU64,
    /// Set once the retained observations would pass the limit.
    over_limit: std::sync::atomic::AtomicBool,
    /// The first error adding a part.
    failure: Mutex<Option<String>>,
}

impl Shards {
    fn new(balanced: bool, halves: bool, retain: Option<usize>) -> Self {
        Self {
            shards: (0..SHARDS)
                .map(|_| {
                    Mutex::new(Shard {
                        retained: retain.map(|_| (Vec::new(), Vec::new())),
                        ..Default::default()
                    })
                })
                .collect(),
            queues: (0..SHARDS).map(|_| Mutex::new(BTreeMap::new())).collect(),
            added: (0..SHARDS).map(|_| AtomicU64::new(0)).collect(),
            balanced,
            halves,
            retain_limit: retain.unwrap_or(0),
            retained_obs: AtomicU64::new(0),
            over_limit: std::sync::atomic::AtomicBool::new(retain.is_none()),
            failure: Mutex::new(None),
        }
    }

    /// Hand block number `block` to every shard, then add the parts that
    /// are ready where a shard is free. Returns the number of blocks every
    /// shard has added.
    fn offer(&self, block: u64, mapped: &Arc<Mapped>) -> Result<u64, String> {
        for queue in &self.queues {
            queue
                .lock()
                .expect("queue lock")
                .insert(block, mapped.clone());
        }
        // Start each block at another shard, so workers seldom meet.
        self.help(block as usize);
        if let Some(e) = self.failure.lock().expect("failure lock").clone() {
            return Err(e);
        }
        Ok(self.blocks_added())
    }

    /// Add the ready parts of every free shard, starting at shard
    /// `start % SHARDS`. True if any part was added.
    fn help(&self, start: usize) -> bool {
        let mut any = false;
        for k in 0..SHARDS {
            any |= self.drain((start + k) % SHARDS);
        }
        any
    }

    /// The blocks every shard has added.
    fn blocks_added(&self) -> u64 {
        self.added
            .iter()
            .map(|a| a.load(Ordering::Acquire))
            .min()
            .unwrap_or(0)
    }

    /// If shard `s` is free, add its queued parts in turn until the next
    /// one is missing. Checking the queue again after letting go means a
    /// part queued while the shard was busy is never left behind.
    fn drain(&self, s: usize) -> bool {
        let mut any = false;
        loop {
            let Ok(mut guard) = self.shards[s].try_lock() else {
                // The holder checks the queue again after letting go.
                return any;
            };
            let shard = &mut *guard;
            loop {
                let ready = self.queues[s]
                    .lock()
                    .expect("queue lock")
                    .remove(&shard.next);
                let Some(m) = ready else { break };
                if let Err(e) = self.add(shard, s, &m) {
                    self.failure.lock().expect("failure lock").get_or_insert(e);
                    return any;
                }
                any = true;
            }
            self.added[s].store(shard.next, Ordering::Release);
            drop(guard);
            // A part may have been queued after the last look but before the
            // lock was free: look again.
            let next = self.added[s].load(Ordering::Acquire);
            if !self.queues[s]
                .lock()
                .expect("queue lock")
                .contains_key(&next)
            {
                return any;
            }
        }
    }

    /// Add block `m`'s part of shard `s`, the shard's next block.
    fn add(&self, shard: &mut Shard, s: usize, m: &Mapped) -> Result<(), String> {
        let part = &m.shards[s];
        if let Some((slots, intensities)) = &mut shard.retained {
            let n = self
                .retained_obs
                .fetch_add(part.len() as u64, Ordering::Relaxed);
            if 12 * (n + part.len() as u64) > self.retain_limit as u64 {
                self.over_limit.store(true, Ordering::Relaxed);
            }
            if self.over_limit.load(Ordering::Relaxed) {
                // Pass 2 reads the input again.
                *slots = Vec::new();
                *intensities = Vec::new();
                shard.retained = None;
            }
        }
        let halves = add_part(
            &mut shard.table,
            &mut shard.keys,
            shard.retained.as_mut(),
            shard.next,
            part,
            self.balanced,
            self.halves,
        )?;
        if let Some(h) = halves {
            let _ = part.halves.set(h);
        }
        shard.next += 1;
        Ok(())
    }

    /// The table in first-seen order; per shard each slot's place in it; and
    /// pass 2's input, if every shard kept it.
    fn finish(self) -> Result<Finished, String> {
        let over = self.over_limit.load(Ordering::Relaxed);
        let shards: Vec<Shard> = self
            .shards
            .into_iter()
            .map(|m| m.into_inner().expect("shard lock"))
            .collect();
        let mut order: Vec<(u64, u32, u32)> = shards
            .iter()
            .enumerate()
            .flat_map(|(s, shard)| {
                shard
                    .keys
                    .iter()
                    .enumerate()
                    .map(move |(slot, &key)| (key, s as u32, slot as u32))
            })
            .collect();
        order.sort_unstable();
        let mut shard_slots: Vec<Vec<u32>> =
            shards.iter().map(|s| vec![0; s.table.len()]).collect();
        let mut reflections = Vec::with_capacity(order.len());
        for (global, &(_, s, slot)) in order.iter().enumerate() {
            shard_slots[s as usize][slot as usize] = global as u32;
            reflections.push(shards[s as usize].table.reflections()[slot as usize]);
        }
        let retained = if over || shards.iter().any(|s| s.retained.is_none()) {
            None
        } else {
            let mut r = Retained::default();
            for shard in shards {
                let (slots, intensities) = shard.retained.expect("checked");
                r.slots.push(slots);
                r.intensities.push(intensities);
            }
            Some(r)
        };
        Ok((Table::from_reflections(reflections)?, shard_slots, retained))
    }
}

/// Add one shard's part of block number `block` to the shard's `table`,
/// noting the first observation of each new reflection in `keys`; keep
/// pass 2's input in `retained`. Returns each observation's half with
/// `halves`.
///
/// The balanced split: each reflection and sign's observations, in input
/// order, pair up as positions (0, 1), (2, 3), …; the pair's first
/// observation goes to the half its [`pair_bit`] names and the second to the
/// other. [`Reflection::open`] holds the sign's last pair bit, and
/// [`Reflection::last_minus`] the last minus observation, for
/// [`Table::settle_balanced`].
fn add_part(
    table: &mut Table,
    keys: &mut Vec<u64>,
    mut retained: Option<&mut (Vec<u32>, Vec<f64>)>,
    block: u64,
    part: &ShardPart,
    balanced: bool,
    halves: bool,
) -> Result<Option<Vec<u8>>, String> {
    let mut out = halves.then(|| Vec::with_capacity(part.len()));
    if let Some((slots, intensities)) = &mut retained {
        slots.reserve(part.len());
        intensities.reserve(part.len());
    }
    for i in 0..part.len() {
        let slot = table.slot(part.asu[i])?;
        if slot == keys.len() {
            keys.push(block << 32 | u64::from(part.index[i]));
        }
        if slot >= 1 << 31 {
            return Err(format!(
                "more than 2³¹ unique reflections in one of {SHARDS} shards"
            ));
        }
        let flags = part.flags[i];
        let minus = flags & 1 != 0;
        let (intensity, sigma) = (part.intensity[i], part.sigma[i]);
        let r: &mut Reflection = table.at_mut(slot);
        let half = if balanced {
            let s = usize::from(minus);
            let bit = flags >> 1 & 1;
            let half = if r.count(minus) & 1 == 0 {
                bit
            } else {
                // Completes the open pair.
                1 - (r.open >> s & 1)
            };
            r.open = (r.open & !(1 << s)) | bit << s;
            if minus {
                r.last_minus = [intensity, sigma];
            }
            half
        } else {
            flags >> 1 & 1
        };
        r.add(minus, half, intensity, sigma);
        if let Some(h) = &mut out {
            h.push(half);
        }
        if let Some((slots, intensities)) = &mut retained {
            slots.push((slot as u32) << 1 | u32::from(minus));
            intensities.push(intensity);
        }
    }
    Ok(out)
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
/// ([`add_part`]); otherwise the sources' crystal halves.
///
/// Workers map blocks and add them to the shards ([`Shards::offer`]); this
/// thread checks and counts them in input order. Workers run at most
/// 2 × `threads` + 2 blocks ahead of the last block every shard has added,
/// which bounds the blocks in memory.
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
    let n = work.len();
    let threads = threads.clamp(1, n.max(1));
    let shards = Shards::new(balanced.is_some(), keep, retain);
    let gate = Gate {
        state: Mutex::new((0, false)),
        changed: Condvar::new(),
        window: 2 * threads + 2,
    };
    let next = AtomicUsize::new(0);
    let mut out = Accumulated::default();
    let mut failure = None;
    // Worker seconds: reading, mapping, adding.
    let mut worker_s = [0.0f64; 4];
    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel::<(usize, Result<Arc<Mapped>, String>)>();
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let tx = tx.clone();
            let (gate, next, shards, work) = (&gate, &next, &shards, &work);
            handles.push(scope.spawn(move || {
                let mut times = [0.0f64; 4];
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let clock = Instant::now();
                    let help = || shards.help(i).then(|| shards.blocks_added() as usize);
                    if i >= n || !gate.enter_helping(i, help) {
                        break;
                    }
                    times[3] += clock.elapsed().as_secs_f64();
                    let (s, b) = work[i];
                    let result = map_block(sources[s].as_ref(), b, asu, Some(cell), keep, balanced)
                        .and_then(|m| {
                            times[0] += m.read_s;
                            times[1] += m.map_s;
                            let clock = Instant::now();
                            let m = Arc::new(m);
                            let added = shards.offer(i as u64, &m)?;
                            times[2] += clock.elapsed().as_secs_f64();
                            gate.combined(added as usize);
                            Ok(m)
                        });
                    if tx.send((i, result)).is_err() {
                        break;
                    }
                }
                times
            }));
        }
        drop(tx);
        // The last crystal of the previous block of the same source.
        let mut last_crystal: Option<(usize, i32)> = None;
        let mut waiting = BTreeMap::new();
        let mut done = 0;
        let mut consume = |i: usize, m: &Mapped| -> Result<(), String> {
            let (s, _) = work[i];
            if let Some((first, last)) = m.block.crystals {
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
            out.counts.add(&m.block.counts);
            if let Some([lo, hi]) = m.range {
                out.observed_d_star_sq = widen(widen(out.observed_d_star_sq, lo), hi);
            }
            if keep {
                let clock = Instant::now();
                // Every shard has added the block once this returns.
                if !gate.wait_combined(i) {
                    return Err("stopped".into());
                }
                let mut next = [0usize; SHARDS];
                out.kept.extend(
                    m.block
                        .observations
                        .iter()
                        .zip(&m.block.origins)
                        .zip(&m.order)
                        .map(|((&observation, &origin), &shard)| {
                            let shard = usize::from(shard);
                            let mut observation = observation;
                            let halves = m.shards[shard].halves.get().expect("added");
                            observation.half = halves[next[shard]];
                            next[shard] += 1;
                            Kept {
                                source: s as u32,
                                origin,
                                observation,
                            }
                        }),
                );
                out.timing.keep_s += clock.elapsed().as_secs_f64();
            }
            if work.get(i + 1).is_none_or(|&(next, _)| next != s) {
                // Every block of the source is in: it can let go of its file.
                sources[s].close();
            }
            Ok(())
        };
        'consume: for (i, result) in rx {
            waiting.insert(i, result);
            while let Some(result) = waiting.remove(&done) {
                if let Err(e) = result.and_then(|m| consume(done, &m)) {
                    failure = Some(e);
                    gate.stop();
                    break 'consume;
                }
                done += 1;
            }
        }
        for h in handles {
            if let Ok(t) = h.join() {
                for (sum, t) in worker_s.iter_mut().zip(t) {
                    *sum += t;
                }
            }
        }
    });
    if let Some(e) = failure {
        return Err(e);
    }
    out.timing.read_s = worker_s[0];
    out.timing.map_s = worker_s[1];
    out.timing.add_s = worker_s[2];
    out.timing.wait_s = worker_s[3];
    let clock = Instant::now();
    let (table, shard_slots, retained) = shards.finish()?;
    out.table = table;
    out.shard_slots = shard_slots;
    out.retained = retained;
    out.timing.finish_s = clock.elapsed().as_secs_f64();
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

/// A pool of `threads` threads for the shards' work.
fn pool(threads: usize) -> Result<rayon::ThreadPool, String> {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads.max(1))
        .build()
        .map_err(|e| format!("starting {threads} threads: {e}"))
}

/// Pass 2: per reflection slot of `table`, Σ|I − ⟨I⟩| about the weighted
/// mean of all its observations, of its Friedel-plus and of its Friedel-minus
/// ones (cctbx's Rmerge numerators, normal and anomalous). From `retained`
/// where pass 1 kept it, otherwise by reading `sources` again; `shard_slots`
/// is pass 1's. Both add each reflection's deviations in input order, so
/// they give identical results, as does any thread count.
pub fn deviations(
    sources: &[Box<dyn Source>],
    asu: &Asu,
    table: &Table,
    shard_slots: &[Vec<u32>],
    retained: Option<&Retained>,
    threads: usize,
) -> Result<Vec<Deviations>, String> {
    if shard_slots.len() != SHARDS {
        return Err(format!(
            "pass 2: {} shards, expected {SHARDS}",
            shard_slots.len()
        ));
    }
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
    // Per shard, per shard slot: the sums.
    let mut sums: Vec<Vec<Deviations>> = shard_slots
        .iter()
        .map(|s| vec![[0.0; 3]; s.len()])
        .collect();
    let add = |sums: &mut [Deviations], map: &[u32], slots: &[u32], intensities: &[f64]| {
        for (&packed, &intensity) in slots.iter().zip(intensities) {
            let slot = (packed >> 1) as usize;
            let minus = (packed & 1) as usize;
            let m = &means[map[slot] as usize];
            let d = &mut sums[slot];
            d[0] += (intensity - m[0]).abs();
            d[1 + minus] += (intensity - m[1 + minus]).abs();
        }
    };
    let pool = pool(threads)?;
    match retained {
        Some(r) => pool.install(|| {
            sums.par_iter_mut().enumerate().for_each(|(s, sums)| {
                add(sums, &shard_slots[s], &r.slots[s], &r.intensities[s]);
            });
        }),
        None => {
            // Each shard's slot of a table slot.
            let mut local = vec![0u32; table.len()];
            for map in shard_slots {
                for (slot, &global) in map.iter().enumerate() {
                    local[global as usize] = slot as u32;
                }
            }
            let work = work(sources);
            in_order(
                work.len(),
                threads,
                |i| {
                    let (s, b) = work[i];
                    let m = map_block(sources[s].as_ref(), b, asu, None, false, None)?;
                    // Each observation's shard slot, by shard.
                    let slots = m
                        .shards
                        .iter()
                        .map(|part| {
                            part.asu
                                .iter()
                                .zip(&part.flags)
                                .map(|(&index, &flags)| {
                                    let global = table.find(index).ok_or_else(|| {
                                        format!(
                                            "{}: reflection {index:?} was not in the first pass",
                                            sources[s].name()
                                        )
                                    })?;
                                    Ok(local[global] << 1 | u32::from(flags & 1))
                                })
                                .collect::<Result<Vec<u32>, String>>()
                        })
                        .collect::<Result<Vec<_>, String>>()?;
                    Ok((m, slots))
                },
                |i, (m, slots)| {
                    pool.install(|| {
                        sums.par_iter_mut().enumerate().for_each(|(s, sums)| {
                            add(sums, &shard_slots[s], &slots[s], &m.shards[s].intensity);
                        });
                    });
                    let (s, _) = work[i];
                    if work.get(i + 1).is_none_or(|&(next, _)| next != s) {
                        sources[s].close();
                    }
                    Ok(())
                },
            )?;
        }
    }
    let mut out = vec![[0.0; 3]; table.len()];
    for (map, sums) in shard_slots.iter().zip(&sums) {
        for (&global, d) in map.iter().zip(sums) {
            out[global as usize] = *d;
        }
    }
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
        let retained = one.retained.as_ref().unwrap();
        assert_eq!(retained.slots.len(), SHARDS);
        // 12 bytes per observation, exactly.
        let bytes = retained.bytes();
        assert_eq!(bytes, 12 * 23_000);
        let want = deviations(
            &sources,
            asu(),
            &one.table,
            &one.shard_slots,
            Some(retained),
            1,
        )
        .unwrap();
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
            assert_eq!(many.retained.as_ref(), Some(retained));
            assert_eq!(many.shard_slots, one.shard_slots);
            let got = deviations(
                &sources,
                asu(),
                &many.table,
                &many.shard_slots,
                many.retained.as_ref(),
                threads,
            );
            assert_eq!(got.unwrap(), want, "retained, {threads} threads");
            let reread =
                deviations(&sources, asu(), &one.table, &one.shard_slots, None, threads).unwrap();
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
                // Bit for bit: observations are added one by one, in input
                // order, whatever the blocks.
                assert_eq!(mine, theirs);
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
