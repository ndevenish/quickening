//! The rotation integration schedule (plan §6.3). One streamed pass
//! measures every reference box and as many other boxes as memory allows,
//! models the reference profiles as references close, and fits each
//! measured reflection once its profile is final. Boxes refused for memory
//! are not measured at all; reflections evicted while waiting for their
//! profile lose their pixels. A second pass measures and fits only those.
//! With room for everything it is a single pass. With room for nothing
//! but references it is the two-pass schedule. Profiles receive the same
//! spots in the same order whatever the mix, so the output is identical.
use super::{Images, RAY_BYTES, Ray, Sink, Started, read_at, stream_sweep, strips};
use quicken_integrate::rotation_box::{BoxGeometry, ScanGeometry};
use quicken_integrate::rotation_ledger::{Hold, Ledger};
use quicken_integrate::rotation_pixels::{Counts, Measurement};
use quicken_integrate::rotation_reference::{
    Fit, FitGrid, Kabsch, POINTS, Profiles, Sampler, Spec, fit_reflection, reference_profile,
};
use quicken_integrate::shoebox::{BackgroundStats, Centroid, Summed};
use quicken_reflection::table::Shoebox;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::{Duration, Instant};

/// DIALS reflection flags set by rotation integration.
pub(super) mod flag {
    pub const PREDICTED: u64 = 1 << 0;
    pub const REFERENCE_SPOT: u64 = 1 << 6;
    pub const DONT_INTEGRATE: u64 = 1 << 7;
    pub const INTEGRATED_SUM: u64 = 1 << 8;
    pub const INTEGRATED_PRF: u64 = 1 << 9;
    pub const OVERLOADED: u64 = 1 << 10;
    pub const FOREGROUND_INCLUDES_BAD_PIXELS: u64 = 1 << 14;
    pub const BACKGROUND_INCLUDES_BAD_PIXELS: u64 = 1 << 15;
    pub const FAILED_DURING_BACKGROUND_MODELLING: u64 = 1 << 18;
    pub const FAILED_DURING_SUMMATION: u64 = 1 << 19;
    pub const FAILED_DURING_PROFILE_FITTING: u64 = 1 << 20;
}

/// DIALS' `filter.min_zeta`: reflections nearer the spindle are not integrated.
pub(super) const MIN_ZETA: f64 = 0.05;

/// Bytes a waiting reflection holds besides its shoebox pixels.
const WAIT_OVERHEAD: usize = size_of::<Pending>();

/// The first pass retains the smaller of the packed shoebox (two f32
/// arrays and a byte mask) and the two transformed f64 grids.
pub(super) fn wait_bytes(voxels: usize) -> usize {
    WAIT_OVERHEAD + voxels.saturating_mul(9).min(FitGrid::BYTES)
}

/// Which boxes the first pass measures besides the references.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Policy {
    /// As many as the memory limit leaves room for.
    Auto,
    /// All of them (reflections are still evicted if memory runs out).
    Single,
    /// None: references only, then a second pass, as DIALS does.
    Two,
    /// References, then complete boxes in detector row order.
    Strips,
}

impl Policy {
    /// Select a full pass whenever it fits. Only explicit auto opts in
    /// to a mixed run, which can cost more than two passes.
    pub(super) fn select(requested: Option<Self>, budget: u64, single: u64) -> Self {
        match requested {
            Some(Self::Strips) => Self::Strips,
            Some(Self::Single) => Self::Single,
            Some(Self::Two) => Self::Two,
            _ if budget >= single => Self::Single,
            Some(Self::Auto) => Self::Auto,
            None => Self::Two,
        }
    }

    pub(super) fn from_env() -> Result<Option<Self>, String> {
        match std::env::var("QUICKEN_ROTATION_SCHEDULE").as_deref() {
            Err(_) => Ok(None),
            Ok("strips") => Ok(Some(Self::Strips)),
            Ok("two") => Ok(Some(Self::Two)),
            Ok("auto") => Ok(Some(Self::Auto)),
            Ok("single") => Ok(Some(Self::Single)),
            Ok(other) => Err(format!(
                "QUICKEN_ROTATION_SCHEDULE={other:?}: expected auto, single, two or strips"
            )),
        }
    }
}

/// Whether DIALS keeps a row in `integrated.refl`.
pub(super) fn integrated(flags: u64) -> bool {
    flags & (flag::INTEGRATED_SUM | flag::INTEGRATED_PRF) != 0
}

/// One predicted reflection, before rows are put in prediction order.
/// Rows that are not [`integrated`] carry DIALS' flags for the report
/// and are dropped from the output.
pub(super) struct Row {
    pub index: u32,
    pub ray: Ray,
    pub geometry: BoxGeometry,
    pub flags: u64,
    pub counts: Counts,
    pub sum: Summed,
    pub background: BackgroundStats,
    pub centroid: Centroid,
    pub fit: Option<Fit>,
}

enum FitInput {
    Pixels(Shoebox),
    Grid(FitGrid),
}

/// A measured reflection whose profile fit may still be to come.
struct Pending {
    index: u32,
    ray: Ray,
    geometry: BoxGeometry,
    inherited: u64,
    counts: Counts,
    sum: Summed,
    background: BackgroundStats,
    centroid: Centroid,
    overloaded: bool,
    background_ok: bool,
    summed: bool,
    /// |zeta| below [`MIN_ZETA`]: DIALS never processes the reflection.
    near_axis: bool,
    /// Measurement refused the box (DIALS `dont_integrate`).
    refused: bool,
    /// Pixels or transformed grids, kept only for a pending fit.
    input: Option<FitInput>,
}

impl Pending {
    fn new(key: &Started, m: Measurement, inherited: u64) -> Self {
        let near_axis = key.geometry.zeta.abs() < MIN_ZETA;
        let dont_integrate = m.dont_integrate || near_axis;
        Self {
            index: key.index,
            ray: key.ray,
            geometry: key.geometry,
            inherited,
            counts: m.counts,
            sum: m.sum,
            background: m.background,
            centroid: m.centroid,
            overloaded: m.overloaded,
            background_ok: m.background_ok,
            summed: m.sum.success && !dont_integrate,
            near_axis,
            refused: m.dont_integrate,
            input: (!dont_integrate).then_some(FitInput::Pixels(m.pixels)),
        }
    }

    /// Bytes held while waiting for a profile.
    fn bytes(&self) -> usize {
        WAIT_OVERHEAD
            + match &self.input {
                Some(FitInput::Pixels(sb)) => sb.data.len() * 9,
                Some(FitInput::Grid(_)) => FitGrid::BYTES,
                None => 0,
            }
    }

    /// Only transform early if the grids fit within the pixel reservation.
    fn prepare(mut self, cx: &Context<'_>) -> Self {
        if let Some(FitInput::Pixels(sb)) = &self.input
            && sb.data.len() >= FitGrid::BYTES.div_ceil(9)
        {
            self.input = FitGrid::transform(&cx.spec, cx.model.panel, &cx.kabsch(&self.ray), sb)
                .map(FitInput::Grid);
        }
        self
    }

    /// The finished reflection with DIALS' flags. Near the spindle DIALS
    /// only marks it `dont_integrate`; otherwise a refused box keeps its
    /// pixel and failure flags as well.
    fn complete(self, fit: Option<Fit>) -> Row {
        let mut flags = flag::PREDICTED | self.inherited;
        if self.near_axis {
            flags |= flag::DONT_INTEGRATE;
        } else {
            flags |= self.flags(fit.is_some());
        }
        Row {
            index: self.index,
            ray: self.ray,
            geometry: self.geometry,
            flags,
            counts: self.counts,
            sum: self.sum,
            background: self.background,
            centroid: self.centroid,
            fit,
        }
    }

    fn flags(&self, fitted: bool) -> u64 {
        let mut flags = if self.refused {
            flag::DONT_INTEGRATE
        } else {
            0
        };
        flags |= if self.summed {
            flag::INTEGRATED_SUM
        } else {
            flag::FAILED_DURING_SUMMATION
        };
        flags |= if fitted {
            flag::INTEGRATED_PRF
        } else {
            flag::FAILED_DURING_PROFILE_FITTING
        };
        if self.overloaded {
            flags |= flag::OVERLOADED;
        }
        if self.counts.invalid_foreground > 0 {
            flags |= flag::FOREGROUND_INCLUDES_BAD_PIXELS;
        }
        if self.counts.invalid_background > 0 {
            flags |= flag::BACKGROUND_INCLUDES_BAD_PIXELS;
        }
        if !self.background_ok {
            flags |= flag::FAILED_DURING_BACKGROUND_MODELLING;
        }
        flags
    }
}

/// One sweep's profile model geometry.
pub(super) struct Context<'a> {
    pub spec: Spec,
    pub model: ScanGeometry<'a>,
    pub sampler: Sampler,
}

type Spot = (Vec<(usize, f64)>, Vec<f64>);

impl Context<'_> {
    fn kabsch(&self, ray: &Ray) -> Kabsch {
        Kabsch::new(self.model.axis, self.model.beam, ray.s1, ray.xyz_mm[2])
    }

    fn fit(&self, p: &Pending, profiles: &Profiles) -> Option<Fit> {
        let sb = match p.input.as_ref()? {
            FitInput::Pixels(sb) => sb,
            FitInput::Grid(grid) => {
                let reference = profiles.data[self.sampler.nearest(p.ray.xyz_px)?].as_deref()?;
                return grid.fit(&self.spec, &self.kabsch(&p.ray), reference);
            }
        };
        fit_reflection(
            &self.spec,
            self.model.panel,
            &self.kabsch(&p.ray),
            &self.sampler,
            profiles,
            p.ray.xyz_px,
            sb,
        )
    }

    /// The transformed reference spot and the profiles it adds to.
    fn spot(&self, key: &Started, m: &Measurement) -> Result<Option<Spot>, String> {
        // DIALS flags these `dont_integrate`, so they never gain
        // `integrated_sum` and fail its modelling check.
        if m.dont_integrate || key.geometry.zeta.abs() < MIN_ZETA {
            return Ok(None);
        }
        let spot = reference_profile(
            &self.spec,
            self.model.panel,
            &self.kabsch(&key.ray),
            key.geometry.partiality,
            m,
        )?;
        spot.map(|spot| {
            let targets = self
                .sampler
                .targets(key.ray.xyz_px)
                .ok_or("reference outside the scan or image")?;
            Ok((targets, spot))
        })
        .transpose()
    }
}

struct Measured {
    pending: Pending,
    spot: Result<Option<Spot>, String>,
}

impl Context<'_> {
    /// A measured box for the first pass: its pending fit and, for a
    /// reference, its modelled spot. A reference that is modelled and
    /// would be transformed early anyway gets both grids from one
    /// transform, which share pixel corners and clipping; the results are
    /// those of [`Context::spot`] and [`Pending::prepare`].
    fn measured(&self, key: &Started, m: Measurement, inherited: u64, reference: bool) -> Measured {
        let shared = reference
            && !m.dont_integrate
            && key.geometry.zeta.abs() >= MIN_ZETA
            && m.pixels.data.len() >= FitGrid::BYTES.div_ceil(9)
            && quicken_integrate::rotation_reference::reference_eligible(
                self.model.panel,
                key.geometry.partiality,
                &m,
            );
        if !shared {
            return Measured {
                spot: if reference {
                    self.spot(key, &m)
                } else {
                    Ok(None)
                },
                pending: Pending::new(key, m, inherited).prepare(self),
            };
        }
        let both = quicken_integrate::rotation_reference::transform_for_reference(
            &self.spec,
            self.model.panel,
            &self.kabsch(&key.ray),
            &m.pixels,
        );
        let mut pending = Pending::new(key, m, inherited);
        let (spot, grid) = match both {
            Ok((model, grid)) => (Ok(Some(model)), Some(grid)),
            Err(e) => (Err(e), None),
        };
        pending.input = grid.map(FitInput::Grid);
        let spot = spot.and_then(|spot| {
            spot.map(|spot| {
                let targets = self
                    .sampler
                    .targets(key.ray.xyz_px)
                    .ok_or("reference outside the scan or image")?;
                Ok((targets, spot))
            })
            .transpose()
        });
        Measured { spot, pending }
    }
}

/// The first pass: references always, other boxes as policy and memory
/// allow, fits as profiles become final.
struct First<'a> {
    cx: &'a Context<'a>,
    ledger: &'a Ledger,
    pool: &'a rayon::ThreadPool,
    reference: &'a [bool],
    profiles: Profiles,
    /// Reference boxes still to close, per profile.
    remaining: Vec<usize>,
    /// The frame by which each profile's last reference box closes.
    due: Vec<i32>,
    is_final: Vec<bool>,
    queues: Vec<Vec<Pending>>,
    ready: Vec<Pending>,
    rows: Vec<Row>,
    /// Rays left for the second pass, deferred or evicted.
    later: Vec<u32>,
    deferred: usize,
    evicted: usize,
    modelled: usize,
    /// This frame's reference spots, added to their profiles in parallel
    /// at the end of the frame, each profile in emission order.
    spots: Vec<Spot>,
    /// Profiles whose last reference box closed this frame.
    closing: Vec<usize>,
    /// Wall time adding spots to profiles and fitting.
    add_time: std::time::Duration,
    fit_time: std::time::Duration,
    fit_busy: std::time::Duration,
}

impl First<'_> {
    /// Add the frame's spots to their profiles, then finalise the profiles
    /// that closed. Each profile takes its spots in emission order, so the
    /// sums are those of adding one spot at a time.
    fn flush_spots(&mut self) -> Result<(), String> {
        if !self.spots.is_empty() {
            let start = std::time::Instant::now();
            let spots = std::mem::take(&mut self.spots);
            self.modelled += spots.len();
            let profiles = &mut self.profiles;
            self.pool.install(|| profiles.add_all(&spots));
            self.add_time += start.elapsed();
        }
        for p in std::mem::take(&mut self.closing) {
            self.finalise(p)?;
        }
        Ok(())
    }

    fn finalise(&mut self, p: usize) -> Result<(), String> {
        self.profiles.finalize_one(p)?;
        self.is_final[p] = true;
        let queue = std::mem::take(&mut self.queues[p]);
        if self.profiles.data[p].is_some() {
            self.ready.extend(queue);
        } else {
            for w in queue {
                self.ledger.release(Hold::Waiting, w.bytes());
                self.rows.push(w.complete(None));
            }
        }
        Ok(())
    }

    /// The non-final profile with waiting reflections that is final last.
    fn latest(&self) -> Option<usize> {
        (0..self.queues.len())
            .filter(|&p| !self.is_final[p] && !self.queues[p].is_empty())
            .max_by_key(|&p| (self.due[p], p))
    }

    fn evict_from(&mut self, p: usize) {
        let w = self.queues[p].pop().expect("non-empty queue");
        self.ledger.release(Hold::Waiting, w.bytes());
        self.later.push(w.index);
        self.evicted += 1;
    }

    /// Charge `bytes` of waiting, evicting reflections whose profiles are
    /// final after `due` if needed.
    fn make_room(&mut self, bytes: usize, due: i32) -> bool {
        loop {
            if self.ledger.try_charge(Hold::Waiting, bytes) {
                return true;
            }
            match self.latest() {
                Some(p) if self.due[p] > due => self.evict_from(p),
                _ => return false,
            }
        }
    }

    fn place(&mut self, w: Pending) {
        let target = w
            .input
            .as_ref()
            .and_then(|_| self.cx.sampler.nearest(w.ray.xyz_px));
        let Some(t) = target else {
            self.rows.push(w.complete(None));
            return;
        };
        if self.is_final[t] && self.profiles.data[t].is_none() {
            self.rows.push(w.complete(None));
            return;
        }
        let due = if self.is_final[t] {
            i32::MIN
        } else {
            self.due[t]
        };
        if !self.make_room(w.bytes(), due) {
            self.later.push(w.index);
            self.evicted += 1;
        } else if self.is_final[t] {
            self.ready.push(w);
        } else {
            self.queues[t].push(w);
        }
    }

    /// Fit every reflection whose profile is final.
    fn fit_ready(&mut self) {
        if self.ready.is_empty() {
            return;
        }
        let start = std::time::Instant::now();
        let ready = std::mem::take(&mut self.ready);
        let (cx, profiles) = (self.cx, &self.profiles);
        let busy = std::sync::atomic::AtomicU64::new(0);
        let done: Vec<_> = self.pool.install(|| {
            ready
                .into_par_iter()
                .map(|w| {
                    let t = std::time::Instant::now();
                    let bytes = w.bytes();
                    let fit = cx.fit(&w, profiles);
                    busy.fetch_add(
                        t.elapsed().as_nanos() as u64,
                        std::sync::atomic::Ordering::Relaxed,
                    );
                    (bytes, w.complete(fit))
                })
                .collect()
        });
        self.fit_busy += std::time::Duration::from_nanos(busy.into_inner());
        for (bytes, row) in done {
            self.ledger.release(Hold::Waiting, bytes);
            self.rows.push(row);
        }
        self.fit_time += start.elapsed();
    }
}

impl Sink<Measured> for First<'_> {
    fn emit(&mut self, key: Started, m: Measured) -> Result<(), String> {
        if let Some(spot) = m.spot? {
            self.spots.push(spot);
        }
        if self.reference[key.index as usize] {
            for p in self
                .cx
                .sampler
                .nearest_n(key.ray.xyz_px)
                .unwrap_or_default()
            {
                self.remaining[p] -= 1;
                if self.remaining[p] == 0 {
                    self.closing.push(p);
                }
            }
        }
        self.place(m.pending);
        Ok(())
    }

    fn reclaim(&mut self, bytes: usize) {
        // Reflections whose profile is final cannot be evicted, but
        // fitting them now frees their bytes.
        if self.ledger.available() < bytes {
            if let Err(e) = self.flush_spots() {
                tracing::warn!("{e}");
            }
            self.fit_ready();
        }
        while self.ledger.available() < bytes {
            match self.latest() {
                Some(p) => self.evict_from(p),
                None => break,
            }
        }
    }

    fn frame_done(&mut self) -> Result<(), String> {
        self.flush_spots()?;
        self.fit_ready();
        Ok(())
    }
}

/// What one sweep's schedule did.
pub(super) struct Outcome {
    pub rows: Vec<Row>,
    pub disk: Option<strips::Results>,
    /// Whether each grid point's profile was created, and its spot count.
    pub profiles: Vec<(bool, usize)>,
    pub modelled: usize,
}

fn summary(profiles: &Profiles) -> Vec<(bool, usize)> {
    profiles
        .data
        .iter()
        .zip(&profiles.count)
        .map(|(d, &n)| (d.is_some(), n))
        .collect()
}

/// Integrate one spooled sweep within `limit` bytes of boxes, waiting
/// reflections and profiles.
#[allow(clippy::too_many_arguments)]
pub(super) fn integrate(
    cx: &Context<'_>,
    spool: &std::fs::File,
    offset: u64,
    count: u64,
    images: &Images<'_>,
    flags: &HashMap<u32, u64>,
    limit: usize,
    pool: &rayon::ThreadPool,
    policy: Policy,
    planned: &[bool],
    strips: Option<&strips::Plan>,
) -> Result<Outcome, String> {
    let clock = Instant::now();
    let n = cx.sampler.len();
    let ledger = Arc::new(Ledger::new(limit));
    let profile_bytes = n * POINTS * size_of::<f64>();
    ledger.charge(Hold::Profiles, profile_bytes)?;

    if let Some(plan) = strips {
        // Reference contributions must reach each profile in the same
        // order as a normal pass. Revisit references in their strip so
        // no measured boxes need to wait for a final profile.
        // A frame's spots are added together, in emission order, as in
        // the single pass (`Profiles::add_all` matches sequential adds).
        struct Model<'a> {
            profiles: Profiles,
            modelled: usize,
            spots: Vec<Spot>,
            pool: &'a rayon::ThreadPool,
        }
        impl Sink<Result<Option<Spot>, String>> for Model<'_> {
            fn emit(
                &mut self,
                _: Started,
                spot: Result<Option<Spot>, String>,
            ) -> Result<(), String> {
                if let Some(spot) = spot? {
                    self.spots.push(spot);
                }
                Ok(())
            }

            fn frame_done(&mut self) -> Result<(), String> {
                if !self.spots.is_empty() {
                    let spots = std::mem::take(&mut self.spots);
                    self.modelled += spots.len();
                    let profiles = &mut self.profiles;
                    self.pool.install(|| profiles.add_all(&spots));
                }
                Ok(())
            }
        }
        let mut model = Model {
            profiles: Profiles::new(n),
            modelled: 0,
            spots: Vec::new(),
            pool,
        };
        let inherited = |i: u32| flags.get(&i).copied().unwrap_or(0);
        stream_sweep(
            cx.model,
            spool,
            offset,
            count,
            images,
            &ledger,
            pool,
            true,
            true,
            |i| inherited(i) & flag::REFERENCE_SPOT != 0,
            |key, m| cx.spot(key, &m),
            &mut model,
        )?;
        model.frame_done()?;
        model.profiles.finalize()?;
        let mut results = strips::Results::new(count)?;
        for pass in 0..plan.passes {
            tracing::info!("  Integrating row strip {} of {}", pass + 1, plan.passes);
            stream_sweep(
                cx.model,
                spool,
                offset,
                count,
                images,
                &ledger,
                pool,
                true,
                plan.passes > 1,
                |i| plan.strip[i as usize] == pass,
                |key, m| {
                    let w = Pending::new(key, m, inherited(key.index));
                    let fit = cx.fit(&w, &model.profiles);
                    w.complete(fit)
                },
                &mut results,
            )?;
        }
        tracing::info!(
            "  Strip peak {} bytes including profiles, {} bytes planned for planes",
            ledger.peak_total(),
            plan.peak
        );
        return Ok(Outcome {
            rows: Vec::new(),
            disk: Some(results),
            profiles: summary(&model.profiles),
            modelled: model.modelled,
        });
    }

    // Which profiles each reference box adds to, and when each profile's
    // last reference box closes: a profile is final once all have closed.
    let mut reference = vec![false; count as usize];
    let mut indices: Vec<u32> = flags
        .iter()
        .filter(|(_, f)| *f & flag::REFERENCE_SPOT != 0)
        .map(|(&i, _)| i)
        .collect();
    indices.sort_unstable();
    let mut remaining = vec![0usize; n];
    let mut due = vec![cx.model.frames[0]; n];
    for &i in &indices {
        reference[i as usize] = true;
        let mut raw = [0u8; RAY_BYTES];
        read_at(spool, &mut raw, offset + u64::from(i) * RAY_BYTES as u64)?;
        let ray = Ray::parse(&raw);
        let closes = cx.model.bounds(ray.s1, ray.xyz_px[2])?.bbox[5];
        for p in cx.sampler.nearest_n(ray.xyz_px).unwrap_or_default() {
            remaining[p] += 1;
            due[p] = due[p].max(closes);
        }
    }
    let inherited = |i: u32| flags.get(&i).copied().unwrap_or(0);

    let planned_indices: Vec<u32> = planned
        .iter()
        .enumerate()
        .filter_map(|(i, &skip)| skip.then_some(i as u32))
        .collect();
    let mut first = First {
        cx,
        ledger: &ledger,
        pool,
        reference: &reference,
        profiles: Profiles::new(n),
        is_final: vec![false; n],
        queues: (0..n).map(|_| Vec::new()).collect(),
        ready: Vec::new(),
        rows: Vec::new(),
        deferred: planned_indices.len(),
        later: planned_indices,
        evicted: 0,
        modelled: 0,
        spots: Vec::new(),
        closing: Vec::new(),
        add_time: Default::default(),
        fit_time: Default::default(),
        fit_busy: Default::default(),
        remaining,
        due,
    };
    for p in 0..n {
        if first.remaining[p] == 0 {
            first.finalise(p)?;
        }
    }
    stream_sweep(
        cx.model,
        spool,
        offset,
        count,
        images,
        &ledger,
        pool,
        false,
        false,
        |i| match policy {
            Policy::Strips => unreachable!(),
            Policy::Two => reference[i as usize],
            Policy::Auto => !planned[i as usize],
            Policy::Single => true,
        },
        |key, m| cx.measured(key, m, inherited(key.index), reference[key.index as usize]),
        &mut first,
    )?;
    first.flush_spots()?;
    for p in 0..n {
        if !first.is_final[p] {
            first.finalise(p)?;
        }
    }
    first.fit_ready();
    let first_pass = clock.elapsed();
    tracing::info!(
        "  First pass: adding spots to profiles {:.1?}, fitting {:.1?} with {:.1} threads busy",
        first.add_time,
        first.fit_time,
        first.fit_busy.as_secs_f64() / first.fit_time.as_secs_f64().max(1e-9)
    );
    let First {
        profiles,
        mut rows,
        mut later,
        mut deferred,
        evicted,
        modelled,
        ..
    } = first;

    if policy == Policy::Two {
        let before = later.len();
        later.extend((0..count as u32).filter(|&i| !reference[i as usize]));
        deferred += later.len() - before;
    }
    let clock = Instant::now();
    if !later.is_empty() {
        later.sort_unstable();
        let mut keep = vec![false; count as usize];
        for &i in &later {
            keep[i as usize] = true;
        }
        stream_sweep(
            cx.model,
            spool,
            offset,
            count,
            images,
            &ledger,
            pool,
            false,
            false,
            |i| keep[i as usize],
            |key, m| {
                let w = Pending::new(key, m, inherited(key.index));
                let fit = cx.fit(&w, &profiles);
                w.complete(fit)
            },
            &mut |_: Started, row: Row| rows.push(row),
        )?;
    }
    let second_pass: Duration = clock.elapsed();
    ledger.release(Hold::Profiles, profile_bytes);
    let gb = |b: usize| b as f64 / 1e9;
    tracing::info!(
        "  Schedule {policy:?}: first pass {first_pass:.1?}, second pass {second_pass:.1?} for {deferred} deferred and {evicted} evicted of {count} boxes"
    );
    tracing::info!(
        "  Peak bytes within the {:.2} GB limit: {:.2} GB in total, open boxes {:.2} GB, waiting {:.2} GB, profiles {:.3} GB",
        gb(limit),
        gb(ledger.peak_total()),
        gb(ledger.peak(Hold::Planes)),
        gb(ledger.peak(Hold::Waiting)),
        gb(ledger.peak(Hold::Profiles)),
    );
    Ok(Outcome {
        rows,
        disk: None,
        profiles: summary(&profiles),
        modelled,
    })
}
