//! Input validation and image-by-image sweep geometry.
use crate::params::integrate::{BackgroundAlgorithm, Params};
use quicken_integrate::memory::Budget;
use rayon::prelude::*;
use std::{
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::Path,
    sync::Arc,
};

#[path = "rotation_decode.rs"]
mod decode;
#[path = "rotation_strips.rs"]
mod strips;

#[path = "rotation_native.rs"]
mod native;
#[path = "rotation_report.rs"]
mod report;
#[path = "rotation_schedule.rs"]
mod schedule;
use dx2rs::image::ImageSource;
use dx2rs::{Beam, Experiment, ExperimentList, Goniometer, Scan};
use quicken_index::linalg::V3;
use quicken_index::{
    crystal::RefinedCrystal,
    detector::Panel,
    linalg::{M3, axis_angle, mat_mul, normalize},
    symmetry::SpaceGroup,
};
use quicken_integrate::rotation::{Boundary, Image, Prediction, detector_limit};
use quicken_integrate::rotation_box::{BoxGeometry, ScanGeometry};
use quicken_integrate::rotation_ledger::Ledger;
use quicken_integrate::rotation_pixels::{Finish, Measurement, Window, plane_bytes};
use quicken_integrate::shoebox::RotationBackground;
use std::time::Instant;

fn matrix(flat: [f64; 9]) -> M3 {
    std::array::from_fn(|i| std::array::from_fn(|j| flat[3 * i + j]))
}

struct Sweep<'a> {
    beam: &'a Beam,
    gonio: &'a Goniometer,
    scan: &'a Scan,
    crystal: RefinedCrystal,
    group: SpaceGroup,
    panel: Panel,
    start: f64,
    width: f64,
    d_min: f64,
}

impl<'a> Sweep<'a> {
    fn read(list: &'a ExperimentList, e: &Experiment) -> Result<Self, String> {
        let scan = list.scan(e).ok_or("missing rotation scan")?;
        let beam = list.beam(e).ok_or("missing beam")?;
        let gonio = list.goniometer(e).ok_or("missing goniometer")?;
        let det = list.detector(e).ok_or("missing detector")?;
        if det.panels.len() != 1 {
            return Err("rotation integration requires one detector panel".into());
        }
        let panel = super::index::detector_geometry(det, beam.s0())?
            .panels
            .remove(0);
        let crystal = &list.crystals[e.crystal.ok_or("missing refined crystal")?];
        let hall = crystal["space_group_hall_symbol"]
            .as_str()
            .ok_or("missing crystal space group")?;
        let group = SpaceGroup::from_name(&format!("hall:{}", hall.trim()))?;
        let crystal = RefinedCrystal::from_json(crystal)?;
        let n = scan.num_images();
        let width = scan.oscillation_width().to_radians();
        if n == 0 || width <= 0. {
            return Err("expected a positive rotation scan".into());
        }
        let start = scan
            .oscillation()
            .and_then(|v| v.first())
            .ok_or("missing scan oscillation")?
            .to_radians();
        for (key, len) in [
            ("A", crystal.a_at_scan_points.len()),
            ("s0", beam.s0_at_scan_points.len()),
            (
                "setting_rotation",
                gonio.setting_rotation_at_scan_points.len(),
            ),
        ] {
            if len != 0 && len != n + 1 {
                return Err(format!(
                    "{key}_at_scan_points has {len} entries for {n} images"
                ));
            }
        }
        let d_min = detector_limit(&panel, beam.s0());
        Ok(Self {
            beam,
            gonio,
            scan,
            crystal,
            group,
            panel,
            start,
            width,
            d_min,
        })
    }

    /// DIALS predicts with varying models only when the crystal or beam
    /// has scan points. Otherwise its static predictor ignores goniometer
    /// scan points, so prediction here repeats the static setting rotation.
    fn varying(&self) -> bool {
        !self.crystal.a_at_scan_points.is_empty() || !self.beam.s0_at_scan_points.is_empty()
    }

    fn box_geometry(
        &self,
        sigma_b: f64,
        sigma_m: f64,
    ) -> quicken_integrate::rotation_box::ScanGeometry<'_> {
        let g = self.gonio;
        quicken_integrate::rotation_box::ScanGeometry {
            panel: &self.panel,
            beam: self.beam.s0(),
            axis: quicken_index::linalg::mat_vec(&matrix(g.setting_rotation), g.rotation_axis),
            frames: [
                self.scan.image_range[0] as i32 - 1,
                self.scan.image_range[1] as i32,
            ],
            oscillation: self.width,
            sigma_b,
            sigma_m,
        }
    }

    /// Geometry for matching references and estimating the profile widths.
    fn reference_geometry(
        &self,
    ) -> Result<quicken_integrate::rotation_profile::Geometry<'_>, String> {
        use quicken_index::linalg::inverse;
        let g = self.gonio;
        Ok(quicken_integrate::rotation_profile::Geometry {
            panel: &self.panel,
            beam: self.beam.s0(),
            axis: normalize(g.rotation_axis),
            setting_inverse: inverse(&matrix(g.setting_rotation))
                .ok_or("invalid setting rotation")?,
            fixed_crystal_inverse: mat_mul(
                &self.crystal.basis.a_inv(),
                &inverse(&matrix(g.fixed_rotation)).ok_or("invalid fixed rotation")?,
            ),
            angle_at_zero: self.start - (self.scan.image_range[0] - 1) as f64 * self.width,
            width: self.width,
            degrees: self.degrees(),
        })
    }

    /// The scan's oscillation range.
    fn degrees(&self) -> f64 {
        self.width.to_degrees() * self.scan.num_images() as f64
    }

    fn frames(&self) -> std::ops::Range<i32> {
        let first = self.scan.image_range[0] as i32 - 1;
        let pad = 1f64.to_radians() / self.width;
        first + (0.5 - pad).floor() as i32
            ..first + self.scan.num_images() as i32 + (0.5 + pad).floor() as i32
    }

    fn image(&self, frame: i32) -> Image<'_> {
        let offset = frame - (self.scan.image_range[0] as i32 - 1);
        let index = offset.clamp(0, self.scan.num_images() as i32 - 1) as usize;
        let phi = self.start + offset as f64 * self.width;
        let g = self.gonio;
        let settings: &[[f64; 9]] = if self.varying() {
            &g.setting_rotation_at_scan_points
        } else {
            &[]
        };
        let boundaries = [0, 1].map(|step| {
            let i = index + step;
            let s0 = self
                .beam
                .s0_at_scan_points
                .get(i)
                .copied()
                .unwrap_or_else(|| self.beam.s0());
            let setting = matrix(settings.get(i).copied().unwrap_or(g.setting_rotation));
            let a = self
                .crystal
                .a_at_scan_points
                .get(i)
                .copied()
                .unwrap_or_else(|| self.crystal.basis.a_matrix());
            let r = axis_angle(normalize(g.rotation_axis), phi + step as f64 * self.width);
            let sr = mat_mul(&setting, &r);
            Boundary {
                a: mat_mul(&mat_mul(&sr, &matrix(g.fixed_rotation)), &a),
                s0,
            }
        });
        Image {
            panel: &self.panel,
            group: &self.group,
            boundaries,
            frame,
            phi: [phi, self.width],
            d_min: self.d_min,
        }
    }
}

// Each ray has four i32s (hkl and entering), then s1, xyzcal.mm and
// xyzcal.px as little-endian triples, as write_ray and Ray::parse agree.
const RAY_BYTES: usize = 4 * 4 + 9 * 8;

fn write_ray(writer: &mut impl Write, row: &Prediction) -> std::io::Result<()> {
    for i in row.hkl.into_iter().chain([i32::from(row.entering)]) {
        writer.write_all(&i.to_le_bytes())?;
    }
    for x in row.s1.into_iter().chain(row.xyz_mm).chain(row.xyz_px) {
        writer.write_all(&x.to_le_bytes())?;
    }
    Ok(())
}

/// The fields of a spooled ray needed after prediction.
#[derive(Debug, Clone, Copy)]
struct Ray {
    hkl: [i32; 3],
    entering: bool,
    s1: V3,
    xyz_mm: V3,
    xyz_px: V3,
}

impl Ray {
    fn parse(ray: &[u8]) -> Self {
        let int = |o: usize| i32::from_le_bytes(ray[o..o + 4].try_into().unwrap());
        let num = |o: usize| f64::from_le_bytes(ray[o..o + 8].try_into().unwrap());
        Self {
            hkl: [int(0), int(4), int(8)],
            entering: int(12) != 0,
            s1: [num(16), num(24), num(32)],
            xyz_mm: [num(40), num(48), num(56)],
            xyz_px: [num(64), num(72), num(80)],
        }
    }
}

fn read_at(file: &std::fs::File, buf: &mut [u8], position: u64) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        file.read_exact_at(buf, position)
            .map_err(|e| format!("reading prediction spool: {e}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (file, buf, position);
        Err("rotation integration currently requires Unix".into())
    }
}

/// Bytes native integration of one sweep holds outside its ledger: the
/// input reserve, row tables, decoded frames and one measurement batch's
/// scratch.
fn native_outside(
    model: quicken_integrate::rotation_box::ScanGeometry<'_>,
    count: u64,
    reserve: u64,
) -> [(&'static str, u64); 4] {
    let [w, h] = model.panel.image_size.map(|n| n as u64);
    [
        ("input", reserve),
        // Rows, then the output columns built from them (about 410
        // bytes a row), allowed for every ray.
        (
            "tables",
            count.saturating_mul((size_of::<schedule::Row>() + 512) as u64),
        ),
        ("frames", w.saturating_mul(h).saturating_mul(48)),
        (
            "scratch",
            2 * quicken_integrate::rotation_pixels::MEASURE_BYTES as u64,
        ),
    ]
}

/// What native integration of one sweep needs, in bytes: outside the
/// ledger, and in it for two passes (every box open at once, plus the
/// profiles) or for a single pass throughout (an upper bound).
#[derive(Debug)]
struct Need {
    outside: u64,
    two_pass: u64,
    single_pass: u64,
    policy: schedule::Policy,
    deferred: Vec<bool>,
    strips: Option<strips::Plan>,
}

/// Replay a sweep once the Gaussian widths are known and return the peak
/// plane bytes its open boxes hold if all are open. Only the frame events
/// and a bounded batch of rays are resident, even for long sweeps.
fn estimate_sweep(
    model: quicken_integrate::rotation_box::ScanGeometry<'_>,
    reader: &mut impl Read,
    count: u64,
    pool: &rayon::ThreadPool,
) -> Result<u64, String> {
    let [first, end] = model.frames;
    let mut plane_events = vec![0i128; (end - first) as usize + 1];
    let mut buf = vec![0u8; RAY_BYTES * 8192];
    let mut left = count;
    while left > 0 {
        let n = left.min(8192) as usize;
        let data = &mut buf[..n * RAY_BYTES];
        reader
            .read_exact(data)
            .map_err(|e| format!("reading prediction spool: {e}"))?;
        let boxes = pool.install(|| {
            data.par_chunks_exact(RAY_BYTES)
                .map(|ray| {
                    let ray = Ray::parse(ray);
                    model.bounds(ray.s1, ray.xyz_px[2]).map(|b| b.bbox)
                })
                .collect::<Vec<_>>()
        });
        for bbox in boxes {
            let bbox = bbox?;
            let [.., z, z1] = bbox;
            let planes = i128::try_from(plane_bytes(bbox)?).unwrap_or(i128::MAX);
            plane_events[(z - first) as usize] += planes;
            plane_events[(z1 - first) as usize] -= planes;
        }
        left -= n as u64;
    }
    let mut live = 0i128;
    let mut planes = 0;
    for delta in plane_events {
        live += delta;
        planes = planes.max(live);
    }
    debug_assert_eq!(live, 0);
    let planes = u64::try_from(planes).map_err(|_| "rotation box memory exceeds address space")?;
    tracing::info!("  Open boxes peak at {planes} plane bytes");
    Ok(planes)
}

/// One optional box, in frame offsets relative to the sweep start.
#[derive(Clone, Copy)]
struct Candidate {
    index: u32,
    close: usize,
    due: usize,
    planes: usize,
}

impl Candidate {
    /// Charge the open volume until close, then the smaller fit input
    /// until its reference is ready. Reverse these deltas to defer it.
    fn charge(self, events: &mut [i128], start: usize, sign: i128) {
        let planes = self.planes as i128;
        let wait = schedule::wait_bytes(self.planes / 5) as i128;
        events[start] += sign * planes;
        events[self.close] += sign * (wait - planes);
        events[self.due] -= sign * wait;
    }
}

/// Keep whole frames out of pass two. Start with every candidate deferred.
/// For each frame, try admitting all remaining candidates touching it at
/// once. A successful group is permanent. A failed group can shrink when
/// some boxes close, so reconsider the survivors on the next frame.
fn protect_frames(events: &[i128], openings: &mut [Vec<Candidate>], budget: i128) {
    let mut load = events.to_vec();
    for (start, boxes) in openings.iter().enumerate() {
        for b in boxes {
            b.charge(&mut load, start, -1);
        }
    }
    for i in 1..load.len() {
        load[i] += load[i - 1];
    }
    let mut delta = vec![0; events.len()];
    let mut active: Vec<(usize, Candidate)> = Vec::new();
    let mut begin = 0;
    for frame in 0..openings.len() {
        active.retain(|(_, b)| b.close > frame);
        active.extend(openings[frame].iter().map(|&b| (frame, b)));
        let Some(&(first, _)) = active.first() else {
            begin = frame + 1;
            continue;
        };
        let mut end = frame;
        for &(start, b) in &active {
            b.charge(&mut delta, start, 1);
            end = end.max(b.due);
        }
        // Scan only the affected part of the sweep.
        let mut sum = 0;
        let mut fits = true;
        for i in first..end {
            sum += delta[i];
            delta[i] = sum;
            fits &= load[i] + sum <= budget;
        }
        if fits {
            for i in first..end {
                load[i] += delta[i];
            }
            for group in &mut openings[begin..=frame] {
                group.retain(|b| b.close <= frame);
            }
            begin = frame + 1;
            active.clear();
        }
        delta[first..=end].fill(0);
    }
}

/// Remove optional boxes from the replay until its peaks fit. Prefer
/// neighbouring opening frames so the next pass can skip whole ranges.
/// Within a frame take the longest waits first. The ledger remains the
/// authority if mandatory boxes or transient fit batches exhaust space.
fn plan_deferred(
    mut events: Vec<i128>,
    mut openings: Vec<Vec<Candidate>>,
    budget: i128,
    count: usize,
) -> Vec<bool> {
    protect_frames(&events, &mut openings, budget);
    let mut deferred = vec![false; count];
    let mut active = Vec::new();
    let mut live = 0;
    for frame in 0..openings.len() {
        live += events[frame];
        if !openings[frame].is_empty() {
            openings[frame].sort_unstable_by_key(|b| (b.due - b.close, b.index));
            active.push(frame);
        }
        while live > budget {
            let Some(&start) = active.last() else { break };
            let Some(b) = openings[start].pop() else {
                active.pop();
                continue;
            };
            if frame >= b.due {
                continue;
            }
            deferred[b.index as usize] = true;
            let wait = schedule::wait_bytes(b.planes / 5) as i128;
            if frame < b.close {
                live -= b.planes as i128;
                events[b.close] += b.planes as i128 - wait;
            } else {
                live -= wait;
            }
            events[b.due] += wait;
        }
    }
    deferred
}

/// The most bytes native integration's ledger would hold if every box
/// were measured in the first pass: open planes, reflections waiting for
/// their profile, and the profiles. An upper bound, since reflections
/// excluded by the valid-foreground rule do not wait. The sweep's rays
/// start at `start` in `reader`, which is left after the last.
#[allow(clippy::too_many_arguments)]
fn single_pass_peak(
    model: quicken_integrate::rotation_box::ScanGeometry<'_>,
    reader: &mut (impl Read + Seek),
    start: u64,
    count: u64,
    references: &[(u64, u64)],
    sampler: &quicken_integrate::rotation_reference::Sampler,
    pool: &rayon::ThreadPool,
    mixed_budget: Option<u64>,
) -> Result<(u64, Vec<bool>), String> {
    let [first, end] = model.frames;
    u32::try_from(count).map_err(|_| format!("{count} rays exceed one rotation sweep's index"))?;
    let frames = (end - first) as usize;
    // A profile is final once the last reference box adding to it closes.
    let mut due = vec![first; sampler.len()];
    let mut wanted: Vec<u64> = references
        .iter()
        .filter(|(_, f)| f & schedule::flag::REFERENCE_SPOT != 0)
        .map(|&(i, _)| i)
        .collect();
    wanted.sort_unstable();
    let mut refs = vec![0u8; RAY_BYTES * 8192];
    // Read the spool in order and bound the reference rays of each batch
    // in parallel. A profile's due frame is a maximum, so order is free.
    let mut next = 0;
    let mut done = 0u64;
    reader
        .seek(SeekFrom::Start(start))
        .map_err(|e| e.to_string())?;
    while next < wanted.len() {
        let n = (count - done).min(8192) as usize;
        if n == 0 {
            return Err("reference index beyond the prediction spool".into());
        }
        let data = &mut refs[..n * RAY_BYTES];
        reader
            .read_exact(data)
            .map_err(|e| format!("reading prediction spool: {e}"))?;
        let end = next + wanted[next..].partition_point(|&i| i < done + n as u64);
        let batch = &wanted[next..end];
        let closes = pool.install(|| {
            batch
                .par_iter()
                .map(|&i| {
                    let o = (i - done) as usize * RAY_BYTES;
                    let ray = Ray::parse(&data[o..o + RAY_BYTES]);
                    let closes = model.bounds(ray.s1, ray.xyz_px[2])?.bbox[5];
                    Ok::<_, String>((ray.xyz_px, closes))
                })
                .collect::<Result<Vec<_>, _>>()
        })?;
        for (xyz, closes) in closes {
            for p in sampler.nearest_n(xyz).unwrap_or_default() {
                due[p] = due[p].max(closes);
            }
        }
        next = end;
        done += n as u64;
    }
    // What the replay needs of each ray, found in parallel: its frames,
    // plane bytes, and the profile it waits for if it fits at all.
    struct Replayed {
        z: i32,
        z1: i32,
        planes: usize,
        wait: Option<usize>,
    }
    const BATCH: usize = 1 << 16;
    let mut buf = vec![0u8; RAY_BYTES * BATCH];
    let mut replayed: Vec<Result<Replayed, String>> = Vec::with_capacity(BATCH);
    // Read every ray in batches, in sweep order.
    let mut replay = |f: &mut dyn FnMut(Replayed)| -> Result<(), String> {
        reader
            .seek(SeekFrom::Start(start))
            .map_err(|e| e.to_string())?;
        let mut done = 0u64;
        while done < count {
            let n = (count - done).min(BATCH as u64) as usize;
            let data = &mut buf[..n * RAY_BYTES];
            reader
                .read_exact(data)
                .map_err(|e| format!("reading prediction spool: {e}"))?;
            pool.install(|| {
                data.par_chunks_exact(RAY_BYTES)
                    .map(|ray| {
                        let ray = Ray::parse(ray);
                        let geometry = model.bounds(ray.s1, ray.xyz_px[2])?;
                        let [_, _, _, _, z, z1] = geometry.bbox;
                        let planes = plane_bytes(geometry.bbox)?;
                        let wait = (geometry.zeta.abs() >= schedule::MIN_ZETA)
                            .then(|| sampler.nearest(ray.xyz_px))
                            .flatten();
                        Ok(Replayed {
                            z,
                            z1,
                            planes,
                            wait,
                        })
                    })
                    .collect_into_vec(&mut replayed)
            });
            for r in replayed.drain(..) {
                f(r?);
            }
            done += n as u64;
        }
        Ok(())
    };
    let mut events = vec![0i128; frames + 1];
    let mut candidates = mixed_budget.map(|_| vec![Vec::new(); frames]);
    let mut mandatory = Vec::new();
    if candidates.is_some() {
        mandatory.resize(count as usize, false);
        for &(i, flags) in references {
            if flags & schedule::flag::REFERENCE_SPOT != 0 {
                mandatory[i as usize] = true;
            }
        }
    }
    let mut index = 0usize;
    replay(&mut |r| {
        let i = index;
        index += 1;
        let Replayed {
            z,
            z1,
            planes,
            wait,
        } = r;
        events[(z - first) as usize] += planes as i128;
        events[(z1 - first) as usize] -= planes as i128;
        if let Some(p) = wait
            && due[p] > z1
        {
            // Long boxes would make the second pass decode frames far
            // outside the selected range. Prefer boxes waiting at least
            // as long as they take to collect.
            if let Some(groups) = &mut candidates
                && !mandatory[i]
                && due[p] - z1 >= z1 - z
            {
                groups[(z - first) as usize].push(Candidate {
                    index: i as u32,
                    close: (z1 - first) as usize,
                    due: (due[p] - first) as usize,
                    planes,
                });
            }
            let bytes = schedule::wait_bytes(planes / 5) as i128;
            events[(z1 - first) as usize] += bytes;
            events[(due[p] - first) as usize] -= bytes;
        }
    })?;
    let (mut live, mut peak) = (0i128, 0i128);
    for delta in &events {
        live += delta;
        peak = peak.max(live);
    }
    let profiles = sampler.len() * quicken_integrate::rotation_reference::POINTS * size_of::<f64>();
    let bound = u64::try_from(peak + profiles as i128)
        .map_err(|_| "rotation memory exceeds address space".to_string())?;
    let deferred = match (mixed_budget, candidates) {
        (Some(limit), Some(groups)) if limit < bound => plan_deferred(
            events,
            groups,
            i128::from(limit) - profiles as i128,
            count as usize,
        ),
        _ => Vec::new(),
    };
    Ok((bound, deferred))
}

/// Decoding and pixel conversion for one sweep's imageset.
struct Images<'a> {
    source: &'a dyn ImageSource,
    mask: Option<&'a [bool]>,
    trusted: [f64; 2],
    correction: (f64, f64),
    size: (usize, usize),
    /// Scan frame of the imageset's first image.
    first: i32,
    background: RotationBackground,
}

impl Images<'_> {
    fn finish(&self) -> Finish {
        Finish {
            trusted_max: self.trusted[1],
            background: self.background,
        }
    }
}

/// DIALS' `Auto` background choice over every experiment's detector.
fn background_algorithm(list: &ExperimentList) -> RotationBackground {
    RotationBackground::auto(
        list.experiments
            .iter()
            .filter_map(|e| list.detector(e))
            .flat_map(|d| d.panels.iter().map(|p| (p.gain, p.kind.as_str()))),
    )
}

/// A box opened from a spooled ray, keyed by the ray's index in the spool.
#[derive(Debug, Clone, Copy)]
struct Started {
    index: u32,
    ray: Ray,
    geometry: BoxGeometry,
}

/// What a streamed pass does with each measured box, and how it shares the
/// memory budget with the open boxes. A plain closure only takes results.
trait Sink<R> {
    /// Take one measured box, in a thread-independent order.
    fn emit(&mut self, key: Started, result: R) -> Result<(), String>;
    /// Try to leave at least `bytes` of the shared budget available, for a
    /// box about to open.
    fn reclaim(&mut self, _bytes: usize) {}
    /// After each decoded frame's completed boxes have been emitted.
    fn frame_done(&mut self) -> Result<(), String> {
        Ok(())
    }
}

impl<R, F: FnMut(Started, R)> Sink<R> for F {
    fn emit(&mut self, key: Started, result: R) -> Result<(), String> {
        self(key, result);
        Ok(())
    }
}

/// Measure the spooled rays of a sweep by summation in one frame-ordered
/// pass, apply `work` to each measurement in parallel and pass the results
/// to `sink` in a thread-independent order. Open boxes charge `budget`.
/// Only rays for which `keep` holds are opened. Rays are spooled by predicted
/// frame, but a box may open long before that frame (near the spindle it
/// spans the scan), so rays are first bucketed by opening frame. Each box
/// then rereads its ray from the spool when its first frame arrives.
/// `strip` bounds measurement batches and keeps emission synchronous;
/// `narrow` says the open rows cluster in part of the detector, so routing
/// destination rows to the bitshuffle blocks they need beats a dense decode
/// at higher row counts.
#[allow(clippy::too_many_arguments)]
fn stream_sweep<R: Send>(
    model: ScanGeometry<'_>,
    spool: &std::fs::File,
    offset: u64,
    count: u64,
    images: &Images<'_>,
    ledger: &Arc<Ledger>,
    pool: &rayon::ThreadPool,
    strip: bool,
    narrow: bool,
    keep: impl Fn(u32) -> bool + Sync,
    work: impl Fn(&Started, Measurement) -> R + Sync,
    sink: &mut (impl Sink<R> + Send),
) -> Result<(), String> {
    let [first, end] = model.frames;
    if u32::try_from(count).is_err() {
        return Err(format!("{count} rays exceed one rotation sweep's index"));
    }
    let frames = (end - first) as usize;
    let mut opening = Vec::with_capacity(count as usize);
    // Difference array for the number of open shoebox rows. Decide
    // whether to decode ahead before the next window has been opened.
    let mut rows = vec![0_i64; frames + 1];
    const BATCH: usize = 1 << 16;
    let mut buf = vec![0u8; RAY_BYTES * BATCH];
    let mut batch = Vec::with_capacity(BATCH);
    let mut done = 0u64;
    while done < count {
        let n = (count - done).min(BATCH as u64) as usize;
        let data = &mut buf[..n * RAY_BYTES];
        read_at(spool, data, offset + done * RAY_BYTES as u64)?;
        pool.install(|| {
            data.par_chunks_exact(RAY_BYTES)
                .enumerate()
                .map(|(i, ray)| {
                    if !keep(done as u32 + i as u32) {
                        return Ok(None);
                    }
                    let ray = Ray::parse(ray);
                    model.bounds(ray.s1, ray.xyz_px[2]).map(|b| Some(b.bbox))
                })
                .collect_into_vec(&mut batch)
        });
        for bbox in batch.drain(..) {
            if let Some(bbox) = bbox? {
                let z = bbox[4];
                let height = i64::from(bbox[3]) - i64::from(bbox[2]);
                rows[(z - first) as usize] += height;
                rows[(bbox[5] - first) as usize] -= height;
                opening.push(Some(z));
            } else {
                opening.push(None);
            }
        }
        done += n as u64;
    }
    // Counting sort keeps spool order within each opening frame.
    let mut starts = vec![0usize; frames + 1];
    for &z in opening.iter().flatten() {
        starts[(z - first) as usize + 1] += 1;
    }
    for i in 0..frames {
        starts[i + 1] += starts[i];
        rows[i + 1] += rows[i];
    }
    let mut order = vec![0u32; starts[frames]];
    let mut next = starts.clone();
    for (i, &z) in opening.iter().enumerate() {
        if let Some(z) = z {
            let slot = &mut next[(z - first) as usize];
            order[*slot] = i as u32;
            *slot += 1;
        }
    }
    drop(opening);
    let open = |frame: i32| {
        let k = (frame - first) as usize;
        order[starts[k]..starts[k + 1]]
            .par_iter()
            .map(|&index| {
                let mut raw = [0u8; RAY_BYTES];
                read_at(
                    spool,
                    &mut raw,
                    offset + u64::from(index) * RAY_BYTES as u64,
                )?;
                let ray = Ray::parse(&raw);
                let geometry = model.bounds(ray.s1, ray.xyz_px[2])?;
                let plane = model.mask_plane(ray.s1, geometry.bbox)?;
                let key = Started {
                    index,
                    ray,
                    geometry,
                };
                Ok::<_, String>((key, plane))
            })
            .collect::<Result<Vec<_>, _>>()
    };
    // Split each frame's decode across the pool: the reference pass decodes
    // every frame but measures few boxes, so one-thread decodes would bound it.
    let parts = pool.current_num_threads();
    let mut decoded_frames = 0;
    let decode = |frame: i32, input: &mut decode::Input| {
        input
            .read(
                images,
                frame,
                rows[(frame - first) as usize] as usize,
                parts,
                narrow,
            )
            .map_err(|e| format!("decoding frame {frame}: {e}"))
    };
    #[derive(Default)]
    struct Timing {
        frames: std::time::Duration,
        frame_done: std::time::Duration,
        serial_decode: std::time::Duration,
        ahead: std::time::Duration,
        open: std::time::Duration,
    }
    let mut timing = Timing::default();
    let mut window = Window::new(ledger.clone());
    if strip {
        window = window.with_batch_limit(strips::BATCH);
    }
    let mut opened = pool.install(|| open(first))?;
    let mut buf = decode::Input::default();
    let mut spare = decode::Input::default();
    let mut ready = false;
    let mut open_until = first;
    // Outside strip mode, emit a frame's measured boxes and run the sink's
    // per-frame work while the next frame is copied and measured. Emission
    // order and the sink's calls are unchanged, one frame later. The
    // results keep their plane bytes charged until they are emitted.
    let pipelined = !strip;
    let mut pending: Vec<(Started, R, usize)> = Vec::new();
    let deliver = |pending: Vec<(Started, R, usize)>,
                   sink: &mut (dyn Sink<R> + Send),
                   timing: &mut std::time::Duration|
     -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        let start = Instant::now();
        for (key, r, bytes) in pending {
            ledger.release(quicken_integrate::rotation_ledger::Hold::Planes, bytes);
            sink.emit(key, r)?;
        }
        let done = sink.frame_done();
        *timing += start.elapsed();
        done
    };
    for frame in first..end {
        // Free the last frame's results before evicting anything for room.
        let wanted: usize = opened
            .iter()
            .map(|(key, _)| plane_bytes(key.geometry.bbox).unwrap_or(0))
            .sum();
        if ledger.available() < wanted {
            deliver(std::mem::take(&mut pending), sink, &mut timing.frame_done)?;
        }
        for (key, plane) in opened.drain(..) {
            let bytes = plane_bytes(key.geometry.bbox)?;
            if ledger.available() < bytes {
                sink.reclaim(bytes);
            }
            open_until = open_until.max(key.geometry.bbox[5]);
            window.start_owned(key, key.geometry.bbox, plane)?;
        }
        // Do not speculatively decode the first empty frame after a
        // deferred range. Every box in the opening order is admitted.
        let next = (frame - first) as usize + 1;
        let ahead = next < frames && (open_until > frame + 1 || starts[next] != starts[next + 1]);
        if window.is_empty() {
            ready = false;
            if ahead {
                opened = pool.install(|| open(frame + 1))?;
            }
            continue;
        }
        decoded_frames += 1;
        if !ready {
            let start = Instant::now();
            decode(frame, &mut buf)?;
            timing.serial_decode += start.elapsed();
        }
        let start = Instant::now();
        let decode_ahead = |spare: &mut decode::Input| {
            ahead.then(|| {
                let start = Instant::now();
                let boxes = open(frame + 1)?;
                let opened = start.elapsed();
                decode(frame + 1, spare)?;
                Ok::<_, String>((boxes, start.elapsed(), opened))
            })
        };
        if pipelined {
            let last = std::mem::take(&mut pending);
            let frame_done = &mut timing.frame_done;
            let (measured, (delivered, next)) = pool.install(|| {
                rayon::join(
                    || {
                        window.measure_frame(
                            frame,
                            |active| {
                                buf.copy(images, frame, active)
                                    .map_err(|e| format!("copying frame {frame}: {e}"))
                            },
                            images.finish(),
                            &work,
                        )
                    },
                    || {
                        rayon::join(
                            || deliver(last, sink, frame_done),
                            || decode_ahead(&mut spare),
                        )
                    },
                )
            });
            timing.frames += start.elapsed();
            delivered?;
            pending = measured?;
            ready = next.is_some();
            if let Some(next) = next {
                let (boxes, ahead, open_time) = next?;
                opened = boxes;
                timing.ahead += ahead;
                timing.open += open_time;
                std::mem::swap(&mut buf, &mut spare);
            }
            continue;
        }
        let (pushed, next) = pool.install(|| {
            rayon::join(
                // The sink's per-frame work (fits whose profiles became
                // final) overlaps the next frame's decode, like `work`.
                || {
                    window
                        .push_with(
                            frame,
                            |active| {
                                buf.copy(images, frame, active)
                                    .map_err(|e| format!("copying frame {frame}: {e}"))
                            },
                            images.finish(),
                            &work,
                            |key, r| sink.emit(key, r),
                        )
                        .and_then(|()| {
                            let start = Instant::now();
                            let done = sink.frame_done();
                            timing.frame_done += start.elapsed();
                            done
                        })
                },
                || decode_ahead(&mut spare),
            )
        });
        timing.frames += start.elapsed();
        pushed?;
        ready = next.is_some();
        if let Some(next) = next {
            let (boxes, ahead, open_time) = next?;
            opened = boxes;
            timing.ahead += ahead;
            timing.open += open_time;
            std::mem::swap(&mut buf, &mut spare);
        }
    }
    deliver(pending, sink, &mut timing.frame_done)?;
    tracing::info!("  Decoded {decoded_frames} of {frames} frames");
    let w = window.timing;
    let secs = |d: std::time::Duration| d.as_secs_f64();
    tracing::info!(
        "  Pass wall time: frames {:.1}s (copy {:.1}s, measure {:.1}s with {:.1} threads busy, emit {:.1}s, fits {:.1}s); \
         serial decode {:.1}s; opening ({:.1}s) and decoding ahead {:.1}s alongside",
        secs(timing.frames),
        secs(w.copy),
        secs(w.measure),
        secs(w.measure_busy) / secs(w.measure).max(1e-9),
        secs(w.emit),
        secs(timing.frame_done),
        secs(timing.serial_decode),
        secs(timing.open),
        secs(timing.ahead),
    );
    if !window.is_empty() {
        return Err("rotation boxes remained open after the last frame".into());
    }
    Ok(())
}

/// Strip passes free boxes on whichever worker finishes them, and glibc
/// keeps the freed pages in each worker's arena. On full 9XYK the live heap
/// stayed near the 0.4 GB of planned planes while the arenas grew to 3 GB.
/// A trim takes a few milliseconds, so a background thread hands free pages
/// back every 200 ms for as long as the guard lives.
pub(super) struct Trimmer {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl Trimmer {
    pub(super) fn start() -> Self {
        use std::sync::atomic::Ordering;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new()
            .name("quicken-trim".into())
            .spawn(move || {
                while !flag.load(Ordering::Relaxed) {
                    release_free_memory();
                    std::thread::park_timeout(std::time::Duration::from_millis(200));
                }
            })
            .ok();
        Self { stop, thread }
    }
}

impl Drop for Trimmer {
    fn drop(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::Relaxed);
        if let Some(t) = self.thread.take() {
            t.thread().unpark();
            let _ = t.join();
        }
    }
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn release_free_memory() {
    unsafe extern "C" {
        fn malloc_trim(pad: usize) -> std::ffi::c_int;
    }
    // SAFETY: malloc_trim only returns unused heap pages to the kernel.
    unsafe {
        malloc_trim(0);
    }
}

#[cfg(not(all(target_os = "linux", target_env = "gnu")))]
fn release_free_memory() {}

fn temporary_file(kind: &str) -> Result<std::fs::File, String> {
    let path = std::env::temp_dir().join(format!("quicken-{kind}-{}", dx2rs::identifier::new()));
    let file = std::fs::OpenOptions::new()
        .create_new(true)
        .write(true)
        .read(true)
        .open(&path)
        .map_err(|e| e.to_string())?;
    std::fs::remove_file(path).map_err(|e| e.to_string())?;
    Ok(file)
}

/// Spool fixed-width rays in frame order. Only the current batch of frames is
/// resident. The file is unlinked immediately.
fn spool(
    sweeps: &[Sweep<'_>],
    threads: usize,
    table: &quicken_reflection::table::ReflectionTable,
    boxes: &mut quicken_reflection::refl::ShoeboxReader,
    reserve: u64,
    limit: u64,
) -> Result<(std::fs::File, Vec<u64>, Vec<Need>), String> {
    let file = temporary_file("rays")?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .map_err(|e| e.to_string())?;
    let mut counts = Vec::new();
    let mut needs = Vec::new();
    let mut output = 0u64;
    for (id, sweep) in sweeps.iter().enumerate() {
        use quicken_integrate::rotation_profile::References;
        let start = writer.stream_position().map_err(|e| e.to_string())?;
        let mut reference = References::new(table, id as i32)?;
        let mut count = 0u64;
        let frames = sweep.frames();
        // Workers predict, match against the references and serialise each
        // frame; this thread records matches in prediction order and writes.
        let batch_frames = threads.saturating_mul(4).max(1);
        for first in frames.clone().step_by(batch_frames) {
            let end = frames.end.min(first.saturating_add(batch_frames as i32));
            let shared = &reference;
            let batch = pool.install(|| {
                (first..end)
                    .into_par_iter()
                    .map(|frame| {
                        let rows = sweep.image(frame).predict()?;
                        let mut bytes = Vec::with_capacity(rows.len() * RAY_BYTES);
                        let mut near = Vec::new();
                        for (i, row) in rows.iter().enumerate() {
                            if let Some(n) = shared.nearest(row) {
                                near.push((i as u64, n, *row));
                            }
                            write_ray(&mut bytes, row).map_err(|e| e.to_string())?;
                        }
                        Ok::<_, String>((rows.len() as u64, bytes, near))
                    })
                    .collect::<Vec<_>>()
            });
            for frame in batch {
                let (rows, bytes, near) = frame?;
                for (i, n, row) in near {
                    reference.record(n, count + i, row);
                }
                writer.write_all(&bytes).map_err(|e| e.to_string())?;
                count += rows;
            }
        }
        let geometry = sweep.reference_geometry()?;
        let model = pool.install(|| reference.estimate(&geometry, boxes))?;
        tracing::info!(
            "Sweep {id}: {count} predictions, sigma_b {:.9}°, sigma_m {:.9}°",
            model.sigma_b.to_degrees(),
            model.sigma_m.to_degrees()
        );
        writer
            .seek(SeekFrom::Start(start))
            .map_err(|e| e.to_string())?;
        let geometry = sweep.box_geometry(model.sigma_b, model.sigma_m);
        let planes = estimate_sweep(geometry, writer.get_mut(), count, &pool)?;
        // Use the whole-sweep estimates for the fast schedules. Below
        // their floor, replay the spool to bound individual row strips.
        let estimate = {
            let sampler = quicken_integrate::rotation_reference::Sampler::new(
                sweep.panel.image_size,
                geometry.frames,
                sweep.degrees(),
            )?;
            let profiles = (sampler.len()
                * quicken_integrate::rotation_reference::POINTS
                * size_of::<f64>()) as u64;
            let mut parts = native_outside(geometry, count, reserve).to_vec();
            // The ledger counts live buffers. Leave room for freed
            // allocations retained in worker arenas between fit batches.
            parts.push(("allocator", planes.div_ceil(4)));
            let mut outside = parts.iter().map(|(_, b)| b).sum::<u64>() + output;
            let budget = limit.saturating_sub(outside);
            let requested = schedule::Policy::from_env()?;
            let use_strips = requested == Some(schedule::Policy::Strips)
                || (budget < planes + profiles
                    && matches!(requested, None | Some(schedule::Policy::Auto)));
            let (single_pass, deferred, policy, strips) = if use_strips {
                u32::try_from(count)
                    .map_err(|_| format!("{count} rays exceed one rotation sweep's index"))?;
                // Two raw and decoded frames, detector mask and block routing.
                // Results go to disk. Keep only indices and one output batch.
                let [w, h] = geometry.panel.image_size;
                parts = vec![
                    ("input", reserve),
                    ("indices", count * strips::INDEX_BYTES),
                    (
                        "frames",
                        (w as u64).saturating_mul(h as u64).saturating_mul(16),
                    ),
                ];
                let fixed = parts.iter().map(|(_, v)| v).sum::<u64>() + output;
                let (plan, scratch) = strips::plan(
                    geometry,
                    writer.get_mut(),
                    start,
                    count,
                    &model.flags,
                    &pool,
                    limit.saturating_sub(fixed),
                    profiles,
                )
                .map_err(|e| {
                    format!("rotation sweep {id}: {e}, fixed storage {fixed} bytes, limit {limit}")
                })?;
                parts.push(("scratch", scratch));
                parts.push(("allocator", plan.peak.div_ceil(4)));
                outside = fixed + scratch + plan.peak.div_ceil(4);
                (0, Vec::new(), schedule::Policy::Strips, Some(plan))
            } else {
                let (single, deferred) = single_pass_peak(
                    geometry,
                    writer.get_mut(),
                    start,
                    count,
                    &model.flags,
                    &sampler,
                    &pool,
                    (requested == Some(schedule::Policy::Auto)).then_some(budget),
                )?;
                (
                    single,
                    deferred,
                    schedule::Policy::select(requested, budget, single),
                    None,
                )
            };
            let need = Need {
                outside,
                two_pass: planes + profiles,
                single_pass,
                policy,
                deferred,
                strips,
            };
            log_need(id, &parts, output, &need, limit)?;
            let required = need.outside
                + need
                    .strips
                    .as_ref()
                    .map_or(need.two_pass, |p| p.peak + profiles)
                - output;
            needs.push(need);
            required
        };
        // Strip output stays on disk; the summary report keeps its pairs.
        let per_ray = if needs.last().is_some_and(|n| n.strips.is_some()) {
            4 + report::BYTES_PER_ROW
        } else {
            512
        };
        output = output.saturating_add(count.saturating_mul(per_ray));
        // Reading exactly count records leaves the cursor at the append point.
        // Profile parameters and sparse reference flags follow each ray array.
        for bytes in [
            model.sigma_b.to_le_bytes(),
            model.sigma_m.to_le_bytes(),
            (model.flags.len() as u64).to_le_bytes(),
            estimate.to_le_bytes(),
        ] {
            writer.write_all(&bytes).map_err(|e| e.to_string())?;
        }
        for (index, flags) in model.flags {
            writer
                .write_all(&index.to_le_bytes())
                .map_err(|e| e.to_string())?;
            writer
                .write_all(&flags.to_le_bytes())
                .map_err(|e| e.to_string())?;
        }
        counts.push(count);
    }
    writer.rewind().map_err(|e| e.to_string())?;
    Ok((
        writer.into_inner().map_err(|e| e.to_string())?,
        counts,
        needs,
    ))
}

/// Log a native sweep's memory needs, the limits at which the schedule
/// changes and the one chosen. Enforce the floor for explicit policies.
fn log_need(
    id: usize,
    parts: &[(&str, u64)],
    output: u64,
    need: &Need,
    limit: u64,
) -> Result<(), String> {
    let gb = |b: u64| format!("{:.2} GB", b as f64 / 1e9);
    let parts: Vec<_> = parts
        .iter()
        .chain([("earlier sweeps' rows", output)].iter())
        .map(|(name, b)| format!("{name} {}", gb(*b)))
        .collect();
    let (two, single) = (
        need.outside + need.two_pass,
        need.outside + need.single_pass,
    );
    tracing::info!(
        "  Sweep {id} memory: {} outside the schedule ({})",
        gb(need.outside),
        parts.join(", ")
    );
    if let Some(plan) = &need.strips {
        tracing::info!(
            "  Sweep {id}: reference pass then {} row strip(s), peak open planes {}, limit {}",
            plan.passes,
            gb(plan.peak),
            gb(limit)
        );
        return Ok(());
    }
    tracing::info!(
        "  Sweep {id} schedule thresholds: from {} two passes fit (auto can mix passes); from {} everything runs in a single pass (upper bound)",
        gb(two),
        gb(single.max(two))
    );
    if limit < two {
        return Err(format!(
            "rotation sweep {id} needs at least {two} bytes ({}) for two passes, memory limit {limit} bytes",
            gb(two)
        ));
    }
    let chosen = match need.policy {
        schedule::Policy::Strips => unreachable!(),
        schedule::Policy::Two => "two passes",
        schedule::Policy::Single => "a single pass, evicting reflections if memory runs out",
        schedule::Policy::Auto => "a first pass as memory allows, then a second pass for the rest",
    };
    tracing::info!("  Sweep {id}: limit {} gives {chosen}", gb(limit));
    Ok(())
}

pub(super) fn run(
    params: &Params,
    list: &ExperimentList,
    refl: &Path,
    nproc: Option<usize>,
) -> Result<(), String> {
    if !matches!(params.algorithm.as_str(), "auto" | "3d")
        || !matches!(
            params.integration.background.algorithm,
            BackgroundAlgorithm::Auto | BackgroundAlgorithm::Glm
        )
        || params.prediction.d_min.is_some()
        || params.prediction.d_max.is_some()
    {
        return Err(
            "rotation integration supports only 3d, gaussian_rs, GLM and default prediction limits"
                .into(),
        );
    }
    let defaults = crate::params::integrate::MASTER
        .resolve(&[], &[])
        .map_err(|e| e.0)?;
    let default = Params::from_value(&defaults.value).map_err(|e| e.0)?;
    if params.profile != default.profile || params.output != default.output {
        return Err("rotation integration does not accept stills profile or batch settings".into());
    }
    let mut budget = Budget::detect(params.memory_limit.as_deref())?;
    #[cfg(target_os = "linux")]
    if let Some(existing) = rustix::process::getrlimit(rustix::process::Resource::As).current {
        budget
            .limits
            .push(("inherited address-space limit".into(), existing));
    }
    let limit = budget
        .available()
        .ok_or("cannot determine available memory, set QUICKEN_MEMORY_LIMIT")?;
    tracing::info!("Rotation memory preflight (bytes)");
    for (source, bytes) in &budget.limits {
        let binding = if *bytes == limit { " (binding)" } else { "" };
        tracing::info!("  {source}: {bytes}{binding}");
    }
    tracing::info!(
        "  Effective ceiling: {limit} bytes ({:.2} GiB)",
        limit as f64 / 1073741824.
    );
    let requested = nproc
        .or(match params.nproc {
            Some(phil_rs::Auto::Value(n)) => Some(n),
            _ => None,
        })
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    // Shoebox pixels are decoded a window at a time while the profile is
    // estimated, so the input costs its rows, not its pixels.
    let mut boxes =
        quicken_reflection::refl::ShoeboxReader::open(refl).map_err(|e| e.to_string())?;
    let rows = boxes.len() as u64;
    const WORKER: u64 = 16 << 20;
    // The process holds 0.12-0.21 GB before reading the table (1VQR, 8BXT,
    // 9XYK and 9S04, 2026-12-19, RSS sampled every 50 ms). Per row while
    // reading: the decoded columns and their raw bytes, the shoebox bounds,
    // the reference entry and its measured samples.
    const BASE: u64 = 256 << 20;
    const COLUMN_BYTES: u64 = 57;
    let per_row = 2 * COLUMN_BYTES
        + quicken_reflection::refl::ShoeboxReader::ROW_BYTES
        + quicken_integrate::rotation_profile::References::BYTES_PER_SPOT
        + 160;
    let floor = BASE
        .saturating_add(rows.saturating_mul(per_row))
        .saturating_add(quicken_reflection::refl::ShoeboxReader::WINDOW_BYTES);
    // The table and the shoebox reader are dropped before integration.
    let retained = BASE;
    tracing::info!(
        "  Input reserve: {floor} bytes while reading (256 MiB + {rows} rows × {per_row} + a 64 MiB shoebox window), {retained} during integration"
    );
    let minimum = floor.saturating_add(WORKER);
    if limit < minimum {
        return Err(format!(
            "rotation needs at least {minimum} bytes including one prediction worker, memory limit {limit} bytes"
        ));
    }
    let threads = requested.max(1).min(((limit - floor) / WORKER) as usize);
    let decision = if threads < requested {
        "reduced to fit the memory ceiling"
    } else {
        "requested count fits"
    };
    tracing::info!(
        "  Prediction: {threads} of {requested} workers, 16 MiB reserved per worker ({decision})"
    );
    tracing::info!("  Integration: checking all sweep estimates before decoding images.");
    let mut seen = std::collections::HashSet::new();
    let mut sweeps = Vec::new();
    let mut identifiers = std::collections::HashSet::new();
    for e in &list.experiments {
        if e.identifier.is_empty() || !identifiers.insert(&e.identifier) {
            return Err(
                "rotation integration needs distinct, nonempty experiment identifiers".into(),
            );
        }
        if !seen.insert(e.imageset.ok_or("missing imageset")?) {
            return Err("rotation integration requires one crystal per imageset".into());
        }
        sweeps.push(Sweep::read(list, e)?);
    }
    if sweeps.len() > 1 {
        tracing::info!(
            "  Preflight will spool {} sweep tables to disk so only one is resident at a time",
            sweeps.len()
        );
    }
    let tables = quicken_reflection::refl::read_columns(refl, |name| {
        matches!(
            name,
            "miller_index" | "flags" | "id" | "panel" | "entering" | "xyzcal.px"
        )
    })
    .map_err(|e| e.to_string())?;
    let [table] = tables.as_slice() else {
        return Err("expected one reflection table".into());
    };
    for (i, e) in list.experiments.iter().enumerate() {
        if let Some(id) = table.identifiers.get(&(i as u64))
            && id != &e.identifier
        {
            return Err(format!("experiment identifier mismatch for sweep {i}"));
        }
    }
    if table.nrows() != boxes.len() {
        return Err("shoebox column length differs from the table".into());
    }
    let (file, counts, needs) = spool(&sweeps, threads, table, &mut boxes, retained, limit)?;
    drop(tables);
    drop(boxes);
    tracing::info!("  Integration: native on {threads} workers");
    native::run(list, &sweeps, &file, &counts, &needs, threads, limit)
}

#[cfg(test)]
mod tests {
    use super::*;
    use quicken_reflection::{refl, table::Column};

    #[test]
    fn static_prediction_ignores_goniometer_scan_points() {
        // DIALS predicts statically unless the crystal or beam varies,
        // without the goniometer's scan points. A varying crystal uses them.
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../dx2rs/tests/data/thaumatin_rotation.expt"
        );
        let mut list = dx2rs::serialize::read(Path::new(path)).unwrap();
        list.crystals = vec![serde_json::json!({
            "real_space_a": [58.4, 0.3, 0.1],
            "real_space_b": [-0.2, 58.5, 0.4],
            "real_space_c": [0.5, -0.1, 151.2],
            "space_group_hall_symbol": " P 1",
        })];
        list.experiments[0].crystal = Some(0);
        let predict = |list: &ExperimentList| {
            let sweep = Sweep::read(list, &list.experiments[0]).unwrap();
            let first = sweep.frames().start + 5;
            sweep.image(first).predict().unwrap()
        };
        let reference = predict(&list);
        assert!(!reference.is_empty());
        let e = &list.experiments[0];
        let n = list.scan(e).unwrap().num_images();
        let g = e.goniometer.unwrap();
        let tilt = |i: usize| {
            let m = axis_angle([1., 0., 0.], 1e-3 * (i + 1) as f64);
            std::array::from_fn(|k| m[k / 3][k % 3])
        };
        list.goniometers[g].setting_rotation_at_scan_points = (0..=n).map(tilt).collect();
        let same = predict(&list);
        assert_eq!(same.len(), reference.len());
        for (a, b) in same.iter().zip(&reference) {
            assert_eq!((a.hkl, a.xyz_px), (b.hkl, b.xyz_px));
        }
        let a = RefinedCrystal::from_json(&list.crystals[0])
            .unwrap()
            .basis
            .a_matrix();
        list.crystals[0]["A_at_scan_points"] =
            serde_json::json!(vec![a.as_flattened().to_vec(); n + 1]);
        let moved = predict(&list);
        assert!(
            moved.len() != reference.len()
                || moved
                    .iter()
                    .zip(&reference)
                    .any(|(a, b)| a.xyz_px != b.xyz_px)
        );
    }

    #[test]
    fn default_skips_mixed_and_explicit_policies_win() {
        use schedule::Policy::{self, Auto, Single, Two};
        assert_eq!(Policy::select(None, 100, 100), Single);
        assert_eq!(Policy::select(None, 99, 100), Two);
        assert_eq!(Policy::select(Some(Auto), 99, 100), Auto);
        assert_eq!(Policy::select(Some(Auto), 100, 100), Single);
        assert_eq!(Policy::select(Some(Two), 101, 100), Two);
        assert_eq!(Policy::select(Some(Single), 99, 100), Single);
    }

    #[test]
    fn defer_longer_wait_and_cancel_its_future_charges() {
        let planes = 5000;
        let wait = schedule::wait_bytes(planes / 5) as i128;
        let mut groups = vec![Vec::new(); 5];
        for (index, due) in [(0, 5), (1, 3)] {
            groups[0].push(Candidate {
                index,
                close: 1,
                due,
                planes,
            });
        }
        let events = vec![10000, 2 * wait - 10000, 0, -wait, 0, -wait];
        assert_eq!(
            plan_deferred(events.clone(), groups.clone(), 2 * wait, 3),
            [false; 3]
        );
        // The deficit appears only after both boxes close.
        assert_eq!(
            plan_deferred(events, groups, 10000, 3),
            [true, false, false]
        );
    }

    #[test]
    fn reconsider_a_frame_after_a_short_box_closes() {
        // Both boxes open together. Only the longer box touches the next
        // frame, so admitting it saves a decode even though it waits longer.
        let mut groups = vec![Vec::new(); 6];
        let mut events = vec![0; 7];
        for (index, close, due) in [(0, 1, 3), (1, 2, 6)] {
            let b = Candidate {
                index,
                close,
                due,
                planes: 30_000,
            };
            b.charge(&mut events, 0, 1);
            groups[0].push(b);
        }
        assert_eq!(plan_deferred(events, groups, 30_000, 2), [true, false]);
    }

    #[test]
    fn planned_intervals_fit_the_replayed_limit() {
        // Check the resulting live counts independently of the planner's
        // event updates, including a nonzero mandatory charge throughout.
        let mut groups = vec![Vec::new(); 48];
        let mut events = vec![0; 49];
        events[0] = 2000;
        events[48] = -2000;
        for i in 0..300 {
            let start = i * 13 % 32;
            let close = start + 1 + i % 5;
            let b = Candidate {
                index: i as u32,
                close,
                due: close + 5 + i % 7,
                planes: 5 * (200 + i * 41 % 9000),
            };
            groups[start].push(b);
            b.charge(&mut events, start, 1);
        }
        for limit in [2000, 50_000, 300_000, 1_000_000] {
            let skipped = plan_deferred(events.clone(), groups.clone(), limit, 300);
            let mut live = vec![2000_i128; 48];
            for (start, boxes) in groups.iter().enumerate() {
                for b in boxes {
                    if skipped[b.index as usize] {
                        continue;
                    }
                    for v in &mut live[start..b.close] {
                        *v += b.planes as i128;
                    }
                    for v in &mut live[b.close..b.due] {
                        *v += schedule::wait_bytes(b.planes / 5) as i128;
                    }
                }
            }
            assert!(live.into_iter().all(|v| v <= limit));
        }
    }

    #[test]
    fn deferring_open_planes_removes_the_later_wait() {
        let planes = 30000;
        let wait = schedule::wait_bytes(planes / 5) as i128;
        let mut groups = vec![Vec::new(); 4];
        groups[0].push(Candidate {
            index: 0,
            close: 1,
            due: 4,
            planes,
        });
        groups[1].push(Candidate {
            index: 1,
            close: 2,
            due: 4,
            planes,
        });
        let events = vec![30000, wait, wait - 30000, 0, -2 * wait];
        // A mandatory charge on the first frame forces the first box out.
        let mut with_reference = events;
        with_reference[0] += 1000;
        with_reference[1] -= 1000;
        assert_eq!(
            plan_deferred(with_reference, groups, 30000, 2),
            [true, false]
        );
    }

    #[test]
    #[ignore = "requires tools/rotation/capture.py outputs"]
    fn prediction_fixture() {
        let dir = std::path::PathBuf::from(std::env::var_os("ROTATION_FIXTURE").unwrap());
        let list = dx2rs::serialize::read(&dir.join("refined.expt")).unwrap();
        let sweep = Sweep::read(&list, &list.experiments[0]).unwrap();
        let tables = refl::read_columns(&dir.join("predictions.refl"), |k| {
            matches!(k, "miller_index" | "xyzcal.px" | "entering")
        })
        .unwrap();
        let table = &tables[0];
        let Some(Column::MillerIndex(hkl)) = table.get("miller_index") else {
            panic!()
        };
        let Some(Column::Vec3Double(xyz)) = table.get("xyzcal.px") else {
            panic!()
        };
        let Some(Column::Bool(enter)) = table.get("entering") else {
            panic!()
        };
        let mut expected = std::collections::HashMap::new();
        for i in 0..hkl.len() {
            assert!(
                expected
                    .insert((xyz[i][2].floor() as i32, hkl[i], enter[i]), xyz[i])
                    .is_none()
            );
        }
        // Static models go through the varying predictor's linear
        // interpolation (a chord), not DIALS' exact rotation (§8). The chord
        // moves rays near a panel edge across it, and shifts phi most where
        // the rotation axis lies in the diffraction plane, where DIALS does
        // not integrate (|zeta| < 0.05). Varying models must match exactly.
        let exact = sweep.varying();
        let geometry = sweep.box_geometry(0., 0.);
        let s0 = normalize(sweep.beam.s0());
        let size = sweep.panel.image_size.map(|n| n as f64);
        let mut extra = 0;
        let mut max = 0f64;
        let mut worst = None;
        for frame in sweep.frames() {
            for pred in sweep.image(frame).predict().unwrap() {
                let Some(point) = expected.remove(&(frame, pred.hkl, pred.entering)) else {
                    let [x, y, _] = pred.xyz_px;
                    let edge = x.min(y).min(size[0] - x).min(size[1] - y);
                    if exact || edge > 2. {
                        eprintln!("extra {frame} {pred:?}");
                        extra += 1;
                    }
                    continue;
                };
                let zeta = quicken_index::linalg::dot(
                    normalize(geometry.axis),
                    quicken_index::linalg::cross(normalize(pred.s1), s0),
                );
                if !exact && zeta.abs() < 0.05 {
                    continue;
                }
                for (a, b) in pred.xyz_px.into_iter().zip(point) {
                    if (a - b).abs() > max {
                        max = (a - b).abs();
                        worst = Some((pred, point));
                    }
                }
            }
        }
        for (key, point) in expected.iter().take(20) {
            eprintln!("missing {key:?} {point:?}");
        }
        eprintln!(
            "d_min {}, missing {}, extra {extra}, max error {max} at {worst:?}",
            sweep.d_min,
            expected.len()
        );
        let tolerance = if exact { 1e-6 } else { 1e-2 };
        assert!(expected.is_empty() && extra == 0 && max < tolerance);
    }

    #[test]
    #[ignore = "requires tools/rotation/capture.py outputs"]
    fn box_fixture() {
        let dir = std::path::PathBuf::from(std::env::var_os("ROTATION_FIXTURE").unwrap());
        let list = dx2rs::serialize::read(&dir.join("integrated.expt")).unwrap();
        let sweep = Sweep::read(&list, &list.experiments[0]).unwrap();
        let profile = &list.profiles[0];
        let width = |k: &str| profile[k].as_f64().unwrap().to_radians();
        let model = sweep.box_geometry(width("sigma_b"), width("sigma_m"));
        let mut checks = 0;
        let mut pixels = 0;
        let mut differences = 0;
        for path in std::fs::read_dir(&dir).unwrap() {
            let path = path.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            if name != "unfiltered.refl"
                && !(name.starts_with("sample-") && name.ends_with(".refl"))
            {
                continue;
            }
            let tables = refl::read_columns(&path, |k| {
                matches!(
                    k,
                    "s1" | "xyzcal.px" | "bbox" | "partiality" | "zeta" | "shoebox"
                )
            })
            .unwrap();
            let t = &tables[0];
            let Some(Column::Vec3Double(s1)) = t.get("s1") else {
                panic!()
            };
            let Some(Column::Vec3Double(px)) = t.get("xyzcal.px") else {
                panic!()
            };
            let Some(Column::Int6(bbox)) = t.get("bbox") else {
                panic!()
            };
            let Some(Column::Double(partiality)) = t.get("partiality") else {
                panic!()
            };
            let Some(Column::Double(zeta)) = t.get("zeta") else {
                panic!()
            };
            for i in 0..s1.len() {
                let b = model.bounds(s1[i], px[i][2]).unwrap();
                assert_eq!(b.bbox, bbox[i], "{name} row {i}");
                assert!((b.zeta - zeta[i]).abs() < 1e-12);
                assert!(
                    (b.partiality - partiality[i]).abs() < 1e-10,
                    "{name} {i} {} vs {}",
                    b.partiality,
                    partiality[i]
                );
                if let Some(Column::Shoebox(boxes)) = t.get("shoebox") {
                    let plane = model.mask_plane(s1[i], bbox[i]).unwrap();
                    for (&code, &expected) in plane.iter().cycle().zip(&boxes[i].mask) {
                        differences += usize::from(code != expected & 6);
                        pixels += 1;
                    }
                } else {
                    checks += 1;
                }
            }
        }
        eprintln!("{checks} boxes, {differences} mismatched pixels of {pixels}");
        assert!(checks > 0 && pixels > 0 && differences * 10000 <= pixels);
    }

    #[test]
    fn preflight_handles_batches_and_nonzero_scan_starts() {
        let panel = Panel::new(
            [-50., 50., -100.],
            [1., 0., 0.],
            [0., -1., 0.],
            [1.; 2],
            [100; 2],
            None,
        )
        .unwrap();
        let model = quicken_integrate::rotation_box::ScanGeometry {
            panel: &panel,
            beam: [0., 0., -1.],
            axis: [0., 1., 0.],
            frames: [20, 30],
            oscillation: 0.01,
            sigma_b: 0.005,
            sigma_m: 0.005,
        };
        let mut bytes = Vec::new();
        let s1 = [0.1, 0., -1.];
        for z in [21.5f64, 27.5] {
            let mut row = vec![0u8; 16];
            for field in s1.into_iter().chain([0., 0., 0., 0., 0., z]) {
                row.extend(field.to_le_bytes());
            }
            bytes.extend(row.repeat(4097));
        }
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap();
        let bbox = model.bounds(s1, 21.5).unwrap().bbox;
        let planes = estimate_sweep(model, &mut &bytes[..], 8194, &pool).unwrap();
        assert_eq!(planes, 4097 * plane_bytes(bbox).unwrap() as u64);
        // Only two overlapping boxes fit. The second frame range can
        // reuse the same budget. Three mandatory references cannot.
        let pair = 2 * plane_bytes(bbox).unwrap() as u64;
        let available = 2 * strips::BATCH as u64 + pair + pair.div_ceil(4);
        let plan = |refs: &[(u64, u64)]| {
            strips::plan(
                model,
                &mut std::io::Cursor::new(&bytes),
                0,
                8194,
                refs,
                &pool,
                available,
                0,
            )
        };
        let (p, _) = plan(&[]).unwrap();
        assert_eq!(p.peak, pair);
        assert_eq!(p.strip.len(), 8194);
        assert_eq!(&p.strip[..4], &[0, 0, 1, 1]);
        let flag = schedule::flag::REFERENCE_SPOT;
        assert!(
            plan(&[(0, flag), (1, flag), (2, flag)])
                .unwrap_err()
                .contains("reference planes")
        );
        assert!(estimate_sweep(model, &mut &bytes[..87], 1, &pool).is_err());
    }
    /// The arrays of an uncompressed `np.savez` file, as (descr, shape,
    /// little-endian bytes). numpy writes zip64 local headers.
    fn read_npz(path: &Path) -> std::collections::HashMap<String, (String, Vec<usize>, Vec<u8>)> {
        let bytes = std::fs::read(path).unwrap();
        let u16_at = |o: usize| u16::from_le_bytes(bytes[o..o + 2].try_into().unwrap()) as usize;
        let u32_at = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        let mut arrays = std::collections::HashMap::new();
        let mut at = 0;
        while u32_at(at) == 0x0403_4b50 {
            assert_eq!(u16_at(at + 6) & 8, 0, "data descriptors are not supported");
            assert_eq!(u16_at(at + 8), 0, "only stored entries are supported");
            let mut size = u32_at(at + 18);
            let (name_len, extra_len) = (u16_at(at + 26), u16_at(at + 28));
            let name = std::str::from_utf8(&bytes[at + 30..at + 30 + name_len]).unwrap();
            let extra = at + 30 + name_len;
            if size == u32::MAX as usize {
                let mut e = extra;
                while e < extra + extra_len {
                    if u16_at(e) == 1 {
                        // Original then compressed size; equal when stored.
                        size =
                            u64::from_le_bytes(bytes[e + 4..e + 12].try_into().unwrap()) as usize;
                    }
                    e += 4 + u16_at(e + 2);
                }
            }
            let data = &bytes[extra + extra_len..extra + extra_len + size];
            assert_eq!(&data[..6], b"\x93NUMPY");
            let (header_len, start) = if data[6] == 1 {
                (u16::from_le_bytes([data[8], data[9]]) as usize, 10)
            } else {
                (
                    u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize,
                    12,
                )
            };
            let header = std::str::from_utf8(&data[start..start + header_len]).unwrap();
            let field = |key: &str| {
                let rest = &header[header.find(key).unwrap() + key.len()..];
                rest.trim_start_matches([':', ' ']).to_owned()
            };
            let descr = field("'descr'");
            let descr = descr.split('\'').nth(1).unwrap().to_owned();
            assert!(field("'fortran_order'").starts_with("False"));
            let shape = field("'shape'");
            let shape: Vec<usize> = shape[1..shape.find(')').unwrap()]
                .split(',')
                .filter(|s| !s.trim().is_empty())
                .map(|s| s.trim().parse().unwrap())
                .collect();
            let name = name.trim_end_matches(".npy").to_owned();
            arrays.insert(name, (descr, shape, data[start + header_len..].to_vec()));
            at = extra + extra_len + size;
        }
        arrays
    }

    /// The packet 7a bar: the same profiles created as DIALS, each
    /// correlating above 0.999 with DIALS' profile.
    fn compare_profiles(npz: &Path, profiles: &quicken_integrate::rotation_reference::Profiles) {
        let arrays = read_npz(npz);
        let (mut worst, mut max_diff) = (1f64, 0f64);
        for (i, native) in profiles.data.iter().enumerate() {
            let (descr, _, bytes) = &arrays[&format!("count_{i}")];
            assert_eq!(descr, "<i8");
            let count = i64::from_le_bytes(bytes[..8].try_into().unwrap());
            let dials = arrays
                .get(&format!("profile_{i}"))
                .map(|(descr, shape, bytes)| {
                    assert_eq!(
                        (descr.as_str(), shape.as_slice()),
                        ("<f8", &[11, 11, 11][..])
                    );
                    bytes
                        .as_chunks::<8>()
                        .0
                        .iter()
                        .map(|&b| f64::from_le_bytes(b))
                        .collect::<Vec<_>>()
                });
            let correlation = match (native, &dials) {
                (Some(a), Some(b)) => {
                    for (x, y) in a.iter().zip(b) {
                        max_diff = max_diff.max((x - y).abs());
                    }
                    let n = a.len() as f64;
                    let (ma, mb) = (a.iter().sum::<f64>() / n, b.iter().sum::<f64>() / n);
                    let cov: f64 = a.iter().zip(b).map(|(x, y)| (x - ma) * (y - mb)).sum();
                    let va: f64 = a.iter().map(|x| (x - ma).powi(2)).sum();
                    let vb: f64 = b.iter().map(|y| (y - mb).powi(2)).sum();
                    cov / (va * vb).sqrt()
                }
                (None, None) => f64::NAN,
                _ => panic!("profile {i} created on one side only"),
            };
            eprintln!(
                "profile {i}: {} native vs {count} DIALS spots, correlation {correlation:.9}",
                profiles.count[i]
            );
            if correlation.is_finite() {
                worst = worst.min(correlation);
            }
        }
        eprintln!("worst correlation {worst}, max point difference {max_diff:e}");
        assert!(worst > 0.999, "worst profile correlation {worst}");
    }

    /// Stream the whole fixture natively and compare every row DIALS
    /// integrated. DIALS' widths isolate this from profile estimation.
    #[test]
    #[ignore = "requires tools/rotation/capture.py outputs and detector images"]
    fn stream_fixture() {
        use dx2rs::image::Source;
        use quicken_reflection::table::flags::INTEGRATED_SUM;
        let dir = std::path::PathBuf::from(std::env::var_os("ROTATION_FIXTURE").unwrap());
        let list = dx2rs::serialize::read(&dir.join("integrated.expt")).unwrap();
        let exp = &list.experiments[0];
        let sweep = Sweep::read(&list, exp).unwrap();
        let panel = &list.detector(exp).unwrap().panels[0];
        let (src, mask) = Source::open(&list, exp.imageset.unwrap()).unwrap();
        let src = src.boxed();
        let mask = panel.static_mask(mask).unwrap();
        let width = |k: &str| list.profiles[0][k].as_f64().unwrap().to_radians();
        let model = sweep.box_geometry(width("sigma_b"), width("sigma_m"));
        let path = std::env::temp_dir().join(format!("quicken-test-{}", std::process::id()));
        let mut spool = std::fs::OpenOptions::new()
            .create_new(true)
            .read(true)
            .write(true)
            .open(&path)
            .unwrap();
        std::fs::remove_file(path).unwrap();
        // Native reference matching, as in spool(). The full-sweep runs
        // keep refined.refl one level up.
        let input = [dir.join("refined.refl"), dir.join("../refined.refl")]
            .into_iter()
            .find(|p| p.exists())
            .unwrap();
        let mut boxes = refl::ShoeboxReader::open(&input).unwrap();
        let input = refl::read_columns(&input, |name| {
            matches!(
                name,
                "miller_index" | "flags" | "id" | "panel" | "entering" | "xyzcal.px"
            )
        })
        .unwrap();
        let mut references =
            quicken_integrate::rotation_profile::References::new(&input[0], 0).unwrap();
        let mut count = 0u64;
        {
            let mut writer = BufWriter::new(&mut spool);
            for frame in sweep.frames() {
                for row in sweep.image(frame).predict().unwrap() {
                    references.observe(count, row);
                    write_ray(&mut writer, &row).unwrap();
                    count += 1;
                }
            }
            writer.flush().unwrap();
        }
        let estimated = references
            .estimate(&sweep.reference_geometry().unwrap(), &mut boxes)
            .unwrap();
        let reference: std::collections::HashSet<u32> = estimated
            .flags
            .iter()
            .filter(|(_, f)| f & (1 << 6) != 0)
            .map(|&(i, _)| i as u32)
            .collect();
        use quicken_integrate::rotation_reference::{Kabsch, Profiles, Sampler, Spec};
        let spec = Spec {
            sigma_b: model.sigma_b,
            sigma_m: model.sigma_m,
            n_sigma: 4.5,
            first_frame: model.frames[0],
            first_angle: sweep.start,
            oscillation: sweep.width,
        };
        let sampler = Sampler::new(panel.image_size, model.frames, sweep.degrees()).unwrap();
        let mut profiles = Profiles::new(sampler.len());
        let mut modelled = 0;
        let [w, h] = panel.image_size;
        let images = Images {
            source: src.as_ref(),
            mask: mask.as_deref(),
            trusted: panel.trusted_range,
            correction: panel.pixel_correction(),
            size: (w, h),
            first: model.frames[0],
            background: background_algorithm(&list),
        };
        let pool = rayon::ThreadPoolBuilder::new().build().unwrap();
        // Everything except the pixels themselves, keyed as DIALS' rows are.
        struct Native {
            key: Started,
            counts: quicken_integrate::rotation_pixels::Counts,
            sum: quicken_integrate::shoebox::Summed,
            centroid: V3,
            dont_integrate: bool,
            mean: f64,
        }
        type Spot = (Vec<(usize, f64)>, Vec<f64>);
        // Padding frames can predict one reflection twice into one edge box.
        let mut native = std::collections::HashMap::<_, Vec<Native>>::new();
        let mut seen = vec![false; count as usize];
        let kabsch = |ray: &Ray| Kabsch::new(model.axis, model.beam, ray.s1, ray.xyz_mm[2]);
        let clock = std::time::Instant::now();
        // Pass 1 measures every box and models the references (mode B).
        let ledger = Arc::new(Ledger::new(usize::MAX));
        stream_sweep(
            model,
            &spool,
            0,
            count,
            &images,
            &ledger,
            &pool,
            false,
            false,
            |_| true,
            |key, m| {
                let spot = reference.contains(&key.index).then(|| {
                    quicken_integrate::rotation_reference::reference_profile(
                        &spec,
                        &sweep.panel,
                        &kabsch(&key.ray),
                        key.geometry.partiality,
                        &m,
                    )
                    .unwrap()
                    .map(|spot| (sampler.targets(key.ray.xyz_px).unwrap(), spot))
                });
                let row = Native {
                    key: *key,
                    counts: m.counts,
                    sum: m.sum,
                    centroid: m.centroid.px,
                    dont_integrate: m.dont_integrate,
                    mean: m.background.mean,
                };
                (row, spot.flatten())
            },
            &mut |key: Started, (row, spot): (Native, Option<Spot>)| {
                if let Some((targets, spot)) = spot {
                    profiles.add(&targets, &spot);
                    modelled += 1;
                }
                assert!(!std::mem::replace(&mut seen[key.index as usize], true));
                let k = (key.ray.hkl, key.ray.entering, key.geometry.bbox);
                native.entry(k).or_default().push(row);
            },
        )
        .unwrap();
        let peak = ledger.peak(quicken_integrate::rotation_ledger::Hold::Planes);
        let elapsed = clock.elapsed();
        assert!(seen.into_iter().all(|x| x), "every ray is measured once");
        profiles.finalize().unwrap();
        let created = profiles.data.iter().flatten().count();
        eprintln!(
            "{} references, {modelled} modelled, {created} of {} profiles created",
            reference.len(),
            profiles.data.len()
        );
        let npz = dir.join("profiles.npz");
        if npz.exists() {
            compare_profiles(&npz, &profiles);
        }
        // Pass 2 fits every reflection DIALS would integrate.
        let clock = std::time::Instant::now();
        let mut fits = vec![None; count as usize];
        stream_sweep(
            model,
            &spool,
            0,
            count,
            &images,
            &ledger,
            &pool,
            false,
            false,
            |_| true,
            |key, m| {
                let skip = m.dont_integrate || key.geometry.zeta.abs() < 0.05;
                (!skip)
                    .then(|| {
                        quicken_integrate::rotation_reference::fit_reflection(
                            &spec,
                            &sweep.panel,
                            &kabsch(&key.ray),
                            &sampler,
                            &profiles,
                            key.ray.xyz_px,
                            &m.pixels,
                        )
                    })
                    .flatten()
            },
            &mut |key: Started, fit: Option<quicken_integrate::rotation_reference::Fit>| {
                fits[key.index as usize] = fit
            },
        )
        .unwrap();
        eprintln!(
            "pass 2: {} fitted in {:.1?}",
            fits.iter().flatten().count(),
            clock.elapsed()
        );
        let tables = refl::read(&dir.join("integrated.refl")).unwrap();
        let t = &tables[0];
        macro_rules! col {
            ($name:literal, $kind:ident) => {{
                let Some(Column::$kind(v)) = t.get($name) else {
                    panic!($name)
                };
                v
            }};
        }
        let hkl = col!("miller_index", MillerIndex);
        let bbox = col!("bbox", Int6);
        let flags = col!("flags", SizeT);
        let entering = col!("entering", Bool);
        let partiality = col!("partiality", Double);
        let sum = col!("intensity.sum.value", Double);
        let var = col!("intensity.sum.variance", Double);
        let mean = col!("background.mean", Double);
        let obs = col!("xyzobs.px.value", Vec3Double);
        let prf = col!("intensity.prf.value", Double);
        let prf_var = col!("intensity.prf.variance", Double);
        let correlation = col!("profile.correlation", Double);
        let (mut prf_flag, mut residuals) = (0, Vec::new());
        let (mut max_var, mut max_cor) = (0f64, 0f64);
        let counts = [
            col!("num_pixels.valid", Int),
            col!("num_pixels.foreground", Int),
            col!("num_pixels.background", Int),
            col!("num_pixels.background_used", Int),
        ];
        let (mut sums, mut bad_sum, mut bad_mean, mut bad_flag, mut bad_count) = (0, 0, 0, 0, 0);
        // DIALS at nproc > 1 cuts boxes that cross its image blocks into
        // z pieces. Native boxes are never cut, as at nproc=1.
        let mut whole = std::collections::HashMap::<_, Vec<[i32; 6]>>::new();
        for ((h, e, b), rows) in &native {
            whole
                .entry((*h, *e))
                .or_default()
                .extend(rows.iter().map(|_| *b));
        }
        let piece_of = |b: [i32; 6], w: &[i32; 6]| b[..4] == w[..4] && w[4] <= b[4] && b[5] <= w[5];
        let (mut split, mut unmatched) = (0, 0);
        let (mut max_centroid, mut max_partiality) = (0f64, 0f64);
        for i in 0..hkl.len() {
            let Some(candidates) = native
                .get_mut(&(hkl[i], entering[i], bbox[i]))
                .filter(|v| !v.is_empty())
            else {
                let cut = whole
                    .get(&(hkl[i], entering[i]))
                    .is_some_and(|bs| bs.iter().any(|w| piece_of(bbox[i], w)));
                if cut {
                    split += 1;
                } else {
                    unmatched += 1;
                }
                continue;
            };
            // Partiality depends on the predicted frame, which tells a
            // duplicated pair apart.
            let nearest = (0..candidates.len())
                .min_by(|&a, &b| {
                    let error =
                        |k: usize| (candidates[k].key.geometry.partiality - partiality[i]).abs();
                    error(a).total_cmp(&error(b))
                })
                .unwrap();
            let m = candidates.swap_remove(nearest);
            let fit = fits[m.key.index as usize];
            let dials_prf = flags[i] & quicken_reflection::table::flags::INTEGRATED_PRF != 0;
            prf_flag += usize::from(dials_prf != fit.is_some());
            if let (true, Some(fit)) = (dials_prf, fit) {
                residuals.push((fit.intensity - prf[i]).abs() / prf_var[i].sqrt());
                max_var = max_var.max((fit.variance - prf_var[i]).abs() / prf_var[i]);
                max_cor = max_cor.max((fit.correlation - correlation[i]).abs());
            }
            let key = m.key;
            max_partiality = max_partiality.max((key.geometry.partiality - partiality[i]).abs());
            let c = m.counts;
            let mine = [c.valid, c.foreground, c.background, c.background_used];
            bad_count += usize::from(mine.iter().zip(&counts).any(|(&a, b)| a as i32 != b[i]));
            let dials_sum = flags[i] & INTEGRATED_SUM != 0;
            bad_flag += usize::from(dials_sum != (m.sum.success && !m.dont_integrate));
            if !dials_sum {
                continue;
            }
            sums += 1;
            bad_sum += usize::from((m.sum.intensity - sum[i]).abs() > 0.01 * var[i].sqrt());
            bad_mean += usize::from((m.mean - mean[i]).abs() > 1e-4 * mean[i].abs());
            for (a, b) in m.centroid.into_iter().zip(obs[i]) {
                max_centroid = max_centroid.max((a - b).abs());
            }
        }
        eprintln!(
            "{count} rays streamed in {elapsed:.1?}, peak {peak} plane bytes; {} DIALS rows, \
             {sums} sums: {bad_sum} beyond 0.01σ, {bad_mean} background means beyond 1e-4, \
             {bad_flag} sum flags differ, {bad_count} pixel counts differ, \
             {split} block-split pieces, {unmatched} unmatched, max centroid error {max_centroid}, \
             max partiality error {max_partiality}, peak RSS {}",
            hkl.len(),
            std::fs::read_to_string("/proc/self/status")
                .ok()
                .and_then(|s| s
                    .lines()
                    .find(|l| l.starts_with("VmHWM"))
                    .map(str::to_owned))
                .unwrap_or_default()
        );
        residuals.sort_by(f64::total_cmp);
        let fitted = residuals.len();
        let within = residuals.iter().filter(|&&r| r <= 1.).count();
        eprintln!(
            "{fitted} profile fits: {prf_flag} prf flags differ, median residual {:.3e}σ, \
             max {:.3e}σ, {} beyond 1σ, max relative variance error {max_var:.3e}, \
             max correlation error {max_cor:.3e}",
            residuals.get(fitted / 2).copied().unwrap_or(0.),
            residuals.last().copied().unwrap_or(0.),
            fitted - within
        );
        assert!(fitted > 0 && residuals[fitted / 2] <= 0.05 && within * 1000 >= fitted * 995);
        assert!(prf_flag * 1000 <= hkl.len());
        assert!(bad_sum * 1000 <= sums && bad_mean * 1000 <= sums);
        assert!(unmatched == 0 && bad_flag == 0 && bad_count == 0);
        assert!(max_centroid < 0.01 && max_partiality < 1e-10);
    }

    #[test]
    #[ignore = "requires captured rotation samples and detector images"]
    fn pixel_fixture() {
        use crate::commands::integrate::Frame;
        use dx2rs::image::Source;
        use quicken_integrate::rotation_pixels::Window;
        let dir = std::path::PathBuf::from(std::env::var_os("ROTATION_FIXTURE").unwrap());
        let list = dx2rs::serialize::read(&dir.join("integrated.expt")).unwrap();
        let exp = &list.experiments[0];
        let sweep = Sweep::read(&list, exp).unwrap();
        let panel = &list.detector(exp).unwrap().panels[0];
        let (src, mask) = Source::open(&list, exp.imageset.unwrap()).unwrap();
        let src = src.boxed();
        let mask = panel.static_mask(mask).unwrap();
        let [w, h] = panel.image_size;
        let width = |k: &str| list.profiles[0][k].as_f64().unwrap().to_radians();
        let geom = sweep.box_geometry(width("sigma_b"), width("sigma_m"));
        let mut samples = Vec::new();
        for entry in std::fs::read_dir(&dir).unwrap() {
            let path = entry.unwrap().path();
            let name = path.file_name().unwrap().to_str().unwrap();
            if name.starts_with("sample-") && name.ends_with(".refl") {
                samples.push(refl::read(&path).unwrap().remove(0));
            }
        }
        let mut live = Window::new(Arc::new(Ledger::new(16 << 20)));
        let mut num = 0;
        let mut pixels = 0;
        let mut sums = 0;
        let mut max_centroid = 0f64;
        for frame in geom.frames[0]..geom.frames[1] {
            for t in &samples {
                let Some(Column::Shoebox(boxes)) = t.get("shoebox") else {
                    panic!()
                };
                let Some(Column::Vec3Double(s1)) = t.get("s1") else {
                    panic!()
                };
                for (i, b) in boxes.iter().enumerate() {
                    if b.bbox[4] == frame {
                        let plane = geom.mask_plane(s1[i], b.bbox).unwrap();
                        live.start((t, i, b), b.bbox, &plane).unwrap();
                    }
                }
            }
            if live.is_empty() {
                continue;
            }
            let buf = src.image(frame as usize).unwrap();
            let image = Frame::new(
                &buf,
                src.value_map(),
                mask.as_deref(),
                panel.trusted_range,
                panel.pixel_correction(),
                (w, h),
            );
            live.push(
                frame,
                &image,
                Finish {
                    trusted_max: panel.trusted_range[1],
                    background: background_algorithm(&list),
                },
                |_, m| m,
                |(t, i, b), result| {
                    let number = |name| match t.get(name) {
                        Some(Column::Double(v)) => v[i],
                        _ => panic!("{name}"),
                    };
                    let Some(Column::SizeT(flags)) = t.get("flags") else {
                        panic!()
                    };
                    let Some(Column::Vec3Double(obs)) = t.get("xyzobs.px.value") else {
                        panic!()
                    };
                    for (k, (a, expected)) in result.pixels.data.iter().zip(&b.data).enumerate() {
                        assert_eq!(a, expected, "pixel {k} in {:?}", b.bbox);
                        assert_eq!(result.pixels.mask[k], b.mask[k], "mask {k} in {:?}", b.bbox);
                        pixels += 1;
                    }
                    let counts = result.counts;
                    for (key, n) in [
                        ("num_pixels.valid", counts.valid),
                        ("num_pixels.foreground", counts.foreground),
                        ("num_pixels.background", counts.background),
                        ("num_pixels.background_used", counts.background_used),
                    ] {
                        let Some(Column::Int(values)) = t.get(key) else {
                            panic!("{key}")
                        };
                        assert_eq!(n as i32, values[i], "{key}");
                    }
                    if flags[i] & quicken_reflection::table::flags::INTEGRATED_SUM != 0 {
                        for (key, actual) in [
                            ("background.mean", result.background.mean),
                            ("intensity.sum.variance", result.sum.variance),
                            ("background.sum.value", result.sum.background),
                            ("background.sum.variance", result.sum.background_variance),
                        ] {
                            let expected = number(key);
                            assert!(
                                (actual - expected).abs() <= 1e-4 * expected.abs(),
                                "{key} {actual} != {expected}"
                            );
                        }
                        let Some(Column::Vec3Double(var)) = t.get("xyzobs.px.variance") else {
                            panic!()
                        };
                        for (x, y) in result.centroid.variance.into_iter().zip(var[i]) {
                            assert!((x - y).abs() < 1e-5, "variance {x} != {y}");
                        }
                        assert!(
                            (result.sum.intensity - number("intensity.sum.value")).abs()
                                <= 0.01 * number("intensity.sum.variance").sqrt()
                        );
                        for (x, y) in result.centroid.px.into_iter().zip(obs[i]) {
                            max_centroid = max_centroid.max((x - y).abs());
                        }
                        sums += 1;
                    }
                    num += 1;
                    Ok(())
                },
            )
            .unwrap();
        }
        eprintln!(
            "{num} shoeboxes, {pixels} pixels, {sums} sums, max centroid error {max_centroid}"
        );
        assert!(live.is_empty() && sums > 0 && max_centroid < 0.01);
    }
}
