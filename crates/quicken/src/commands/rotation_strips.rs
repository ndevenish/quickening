//! Low-memory rotation passes. Assign by detector row, accounting for
//! each entire shoebox on every frame for which it will be resident.
use super::{
    RAY_BYTES, Ray, Sink, Started, plane_bytes, read_at,
    schedule::{Row, flag},
};
use quicken_integrate::rotation_box::ScanGeometry;
use quicken_integrate::{
    rotation_pixels::Counts,
    rotation_reference::Fit,
    shoebox::{BackgroundStats, Centroid, Summed},
};
use rayon::prelude::*;
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom, Write};

pub(super) const BATCH: usize = 16 << 20;

#[derive(Debug)]
pub(super) struct Plan {
    pub strip: Vec<u32>,
    pub passes: u32,
    pub peak: u64,
}

struct BoxCost {
    index: u32,
    row: i32,
    first: usize,
    end: usize,
    bytes: u64,
}

// Planning holds one cost, one reference marker and one strip ID per
// prediction. The opening order and frame offsets use less during replay.
pub(super) const INDEX_BYTES: u64 =
    (size_of::<BoxCost>() + size_of::<bool>() + size_of::<u32>()) as u64;

fn partition(mut boxes: Vec<BoxCost>, frames: usize, budget: u64) -> Result<Plan, String> {
    boxes.sort_unstable_by_key(|b| (b.row, b.index));
    let mut strip = vec![0; boxes.len()];
    let mut live = vec![0u64; frames];
    let mut current = 0;
    let mut peak = 0;
    for b in boxes {
        if b.bytes > budget {
            return Err(format!(
                "one shoebox needs {} bytes, strip budget {budget}",
                b.bytes
            ));
        }
        if live[b.first..b.end].iter().any(|&v| v > budget - b.bytes) {
            current += 1;
            live.fill(0);
        }
        strip[b.index as usize] = current;
        for v in &mut live[b.first..b.end] {
            *v += b.bytes;
            peak = peak.max(*v);
        }
    }
    Ok(Plan {
        passes: if strip.is_empty() { 0 } else { current + 1 },
        strip,
        peak,
    })
}

#[allow(clippy::too_many_arguments)]
pub(super) fn plan(
    model: ScanGeometry<'_>,
    reader: &mut (impl Read + Seek),
    start: u64,
    count: u64,
    flags: &[(u64, u64)],
    pool: &rayon::ThreadPool,
    available: u64,
    profiles: u64,
) -> Result<(Plan, u64), String> {
    let [first, end] = model.frames;
    let frames = (end - first) as usize;
    let mut refs = vec![false; count as usize];
    for &(i, f) in flags {
        if f & flag::REFERENCE_SPOT != 0 {
            refs[i as usize] = true;
        }
    }
    let mut live = vec![0u64; frames];
    let mut boxes = Vec::with_capacity(count as usize);
    reader
        .seek(SeekFrom::Start(start))
        .map_err(|e| e.to_string())?;
    let mut buf = vec![0; 8192 * RAY_BYTES];
    let mut largest = 0;
    while boxes.len() < count as usize {
        let base = boxes.len();
        let n = (count as usize - base).min(8192);
        let data = &mut buf[..n * RAY_BYTES];
        reader.read_exact(data).map_err(|e| e.to_string())?;
        let batch = pool.install(|| {
            data.par_chunks_exact(RAY_BYTES)
                .enumerate()
                .map(|(i, raw)| {
                    let ray = Ray::parse(raw);
                    let bbox = model.bounds(ray.s1, ray.xyz_px[2])?.bbox;
                    Ok(BoxCost {
                        index: (base + i) as u32,
                        row: ray.xyz_px[1].floor() as i32,
                        first: (bbox[4] - first) as usize,
                        end: (bbox[5] - first) as usize,
                        bytes: plane_bytes(bbox)? as u64,
                    })
                })
                .collect::<Result<Vec<_>, String>>()
        })?;
        for b in batch {
            largest = largest.max(b.bytes);
            if refs[b.index as usize] {
                for v in &mut live[b.first..b.end] {
                    *v = v.saturating_add(b.bytes);
                }
            }
            boxes.push(b);
        }
    }
    let reference = live.into_iter().max().unwrap_or(0);
    // One oversized box is measured on its own. Reserve scratch for it
    // and a quarter of the live plane cost for retained allocations.
    let scratch = 2 * largest.max(BATCH as u64);
    let floor = profiles + scratch;
    let minimum = reference.max(largest);
    let required = floor + minimum + minimum.div_ceil(4);
    if available < required {
        return Err(format!(
            "strip mode needs {required} schedule bytes including {reference} reference planes and {scratch} scratch, only {available} available"
        ));
    }
    let budget = available - floor - (available - floor).div_ceil(5);
    let mut plan = partition(boxes, frames, budget)?;
    plan.peak = plan.peak.max(reference);
    Ok((plan, scratch))
}

// Each prediction owns one slot. Holes have zero flags, while every
// surviving row carries PREDICTED. Reuse the ray spool for geometry.
const SLOT: usize = 23 * 8;
pub(super) struct Results {
    file: File,
    count: u64,
    pub len: usize,
    pub summed: usize,
    pub fitted: usize,
}

impl Results {
    pub fn new(count: u64) -> Result<Self, String> {
        let file = super::temporary_file("rows")?;
        file.set_len(count * SLOT as u64)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            file,
            count,
            len: 0,
            summed: 0,
            fitted: 0,
        })
    }

    pub fn replay(
        self,
        spool: &File,
        offset: u64,
        model: ScanGeometry<'_>,
        mut emit: impl FnMut(Row) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut input = BufReader::with_capacity(1 << 20, self.file);
        input.rewind().map_err(|e| e.to_string())?;
        let mut rays = vec![0; 8192 * RAY_BYTES];
        for base in (0..self.count).step_by(8192) {
            let n = (self.count - base).min(8192) as usize;
            read_at(
                spool,
                &mut rays[..n * RAY_BYTES],
                offset + base * RAY_BYTES as u64,
            )?;
            for (j, raw) in rays[..n * RAY_BYTES]
                .as_chunks::<RAY_BYTES>()
                .0
                .iter()
                .enumerate()
            {
                let mut slot = [0; SLOT];
                input.read_exact(&mut slot).map_err(|e| e.to_string())?;
                let word =
                    |i: usize| u64::from_le_bytes(slot[i * 8..i * 8 + 8].try_into().unwrap());
                let f = |i| f64::from_bits(word(i));
                let flags = word(0);
                if flags == 0 {
                    continue;
                }
                let ray = Ray::parse(raw);
                emit(Row {
                    index: base as u32 + j as u32,
                    ray,
                    flags,
                    geometry: model.bounds(ray.s1, ray.xyz_px[2])?,
                    counts: Counts {
                        valid: word(1) as usize,
                        foreground: word(2) as usize,
                        background: word(3) as usize,
                        background_used: word(4) as usize,
                        invalid_foreground: word(5) as usize,
                        invalid_background: word(6) as usize,
                    },
                    background: BackgroundStats {
                        mean: f(7),
                        mse: f(21),
                        dispersion: f(22),
                    },
                    sum: Summed {
                        intensity: f(8),
                        variance: f(9),
                        background: f(10),
                        background_variance: f(11),
                        success: flags & flag::INTEGRATED_SUM != 0,
                    },
                    centroid: Centroid {
                        px: [f(12), f(13), f(14)],
                        variance: [f(15), f(16), f(17)],
                    },
                    fit: (flags & flag::INTEGRATED_PRF != 0).then(|| Fit {
                        intensity: f(18),
                        variance: f(19),
                        correlation: f(20),
                    }),
                })?;
            }
        }
        Ok(())
    }
}

impl Sink<Row> for Results {
    fn emit(&mut self, _: Started, r: Row) -> Result<(), String> {
        let n = r.counts;
        let fit = r
            .fit
            .map_or([0.; 3], |f| [f.intensity, f.variance, f.correlation]);
        let mut slot = [0; SLOT];
        let words = [
            r.flags,
            n.valid as u64,
            n.foreground as u64,
            n.background as u64,
            n.background_used as u64,
            n.invalid_foreground as u64,
            n.invalid_background as u64,
        ]
        .into_iter()
        .chain(
            [
                r.background.mean,
                r.sum.intensity,
                r.sum.variance,
                r.sum.background,
                r.sum.background_variance,
            ]
            .into_iter()
            .chain(r.centroid.px)
            .chain(r.centroid.variance)
            .chain(fit)
            .chain([r.background.mse, r.background.dispersion])
            .map(f64::to_bits),
        );
        for (dst, w) in slot.as_chunks_mut::<8>().0.iter_mut().zip(words) {
            dst.copy_from_slice(&w.to_le_bytes());
        }
        self.file
            .seek(SeekFrom::Start(u64::from(r.index) * SLOT as u64))
            .and_then(|_| self.file.write_all(&slot))
            .map_err(|e| format!("writing rotation results: {e}"))?;
        self.len += usize::from(super::schedule::integrated(r.flags));
        self.summed += usize::from(r.flags & flag::INTEGRATED_SUM != 0);
        self.fitted += usize::from(r.fit.is_some());
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn cost(index: u32, row: i32, first: usize, end: usize, bytes: u64) -> BoxCost {
        BoxCost {
            index,
            row,
            first,
            end,
            bytes,
        }
    }
    #[test]
    fn strips_keep_whole_boxes_and_reuse_disjoint_frames() {
        let p = partition(
            vec![
                cost(0, 20, 1, 3, 5),
                cost(1, 10, 0, 1, 8),
                cost(2, 20, 2, 3, 4),
                cost(3, 21, 0, 2, 8),
            ],
            3,
            8,
        )
        .unwrap();
        assert_eq!(p.strip, [0, 0, 1, 1]);
        assert_eq!((p.passes, p.peak), (2, 8));
        assert!(partition(vec![cost(0, 1, 0, 1, 9)], 1, 8).is_err());
        assert_eq!(partition(vec![], 0, 0).unwrap().passes, 0);
    }
}
