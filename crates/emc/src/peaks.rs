//! Candidate peaks ([Lan18] §2.1; plan Design §Inputs): a frame's background outliers
//! grouped into 8-connected clusters. Clusters of `min_pixels..=max_pixels` are
//! candidate peaks; larger ones (ice, streaks, hot regions) are masked for the frame.
//! [Lan18]'s 2–10 pixels was for 172 µm pixels; on albion (75 µm) DIALS' indexed spots
//! reach 100+ outlier pixels, so the default upper limit is 200 (parity record,
//! packet 1).

use std::collections::HashMap;

use quicken_index::detector::Geometry;

use crate::detector::DetectorTable;

/// One candidate peak.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Peak {
    /// Count-weighted centroid `(x, y)` (pixels; a pixel's centre is at +0.5).
    pub xy: [f64; 2],
    /// `s1 − s0` at the centroid (Å⁻¹, lab frame).
    pub q: [f64; 3],
    /// Total counts over the cluster.
    pub counts: u32,
    /// Counts above the background, Σ (K_i − c_i b).
    pub excess: f64,
    pub pixels: u16,
}

impl Peak {
    /// Resolution (Å).
    pub fn d(&self) -> f64 {
        1.0 / (self.q[0] * self.q[0] + self.q[1] * self.q[1] + self.q[2] * self.q[2]).sqrt()
    }
}

/// Cluster limits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PeakParams {
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl Default for PeakParams {
    /// 2–200 contiguous pixels ([Lan18]: 2–10, for 172 µm pixels).
    fn default() -> Self {
        PeakParams {
            min_pixels: 2,
            max_pixels: 200,
        }
    }
}

/// Group outliers into peaks. `outliers` are `(table index, count, background
/// expectation c_i b)`. Returns the peaks (in order of their first pixel in the
/// table) and the table indices of pixels in clusters too large to be peaks.
pub fn find_peaks(
    outliers: &[(u32, u32, f64)],
    table: &DetectorTable,
    geometry: &Geometry,
    params: PeakParams,
) -> (Vec<Peak>, Vec<u32>) {
    let w = table.image_size[0] as i64;
    let h = table.image_size[1] as i64;
    let at: HashMap<u32, usize> = outliers
        .iter()
        .enumerate()
        .map(|(k, &(i, _, _))| (table.pixel[i as usize], k))
        .collect();
    let mut seen = vec![false; outliers.len()];
    let mut peaks = Vec::new();
    let mut masked = Vec::new();
    let mut stack = Vec::new();
    let mut cluster = Vec::new();
    for start in 0..outliers.len() {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        stack.push(start);
        cluster.clear();
        while let Some(k) = stack.pop() {
            cluster.push(k);
            let p = i64::from(table.pixel[outliers[k].0 as usize]);
            let (x, y) = (p % w, p / w);
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let (nx, ny) = (x + dx, y + dy);
                    if (dx, dy) == (0, 0) || nx < 0 || ny < 0 || nx >= w || ny >= h {
                        continue;
                    }
                    if let Some(&n) = at.get(&((ny * w + nx) as u32))
                        && !seen[n]
                    {
                        seen[n] = true;
                        stack.push(n);
                    }
                }
            }
        }
        if cluster.len() > params.max_pixels {
            masked.extend(cluster.iter().map(|&k| outliers[k].0));
            continue;
        }
        if cluster.len() < params.min_pixels {
            continue;
        }
        let (mut sx, mut sy, mut sk, mut excess) = (0.0, 0.0, 0u32, 0.0);
        for &k in &cluster {
            let (i, count, bg) = outliers[k];
            let p = table.pixel[i as usize] as i64;
            let wgt = f64::from(count);
            sx += wgt * ((p % w) as f64 + 0.5);
            sy += wgt * ((p / w) as f64 + 0.5);
            sk += count;
            excess += f64::from(count) - bg;
        }
        let xy = [sx / f64::from(sk), sy / f64::from(sk)];
        let obs = geometry.observe(0, xy, [0.0, 0.0]);
        peaks.push(Peak {
            xy,
            q: obs.rlp,
            counts: sk,
            excess,
            pixels: cluster.len() as u16,
        });
    }
    masked.sort_unstable();
    (peaks, masked)
}
