//! Drawing one image: spot footprints into a sparse λ list, then Poisson counts for
//! every pixel from counter-based streams (docs/sim.md §1–2).

use crate::background::{GAP, Maps, SHADOW};
use crate::math::exp;
use crate::rng::{Domain, Stream, block, poisson_word, thresholds};

/// Footprints smaller than this many expected photons are not drawn.
const MIN_PHOTONS: f64 = 1e-4;
/// Sub-samples per pixel side.
const SUB: usize = 3;
/// Their offsets within a pixel, `(s + ½)/SUB`.
const OFFSETS: [f64; SUB] = [0.5 / 3.0, 1.5 / 3.0, 2.5 / 3.0];

/// One spot on one image: its pixel-space Gaussian and expected photons.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Footprint {
    pub xy: [f64; 2],
    /// Covariance (xx, xy, yy), px².
    pub cov: [f64; 3],
    pub photons: f64,
}

/// Append the expected photons of `f` per pixel to `out` as `(pixel, λ)`. The weights
/// are normalised over the footprint, so they sum to `photons` (less the part that
/// falls off the image).
pub fn footprint(f: &Footprint, width: usize, height: usize, out: &mut Vec<(u32, f64)>) {
    if f.photons < MIN_PHOTONS {
        return;
    }
    let [sxx, sxy, syy] = f.cov;
    let det = sxx * syy - sxy * sxy;
    let (ixx, ixy, iyy) = (syy / det, -sxy / det, sxx / det);
    let half_x = (3.5 * sxx.sqrt()).ceil() + 1.0;
    let half_y = (3.5 * syy.sqrt()).ceil() + 1.0;
    let (fx0, fy0) = ((f.xy[0] - half_x).floor(), (f.xy[1] - half_y).floor());
    let (fx1, fy1) = ((f.xy[0] + half_x).ceil(), (f.xy[1] + half_y).ceil());
    let clipped = fx0 < 0.0 || fy0 < 0.0 || fx1 > width as f64 || fy1 > height as f64;
    let x0 = fx0.max(0.0) as usize;
    let y0 = fy0.max(0.0) as usize;
    let x1 = (fx1.max(0.0) as usize).min(width);
    let y1 = (fy1.max(0.0) as usize).min(height);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let start = out.len();
    let mut total = 0.0;
    for y in y0..y1 {
        for x in x0..x1 {
            let mut w = 0.0;
            for oy in OFFSETS {
                let dy = y as f64 + oy - f.xy[1];
                for ox in OFFSETS {
                    let dx = x as f64 + ox - f.xy[0];
                    let q = ixx * dx * dx + 2.0 * ixy * dx * dy + iyy * dy * dy;
                    if q < 30.0 {
                        w += exp(-0.5 * q);
                    }
                }
            }
            if w > 0.0 {
                out.push(((y * width + x) as u32, w));
                total += w;
            }
        }
    }
    if total <= 0.0 {
        out.truncate(start);
        return;
    }
    // A whole footprint is normalised by its own sum. One cut by the image edge uses
    // the whole Gaussian's sum (in sub-sample units), so it loses its off-image part
    // instead of being rescaled.
    let norm = if clipped {
        (2.0 * std::f64::consts::PI * det.sqrt() * (SUB * SUB) as f64).max(total)
    } else {
        total
    };
    let s = f.photons / norm;
    for e in &mut out[start..] {
        e.1 *= s;
    }
}

/// Merge `(pixel, λ)` entries: a stable sort by pixel, then sum in order.
pub fn merge(entries: &mut Vec<(u32, f64)>) {
    entries.sort_by_key(|e| e.0);
    let mut w = 0;
    for r in 0..entries.len() {
        if w > 0 && entries[w - 1].0 == entries[r].0 {
            entries[w - 1].1 += entries[r].1;
        } else {
            entries[w] = entries[r];
            w += 1;
        }
    }
    entries.truncate(w);
}

/// Render image `image` with the merged signal entries into `out` (row-major counts).
pub fn render(
    key: [u32; 2],
    image: usize,
    maps: &Maps,
    signal: &[(u32, f64)],
    saturation: u32,
    gap_value: u32,
    out: &mut [u32],
) {
    let n = maps.width * maps.height;
    assert_eq!(out.len(), n);
    let id = image as u64;
    let ptrs = |p: usize| move || Stream::with_key(key, Domain::Ptrs, (id << 32) | p as u64);
    for (b, chunk) in out.chunks_mut(4).enumerate() {
        let w = block(key, Domain::Noise, id, b as u32);
        for (lane, v) in chunk.iter_mut().enumerate() {
            let p = 4 * b + lane;
            *v = if maps.flags[p] & GAP != 0 {
                gap_value
            } else {
                let t = [maps.zero[p], maps.one[p]];
                poisson_word(w[lane], t, f64::from(maps.lambda[p]), ptrs(p)).min(saturation)
            };
        }
    }
    for &(p, l) in signal {
        let p = p as usize;
        let f = maps.flags[p];
        if f & GAP != 0 {
            continue;
        }
        let l = if f & SHADOW != 0 {
            l * maps.shadow_transmission
        } else {
            l
        };
        let w = block(key, Domain::Signal, id, (p / 4) as u32)[p % 4];
        let c = poisson_word(w, thresholds(l), l, ptrs(p | 1 << 31));
        out[p] = out[p].saturating_add(c).min(saturation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn footprint_sums_to_photons() {
        let mut out = Vec::new();
        let f = Footprint {
            xy: [50.3, 40.7],
            cov: [1.2, 0.3, 0.8],
            photons: 1000.0,
        };
        footprint(&f, 100, 100, &mut out);
        let s: f64 = out.iter().map(|e| e.1).sum();
        assert!((s - 1000.0).abs() < 1.0, "{s}");
        // Narrow spots, which sub-sampling misjudges, are normalised by their sum.
        out.clear();
        let f = Footprint {
            cov: [0.05, 0.0, 0.05],
            ..f
        };
        footprint(&f, 100, 100, &mut out);
        let s: f64 = out.iter().map(|e| e.1).sum();
        assert!((s - 1000.0).abs() < 1e-9, "{s}");
        // Half off the edge: about half kept.
        out.clear();
        let f = Footprint {
            xy: [0.0, 50.0],
            cov: [2.0, 0.0, 2.0],
            photons: 1000.0,
        };
        footprint(&f, 100, 100, &mut out);
        let s: f64 = out.iter().map(|e| e.1).sum();
        assert!((s - 500.0).abs() < 30.0, "{s}");
    }

    #[test]
    fn merge_sums_in_order() {
        let mut e = vec![(5, 1.0), (2, 0.5), (5, 2.0), (2, 0.25)];
        merge(&mut e);
        assert_eq!(e, vec![(2, 0.75), (5, 3.0)]);
    }
}
