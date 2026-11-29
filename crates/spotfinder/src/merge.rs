//! The 3D merge for rotation data (docs/spotfinding.md §1 step 3): each image is
//! labelled in 2D on its own, then its spots are joined to the spots still open on the
//! previous image wherever they share a pixel position. The result equals DIALS' 3D
//! labelling of all the strong pixels at once ([`crate::reference::label_3d`]), but only
//! the open spots are held, and images are merged in order as they finish.

use std::collections::HashMap;

use crate::measure::{Pixel, raster_key};

/// Streaming 3D merge of per-image 2D spots.
#[derive(Debug, Default)]
pub struct Merger<T = i32> {
    /// Spots with pixels on the last image, unsorted.
    open: Vec<Vec<Pixel<T>>>,
    /// The open spot holding each pixel position `(x, y)` on the last image.
    last: HashMap<(u32, u32), usize>,
    /// The last image merged.
    last_z: Option<u32>,
}

impl<T: Copy + Default> Merger<T> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Merge the 2D spots of image `z` (each with pixels on `z` only) into the open
    /// spots. Images come in increasing order; a gap closes every open spot. Returns the
    /// spots that are complete, each in raster order.
    pub fn push(&mut self, z: u32, spots: Vec<Vec<Pixel<T>>>) -> Vec<Vec<Pixel<T>>> {
        if let Some(last) = self.last_z {
            assert!(z > last, "images merged out of order: {z} after {last}");
            if z != last + 1 {
                self.last.clear();
            }
        }
        self.last_z = Some(z);
        // Union–find over the open spots (0..n_open) and the new ones after them.
        let n_open = self.open.len();
        let mut parent: Vec<usize> = (0..n_open + spots.len()).collect();
        fn find(parent: &mut [usize], mut i: usize) -> usize {
            while parent[i] != i {
                parent[i] = parent[parent[i]];
                i = parent[i];
            }
            i
        }
        for (k, spot) in spots.iter().enumerate() {
            for p in spot {
                debug_assert_eq!(p.2, z);
                if let Some(&o) = self.last.get(&(p.0, p.1)) {
                    let (a, b) = (find(&mut parent, o), find(&mut parent, n_open + k));
                    parent[a.max(b)] = a.min(b);
                }
            }
        }
        // Group by root. A group with a new spot stays open; one without is complete.
        let mut group_of: HashMap<usize, usize> = HashMap::new();
        let mut groups: Vec<(bool, Vec<Pixel<T>>)> = Vec::new();
        let old = std::mem::take(&mut self.open);
        let members = old.into_iter().map(|s| (false, s));
        let members = members.chain(spots.into_iter().map(|s| (true, s)));
        for (i, (new, pixels)) in members.enumerate() {
            let r = find(&mut parent, i);
            let g = *group_of.entry(r).or_insert_with(|| {
                groups.push((false, Vec::new()));
                groups.len() - 1
            });
            groups[g].0 |= new;
            if groups[g].1.is_empty() {
                groups[g].1 = pixels;
            } else {
                groups[g].1.extend(pixels);
            }
        }
        self.last.clear();
        let mut done = Vec::new();
        for (open, mut pixels) in groups {
            if open {
                let k = self.open.len();
                for p in pixels.iter().filter(|p| p.2 == z) {
                    self.last.insert((p.0, p.1), k);
                }
                self.open.push(pixels);
            } else {
                pixels.sort_unstable_by_key(raster_key);
                done.push(pixels);
            }
        }
        done
    }

    /// Close every open spot; each is returned in raster order.
    pub fn finish(self) -> Vec<Vec<Pixel<T>>> {
        self.open
            .into_iter()
            .map(|mut p| {
                p.sort_unstable_by_key(raster_key);
                p
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::{label_3d, label_pixels};

    /// Random strong pixels on `nz` images of `w × h`, merged image by image, give
    /// DIALS' 3D labelling.
    #[test]
    fn merge_equals_3d_labelling() {
        let (w, h, nz) = (23usize, 17usize, 9u32);
        let mut state = 0x2545_f491_4f6c_dd1du64;
        let mut rand = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        for density in [10, 30, 45, 60] {
            let mut all = Vec::new();
            let mut merger = Merger::new();
            let mut got = Vec::new();
            for z in 0..nz {
                let strong: Vec<bool> = (0..w * h).map(|_| rand() % 100 < density).collect();
                let values: Vec<i32> = (0..w * h).map(|_| (rand() % 50) as i32).collect();
                let spots = label_pixels(&strong, &values, w, z);
                all.extend(spots.iter().flatten().copied());
                got.extend(merger.push(z, spots));
            }
            got.extend(merger.finish());
            got.sort_by_key(|s| raster_key(&s[0]));
            all.sort_unstable_by_key(raster_key);
            let want = label_3d(&all);
            assert!(want.iter().any(|s| s.len() > 3), "density {density}");
            assert_eq!(got, want, "density {density}");
        }
    }

    #[test]
    fn a_gap_closes_spots() {
        let mut m = Merger::new();
        assert!(m.push(0, vec![vec![(1, 1, 0, 5)]]).is_empty());
        let done = m.push(2, vec![vec![(1, 1, 2, 5)]]);
        assert_eq!(done, vec![vec![(1, 1, 0, 5)]]);
        assert_eq!(m.finish(), vec![vec![(1, 1, 2, 5)]]);
    }

    #[test]
    fn spots_joined_through_a_later_image() {
        // Two spots on image 0 joined by one spot on image 1 that touches both.
        let mut m = Merger::new();
        m.push(0, vec![vec![(0, 0, 0, 1)], vec![(2, 0, 0, 1)]]);
        let done = m.push(1, vec![vec![(0, 0, 1, 1), (1, 0, 1, 1), (2, 0, 1, 1)]]);
        assert!(done.is_empty());
        assert_eq!(
            m.finish(),
            vec![vec![
                (0, 0, 0, 1),
                (2, 0, 0, 1),
                (0, 0, 1, 1),
                (1, 0, 1, 1),
                (2, 0, 1, 1)
            ]]
        );
    }
}
