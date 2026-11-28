//! Candidate crystals from triples of basis vectors (DIALS
//! `combinations.candidate_orientation_matrices`; docs/dials-indexing.md §3.4).

use crate::crystal::Crystal;
use crate::linalg::{V3, angle, cross, dot, scale};

/// P1 Niggli-reduced crystals from triples of `vectors` (the first 100), triples of
/// the strongest vectors first (sorted by i² + j² + k²). Triples with two vectors
/// within 20° of parallel, or nearly coplanar (the third within 20° of the plane of the
/// first two), are skipped, as are reduced cells with `V ≤ abc/100`.
pub fn candidate_crystals(vectors: &[V3]) -> impl Iterator<Item = Crystal> + '_ {
    let n = vectors.len().min(100);
    let mut triples: Vec<[usize; 3]> = Vec::new();
    if n >= 3 {
        for i in 0..n {
            for j in i + 1..n {
                for k in j + 1..n {
                    triples.push([i, j, k]);
                }
            }
        }
    }
    // Stable, so ties keep the lexicographic order of itertools.combinations.
    triples.sort_by_key(|t| t.iter().map(|v| v * v).sum::<usize>());
    let half_pi = std::f64::consts::FRAC_PI_2;
    let min_angle = 20f64.to_radians();
    triples.into_iter().filter_map(move |[i, j, k]| {
        let (a, mut b, mut c) = (vectors[i], vectors[j], vectors[k]);
        let ab = angle(a, b);
        if ab < min_angle || std::f64::consts::PI - ab < min_angle {
            return None;
        }
        if ab < half_pi {
            b = scale(b, -1.0);
        }
        let axb = cross(a, b);
        if (half_pi - angle(axb, c)).abs() < min_angle {
            return None;
        }
        if angle(b, c) < half_pi {
            c = scale(c, -1.0);
        }
        let (a, b, c) = if dot(axb, c) < 0.0 {
            (scale(a, -1.0), scale(b, -1.0), scale(c, -1.0))
        } else {
            (a, b, c)
        };
        let reduced = Crystal::new(a, b, c).niggli_reduced()?;
        let p = reduced.unit_cell();
        (reduced.volume() > p[0] * p[1] * p[2] / 100.0).then_some(reduced)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_candidate_is_the_cell() {
        let v = [
            [40.0, 0.0, 0.0],
            [0.0, 50.0, 0.0],
            [40.0, 50.0, 0.0], // coplanar with the first two
            [0.0, 0.0, 60.0],
        ];
        let first = candidate_crystals(&v).next().unwrap();
        let p = first.unit_cell();
        assert!(
            (p[0] - 40.0).abs() < 1e-9 && (p[1] - 50.0).abs() < 1e-9 && (p[2] - 60.0).abs() < 1e-9
        );
    }
}
