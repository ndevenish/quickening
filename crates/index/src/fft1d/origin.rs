//! Sauter–Poon local origin search. Hold the DPS directions fixed while
//! moving the panel, then measure the Fourier phase at reciprocal zero.
use super::{Direction, Dps, FftWorkspace};
use crate::linalg::{V3, add, dot, scale};
use crate::rotation::sweep::Sweep;
use rayon::prelude::*;
use std::f64::consts::TAU;

#[derive(Debug, Clone, Copy)]
pub struct Peak {
    /// Beam-centre correction in panel millimetres.
    pub shift: [f64; 2],
    pub score: f64,
    pub directions: usize,
}

#[derive(Default)]
struct Scorer {
    fft: FftWorkspace,
    points: Vec<V3>,
    proj: Vec<f64>,
}

impl Scorer {
    fn score(
        &mut self,
        sweep: &Sweep,
        mm: &[V3],
        dirs: &[Direction],
        limit: f64,
        shift: [f64; 2],
    ) -> Peak {
        let mut trial = sweep.clone();
        let panel = &mut trial.panel;
        panel.origin = add(
            panel.origin,
            add(scale(panel.fast, -shift[0]), scale(panel.slow, -shift[1])),
        );
        self.points.clear();
        self.points.extend(mm.iter().map(|&p| trial.rlp(p).1));
        let mut peak = Peak {
            shift,
            score: 0.,
            directions: 0,
        };
        for dir in dirs {
            self.proj.clear();
            self.proj
                .extend(self.points.iter().map(|&q| dot(q, dir.dvec)));
            let lo = self.proj.iter().copied().fold(f64::INFINITY, f64::min);
            let hi = self.proj.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if hi <= lo {
                continue;
            }
            let step = self.fft.transform(self.proj.iter().copied(), lo, hi, limit);
            // Suppress the low-frequency envelope and weak directions.
            let Some((k, c)) = self
                .fft
                .spectrum
                .iter()
                .enumerate()
                .skip(11)
                .max_by(|a, b| a.1.norm_sqr().total_cmp(&b.1.norm_sqr()))
            else {
                continue;
            };
            if c.norm() > mm.len() as f64 / 4. {
                // Histogram bin zero is centred on lo (nearest-bin rounding).
                let zero = -lo / step;
                peak.score += (c.arg() + TAU * k as f64 * zero / self.fft.hist.len() as f64).cos();
                peak.directions += 1;
            }
        }
        peak
    }
}

/// Search ±4 mm on a coarse grid, then refine the phase maximum locally.
/// The input is one interleaved half of the observed spots, in mm and radians.
pub fn search(sweep: &Sweep, mm: &[V3], limit: f64) -> Option<Peak> {
    if mm.len() < 100 || !(3.0..=1000.).contains(&limit) {
        return None;
    }
    let points: Vec<_> = mm.iter().map(|&p| sweep.rlp(p).1).collect();
    let mut dirs = Dps::new(&points, limit).search();
    dirs.truncate(20);
    if dirs.len() < 3 {
        return None;
    }
    let sample: Vec<_> = mm.iter().step_by(mm.len().div_ceil(512)).copied().collect();
    let grid: Vec<_> = (-20..=20i32)
        .into_par_iter()
        .map_init(Scorer::default, |s, y| {
            (-20..=20)
                .map(|x| {
                    s.score(
                        sweep,
                        &sample,
                        &dirs,
                        limit,
                        [x as f64 * 0.2, y as f64 * 0.2],
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let best = grid.iter().flatten().map(|p| p.score).fold(0., f64::max);
    let start = grid
        .iter()
        .flatten()
        .filter(|p| p.score > 0.9 * best)
        .min_by(|a, b| {
            a.shift[0]
                .hypot(a.shift[1])
                .total_cmp(&b.shift[0].hypot(b.shift[1]))
        })?;
    let mut scorer = Scorer::default();
    let mut peak = scorer.score(sweep, mm, &dirs, limit, start.shift);
    for step in [0.1, 0.05, 0.025, 0.0125, 0.00625] {
        let [x, y] = peak.shift;
        for dx in [-step, 0., step] {
            for dy in [-step, 0., step] {
                if dx == 0. && dy == 0. {
                    continue;
                }
                let shift = [x + dx, y + dy];
                if shift.iter().any(|v| v.abs() > 4.) {
                    continue;
                }
                let p = scorer.score(sweep, mm, &dirs, limit, shift);
                if p.score > peak.score {
                    peak = p;
                }
            }
        }
    }
    (peak.score > 0.).then_some(peak)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{detector::Panel, linalg::IDENTITY};

    #[test]
    fn phase_recovers_panel_shift_and_rejects_half_period() {
        let sweep = Sweep {
            panel: Panel::new(
                [-99., -100., -200.],
                [1., 0., 0.],
                [0., 1., 0.],
                [0.1, 0.1],
                [2000, 2000],
                None,
            )
            .unwrap(),
            s0: [0., 0., -1.],
            axis: [1., 0., 0.],
            fixed: IDENTITY,
            setting: IDENTITY,
            osc_start: 0.,
            osc_width: 0.1,
            array_start: 0.,
            num_images: 50,
        };
        // Rays with q.x = h/50 at the true beam centre (100,100) mm.
        let mm: Vec<_> = (-15..=15)
            .map(|h| {
                let x = h as f64 / 50.;
                [100. + 200. * x / (1. - x * x).sqrt(), 100., 0.]
            })
            .collect();
        let points: Vec<_> = mm.iter().map(|&p| sweep.rlp(p).1).collect();
        let dirs = [Dps::new(&points, 70.).sample([1., 0., 0.])];
        let mut scorer = Scorer::default();
        let correct = scorer.score(&sweep, &mm, &dirs, 70., [1., 0.]);
        let wrong = scorer.score(&sweep, &mm, &dirs, 70., [-1., 0.]);
        assert_eq!(correct.directions, 1);
        assert!(
            correct.score > 0.9 && wrong.score < -0.8,
            "{correct:?} {wrong:?}"
        );
        assert!(search(&sweep, &mm, 70.).is_none());
    }
}
