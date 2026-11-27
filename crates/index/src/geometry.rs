//! A flat detector panel, for spot `q = |s₁ − s₀|` and its change with the beam centre.

pub type Vec3 = [f64; 3];

fn dot(a: Vec3, b: Vec3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn norm(a: Vec3) -> f64 {
    dot(a, a).sqrt()
}

/// One spot, reduced to what the candidate-cell likelihood needs: its `q` (Å⁻¹) at the
/// header geometry, and `dq/d(dx)`, `dq/d(dy)` for a beam-centre offset `(dx, dy)` px
/// (the true centre at header + offset).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spot {
    pub q: f32,
    pub gx: f32,
    pub gy: f32,
}

impl Spot {
    /// `q` with the centre offset `(dx, dy)` px (linearised; offsets are a few px).
    pub fn q_at(&self, dx: f64, dy: f64) -> f64 {
        f64::from(self.q) + f64::from(self.gx) * dx + f64::from(self.gy) * dy
    }
}

/// A flat panel: lab position (mm) of pixel coordinate `(x, y)` is
/// `origin + x·px·fast + y·py·slow`, as dxtbx without parallax.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatPanel {
    pub origin: Vec3,
    pub fast: Vec3,
    pub slow: Vec3,
    pub pixel_size: [f64; 2],
    /// Beam vector, `|s0| = 1/λ` (Å⁻¹).
    pub s0: Vec3,
}

impl FlatPanel {
    fn lab(&self, x: f64, y: f64) -> Vec3 {
        let (a, b) = (x * self.pixel_size[0], y * self.pixel_size[1]);
        [0, 1, 2].map(|i| self.origin[i] + a * self.fast[i] + b * self.slow[i])
    }

    /// `q = |s₁ − s₀|` (Å⁻¹) at pixel coordinate `(x, y)`.
    pub fn q(&self, x: f64, y: f64) -> f64 {
        let p = self.lab(x, y);
        let k = norm(self.s0) / norm(p);
        norm([0, 1, 2].map(|i| p[i] * k - self.s0[i]))
    }

    /// The [`Spot`] at a centroid `(x, y)`. Moving the beam centre by `+dx` is moving
    /// the detector by `−dx` pixels, so `q(x, y; dx) = q(x − dx, y)`.
    pub fn spot(&self, x: f64, y: f64) -> Spot {
        let h = 0.5;
        Spot {
            q: self.q(x, y) as f32,
            gx: ((self.q(x - h, y) - self.q(x + h, y)) / (2.0 * h)) as f32,
            gy: ((self.q(x, y - h) - self.q(x, y + h)) / (2.0 * h)) as f32,
        }
    }

    /// Where the diffracted beam `s1` meets the panel, in pixel coordinates.
    pub fn project(&self, s1: Vec3) -> Option<(f64, f64)> {
        // origin + a·fast + b·slow = t·s1
        let (f, s, o) = (self.fast, self.slow, self.origin);
        let cross = |a: Vec3, b: Vec3| {
            [
                a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0],
            ]
        };
        let det3 = |a: Vec3, b: Vec3, c: Vec3| dot(a, cross(b, c));
        let neg = s1.map(|v| -v);
        let d = det3(f, s, neg);
        if d.abs() < 1e-12 {
            return None;
        }
        let rhs = o.map(|v| -v);
        let a = det3(rhs, s, neg) / d;
        let b = det3(f, rhs, neg) / d;
        let t = det3(f, s, rhs) / d;
        (t > 0.0).then(|| (a / self.pixel_size[0], b / self.pixel_size[1]))
    }

    /// A panel normal to the beam: `size` pixels of `pixel` mm at `distance` mm, beam
    /// centre `centre` px, wavelength `wavelength` Å (DIALS' conventional axes).
    pub fn normal(distance: f64, pixel: f64, centre: (f64, f64), wavelength: f64) -> FlatPanel {
        FlatPanel {
            origin: [-centre.0 * pixel, centre.1 * pixel, -distance],
            fast: [1.0, 0.0, 0.0],
            slow: [0.0, -1.0, 0.0],
            pixel_size: [pixel, pixel],
            s0: [0.0, 0.0, -1.0 / wavelength],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q_and_gradient() {
        let p = FlatPanel::normal(100.0, 0.1, (500.0, 500.0), 1.0);
        assert!(p.q(500.0, 500.0).abs() < 1e-12);
        // 2θ = atan(10/100); q = 2 sin θ / λ.
        let q = 2.0 * ((10f64 / 100.0).atan() / 2.0).sin();
        assert!((p.q(600.0, 500.0) - q).abs() < 1e-12);
        // Beam centre moved +1 px in x: a spot right of the centre gets closer.
        let s = p.spot(600.0, 500.0);
        assert!(s.gx < 0.0 && s.gy.abs() < 1e-9);
        let moved = FlatPanel::normal(100.0, 0.1, (501.0, 500.0), 1.0);
        let (a, b) = (s.q_at(1.0, 0.0), moved.q(600.0, 500.0));
        // Linearised: second-order error ~1e-7 at 1 px (1e-4 px of q).
        assert!((a - b).abs() < 1e-6, "{a} {b} {s:?}");
        let (x, y) = p.project([0.1, 0.0, -1.0]).unwrap();
        assert!((x - 600.0).abs() < 1e-9 && (y - 500.0).abs() < 1e-9);
    }
}
