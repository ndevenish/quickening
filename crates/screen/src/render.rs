//! Annotated frame images (docs/spotfinding.md §4, `output.images`): the frame in grey
//! (white = 0, black = `max_value`), with the header and fitted beam centres,
//! resolution rings, a box around each spot and the rings found on the frame.
//!
//! Coordinates are DIALS pixel coordinates `(fast, slow)`: pixel `i` spans `[i, i + 1)`.
//! This is slow next to screening (an RGB copy of the frame and an image encoder per
//! frame); it is for looking at results, not for the fast path.

use std::f64::consts::{PI, TAU};
use std::io::{BufWriter, Write};
use std::path::Path;

/// Image file format.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    Png,
    Jpeg,
}

impl Format {
    pub fn extension(self) -> &'static str {
        match self {
            Format::Png => "png",
            Format::Jpeg => "jpg",
        }
    }
}

/// How the frame is drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Style {
    /// Output pixel = the maximum over `binning × binning` frame pixels (spots stay
    /// visible); overlays are scaled to match.
    pub binning: usize,
    /// The value drawn black; `None`: from the frame ([`auto_max_value`]).
    pub max_value: Option<f64>,
}

impl Default for Style {
    fn default() -> Self {
        Style {
            binning: 1,
            max_value: None,
        }
    }
}

/// A resolution ring: where the detector sees resolution `d`, as a closed polyline.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolutionRing {
    /// Å.
    pub d: f64,
    /// Points `(fast, slow)`, px; the last joins the first.
    pub points: Vec<(f64, f64)>,
}

/// A ring found on the frame, drawn as a circle.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoundRing {
    pub centre: (f64, f64),
    pub radius: f64,
    /// Å.
    pub d: f64,
}

/// What is drawn over the frame.
#[derive(Debug, Clone, Copy, Default)]
pub struct Overlay<'a> {
    /// The beam centre from the header (or `fast_slow_beam_centre`).
    pub beam_centre: Option<(f64, f64)>,
    /// The beam centre from this frame's ring fit; drawn with an arrow from
    /// `beam_centre`.
    pub fitted_centre: Option<(f64, f64)>,
    pub resolution_rings: &'a [ResolutionRing],
    /// Spot bounding boxes `[x0, x1, y0, y1]`, upper bounds exclusive (as `.refl`).
    pub spots: &'a [[u32; 4]],
    pub rings: &'a [FoundRing],
}

/// An RGB8 image.
#[derive(Debug, Clone, PartialEq)]
pub struct Canvas {
    pub width: usize,
    pub height: usize,
    pub rgb: Vec<u8>,
}

type Rgb = [u8; 3];

const MASKED: Rgb = [214, 222, 236];
const SPOT: Rgb = [0, 170, 40];
const RESOLUTION: Rgb = [60, 120, 230];
const FOUND_RING: Rgb = [255, 140, 0];
const HEADER_CENTRE: Rgb = [0, 70, 255];
const FITTED_CENTRE: Rgb = [220, 0, 200];

/// The value drawn black when none is given: the 99.9th percentile of the usable
/// values, at least 4, so the background stays light and spots are dark.
pub fn auto_max_value(values: impl Iterator<Item = i32>) -> f64 {
    const N: usize = 1 << 16;
    let mut hist = vec![0u64; N];
    let mut n = 0u64;
    for v in values {
        hist[v.clamp(0, N as i32 - 1) as usize] += 1;
        n += 1;
    }
    let target = (n as f64 * 0.999).ceil() as u64;
    let mut acc = 0;
    let mut p = 0;
    for (v, &c) in hist.iter().enumerate() {
        acc += c;
        if acc >= target {
            p = v;
            break;
        }
    }
    (p as f64).max(4.0)
}

/// Resolution rings for a frame `width × height` with the beam at `centre`: `n` rings
/// evenly spaced in `1/d²` out to the farthest corner, at rounded `d`. `d_at(x, y)`
/// is the resolution (Å) at a pixel coordinate; it must fall with distance from the
/// centre (a flat detector).
pub fn resolution_rings(
    width: usize,
    height: usize,
    centre: (f64, f64),
    d_at: impl Fn(f64, f64) -> f64,
    n: usize,
) -> Vec<ResolutionRing> {
    let corners = [(0.0, 0.0), (width as f64, 0.0), (0.0, height as f64)];
    let s_max = corners
        .iter()
        .chain(&[(width as f64, height as f64)])
        .map(|&(x, y)| 1.0 / d_at(x, y))
        .filter(|s| s.is_finite())
        .fold(0.0, f64::max);
    let r_max = 2.0 * (width as f64).hypot(height as f64);
    let mut ds: Vec<f64> = (1..=n)
        .map(|k| round_d(1.0 / (s_max * (k as f64 / n as f64).sqrt())))
        .filter(|d| d.is_finite() && *d > 0.0)
        .collect();
    ds.dedup();
    ds.into_iter()
        .map(|d| {
            let n_pts = 360;
            let points = (0..n_pts)
                .map(|k| {
                    let phi = TAU * k as f64 / n_pts as f64;
                    let (ux, uy) = (phi.cos(), phi.sin());
                    let at = |r: f64| d_at(centre.0 + r * ux, centre.1 + r * uy);
                    // Bisection: d falls with r.
                    let (mut lo, mut hi) = (0.0, r_max);
                    for _ in 0..50 {
                        let mid = 0.5 * (lo + hi);
                        if at(mid) > d {
                            lo = mid;
                        } else {
                            hi = mid;
                        }
                    }
                    let r = 0.5 * (lo + hi);
                    (centre.0 + r * ux, centre.1 + r * uy)
                })
                .collect();
            ResolutionRing { d, points }
        })
        .collect()
}

/// `d` rounded to two significant figures (integers from 10 Å).
fn round_d(d: f64) -> f64 {
    if d >= 10.0 {
        d.round()
    } else {
        (d * 10.0).round() / 10.0
    }
}

/// Format a resolution for a label: `3.5Å`, `12Å`.
fn d_label(d: f64) -> String {
    if d >= 10.0 {
        format!("{d:.0}Å")
    } else if d >= 1.0 {
        format!("{d:.1}Å")
    } else {
        format!("{d:.2}Å")
    }
}

/// Draw a frame. `value(i)` is the value of pixel `i` (raster order), or `None` when
/// it is masked or untrusted.
pub fn render(
    width: usize,
    height: usize,
    value: impl Fn(usize) -> Option<i32>,
    overlay: &Overlay,
    style: &Style,
) -> Canvas {
    let b = style.binning.max(1);
    let (w, h) = (width.div_ceil(b), height.div_ceil(b));
    let max_value = style
        .max_value
        .unwrap_or_else(|| auto_max_value((0..width * height).filter_map(&value)));
    let mut c = Canvas {
        width: w,
        height: h,
        rgb: vec![0; w * h * 3],
    };
    for oy in 0..h {
        for ox in 0..w {
            let mut best: Option<i32> = None;
            for y in oy * b..((oy + 1) * b).min(height) {
                for x in ox * b..((ox + 1) * b).min(width) {
                    if let Some(v) = value(y * width + x) {
                        best = Some(best.map_or(v, |m| m.max(v)));
                    }
                }
            }
            let px = match best {
                None => MASKED,
                Some(v) => {
                    let g = 255.0 * (1.0 - (f64::from(v) / max_value).clamp(0.0, 1.0));
                    let g = g.round() as u8;
                    [g, g, g]
                }
            };
            c.rgb[(oy * w + ox) * 3..][..3].copy_from_slice(&px);
        }
    }
    c.draw(overlay, b as f64);
    c
}

impl Canvas {
    fn draw(&mut self, o: &Overlay, binning: f64) {
        let size = self.width.max(self.height) as f64;
        // Line width and text scale grow with the image, so they survive zooming out.
        let t = (size / 1500.0).round().max(1.0) as i64;
        let font = (size / 700.0).round().max(2.0) as i64;
        let to = |p: (f64, f64)| (p.0 / binning, p.1 / binning);

        for ring in o.resolution_rings {
            let pts: Vec<(f64, f64)> = ring.points.iter().map(|&p| to(p)).collect();
            self.polyline(&pts, true, t, RESOLUTION, None);
            if let Some(&p) = self.label_point(&pts, &[-PI / 4.0, -3.0 * PI / 4.0, PI / 4.0]) {
                self.text(p, &d_label(ring.d), font, RESOLUTION);
            }
        }
        for ring in o.rings {
            let (cx, cy) = to(ring.centre);
            let r = ring.radius / binning;
            let n = ((TAU * r / 4.0) as usize).clamp(64, 8192);
            let pts: Vec<(f64, f64)> = (0..n)
                .map(|k| {
                    let phi = TAU * k as f64 / n as f64;
                    (cx + r * phi.cos(), cy + r * phi.sin())
                })
                .collect();
            self.polyline(&pts, true, t + 1, FOUND_RING, Some(4));
            if let Some(&p) = self.label_point(&pts, &[PI / 6.0, 5.0 * PI / 6.0, -PI / 6.0]) {
                self.text(p, &d_label(ring.d), font, FOUND_RING);
            }
        }
        let pad = 2 + t;
        for &[x0, x1, y0, y1] in o.spots {
            let fx = |v: u32| (f64::from(v) / binning).floor() as i64;
            let fx1 = |v: u32| (f64::from(v) / binning).ceil() as i64 - 1;
            self.rect(
                (fx(x0) - pad, fx(y0) - pad),
                (fx1(x1) + pad, fx1(y1) + pad),
                t,
                SPOT,
            );
        }
        let arm = (size / 120.0).max(6.0);
        if let Some(c) = o.beam_centre {
            let (x, y) = to(c);
            self.line((x - arm, y), (x + arm, y), t, HEADER_CENTRE);
            self.line((x, y - arm), (x, y + arm), t, HEADER_CENTRE);
        }
        if let Some(f) = o.fitted_centre {
            let (x, y) = to(f);
            let a = arm / 2f64.sqrt();
            self.line((x - a, y - a), (x + a, y + a), t, FITTED_CENTRE);
            self.line((x - a, y + a), (x + a, y - a), t, FITTED_CENTRE);
            if let Some(c) = o.beam_centre {
                self.arrow(to(c), (x, y), t, FITTED_CENTRE);
            }
        }
    }

    /// The point of a closed polyline at the first of `angles` (about its centroid)
    /// where a label fits on the image.
    fn label_point<'p>(&self, pts: &'p [(f64, f64)], angles: &[f64]) -> Option<&'p (f64, f64)> {
        if pts.is_empty() {
            return None;
        }
        let n = pts.len() as f64;
        let (cx, cy) = pts
            .iter()
            .fold((0.0, 0.0), |(a, b), p| (a + p.0 / n, b + p.1 / n));
        let margin = 0.04 * self.width.min(self.height) as f64;
        angles.iter().find_map(|&a| {
            let p = pts.iter().min_by(|p, q| {
                let da = |p: &(f64, f64)| angle_diff((p.1 - cy).atan2(p.0 - cx), a);
                da(p).total_cmp(&da(q))
            })?;
            (p.0 >= margin
                && p.1 >= margin
                && p.0 < self.width as f64 - 4.0 * margin
                && p.1 < self.height as f64 - margin)
                .then_some(p)
        })
    }

    fn put(&mut self, x: i64, y: i64, c: Rgb) {
        if x >= 0 && y >= 0 && (x as usize) < self.width && (y as usize) < self.height {
            let i = (y as usize * self.width + x as usize) * 3;
            self.rgb[i..i + 3].copy_from_slice(&c);
        }
    }

    /// A `t × t` square at `(x, y)`.
    fn dot(&mut self, x: i64, y: i64, t: i64, c: Rgb) {
        let o = t / 2;
        for dy in 0..t {
            for dx in 0..t {
                self.put(x - o + dx, y - o + dy, c);
            }
        }
    }

    fn line(&mut self, a: (f64, f64), b: (f64, f64), t: i64, c: Rgb) {
        let (mut x, mut y) = (a.0.floor() as i64, a.1.floor() as i64);
        let (x1, y1) = (b.0.floor() as i64, b.1.floor() as i64);
        // Far off-canvas segments (rings much larger than the frame) are skipped.
        let lim = 4 * (self.width + self.height) as i64;
        if [x, y, x1, y1].iter().any(|v| v.abs() > lim) {
            return;
        }
        let (dx, dy) = ((x1 - x).abs(), -(y1 - y).abs());
        let (sx, sy) = ((x1 - x).signum(), (y1 - y).signum());
        let mut err = dx + dy;
        loop {
            self.dot(x, y, t, c);
            if x == x1 && y == y1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// A polyline; `dash`: draw `dash` segments, skip `dash`, and so on.
    fn polyline(&mut self, pts: &[(f64, f64)], closed: bool, t: i64, c: Rgb, dash: Option<usize>) {
        let n = pts.len();
        let segments = if closed { n } else { n.saturating_sub(1) };
        for k in 0..segments {
            if dash.is_some_and(|d| (k / d) % 2 == 1) {
                continue;
            }
            self.line(pts[k], pts[(k + 1) % n], t, c);
        }
    }

    fn rect(&mut self, a: (i64, i64), b: (i64, i64), t: i64, c: Rgb) {
        let (x0, y0, x1, y1) = (a.0 as f64, a.1 as f64, b.0 as f64, b.1 as f64);
        self.polyline(&[(x0, y0), (x1, y0), (x1, y1), (x0, y1)], true, t, c, None);
    }

    fn arrow(&mut self, from: (f64, f64), to: (f64, f64), t: i64, c: Rgb) {
        let (dx, dy) = (to.0 - from.0, to.1 - from.1);
        let len = dx.hypot(dy);
        if len < 1.0 {
            return;
        }
        self.line(from, to, t, c);
        let head = (len / 2.0).min(3.0 + 3.0 * t as f64);
        let a = dy.atan2(dx);
        for s in [-1.0, 1.0] {
            let b = a + PI - s * 0.45;
            self.line(to, (to.0 + head * b.cos(), to.1 + head * b.sin()), t, c);
        }
    }

    /// Text in the built-in 5×7 font, `scale` px per font pixel, top-left at `at`
    /// nudged right and up off the line it labels.
    fn text(&mut self, at: (f64, f64), s: &str, scale: i64, c: Rgb) {
        let x0 = at.0 as i64 + 2 * scale;
        let y0 = at.1 as i64 - 9 * scale;
        // A white halo, then the glyphs.
        for (halo, colour) in [(true, [255, 255, 255]), (false, c)] {
            let mut x = x0;
            for ch in s.chars() {
                let g = glyph(ch);
                for (row, bits) in g.iter().enumerate() {
                    for col in 0..5 {
                        if bits & (0x10 >> col) == 0 {
                            continue;
                        }
                        let (px, py) = (x + col * scale, y0 + row as i64 * scale);
                        if halo {
                            for dy in -1..=scale {
                                for dx in -1..=scale {
                                    self.put(px + dx, py + dy, colour);
                                }
                            }
                        } else {
                            for dy in 0..scale {
                                for dx in 0..scale {
                                    self.put(px + dx, py + dy, colour);
                                }
                            }
                        }
                    }
                }
                x += 6 * scale;
            }
        }
    }

    /// Encode as `format`.
    pub fn write(&self, path: &Path, format: Format) -> Result<(), String> {
        let err = |e: &dyn std::fmt::Display| format!("{}: {e}", path.display());
        let file = std::fs::File::create(path).map_err(|e| err(&e))?;
        let mut out = BufWriter::new(file);
        match format {
            Format::Png => {
                let mut enc = png::Encoder::new(&mut out, self.width as u32, self.height as u32);
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Eight);
                enc.set_compression(png::Compression::Fast);
                enc.write_header()
                    .and_then(|mut w| w.write_image_data(&self.rgb))
                    .map_err(|e| err(&e))?;
            }
            Format::Jpeg => {
                let (w, h) = (
                    u16::try_from(self.width).map_err(|_| err(&"too wide for JPEG"))?,
                    u16::try_from(self.height).map_err(|_| err(&"too tall for JPEG"))?,
                );
                jpeg_encoder::Encoder::new(&mut out, 90)
                    .encode(&self.rgb, w, h, jpeg_encoder::ColorType::Rgb)
                    .map_err(|e| err(&e))?;
            }
        }
        out.flush().map_err(|e| err(&e))
    }
}

fn angle_diff(a: f64, b: f64) -> f64 {
    let d = (a - b).rem_euclid(TAU);
    d.min(TAU - d)
}

/// 5×7 glyphs, one byte per row, bit 4 the leftmost column.
fn glyph(c: char) -> [u8; 7] {
    match c {
        '0' => [0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E],
        '1' => [0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E],
        '2' => [0x0E, 0x11, 0x01, 0x02, 0x04, 0x08, 0x1F],
        '3' => [0x1F, 0x02, 0x04, 0x02, 0x01, 0x11, 0x0E],
        '4' => [0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02],
        '5' => [0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E],
        '6' => [0x06, 0x08, 0x10, 0x1E, 0x11, 0x11, 0x0E],
        '7' => [0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E],
        '9' => [0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C],
        '.' => [0x00, 0x00, 0x00, 0x00, 0x00, 0x0C, 0x0C],
        'Å' => [0x04, 0x0A, 0x04, 0x0E, 0x11, 0x1F, 0x11],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A flat detector normal to the beam, 0.1 mm pixels at 100 mm, λ = 1 Å.
    fn d_at(c: (f64, f64)) -> impl Fn(f64, f64) -> f64 {
        move |x, y| {
            let r = 0.1 * (x - c.0).hypot(y - c.1);
            let two_theta = (r / 100.0).atan();
            1.0 / (2.0 * (two_theta / 2.0).sin())
        }
    }

    #[test]
    fn resolution_rings_are_circles_at_their_d() {
        let c = (200.0, 150.0);
        let rings = resolution_rings(400, 300, c, d_at(c), 4);
        assert_eq!(rings.len(), 4);
        // Rounded and decreasing outwards.
        assert!(rings.windows(2).all(|w| w[0].d > w[1].d), "{rings:?}");
        for ring in &rings {
            assert_eq!(ring.d, round_d(ring.d));
            let r0 = (ring.points[0].0 - c.0).hypot(ring.points[0].1 - c.1);
            for &(x, y) in &ring.points {
                assert!(((x - c.0).hypot(y - c.1) - r0).abs() < 1e-6);
                assert!((d_at(c)(x, y) - ring.d).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn grey_scale_mask_and_overlays() {
        let (w, h) = (64, 48);
        // Masked column 0; value 10 at (30, 20), 0 elsewhere.
        let value = |i: usize| {
            let (x, y) = (i % w, i / w);
            match (x, y) {
                (0, _) => None,
                (30, 20) => Some(10),
                _ => Some(0),
            }
        };
        let px = |c: &Canvas, x: usize, y: usize| {
            let i = (y * c.width + x) * 3;
            [c.rgb[i], c.rgb[i + 1], c.rgb[i + 2]]
        };
        let style = Style {
            binning: 1,
            max_value: Some(10.0),
        };
        let c = render(w, h, value, &Overlay::default(), &style);
        assert_eq!(
            (px(&c, 0, 5), px(&c, 30, 20), px(&c, 5, 5)),
            (MASKED, [0; 3], [255; 3])
        );

        let spots = [[30, 31, 20, 21]];
        let o = Overlay {
            spots: &spots,
            beam_centre: Some((10.5, 10.5)),
            ..Default::default()
        };
        let c = render(w, h, value, &o, &style);
        // The box clears the spot by 3 px; the spot itself is not drawn over.
        assert_eq!(px(&c, 27, 20), SPOT);
        assert_eq!(px(&c, 33, 17), SPOT);
        assert_eq!(px(&c, 30, 20), [0; 3]);
        assert_eq!(px(&c, 28, 20), [255; 3]);
        assert_eq!(px(&c, 10, 10), HEADER_CENTRE);

        // Binning 2 keeps the maximum.
        let c = render(
            w,
            h,
            value,
            &Overlay::default(),
            &Style {
                binning: 2,
                ..style
            },
        );
        assert_eq!((c.width, c.height), (32, 24));
        assert_eq!(px(&c, 15, 10), [0; 3]);
        assert_eq!(px(&c, 0, 0), [255; 3]);
    }

    #[test]
    fn auto_max_value_is_a_high_percentile() {
        let v = (0..10_000).map(|i| if i < 9_995 { 1 } else { 1000 });
        assert_eq!(auto_max_value(v), 4.0);
        let v = (0..10_000).map(|i| i % 100);
        assert_eq!(auto_max_value(v), 99.0);
    }

    #[test]
    fn encodes() {
        let c = render(8, 8, |_| Some(1), &Overlay::default(), &Style::default());
        let dir = std::env::temp_dir().join(format!("quicken-render-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [Format::Png, Format::Jpeg] {
            let p = dir.join(format!("t.{}", f.extension()));
            c.write(&p, f).unwrap();
            let head = std::fs::read(&p).unwrap();
            match f {
                Format::Png => assert_eq!(&head[1..4], b"PNG"),
                Format::Jpeg => assert_eq!(&head[..2], &[0xFF, 0xD8]),
            }
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
