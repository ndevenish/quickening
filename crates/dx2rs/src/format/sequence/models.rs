//! Single-panel rotation models matching the corresponding dxtbx readers.
use super::*;
use chrono::{Local, NaiveDateTime, TimeZone};
use header::{field, smv_fields, word};

pub(super) struct Metadata {
    pub panel: Panel,
    pub beam: Beam,
    pub axis: f64,
    pub start: f64,
    pub step: f64,
    pub exposure: f64,
    pub epoch: f64,
}

fn number(s: &str) -> Result<f64> {
    s.split_whitespace()
        .next()
        .and_then(|x| x.parse::<f64>().ok())
        .filter(|x| x.is_finite())
        .ok_or_else(|| FormatError(format!("expected a finite number, got {s:?}")))
}

fn timestamp(dt: NaiveDateTime) -> f64 {
    dt.and_utc().timestamp_millis() as f64 / 1000.
}

impl Metadata {
    pub fn read(path: &Path) -> Result<Self> {
        let data = header::read_header(path)?;
        let layout = Layout::parse(&data)?;
        let mut panel = Panel::template("Panel".into(), "SENSOR_CCD");
        panel.image_size = [layout.width, layout.height];
        panel.slow_axis = [0., -1., 0.];
        let mut m = Self {
            panel,
            beam: Beam {
                id: "monochromatic".into(),
                direction: [0., 0., 1.],
                wavelength: 0.,
                divergence: 0.,
                sigma_divergence: 0.,
                polarization_normal: [0., 1., 0.],
                polarization_fraction: 0.999,
                flux: 0.,
                transmission: 1.,
                probe: "x-ray".into(),
                s0_at_scan_points: Vec::new(),
                sample_to_source_distance: 0.,
            },
            axis: 1.,
            start: 0.,
            step: 0.,
            exposure: 0.,
            epoch: 0.,
        };
        match layout.encoding {
            Encoding::ByteOffset => m.cbf(&String::from_utf8_lossy(&data[..layout.offset - 4]))?,
            Encoding::U16 { .. } if data[0] == b'{' => {
                m.smv(&String::from_utf8_lossy(&data[..layout.offset]))?
            }
            Encoding::U16 { bias } => m.mmx(&data, bias)?,
        }
        if m.beam.wavelength <= 0.
            || m.panel.pixel_size.iter().any(|&x| x <= 0.)
            || m.panel.origin[2] >= 0.
            || m.step <= 0.
            || m.exposure < 0.
        {
            return Err(FormatError(
                "invalid geometry or unsupported rotation increment".into(),
            ));
        }
        Ok(m)
    }

    fn smv(&mut self, s: &str) -> Result<()> {
        let f = smv_fields(s);
        let get = |k: &str| {
            f.get(k)
                .copied()
                .ok_or_else(|| FormatError(format!("missing SMV {k}")))
        };
        let val = |k| number(get(k)?);
        let p = &mut self.panel;
        let serial = get("DETECTOR_SN")?;
        let (x, y) = if serial == "905" {
            (val("DENZO_XBEAM")?, val("DENZO_YBEAM")?)
        } else {
            (val("BEAM_CENTER_X")?, val("BEAM_CENTER_Y")?)
        };
        p.origin = [-y, x, -val("DISTANCE")?];
        p.pixel_size = [val("PIXEL_SIZE")?; 2];
        p.gain = if f.contains_key("GAIN") {
            val("GAIN")?
        } else if p.image_size == [3072, 3072] && p.pixel_size[0] == 0.1024 {
            2.4
        } else {
            1.
        };
        p.pedestal = if serial == "905" {
            40.
        } else {
            f.get("IMAGE_PEDESTAL")
                .map(|s| number(s))
                .transpose()?
                .unwrap_or(0.)
        };
        p.trusted_range = [1., 65534.];
        self.beam.wavelength = val("WAVELENGTH")?;
        self.start = val("OSC_START")?;
        self.step = val("OSC_RANGE")?;
        self.exposure = val("TIME")?;
        if let Some(date) = f.get("DATE") {
            let date = date.replace(" PDT ", " ").replace(" PST ", " ");
            if let Ok(dt) = NaiveDateTime::parse_from_str(&date, "%a %b %e %T %Y") {
                self.epoch = timestamp(dt)
            }
        }
        Ok(())
    }

    fn mmx(&mut self, d: &[u8], bias: i32) -> Result<()> {
        let v = |pos| f64::from(word(d, pos));
        let axis = word(d, 1756);
        if !(1..=6).contains(&axis)
            || [1692, 1764, 1768, 1772].iter().any(|&i| word(d, i) != 0)
            || (0..7).any(|i| i != axis as usize && word(d, 1692 + 4 * i) != word(d, 1724 + 4 * i))
        {
            return Err(FormatError(
                "unsupported tilted or multi-axis MMX geometry".into(),
            ));
        }
        let p = &mut self.panel;
        let distance = if v(1664) == 0. { v(1720) } else { v(1664) };
        p.pixel_size = [v(1796) * 1e-6, v(1800) * 1e-6];
        p.origin = [
            -v(1668) * 0.001 * p.pixel_size[0],
            v(1672) * 0.001 * p.pixel_size[1],
            -distance * 0.001,
        ];
        p.trusted_range = [-f64::from(bias), v(1128) - f64::from(bias)];
        p.gain = match (p.image_size, word(d, 1796)) {
            ([4096, 4096], 73242) | ([3072, 3072], _) => 1.5,
            ([4096, 4096], 79346) => 1.3,
            _ => 1.,
        };
        self.beam.wavelength = v(1932) * 1e-5;
        self.start = v(1692 + axis as usize * 4) * 0.001;
        self.step = v(1760) * 0.001;
        self.exposure = v(1680) * 0.001;
        // Rayonix timestamps are interpreted as local time by dxtbx.
        let date = String::from_utf8_lossy(&d[2368..2383]);
        if let Ok(dt) = NaiveDateTime::parse_from_str(&date, "%m%d%H%M%Y.%S")
            && let Some(t) = Local.from_local_datetime(&dt).earliest()
        {
            self.epoch = t.timestamp() as f64
        }
        Ok(())
    }

    fn cbf(&mut self, s: &str) -> Result<()> {
        let val = |k| number(field(s, k)?);
        let detector = field(s, "Detector:")?;
        let eiger = detector.contains("EIGER");
        if !eiger && !detector.contains("PILATUS") {
            return Err(FormatError(format!("unsupported CBF detector {detector}")));
        }
        let p = &mut self.panel;
        p.kind = "SENSOR_PAD".into();
        if eiger {
            p.identifier = detector.into()
        }
        let (x, y) = field(s, "Pixel_size")?
            .split_once(" x ")
            .ok_or_else(|| FormatError("invalid Pixel_size".into()))?;
        p.pixel_size = [number(x)? * 1000., number(y)? * 1000.];
        let (x, y) = field(s, "Beam_xy")?
            .trim_start_matches('(')
            .split_once(',')
            .ok_or_else(|| FormatError("invalid Beam_xy".into()))?;
        p.origin = [
            -number(x)? * p.pixel_size[0],
            number(y.split(')').next().unwrap())? * p.pixel_size[1],
            -val("Detector_distance")? * 1000.,
        ];
        p.trusted_range = [0., val("Count_cutoff")?];
        self.beam.wavelength = val("Wavelength")?;
        self.beam.flux = val("Flux").unwrap_or(0.);
        self.beam.transmission = val("Transmission").unwrap_or(1.);
        let (material, line) = if let Ok(line) = field(s, "Silicon") {
            ("Si", line)
        } else {
            ("CdTe", field(s, "CdTe")?)
        };
        p.material = material.into();
        p.thickness = number(
            line.split_once("thickness")
                .ok_or_else(|| FormatError("missing sensor thickness".into()))?
                .1,
        )? * 1000.;
        p.mu = attenuation::mu_at_angstrom(material, self.beam.wavelength)
            .ok_or_else(|| FormatError("no sensor attenuation data".into()))?;
        p.px_mm_strategy = PxMmStrategy::ParallaxCorrectedPxMmStrategy;
        let [w, h] = p.image_size.map(|x| x as i64);
        let (mx, my, gx, gy) = if eiger {
            (1030, 514, 10, 37)
        } else {
            (487, 195, 7, 17)
        };
        if (w + gx) % (mx + gx) != 0 || (h + gy) % (my + gy) != 0 {
            return Err(FormatError("unsupported CBF module layout".into()));
        }
        for x in (mx..w).step_by((mx + gx) as usize) {
            p.mask.push([x, 0, x + gx, h]);
        }
        for y in (my..h).step_by((my + gy) as usize) {
            p.mask.push([0, y, w, y + gy]);
        }
        // APS 19-ID PILATUS3 has the reversed spindle convention.
        if detector.contains("PILATUS3") && detector.contains("S/N 60-0132") {
            self.axis = -1.;
        }
        self.start = val("Start_angle")?;
        self.step = val("Angle_increment")?;
        self.exposure = val("Exposure_period")?;
        if let Some(dt) = s
            .lines()
            .filter_map(|l| l.strip_prefix("# "))
            .find_map(|s| {
                NaiveDateTime::parse_from_str(s, "%Y-%m-%dT%T%.f")
                    .or_else(|_| NaiveDateTime::parse_from_str(s, "%Y/%b/%d %T"))
                    .ok()
            })
        {
            self.epoch = timestamp(dt)
        }
        Ok(())
    }
}
