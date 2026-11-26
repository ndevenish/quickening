//! Unit conversion for the NeXus `units` attributes that occur in practice.

/// Scale factor converting `unit` to `target` (`"mm"`, `"deg"`, `"angstrom"`, `"s"`).
/// An empty or missing unit is taken to be the target unit.
pub fn factor(unit: Option<&str>, target: &str) -> Result<f64, String> {
    let u = unit.map(str::trim).unwrap_or("");
    let (kind, value) = match u {
        "" => return Ok(1.0),
        "m" | "metre" | "meter" | "meters" | "metres" => ("length", 1e3),
        "mm" | "millimetre" | "millimeter" | "millimeters" | "millimetres" => ("length", 1.0),
        "cm" => ("length", 10.0),
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometre" | "micrometer" => {
            ("length", 1e-3)
        }
        "nm" | "nanometre" | "nanometer" => ("length", 1e-6),
        "angstrom" | "Angstrom" | "angstroms" | "Å" | "A" => ("length", 1e-7),
        "deg" | "degree" | "degrees" => ("angle", 1.0),
        "rad" | "radian" | "radians" => ("angle", 180.0 / std::f64::consts::PI),
        "s" | "sec" | "second" | "seconds" => ("time", 1.0),
        "ms" | "millisecond" | "milliseconds" => ("time", 1e-3),
        "us" | "µs" | "microsecond" | "microseconds" => ("time", 1e-6),
        "counts" | "count" | "1" | "NX_UNITLESS" => return Ok(1.0),
        other => return Err(format!("unsupported unit '{other}'")),
    };
    let (tkind, tvalue) = match target {
        "mm" => ("length", 1.0),
        "angstrom" => ("length", 1e-7),
        "deg" => ("angle", 1.0),
        "s" => ("time", 1.0),
        other => return Err(format!("unsupported target unit '{other}'")),
    };
    if kind != tkind {
        return Err(format!("cannot convert '{u}' to '{target}'"));
    }
    Ok(value / tvalue)
}

#[cfg(test)]
mod tests {
    use super::factor;

    #[test]
    fn conversions() {
        assert_eq!(factor(Some("m"), "mm").unwrap(), 1000.0);
        assert_eq!(factor(Some("angstrom"), "angstrom").unwrap(), 1.0);
        assert!((factor(Some("nm"), "angstrom").unwrap() - 10.0).abs() < 1e-12);
        assert!(factor(Some("deg"), "mm").is_err());
        assert_eq!(factor(None, "mm").unwrap(), 1.0);
    }
}
