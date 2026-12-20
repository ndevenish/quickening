//! Optional local dxtbx references: one single-frame .expt and matching
//! .sha256 (little-endian signed int32 raw values) per test case.
use dx2rs::{format::sequence, image::Source, serialize};
use sha2::{Digest, Sha256};
use std::{fs, path::PathBuf};

#[test]
fn dxtbx_numbered_frames() {
    let Some(dir) = std::env::var_os("QUICKEN_NUMBERED_REF_DIR") else {
        return;
    };
    let mut count = 0;
    for file in fs::read_dir(dir).unwrap() {
        let path = file.unwrap().path();
        if !path.extension().is_some_and(|s| s == "expt") {
            continue;
        }
        println!("{}", path.display());
        let reference = serialize::read(&path).unwrap();
        let scan = &reference.scans[0];
        let frame = (scan.image_range[0] - 1) as usize;
        let pattern = &reference.imagesets[0].template;
        let width = pattern.matches('#').count();
        let image =
            PathBuf::from(pattern.replace(&"#".repeat(width), &format!("{:0width$}", frame + 1)));
        let actual = sequence::import(&[image]).unwrap();
        let (source, _) = Source::open(&reference, 0).unwrap();
        let source = source.boxed();
        let buf = source.image(frame).unwrap();
        let values = source.value_map().values(&buf);
        let digest = Sha256::digest(bytemuck::cast_slice(&values));
        assert_eq!(
            format!("{digest:x}"),
            fs::read_to_string(path.with_extension("sha256"))
                .unwrap()
                .trim()
        );
        compare(
            serde_json::to_value(&actual.beams).unwrap(),
            serde_json::to_value(&reference.beams).unwrap(),
        );
        assert_eq!(actual.goniometers, reference.goniometers);
        compare(
            serde_json::to_value(&actual.detectors).unwrap(),
            serde_json::to_value(&reference.detectors).unwrap(),
        );
        compare(
            serde_json::to_value(&actual.scans).unwrap(),
            serde_json::to_value(&reference.scans).unwrap(),
        );
        count += 1;
    }
    assert!(count > 0);
}

// Allow floating-point roundoff in geometry, angles and attenuation.
fn compare(a: serde_json::Value, b: serde_json::Value) {
    use serde_json::Value;
    match (a, b) {
        (Value::Array(x), Value::Array(y)) => {
            assert_eq!(x.len(), y.len());
            for (a, b) in x.into_iter().zip(y) {
                compare(a, b)
            }
        }
        (Value::Object(x), Value::Object(mut y)) => {
            assert_eq!(x.len(), y.len());
            for (k, v) in x {
                compare(v, y.remove(&k).unwrap())
            }
        }
        (Value::Number(x), Value::Number(y)) if x.is_f64() => assert!(
            (x.as_f64().unwrap() - y.as_f64().unwrap()).abs() < 1e-10,
            "{x} != {y}"
        ),
        (x, y) => assert_eq!(x, y),
    }
}

struct Fixtures(PathBuf);
impl Fixtures {
    fn new() -> Self {
        let dir = std::env::temp_dir().join(format!("numbered-{}", dx2rs::identifier::new()));
        fs::create_dir(&dir).unwrap();
        Self(dir)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, bytes).unwrap();
        path
    }
}
impl Drop for Fixtures {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

#[test]
fn numbered_smv_sweeps_and_gaps() {
    let dir = Fixtures::new();
    let image = |start| {
        let mut data=format!("{{\nHEADER_BYTES=512;TYPE=unsigned_short;BYTE_ORDER=little_endian;SIZE1=1;SIZE1=2;SIZE2=1;DETECTOR_SN=905;DENZO_XBEAM=3;DENZO_YBEAM=4;PIXEL_SIZE=0.1;DISTANCE=200;WAVELENGTH=1;TIME=2;OSC_START={start};OSC_RANGE=0.5;}}").into_bytes();
        data.resize(512, 0);
        data.extend([0, 1, 255, 255]);
        data
    };
    let a = dir.write("x2_009.img", &image(12.));
    let b = dir.write("x2_010.img", &image(12.5));
    dir.write("x2_012.img", &image(13.5));
    let c = dir.write("x3_001.img", &image(41.));
    let d = dir.write("x4_001.img", &image(51.));
    let list = sequence::import(&[dir.0.join("x2_###.img"), c, d]).unwrap();
    assert_eq!(
        (
            list.beams.len(),
            list.detectors.len(),
            list.goniometers.len()
        ),
        (3, 3, 3)
    );
    for (experiment, index) in list.experiments.iter().zip([0, 1, 2, 2]) {
        assert_eq!(
            (experiment.beam, experiment.detector, experiment.goniometer),
            (Some(index), Some(index), Some(index))
        );
    }
    assert_eq!(
        list.scans.iter().map(|s| s.image_range).collect::<Vec<_>>(),
        [[9, 10], [12, 12], [1, 1], [1, 1]]
    );
    assert_eq!(list.scans[0].oscillation().unwrap(), [12., 12.5]);
    assert_eq!(list.scans[0].batch_offset, 8);
    assert_eq!(list.detectors[0].panels[0].origin, [-4., 3., -200.]);
    assert_eq!(list.detectors[0].panels[0].pedestal, 40.);
    let roundtrip = serialize::from_str(&serialize::to_string(&list).unwrap(), None).unwrap();
    let source = Source::open(&roundtrip, 0).unwrap().0.boxed();
    assert!(source.image(7).is_err());
    assert_eq!(
        source.value_map().values(&source.image(9).unwrap()),
        [256, 65535]
    );
    let explicit = sequence::import(&[b.clone(), a]).unwrap();
    assert_eq!(explicit.scans.len(), 1);
    assert_eq!(explicit.scans[0].image_range, [9, 10]);
    fs::write(b, &image(12.5)[..514]).unwrap();
    assert!(source.image(9).is_err());
    assert!(sequence::import(&[dir.0.join("absent_###.img")]).is_err());
}

#[test]
fn pilatus_signed_values_and_module_mask() {
    let dir = Fixtures::new();
    let n = 981 * 195;
    let mut bytes = format!(
        r#"###CBF: VERSION 1.5
# Detector: PILATUS3 6M, S/N 60-0132
# Pixel_size 172e-6 m x 172e-6 m
# Silicon sensor, thickness 0.001 m
# Exposure_period 0.3 s
# Count_cutoff 1000 counts
# Wavelength 1.0 A
# Detector_distance 0.2 m
# Beam_xy (50.0, 100.0) pixels
# Start_angle 20 deg.
# Angle_increment 0.2 deg.
     conversions="x-CBF_BYTE_OFFSET"
X-Binary-Size: {n}
X-Binary-Element-Type: "signed 32-bit integer"
X-Binary-Element-Byte-Order: LITTLE_ENDIAN
X-Binary-Number-of-Elements: {n}
X-Binary-Size-Fastest-Dimension: 981
X-Binary-Size-Second-Dimension: 195
"#
    )
    .into_bytes();
    bytes.extend([12, 26, 4, 213]);
    let offset = bytes.len();
    bytes.resize(offset + n, 0);
    bytes[offset..offset + 3].copy_from_slice(&[255, 255, 7]);
    let path = dir.write("image_01.cbf", &bytes);
    let list = dx2rs::format::open(&path).unwrap().experiments().unwrap();
    assert_eq!(list.detectors[0].panels[0].mask, [[487, 0, 494, 195]]);
    assert_eq!(list.goniometers[0].rotation_axis, [-1., 0., 0.]);
    let source = Source::open(&list, 0).unwrap().0.boxed();
    let buf = source.image(0).unwrap();
    assert_eq!(&source.value_map().values(&buf)[..3], [-1, -2, 5]);
    bytes.pop();
    fs::write(path, bytes).unwrap();
    assert!(source.image(0).is_err());
}

#[test]
fn mmx_bias_and_tiff_layout() {
    let dir = Fixtures::new();
    let mut d = vec![0u8; 4096];
    d[..4].copy_from_slice(b"II*\0");
    d[1028..1032].copy_from_slice(b"MMX\0");
    let tags: [(u16, i32); 9] = [
        (256, 2),
        (257, 1),
        (258, 16),
        (259, 1),
        (273, 4096),
        (274, 1),
        (278, 1),
        (279, 4),
        (34710, 1024),
    ];
    d[8] = tags.len() as u8;
    for (i, (tag, value)) in tags.into_iter().enumerate() {
        let j = 10 + 12 * i;
        d[j..j + 2].copy_from_slice(&tag.to_le_bytes());
        d[j + 2] = 4;
        d[j + 4] = 1;
        d[j + 8..j + 12].copy_from_slice(&value.to_le_bytes());
    }
    for (pos, v) in [
        (4, 8i32),
        (1104, 2),
        (1108, 1),
        (1112, 2),
        (1116, 4),
        (1120, 16),
        (1128, 65535),
        (1136, 1),
        (1664, 220000),
        (1756, 4),
        (1760, 500),
        (1796, 73242),
        (1800, 73242),
        (1804, 10000),
        (1932, 100000),
    ] {
        d[pos..pos + 4].copy_from_slice(&v.to_le_bytes());
    }
    d.extend([0, 0, 11, 0]);
    let path = dir.write("sweep.001", &d);
    let list = sequence::import(std::slice::from_ref(&path)).unwrap();
    assert_eq!(list.detectors[0].panels[0].trusted_range, [-10., 65525.]);
    let source = Source::open(&list, 0).unwrap().0.boxed();
    assert_eq!(
        source.value_map().values(&source.image(0).unwrap()),
        [-10, 1]
    );
    d[10 + 3 * 12 + 8] = 5;
    fs::write(path, d).unwrap();
    assert!(source.image(0).is_err());
}
