//! The same simulation gives the same frames whatever the thread count, and the same
//! bytes as when this test was written (docs/sim.md §1).

use quicken_sim::config::{
    Background, Beamstop, Config, ICE_RINGS, Mode, Ring, RotationConfig, Scale, StillsConfig,
};
use quicken_sim::{Simulation, detector, structure};

fn p1() -> structure::P1 {
    // A P 21 21 21 cell with Wilson-like intensities from a fixed formula.
    let input = structure::Input {
        hall: " P 2ac 2ab".into(),
        cell: [38.0, 42.0, 51.0, 90.0, 90.0, 90.0],
        anomalous: false,
        hkl: (1..12)
            .flat_map(|h| (0..12).flat_map(move |k| (0..14).map(move |l| [h, k, l])))
            .collect(),
        intensity: (0..11 * 12 * 14)
            .map(|i| 1000.0 * (1.0 + ((i * 7919) % 101) as f64) / 50.0)
            .collect(),
    };
    structure::expand(
        &input,
        &structure::Options {
            d_min: 2.0,
            fill_missing: true,
            b_extra: 20.0,
            seed: 5,
        },
    )
    .unwrap()
}

fn config(mode: Mode) -> Config {
    let detector = detector::preset("eiger2_1m").unwrap().clone();
    Config {
        seed: 42,
        mode,
        wavelength: 0.9762,
        polarization: 0.999,
        divergence_deg: 0.02,
        beam_size_mm: 0.01,
        beam_centre: [489.0, 556.0],
        saturation_value: detector.saturation_value,
        detector,
        distance: 60.0,
        bit_depth: 32,
        exposure_time: 0.01,
        mosaicity_deg: 0.05,
        d_min: 2.0,
        background: Background {
            air: 0.3,
            rings: ICE_RINGS
                .iter()
                .map(|&(d, rel)| Ring {
                    d,
                    width: 0.003,
                    intensity: rel,
                })
                .collect(),
            beamstop: Some(Beamstop {
                radius_mm: 2.0,
                arm_angle_deg: 45.0,
                arm_width_mm: 1.0,
                transmission: 0.0,
            }),
        },
        scale: Scale::Fixed(1.0),
    }
}

fn frames(cfg: &Config, threads: usize) -> Vec<Vec<u8>> {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap();
    pool.install(|| {
        let sim = Simulation::new(cfg.clone(), p1());
        let mut out = Vec::new();
        sim.run(
            |i, f| {
                assert_eq!(i, out.len());
                out.push(f.to_vec());
                Ok(())
            },
            None,
            &|_| {},
        )
        .unwrap();
        out
    })
}

/// FNV-1a over every frame.
fn checksum(frames: &[Vec<u8>]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for b in frames.iter().flatten() {
        h ^= u64::from(*b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn stills() -> Config {
    config(Mode::Stills(StillsConfig {
        n_images: 6,
        hit_rate: 0.8,
        size_sigma: 0.5,
        cell_sigma: 0.002,
        domain_size: 2000.0,
        bandwidth: 0.0003,
        wavelength_sigma: 0.001,
    }))
}

fn rotation() -> Config {
    config(Mode::Rotation(RotationConfig {
        axis: [1.0, 0.0, 0.0],
        start: 10.0,
        width: 0.2,
        n_images: 5,
        orientation: None,
        scale_variation: 0.2,
    }))
}

#[test]
fn stills_independent_of_threads() {
    let cfg = stills();
    let a = frames(&cfg, 1);
    let b = frames(&cfg, 5);
    assert_eq!(a, b);
}

#[test]
fn rotation_independent_of_threads() {
    let cfg = rotation();
    let a = frames(&cfg, 1);
    let b = frames(&cfg, 3);
    assert_eq!(a, b);
}

/// The frames of a fixed simulation, pinned. A change here means the data for a given
/// seed changed: fine when deliberate (update the value and say so in the commit), a
/// bug when not, and on another architecture a determinism failure (docs/sim.md §1).
#[test]
fn pinned_checksums() {
    let s = checksum(&frames(&stills(), 2));
    let r = checksum(&frames(&rotation(), 2));
    assert_eq!(
        (s, r),
        (0x1d47_94b2_03f0_dff2, 0xf9ed_9c9a_8bf3_aeaf),
        "stills {s:#018x}, rotation {r:#018x}"
    );
}

#[test]
fn signal_is_drawn() {
    // A sanity check of the frames: decode one and find counts well above background.
    let f = frames(&rotation(), 2);
    let mut px = vec![0u8; 1028 * 1062 * 4];
    quicken_codecs::bslz4::decode(&f[2], 4, &mut px).unwrap();
    let v: Vec<u32> = px
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes(*c))
        .collect();
    let gaps = v.iter().filter(|&&x| x == u32::MAX).count();
    assert_eq!(gaps, 1028 * 38);
    let bright = v.iter().filter(|&&x| x > 20 && x != u32::MAX).count();
    assert!(bright > 50, "{bright} bright pixels");
}
