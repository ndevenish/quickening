//! Time the GPU matrix screen over a real frame store (docs/quicken-emc-plan.md,
//! packet 13): every frame against the Laue group's zone at `--order`, keeping `--top`.
//!
//!   emc_screen_time --cell a,b,c,al,be,ga --space-group SG [--mtz MERGED.mtz]
//!                   [--order 25] [--d-min 6] [--top 1000] [--frames N] <frames.h5>
//!
//! The model is the one `quicken emc` seeds (radius 0.35/a_max, dense storage), from the
//! MTZ when given. Prints the pairs (orientation × pixel × frame) per second.

fn run() -> Result<(), String> {
    use quicken_emc::{
        cuda::Cuda,
        model::Storage,
        sampling::Sampling,
        seed::from_cell_with_step,
        store::FrameStore,
        symmetry::{b_matrix, laue_rotations},
    };
    use quicken_index::symmetry::SpaceGroup;
    use std::{path::PathBuf, time::Instant};
    let floats = |v: Option<String>| -> Vec<f64> {
        v.unwrap_or_default()
            .split(',')
            .filter_map(|x| x.parse().ok())
            .collect()
    };
    let mut args = std::env::args().skip(1);
    let (mut cell, mut sg, mut mtz, mut input) = (None, None, None, None);
    let (mut order, mut d_min, mut top, mut frames) = (25u32, 6., 1000usize, usize::MAX);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--cell" => cell = <[f64; 6]>::try_from(floats(args.next())).ok(),
            "--space-group" => sg = args.next(),
            "--mtz" => mtz = args.next().map(PathBuf::from),
            "--order" => order = floats(args.next())[0] as u32,
            "--d-min" => d_min = floats(args.next())[0],
            "--top" => top = floats(args.next())[0] as usize,
            "--frames" => frames = floats(args.next())[0] as usize,
            _ if !arg.starts_with("--") => input = Some(PathBuf::from(arg)),
            _ => return Err(format!("unknown option {arg}")),
        }
    }
    let (Some(cell), Some(sg), Some(input)) = (cell, sg, input) else {
        return Err("usage: emc_screen_time --cell ... --space-group SG <frames.h5>".into());
    };
    let group = SpaceGroup::from_name(&sg)?;
    let rotations = laue_rotations(&group, &b_matrix(cell)?)?;
    let started = Instant::now();
    let mut store = FrameStore::read(&input)?;
    store.frames.truncate(frames);
    let pixels = store.table.prefix_for(d_min);
    let longest = cell[..3].iter().copied().fold(0., f64::max);
    let radius = 0.35 / longest;
    let model = from_cell_with_step(
        cell,
        &group,
        d_min,
        radius,
        radius / 2.,
        None,
        Storage::Dense,
        11,
        mtz.as_deref().map(|p| (p, "IMEAN")),
    )?;
    let sampling = Sampling::zone(order, &rotations);
    eprintln!(
        "{} frames, {pixels} pixels to {d_min} Å, {} samples; read in {:.1} s",
        store.frames.len(),
        sampling.len(),
        started.elapsed().as_secs_f64()
    );
    let cuda = Cuda::new(0)?;
    let started = Instant::now();
    let rows = cuda.top_orientations(&model, &store, &sampling, d_min, top, f32::INFINITY)?;
    let seconds = started.elapsed().as_secs_f64();
    let pairs = sampling.len() as f64 * pixels as f64 * rows.len() as f64;
    println!(
        "screen of {} frames × {} samples × {pixels} pixels, top {top}: {seconds:.1} s, {:.2e} pairs/s",
        rows.len(),
        sampling.len(),
        pairs / seconds
    );
    Ok(())
}

fn main() {
    if let Err(error) = run() {
        eprintln!("emc_screen_time: {error}");
        std::process::exit(1);
    }
}
