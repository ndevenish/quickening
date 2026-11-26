//! `cargo run -p quicken-nxsubset --example subset -- INPUT.nxs OUTPUT.nxs 1,5,7-9`:
//! write the given 1-based images of INPUT to OUTPUT (in the same folder).

use std::path::Path;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let [input, output, images] = &args[..] else {
        eprintln!("usage: subset INPUT.nxs OUTPUT.nxs 1,5,7-9");
        std::process::exit(2);
    };
    let mut frames = Vec::new();
    for part in images.split(',') {
        let (a, b) = part.split_once('-').unwrap_or((part, part));
        let (a, b): (usize, usize) = (a.parse().expect("image"), b.parse().expect("image"));
        frames.extend(a - 1..b);
    }
    match quicken_nxsubset::write(Path::new(input), Path::new(output), &frames) {
        Ok(r) => println!("{r:#?}"),
        Err(e) => {
            eprintln!("{e}");
            std::process::exit(1);
        }
    }
}
