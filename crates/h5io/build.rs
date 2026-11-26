//! Fail the build with a clear message unless HDF5 >= 2.0 (decided; no 1.x code paths).

fn main() {
    let versions: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| k.strip_prefix("DEP_HDF5_VERSION_").map(String::from))
        .collect();
    let major = versions
        .iter()
        .filter_map(|v| v.split('_').next()?.parse::<u32>().ok())
        .max();
    match major {
        Some(m) if m >= 2 => {}
        Some(_) => panic!(
            "quicken requires HDF5 >= 2.0, found {}. Point HDF5_DIR at an HDF5 2.x install.",
            versions.join(", ").replace('_', ".")
        ),
        None => println!("cargo::warning=could not determine the HDF5 version"),
    }
    println!("cargo::rerun-if-env-changed=HDF5_DIR");
}
