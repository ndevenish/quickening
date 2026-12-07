use std::{env, path::PathBuf, process::Command};

fn main() {
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let image = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join("emc.fatbin");
    let nvcc = env::var_os("NVCC").map(PathBuf::from).unwrap_or_else(|| {
        let default =
            PathBuf::from(env::var_os("CUDA_HOME").unwrap_or_else(|| "/usr/local/cuda".into()))
                .join("bin/nvcc");
        if default.is_file() {
            default
        } else {
            PathBuf::from("nvcc")
        }
    });
    let status = Command::new(nvcc)
        .args([
            "--fatbin",
            "--generate-code=arch=compute_80,code=[sm_80,compute_80]",
            "--generate-code=arch=compute_90,code=sm_90",
            // Keep the image readable by drivers older than the build toolkit.
            "--no-compress",
            "--fmad=false",
        ])
        .arg("src/cuda/kernels.cu")
        .arg("-o")
        .arg(image)
        .status()
        .expect("run nvcc (set NVCC to the CUDA compiler path)");
    assert!(status.success(), "compile EMC CUDA kernels");
}
