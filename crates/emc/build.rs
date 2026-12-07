fn main() {
    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    println!("cargo:rerun-if-env-changed=NVCC");
    if std::env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let ptx = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("emc.ptx");
    let status =
        std::process::Command::new(std::env::var_os("NVCC").unwrap_or_else(|| "nvcc".into()))
            .args(["--ptx", "--gpu-architecture=compute_80", "--fmad=false"])
            .arg("src/cuda/kernels.cu")
            .arg("-o")
            .arg(ptx)
            .status()
            .expect("run nvcc (set NVCC to the CUDA compiler path)");
    assert!(status.success(), "compile EMC CUDA kernels");
}
