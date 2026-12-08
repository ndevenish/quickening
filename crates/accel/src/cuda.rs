//! Shared CUDA driver initialization and loading of build-time kernels.

use std::sync::Arc;

pub use cudarc::{cublas, driver};
use driver::{CudaContext, CudaModule};

/// Open the selected device and load an embedded CUDA fat binary.
pub fn load(device: usize, image: &[u8]) -> Result<(Arc<CudaContext>, Arc<CudaModule>), String> {
    // cudarc's dynamic loader panics on a missing driver. Check availability first.
    if !unsafe { driver::sys::is_culib_present() } {
        return Err("CUDA driver library is unavailable".into());
    }
    let ctx = CudaContext::new(device).map_err(|e| format!("CUDA device {device}: {e}"))?;
    let module = ctx
        .load_module(cudarc::nvrtc::Ptx::from_binary(image.to_vec()))
        .map_err(|e| format!("load CUDA kernel image: {e}"))?;
    Ok((ctx, module))
}
