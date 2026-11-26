#!/bin/bash
# Run the CI checks locally, against the same micromamba environment as GitHub Actions
# (environment.yml): HDF5 >= 2.0 and the filter plugins (hdf5plugin).
#
# Usage: tools/ci.sh            # create/update the env, then fmt, clippy, test
#        QUICKEN_CI_ENV=name tools/ci.sh
# In CI the environment is already active (MAMBA_ROOT_PREFIX/CONDA_PREFIX set by
# setup-micromamba), so it is only created here when running locally.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$root"
env_name="${QUICKEN_CI_ENV:-quicken-ci}"

if [ -z "${GITHUB_ACTIONS:-}" ]; then
  command -v micromamba >/dev/null || { echo "micromamba not found" >&2; exit 1; }
  if ! micromamba env list | awk '{print $1}' | grep -qx "$env_name"; then
    micromamba create -y -n "$env_name" -f environment.yml
  fi
  prefix="$(micromamba env list --json | python3 -c "
import json, sys, os
envs = json.load(sys.stdin)['envs']
print(next(e for e in envs if os.path.basename(e) == '$env_name'))")"
  # A separate target dir, so switching HDF5 installs doesn't rebuild the dev tree.
  export CARGO_TARGET_DIR="$root/target/ci"
else
  prefix="${CONDA_PREFIX:?setup-micromamba should activate the environment}"
fi

export HDF5_DIR="$prefix"
export HDF5_PLUGIN_PATH="$("$prefix/bin/python" -c 'import hdf5plugin; print(hdf5plugin.PLUGIN_PATH)')"
# The binaries link the environment's libhdf5 at run time too.
export DYLD_FALLBACK_LIBRARY_PATH="$prefix/lib${DYLD_FALLBACK_LIBRARY_PATH:+:$DYLD_FALLBACK_LIBRARY_PATH}"
export LD_LIBRARY_PATH="$prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export RUSTFLAGS="${RUSTFLAGS:--D warnings}"

echo "HDF5_DIR=$HDF5_DIR"
echo "HDF5_PLUGIN_PATH=$HDF5_PLUGIN_PATH"
cargo fmt --all --check
cargo clippy --all-targets
cargo test
