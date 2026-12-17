"""Run one scaling command with pinned affinity and simultaneous tree PSS."""
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import psutil


def main():
    command = sys.argv[1:]
    inputs = {}
    for arg in command:
        if arg.endswith((".expt", ".refl")) and Path(arg).is_file():
            with open(arg, "rb") as stream:
                inputs[arg] = hashlib.file_digest(stream, "sha256").hexdigest()
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    peak = 0
    start = time.monotonic()
    with subprocess.Popen(command, env=env, stdout=sys.stderr) as child:
        root = psutil.Process(child.pid)
        while child.poll() is None:
            total = 0
            for proc in [root, *root.children(recursive=True)]:
                try:
                    total += proc.memory_full_info().pss
                except psutil.NoSuchProcess:
                    pass
            peak = max(peak, total)
            time.sleep(0.1)
    if child.returncode:
        raise SystemExit(child.returncode)
    print(json.dumps(dict(command=command, sha256=inputs, peak_pss=peak,
                          seconds=time.monotonic()-start, cpu=sorted(os.sched_getaffinity(0)),
                          host=platform.machine())))


if __name__ == "__main__":
    main()
