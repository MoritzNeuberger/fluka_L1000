#!/usr/bin/env python3
"""Compile the source once, then run one FLUKA job per MUSUN file.

    FLUKA_BIN=/path/to/fluka4-5.1/bin pixi run fluka-run

One executable serves every job, because source_musun.f reads the MUSUN file from the
environment.  The old campaign built and linked 97 MB per job and filled /tmp doing it.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load

SOURCE = Path(__file__).resolve().parent / "source_musun.f"
END_OF_RUN = "End of FLUKA v4 run"  # rfluka exits 0 even when FLUKA stops early

# Read at import, not in __main__: a worker process re-imports this file, and anything set
# under __main__ is missing there.  Python 3.14 no longer forks by default.
SETTINGS = load()
JOBS = SETTINGS["paths"]["fluka_jobs"]
MUSUN = SETTINGS["paths"]["musun"]
FLUKA_BIN = SETTINGS["paths"]["fluka_bin"]
EXECUTABLE = JOBS / "fluka_source"


def run_one(index: int) -> tuple[int, bool]:
    """Run one job.  Return the index and whether FLUKA reached the end of the run."""
    job = JOBS / f"musun-{index:05d}"
    output = job / "fluka_input001.out"
    if output.exists() and END_OF_RUN in output.read_text(errors="ignore"):
        return index, True
    subprocess.run([str(FLUKA_BIN / "rfluka"), "-N0", "-M1", "-e", str(EXECUTABLE),
                    "fluka_input.inp"], cwd=job, capture_output=True, check=False,
                   env=os.environ | {"MUSUN_FILE": str(MUSUN / f"musun_output_{index}.dat")})
    return index, output.exists() and END_OF_RUN in output.read_text(errors="ignore")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    run = SETTINGS["run"]
    parser.add_argument("--runs", default=f"0-{run['n_jobs'] - 1}")
    parser.add_argument("--threads", type=int, default=run["threads"])
    args = parser.parse_args()

    JOBS.mkdir(parents=True, exist_ok=True)
    # fff writes the object file beside the source, so the source has to sit in the build
    # directory.  It also treats every argument as a source file, so it takes no flags.
    shutil.copy(SOURCE, JOBS / SOURCE.name)
    subprocess.run([str(FLUKA_BIN / "fff"), SOURCE.name], cwd=JOBS, check=True)
    subprocess.run([str(FLUKA_BIN / "ldpmqmd"), "-o", str(EXECUTABLE), "source_musun.o"],
                   cwd=JOBS, check=True)
    print(f"built {EXECUTABLE}")

    first, last = (int(v) for v in args.runs.split("-"))
    failed = []
    with ProcessPoolExecutor(max_workers=args.threads) as pool:
        for index, worked in pool.map(run_one, range(first, last + 1)):
            if not worked:
                failed.append(index)
                print(f"[warn] run {index} did not reach the end of the run", flush=True)
    print(f"{last - first + 1 - len(failed)} of {last - first + 1} runs finished")
