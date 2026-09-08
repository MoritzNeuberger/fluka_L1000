#!/usr/bin/env python3
"""Run remage once per MUSUN file, in parallel.

    pixi run remage-run -- --physics-list QGSP_BIC_HP
    pixi run remage-run -- --library G4NDL-4.7

One campaign is one hadronic physics list and one neutron library, and it writes to its own
folder, so two campaigns differ in exactly one thing.  config.yaml lists the libraries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load


def run_one(index: int) -> tuple[int, bool]:
    """Run remage on one MUSUN file.  Return the index and whether it worked."""
    output = OUTPUT_DIR / f"run_{index:05d}.lh5"
    if output.exists():
        return index, True
    # The -s option takes a list, so it has to follow the macro name.
    done = subprocess.run(
        ["remage", "--no-banner", "--quiet", "--threads", "1", str(MACRO), "-s",
         f"geometry_file={GEOMETRY}", f"musun_file={MUSUN / f'musun_output_{index}.dat'}",
         f"output_file={output}", f"n_muons={N_MUONS}"],
        capture_output=True, text=True, check=False)
    # remage returns 2 on a warning, and the geometry overlaps warn on every run.
    return index, done.returncode in (0, 2) and output.exists()


if __name__ == "__main__":
    settings = load()
    paths, run = settings["paths"], settings["run"]
    GEOMETRY, MUSUN, N_MUONS = paths["geometry"], paths["musun"], run["n_muons"]
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--physics-list", default="Shielding",
                        choices=settings["physics"]["hadronic_lists"])
    parser.add_argument("--library", default="G4NDL-4.7.1", choices=settings["libraries"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--runs", default=f"0-{run['n_jobs'] - 1}")
    parser.add_argument("--threads", type=int, default=run["threads"])
    args = parser.parse_args()
    MACRO = paths["deck"].parent / f"macro_{args.physics_list}.mac"
    campaign = f"{args.physics_list}-{args.library}"
    OUTPUT_DIR = args.output_dir or paths["remage_out"] / campaign / "out"
    # An empty path means the library that the remage package ships, so leave the
    # environment alone in that case.
    if settings["libraries"][args.library]:
        os.environ["G4NEUTRONHPDATA"] = settings["libraries"][args.library]
    print(f"{campaign}: {os.environ.get('G4NEUTRONHPDATA', 'library of the remage package')}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # post_proc.py needs the muon count for the exposure and cannot read it from a track file.
    (OUTPUT_DIR / "run_settings.json").write_text(json.dumps(
        {"n_muons": N_MUONS, "musun_dataset": MUSUN.name, "geometry": str(GEOMETRY),
         "physics_list": args.physics_list, "library": args.library}, indent=2))

    first, last = (int(v) for v in args.runs.split("-"))
    failed = []
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        for index, worked in pool.map(run_one, range(first, last + 1)):
            if not worked:
                failed.append(index)
                print(f"[warn] run {index} failed", flush=True)
    print(f"{last - first + 1 - len(failed)} of {last - first + 1} runs finished")
