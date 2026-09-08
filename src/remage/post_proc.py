#!/usr/bin/env python3
"""Turn the isotope counts of each run into a production rate.

    pixi run remage-post -- --output-dir <campaign>/out --out gen/remage-production.json

For each run

    rate [1 / (kg yr)] = number of nuclei / exposure,
    exposure [kg yr]   = n_muons / (FI * seconds per year) * target mass,

with FI the musun-gs global intensity, the muon rate through the sampling box.  The value
quoted is the mean over the runs and the uncertainty is the standard error of that mean.
This is the convention of the remage study of L200 and of the FLUKA study, so the three
compare directly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


import h5py
import lh5
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "geom"))
import target_volumes as volumes_module

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load

SECONDS_PER_YEAR = 365.25 * 24 * 3600
SETTINGS = load()
TARGET_OF_VOLUME = SETTINGS["targets"]
PROCESS_BLACKLIST = tuple(SETTINGS["process_blacklist"])

ELEMENTS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr "
    "Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra "
    "Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm"
).split()


def run_counts(path: Path, placed: list[dict]) -> dict:
    """Return the nuclei of one run, by target and (Z, A), and how many were excited."""
    # Reading the whole campaign again takes an hour, so the counts go beside the run.
    cache = path.with_suffix(".counts_by_volume_and_process.json")
    if cache.exists() and cache.stat().st_mtime >= path.stat().st_mtime:
        return json.loads(cache.read_text())

    pdg = lh5.read("/tracks/particle", str(path)).view_as("np").astype(np.int64)
    nucleus = pdg > 1000000000
    nuclei = pdg[nucleus]
    points = np.stack([lh5.read(f"/tracks/{axis}loc", str(path)).view_as("np")[nucleus]
                       for axis in "xyz"], axis=1) * 1000.0  # file in metres, geometry in mm
    target = np.array([TARGET_OF_VOLUME.get(v, "")
                       for v in volumes_module.classify(points, placed)])

    with h5py.File(path, "r") as h5:
        dropped = {int(h5[f"processes/{name}"][()]) for name in h5["processes"]
                   if name in PROCESS_BLACKLIST}
    produced = ~np.isin(lh5.read("/tracks/procid", str(path)).view_as("np")[nucleus], list(dropped))

    # The last digit of 10LZZZAAAI is the excitation level.  A metastable state is added to
    # its ground state, because the FLUKA index is Z and A alone.
    counts = {}
    for name in (*TARGET_OF_VOLUME.values(), ""):
        codes, n = np.unique(nuclei[produced & (target == name)] // 10, return_counts=True)
        counts[name or "elsewhere"] = {f"{(int(c) // 1000) % 1000},{int(c) % 1000}": int(v)
                                       for c, v in zip(codes, n)}
    result = {"counts": counts, "n_nuclei": int(len(nuclei)),
              "n_produced": int(produced.sum()), "n_excited": int((nuclei % 10 != 0).sum())}
    cache.write_text(json.dumps(result))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--geometry", type=Path, default=SETTINGS["paths"]["geometry"])
    args = parser.parse_args()

    files = sorted(args.output_dir.glob("run_*.lh5"))
    settings = args.settings or args.output_dir / "run_settings.json"
    n_muons = json.loads(settings.read_text())["n_muons"]
    live_time_yr = len(files) * n_muons / SETTINGS["run"]["musun_intensity_s"] / SECONDS_PER_YEAR

    placed, mass = volumes_module.load(args.geometry)
    counts, n_all, n_excited = {}, 0, 0
    for i, path in enumerate(files):
        run = run_counts(path, placed)
        n_all += run["n_nuclei"]
        n_excited += run["n_excited"]
        for where, by_isotope in run["counts"].items():
            for key, n in by_isotope.items():
                z, a = (int(v) for v in key.split(","))
                counts.setdefault((where, z, a), np.zeros(len(files)))[i] += n
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{len(files)} runs", flush=True)

    # FLUKA merges the two argons into one region, so report their sum as well.
    masses = {"germanium": mass["germanium"],
              "argon_underground": mass["liquid_argon_underground"],
              "argon_atmospheric": mass["liquid_argon_atmospheric"],
              "argon": mass["liquid_argon_underground"] + mass["liquid_argon_atmospheric"]}
    for (where, z, a), per_run in list(counts.items()):
        if where.startswith("argon_"):
            counts.setdefault(("argon", z, a), np.zeros(len(files)))[:] += per_run

    rows = []
    for (where, z, a), per_run in counts.items():
        target = where if where in masses else None
        row = {"born_in": where, "isotope": f"{ELEMENTS[z] if z < len(ELEMENTS) else z}{a}",
               "z": z, "a": a, "target": target, "n_total": int(per_run.sum())}
        if target:
            exposure = live_time_yr / len(files) * masses[target]  # the same in every run
            rate = per_run / exposure
            row["exposure_kg_yr"] = exposure * len(files)
            row["rate_per_kg_yr"] = float(rate.mean())
            row["rate_unc_per_kg_yr"] = float(rate.std() / np.sqrt(len(rate)))
        rows.append(row)
    rows.sort(key=lambda r: -r.get("rate_per_kg_yr", 0))

    args.out.write_text(json.dumps({
        "n_runs": len(files), "n_nuclei": n_all, "n_excited": n_excited,
        "n_muons": len(files) * n_muons, "live_time_yr": live_time_yr,
        "target_mass_kg": masses, "isotopes": rows}, indent=2) + "\n")
    print(f"{len(files)} runs, {live_time_yr:.4g} yr live time, {n_all} nuclei; wrote {args.out}")
