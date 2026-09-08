#!/usr/bin/env python3
"""Turn the RESNUCLEI matrices of each FLUKA run into a production rate.

    pixi run fluka-post -- --out gen/fluka-production.json

RESNUCLEI writes its matrices into the .out file, so nothing else is read.  The counts are
nuclei per cm^3 per primary, and multiplying by the detector volume that FLUKA reports back
turns them into a count again, whatever volume the card asked for.

    rate [1 / (kg yr)] = nuclei per primary * FI * seconds per year / target mass

with FI the musun-gs global intensity.  The muon count cancels.  The value quoted is the
mean over the runs and the uncertainty is the standard error of that mean, which is the
convention of the remage half.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load

SECONDS_PER_YEAR = 365.25 * 24 * 3600

DETECTOR = re.compile(r"Res\.\s*nuclei\s*n\.\s*(\d+)\s*\"([^\"]*)\".*region n\.\s*(\d+)")
VOLUME = re.compile(r"detector volume:\s*([-+]?\d+\.\d+E[-+]\d+)\s*cm\*\*3")
RANGE = re.compile(r"Max\.\s*Z:\s*(\d+),\s*Max\.\s*N-Z:\s*(-?\d+)\s*Min\.\s*N-Z:\s*(-?\d+)")
K_VALUE = re.compile(r"k:\s*(-?\d+)")
NUMBER = re.compile(r"[-+]?\d+\.\d+E[-+]\d+")

ELEMENTS = (
    "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn "
    "Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd"
).split()


@dataclass
class Matrix:
    z_axis: np.ndarray
    n_axis: np.ndarray
    values: np.ndarray


def _grid(raw: np.ndarray, k: int) -> Matrix:
    """Put the FLUKA (Z, N-Z) matrix onto a (Z, N) grid."""
    # FLUKA indexes the columns by m, and N = Z + m + k, so each row moves right by one
    # more column than the row above it.
    z_count, m_count = raw.shape
    n_min = max(2 + k, 0)
    n_axis = np.arange(n_min, z_count + m_count + k + 1)
    column = np.add.outer(np.arange(z_count), np.arange(m_count)) + 2 + k - n_min
    row = np.repeat(np.arange(z_count), m_count).reshape(z_count, m_count)
    keep = (column >= 0) & (column < n_axis.size)
    values = np.zeros((z_count, n_axis.size))
    values[row[keep], column[keep]] = raw[keep]
    return Matrix(np.arange(1, z_count + 1), n_axis, values)


def _combine(matrices: list[Matrix]) -> Matrix:
    """Add matrices onto the grid that covers all of them."""
    z_axis = np.unique(np.concatenate([m.z_axis for m in matrices]))
    n_axis = np.unique(np.concatenate([m.n_axis for m in matrices]))
    values = np.zeros((z_axis.size, n_axis.size))
    for matrix in matrices:
        values[np.ix_(np.searchsorted(z_axis, matrix.z_axis),
                      np.searchsorted(n_axis, matrix.n_axis))] += matrix.values
    return Matrix(z_axis, n_axis, values)


def run_matrices(out: Path) -> dict[str, Matrix]:
    """Return one matrix per target, summed over that target's RESNUCLEI detectors."""
    lines = out.read_text(encoding="utf-8", errors="ignore").splitlines()
    found: dict[str, list[Matrix]] = {"GE": [], "AR": []}
    i = 0
    while i < len(lines):
        header = DETECTOR.search(lines[i])
        if not header:
            i += 1
            continue
        name = header.group(2).strip()
        volume = z_max = m_count = k = start = None
        j = i + 1
        while j < len(lines) and not DETECTOR.search(lines[j]):
            if volume is None and (hit := VOLUME.search(lines[j])):
                volume = float(hit.group(1))
            if z_max is None and (hit := RANGE.search(lines[j])):
                z_max, m_count = int(hit.group(1)), int(hit.group(2)) - int(hit.group(3)) + 1
            if "Data follow in a matrix" in lines[j]:
                hit = K_VALUE.search(lines[j])
                k, start = (int(hit.group(1)) if hit else -5), j
                break
            j += 1
        if start is None or None in (volume, z_max, m_count):
            i = max(j, i + 1)
            continue

        values: list[float] = []
        p = start + 1
        while p < len(lines) and len(values) < z_max * m_count:
            if DETECTOR.search(lines[p]):
                break
            values.extend(float(x) for x in NUMBER.findall(lines[p]))
            p += 1
        if len(values) >= z_max * m_count:
            raw = np.array(values[:z_max * m_count]).reshape((z_max, m_count), order="F")
            grid = _grid(raw, k)
            # RESNUCLEI divides by the detector volume, so multiplying it back gives a count.
            found.setdefault(name[:2], []).append(
                Matrix(grid.z_axis, grid.n_axis, grid.values * volume))
        i = p
    return {target: _combine(m) for target, m in found.items() if m}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    settings = load()
    parser.add_argument("--jobs", type=Path, default=settings["paths"]["fluka_jobs"])
    parser.add_argument("--masses", type=Path, default=settings["paths"]["masses"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pattern", default="musun-*/fluka_input001.out")
    args = parser.parse_args()

    intensity, n_primaries = settings["run"]["musun_intensity_s"], settings["run"]["n_muons"]
    masses = json.loads(args.masses.read_text())
    per_run: dict[str, list[Matrix]] = {}
    for i, out in enumerate(sorted(args.jobs.glob(args.pattern))):
        for target, matrix in run_matrices(out).items():
            per_run.setdefault(target, []).append(matrix)
        if (i + 1) % 100 == 0:
            print(f"  {i + 1} runs", flush=True)

    result = {}
    for target, name in (("GE", "germanium"), ("AR", "argon")):
        if target not in per_run:
            continue
        runs = per_run[target]
        total = _combine(runs)
        # The matrix is already nuclei per primary, so the muon count cancels here.
        scale = intensity * SECONDS_PER_YEAR / masses[name]
        rows = []
        for zi, z in enumerate(total.z_axis):
            for ni, n in enumerate(total.n_axis):
                if total.values[zi, ni] <= 0:
                    continue
                spread = np.array([m.values[zi, ni] if zi < m.values.shape[0]
                                   and ni < m.values.shape[1] else 0.0 for m in runs])
                rows.append({
                    "z": int(z), "a": int(z + n),
                    "isotope": f"{ELEMENTS[z] if z < len(ELEMENTS) else z}{int(z + n)}",
                    "per_primary": float(total.values[zi, ni] / len(runs)),
                    "rate_per_kg_yr": float(spread.mean() * scale),
                    "rate_unc_per_kg_yr": float(spread.std() / np.sqrt(len(runs)) * scale),
                })
        rows.sort(key=lambda r: -r["rate_per_kg_yr"])
        result[name] = {"n_jobs": len(runs), "target_mass_kg": masses[name],
                        "live_time_yr": len(runs) * n_primaries / intensity / SECONDS_PER_YEAR,
                        "isotope_rates": rows}
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {args.out}")
