#!/usr/bin/env python3
"""Write one FLUKA input per MUSUN file.

    pixi run fluka-jobs

Each job is the geometry deck, one RESNUCLEI card per target region, and the runtime cards.
The MUSUN file is not named here: source_musun.f reads it from the environment, so every
job shares one executable.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load


def target_regions(deck: str, materials: dict[str, str]) -> tuple[list[str], list[str]]:
    """Return the germanium and the liquid argon regions of the deck."""
    germanium, argon = [], []
    for line in deck.splitlines():
        if not line.startswith("ASSIGNMA"):
            continue
        material, region = line.split()[1:3]
        name = materials.get(material, material).lower()
        if "germanium" in name:
            germanium.append(region)
        elif "argon" in name:
            argon.append(region)
    return germanium, argon


def resnuclei_cards(germanium: list[str], argon: list[str]) -> list[str]:
    """Return one RESNUCLEI card per target region."""
    # WHAT(1)=3 scores every residual nucleus, WHAT(2)=0 writes the matrix into the .out,
    # and WHAT(6) is the region volume.  It stays at 1 cm3: RESNUCLEI divides the counts by
    # it and post_proc.py multiplies the same number back, so it cancels.  The SDUM is ten
    # characters and has to stay unique, which is what lets post_proc split Ge from Ar.
    cards = ["* RESNUCLEI scorers, one detector per Ge and per LAr region"]
    for prefix, regions in (("GE", germanium), ("AR", argon)):
        cards += [f"RESNUCLEI 3.0 0.0 0.0 0.0 {region} 1.0 {(prefix + region)[:10]}"
                  for region in regions]
    return cards


def runtime_cards(seed: int, first: str, last: str, n_primaries: int) -> list[str]:
    """Return the physics, the source and the run control cards."""
    return [
        "DEFAULTS 0.0 0.0 0.0 0.0 0.0 0.0 PRECISIO",
        "* SOURCE overrides the beam, but BEAM still sets the top of the cross-section",
        "* tabulation: musun-gs samples up to 1E6 GeV.",
        "BEAM -1000000.0 0.0 0.0 0.0 0.0 0.0 MUON-",
        "SOURCE 0.0 0.0 0.0 0.0 0.0 0.0 MUSUN",
        f"MUPHOTON 1.0 0.0 0.0 {first} {last} 1.0",
        f"PHOTONUC 1.0 0.0 0.0 {first} {last} 1.0 0.0 ELECTNUC",
        "IONTRANS -2.0",
        "PHYSICS 1.0 0.0 0.0 0.0 0.0 0.0 COALESCE",
        "PHYSICS 2.0 0.0 0.0 0.0 0.0 0.0 EM-DISSO",
        "PHYSICS 3.0 0.0 0.0 0.0 0.0 0.0 EVAPORAT",
        f"RANDOMIZE 1.0 {seed}",
        f"START {n_primaries}",
        "STOP",
    ]


if __name__ == "__main__":
    settings = load()
    paths, run = settings["paths"], settings["run"]
    deck = paths["deck"].read_text()
    # build.py writes the material map under "report", with the region names beside it.
    materials = json.loads(paths["region_report"].read_text())["report"]["materials"]
    germanium, argon = target_regions(deck, materials)
    print(f"{len(germanium)} germanium and {len(argon)} argon regions")

    shorts = sorted(materials)
    body = deck.rstrip().removesuffix("STOP").rstrip() + "\n"
    for index in range(run["n_jobs"]):
        job = paths["fluka_jobs"] / f"musun-{index:05d}"
        job.mkdir(parents=True, exist_ok=True)
        # The seed is the index, so a run can be repeated exactly.
        cards = (resnuclei_cards(germanium, argon)
                 + runtime_cards(index + 1, shorts[0], shorts[-1], run["n_muons"]))
        (job / "fluka_input.inp").write_text(body + "\n".join(cards) + "\n")
    print(f"wrote {run['n_jobs']} jobs under {paths['fluka_jobs']}")
