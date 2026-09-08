#!/usr/bin/env python3
"""Build the LEGEND-1000 FLUKA deck from the GDML.

    python3 build_geometry.py                 # simplified GDML, deck, volumes, report
    python3 build_geometry.py --only volumes  # only the RESNUCLEI volumes

Run this again after each change of the input GDML.

pyg4ometry subtracts each daughter from each zone of its mother.  It writes a daughter that
needs more than one body as a group in parentheses.  FLUKA multiplies out these groups, so
a geometry that Geant4 accepts can give a deck that FLUKA refuses.  The germanium alone
costs 108**336.  This script removes most of that cost in the geometry, and the rest in the
way it writes the regions.

The work is in six modules, in the order they run:

  simplify.py    change the geometry, before the conversion
  patches.py     correct or replace parts of the pyg4ometry converter
  envelopes.py   wrap a costly daughter in one body, and fill the gap it leaves
  regions.py     change the FLUKA regions, after the conversion
  deck.py        clean up the deck text, and check it
  volumes.py     region volumes for RESNUCLEI, and the mass per material

The outputs, beside the input GDML:

  l1000_cosmo_simplified.gdml   the geometry as simulated, for a viewer or a diff
  l1000_cosmo.inp               the FLUKA deck
  region_report.json            material names and region names, read by project.py
  region_volumes.json           region volumes for RESNUCLEI WHAT(6)
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pyg4ometry

import deck
import envelopes
import patches
import regions
import simplify as simplify_module
import region_volumes as volumes_module

log = logging.getLogger(__name__)

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import load


def convert(gdml_path: Path, simplified_gdml: Path | None = None) -> tuple:
    """Read the GDML, simplify it, and convert it to a FLUKA registry."""
    log.info("reading %s", gdml_path)
    registry = pyg4ometry.gdml.Reader(str(gdml_path)).getRegistry()
    log.info(
        "loaded %d logical volume(s), %d physical volume(s), %d solid(s)",
        len(registry.logicalVolumeDict), len(registry.physicalVolumeDict),
        len(registry.solidDict),
    )

    simplify_module.simplify(registry)

    # Written before conversion: this is the geometry the deck is built from.
    if simplified_gdml is not None:
        simplify_module.write_simplified_gdml(registry, simplified_gdml)

    patches.patch_elliptical_tube_radius_bug()
    patches.patch_tessellated_solid_guard()
    slab_stats = patches.patch_polycone_slabs()
    prune_stats = patches.patch_daughter_subtraction_pruning()
    envelope_stats = envelopes.patch_daughter_envelopes()

    # bakeTransforms=True is necessary.  Pruning and the envelopes size themselves from
    # Body.mesh(), which ignores an unbaked ROT-DEFI and compares different frames.
    log.info("converting to FLUKA")
    fluka_registry = pyg4ometry.convert.geant4Reg2FlukaReg(registry, bakeTransforms=True)
    log.info("polycone slabs: %s", slab_stats)

    envelopes.build_envelope_regions(fluka_registry, envelope_stats)
    log.info("daughter envelopes: %s", {k: v for k, v in envelope_stats.items()
                                        if k not in ("records", "gaps")})

    # Group before you split.  A crowded region is crowded because its daughters cluster,
    # and one envelope per cluster is cheaper.  A split first puts the pieces under the
    # body limit, and then the grouping skips them.
    gaps = envelope_stats["gaps"] | regions.group_dense_daughters(fluka_registry)
    splits = regions.split_regions_over_body_limit(fluka_registry)
    log.info("subtraction pruning: %s", prune_stats)
    return registry, fluka_registry, {"gaps": gaps, "splits": splits}


def write_deck(fluka_registry, inp: Path, layout: dict) -> list[str]:
    """Write the deck, clean up its text, and return the faults found in it."""
    log.info("writing %s", inp)
    writer = pyg4ometry.fluka.Writer()
    writer.addDetector(fluka_registry)
    writer.write(str(inp))

    log.info("sanitized %d MATERIAL field(s)", deck.sanitize_material_cards(inp))
    log.info("relocated %d MATERIAL card(s)", deck.relocate_material_cards(inp))
    log.info("repaired %d NaN PLA normal(s)", deck.sanitize_geometry_cards(inp))
    log.info("compacted %d over-long body card(s)", deck.compact_body_cards(inp))

    problems, region_names = deck.validate_deck(inp)
    report = inp.with_name("region_report.json")
    report.write_text(json.dumps({
        "report": {"materials": regions.material_names(fluka_registry)},
        "region_names": region_names,
        **layout,
    }, indent=2), encoding="utf-8")
    log.info(
        "wrote %s; %d region(s), %d bodies", report,
        len(fluka_registry.regionDict), len(fluka_registry.bodyDict),
    )
    return problems


def write_volumes(gdml: Path, inp: Path) -> None:
    """Match each region to its GDML volume, and write the volumes and the masses."""
    # The region names come back from the deck, so this stage stands on its own.
    _, region_names = deck._parse_region_section(inp.read_text(encoding="utf-8").splitlines())
    layout = json.loads(inp.with_name("region_report.json").read_text(encoding="utf-8"))
    volumes, masses = volumes_module.compute_volumes(gdml)

    # A region starts with the volume of the GDML volume it was made from.  Then each
    # filler takes its gap out of its mother, a split region shares what is left between
    # its pieces, and a merged piece is the sum of what went into it.  Volume is only ever
    # moved, so the total over the regions of a material stays the GDML total.
    own: dict[str, float] = {}
    for members in layout["merged_from"].values():
        own.update({region: volumes.get(name, 0.0) for region, name in members.items()})
    for region, gdml_name in region_names.items():
        key = gdml_name.split()[0] if gdml_name else ""
        own.setdefault(region, volumes.get(key, 0.0))

    for filler, gap in layout["gaps"].items():
        own[filler] = gap["volume_cm3"]
        own[gap["mother"]] = own.get(gap["mother"], 0.0) - gap["volume_cm3"]
    for name, pieces in layout["splits"].items():
        # Nothing says how the volume divides between the pieces of a split region, and
        # the pieces of one region are scored together anyway.
        share = own.pop(name, 0.0) / len(pieces)
        own.update(dict.fromkeys(pieces, share))

    resolved, missing = {}, []
    for region, gdml_name in region_names.items():
        key = gdml_name.split()[0] if gdml_name else ""
        if key in volumes:
            resolved[region] = {"gdml_name": key, "volume_cm3": own[region]}
        else:
            missing.append(region)
    for piece, members in layout["merged_from"].items():
        resolved[piece] = {
            "gdml_names": sorted({n for n in members.values() if n}),
            "volume_cm3": sum(own.get(region, 0.0) for region in members),
        }
        if piece in missing:
            missing.remove(piece)

    out = inp.with_name("region_volumes.json")
    out.write_text(
        json.dumps({"masses_kg": masses, "regions": resolved}, indent=2), encoding="utf-8"
    )
    log.info("wrote %s: %d volume(s), %d unresolved", out, len(resolved), len(missing))


def main(argv=None) -> int:
    """Write the simplified GDML, the FLUKA deck and the region volumes."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    paths = load()["paths"]
    gdml, inp = paths["raw_geometry"], paths["deck"]
    inp.parent.mkdir(parents=True, exist_ok=True)

    _, fluka_registry, layout = convert(gdml, simplified_gdml=paths["geometry"])
    layout["merged_from"] = regions.merge_all_materials(fluka_registry)
    problems = write_deck(fluka_registry, inp, layout)
    for problem in problems:
        log.error("deck check: %s", problem)
    if problems:
        return 1

    write_volumes(gdml, inp)
    return 0


if __name__ == "__main__":
    sys.exit(main())
