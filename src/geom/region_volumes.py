"""Region volumes for RESNUCLEI, and the mass per material."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pyg4ometry
from pyg4ometry import config as pyg4config

from simplify import MM3_PER_CM3, simplify

log = logging.getLogger(__name__)

def _revolution_volume_mm3(solid) -> float:
    """Integrate a polycone profile exactly, independent of the mesh slice count."""
    radii = np.array([solid.evaluateParameter(p) for p in solid.pR], dtype=float)
    zs = np.array([solid.evaluateParameter(p) for p in solid.pZ], dtype=float)
    next_r, next_z = np.roll(radii, -1), np.roll(zs, -1)
    full = abs(np.pi * np.sum((next_z - zs) * (radii**2 + radii * next_r + next_r**2) / 3.0))
    return float(full * solid.evaluateParameter(solid.pDPhi) / (2 * np.pi))


def _solid_volume_mm3(solid, cache: dict[str, float]) -> float:
    if solid.name not in cache:
        # The 32-slice mesh underestimates a polycone by 0.64 %, which would bias every
        # RESNUCLEI volume.  Integrate the profile instead.
        cache[solid.name] = (
            _revolution_volume_mm3(solid)
            if solid.type in ("GenericPolycone", "Polycone")
            else float(solid.mesh().volume())
        )
    return cache[solid.name]


def compute_volumes(gdml_path: Path, slices: int = 32) -> tuple[dict[str, float], dict[str, float]]:
    """Return the net volume in cm^3 of each GDML volume, and the mass in kg per material."""
    # The rates need the mass of the target as simulated, after the simplifications.
    pyg4config.setGlobalMeshSliceAndStack(slices)

    registry = pyg4ometry.gdml.Reader(str(gdml_path)).getRegistry()
    # The deck is built from the simplified registry, so the volumes have to be too.
    simplify(registry)

    cache: dict[str, float] = {}
    net: dict[str, float] = {}
    for lv in registry.logicalVolumeDict.values():
        own = _solid_volume_mm3(lv.solid, cache)
        daughters = sum(
            _solid_volume_mm3(pv.logicalVolume.solid, cache) for pv in lv.daughterVolumes
        )
        net[lv.name] = (own - daughters) / MM3_PER_CM3
        if net[lv.name] < 0:
            log.warning(
                "%s: daughters (%.1f cm^3) exceed the mother (%.1f cm^3); "
                "clamping to 0 -- check for overlapping placements",
                lv.name, daughters / MM3_PER_CM3, own / MM3_PER_CM3,
            )
            net[lv.name] = 0.0

    # Regions are named after physical volumes; every placement of an LV has that LV's
    # net volume.
    for pv in registry.physicalVolumeDict.values():
        net[pv.name] = net[pv.logicalVolume.name]

    masses: dict[str, float] = {}
    for pv in registry.physicalVolumeDict.values():
        lv = pv.logicalVolume
        try:
            density = float(lv.material.density)
        except (AttributeError, TypeError, ValueError):
            continue
        masses[lv.material.name] = (
            masses.get(lv.material.name, 0.0) + net[lv.name] * density / 1000.0
        )

    for name, kg in sorted(masses.items(), key=lambda row: -row[1])[:6]:
        log.info("mass of %s as simplified: %.1f kg", name, kg)
    return net, masses


