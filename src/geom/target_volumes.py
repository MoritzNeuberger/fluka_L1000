"""Which volume of the geometry a nucleus was born in.

The remage Track output records the production vertex, not the volume, so the volume has to
be recovered from the point.  FLUKA gets this for free: RESNUCLEI scores one region at a
time and never sees another material.  Without it the remage counts of an isotope that the
copper or the steel among the detectors can also make -- Cu, Zn, Ga, and P through Cl --
hold whatever those structures produced, divided by the germanium or the argon mass.

Only the argon and what sits inside it can be a target, so only that tree is tested: the
atmospheric argon, the underground argon within it, and their 929 daughters.  The innermost
volume containing a point wins, so a nucleus born in a PEN plate or a copper rod is neither
germanium nor argon, and one born in the water tank is outside the tree altogether.

Every solid in that tree is a polycone or a tube, both symmetric about their own z, so the
test is a point in a polygon of the (r, z) half plane with a phi range beside it.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyg4ometry
from pyg4ometry.gdml import Units as _Units
from pyg4ometry.transformation import tbzyx2matrix

ARGON_TREE = "liquid_argon_atmospheric"


def _profile(solid) -> tuple[np.ndarray, np.ndarray, float, float]:
    """The closed (r, z) polygon of a solid, in mm, with its phi range."""
    if solid.type == "Subtraction":
        # A vessel wall is written as one solid of revolution minus another.  Its outer
        # bound is the right shape to test a point against: classify() takes the volumes
        # widest first, so whatever fills the hole is placed later and wins there.
        solid = solid.obj1
    scale = _Units.unit(solid.lunit)
    value = solid.evaluateParameter
    phi = (value(solid.pSPhi), value(solid.pDPhi))
    if solid.type == "Tubs":
        rmin, rmax, dz = value(solid.pRMin), value(solid.pRMax), value(solid.pDz)
        return (np.array([rmin, rmax, rmax, rmin]) * scale,
                np.array([-dz, -dz, dz, dz]) * scale, *phi)
    return (np.array([value(p) for p in solid.pR]) * scale,
            np.array([value(p) for p in solid.pZ]) * scale, *phi)


def placements(registry, root: str = ARGON_TREE) -> list[dict]:
    """The root volume and every volume inside it, with world transforms and a z range."""
    found = []

    def walk(lv, rotation, translation):
        for pv in lv.daughterVolumes:
            r = rotation @ tbzyx2matrix(-np.array(pv.rotation.eval()))
            t = rotation @ np.array(pv.position.eval()) + translation
            found.append(_record(pv.name, pv.logicalVolume, r, t))
            walk(pv.logicalVolume, r, t)

    lv = registry.logicalVolumeDict[root]
    # The root sits in the world unrotated; every placement below it is relative to that.
    found.append(_record(root, lv, np.eye(3), np.zeros(3)))
    walk(lv, np.eye(3), np.zeros(3))
    return found


def _record(name, lv, rotation, translation) -> dict:
    r, z, sphi, dphi = _profile(lv.solid)
    corners = np.array([[sx * r.max(), sy * r.max(), zz]
                        for sx in (-1, 1) for sy in (-1, 1) for zz in (z.min(), z.max())])
    world = corners @ rotation.T + translation
    return {
        "name": name,
        "material": lv.material.name,
        "poly": (r, z),
        "phi": (sphi, dphi),
        "rotation": rotation,
        "translation": translation,
        "lower": world.min(axis=0),
        "upper": world.max(axis=0),
    }


def _in_polygon(r, z, poly_r, poly_z) -> np.ndarray:
    """Even-odd crossing test, vectorised over the points."""
    inside = np.zeros(r.shape, dtype=bool)
    for a_r, a_z, b_r, b_z in zip(poly_r, poly_z, np.roll(poly_r, -1), np.roll(poly_z, -1)):
        if a_z == b_z:
            continue
        with np.errstate(invalid="ignore", divide="ignore"):
            crossing = a_r + (z - a_z) * (b_r - a_r) / (b_z - a_z)
        inside ^= ((a_z > z) != (b_z > z)) & (r < crossing)
    return inside


def _inside(points_mm: np.ndarray, place: dict) -> np.ndarray:
    local = (points_mm - place["translation"]) @ place["rotation"]
    r = np.hypot(local[:, 0], local[:, 1])
    hit = _in_polygon(r, local[:, 2], *place["poly"])
    sphi, dphi = place["phi"]
    if dphi < 2 * np.pi - 1e-9:
        hit &= np.mod(np.arctan2(local[:, 1], local[:, 0]) - sphi, 2 * np.pi) <= dphi
    return hit


def classify(points_mm: np.ndarray, placed: list[dict]) -> np.ndarray:
    """The material of the innermost volume holding each point, or "" for outside the tree."""
    # Largest first, so a daughter overwrites the mother it displaces.  The points are
    # sorted by z once, and each volume then only sees the slice it spans: a detector is
    # 10 cm of a 4 m tree, so this is what makes 930 volumes affordable.
    materials = [""] + sorted({p["material"] for p in placed})
    label = np.zeros(len(points_mm), dtype=np.int8)
    order = np.argsort(points_mm[:, 2])
    z_sorted = points_mm[order, 2]

    for place in sorted(placed, key=lambda p: -np.prod(p["upper"] - p["lower"])):
        lo, hi = np.searchsorted(z_sorted, [place["lower"][2], place["upper"][2]])
        if hi <= lo:
            continue
        window = order[lo:hi]
        points = points_mm[window]
        near = np.all((points >= place["lower"]) & (points <= place["upper"]), axis=1)
        if not near.any():
            continue
        hit = np.zeros(len(points), dtype=bool)
        hit[near] = _inside(points[near], place)
        label[window[hit]] = materials.index(place["material"])
    return np.array(materials)[label]


def _solid_volume_mm3(solid) -> float:
    if solid.type in ("GenericPolycone", "Polycone"):
        # Integrate the profile: a 32-slice mesh underestimates a polycone by 0.64 %.
        r, z, _, dphi = _profile(solid)
        nr, nz = np.roll(r, -1), np.roll(z, -1)
        full = abs(np.pi * np.sum((nz - z) * (r**2 + r * nr + nr**2) / 3.0))
        return full * dphi / (2 * np.pi)
    return float(solid.mesh().volume())


def masses_kg(registry, names) -> dict[str, float]:
    """The mass of each named volume, less what its daughters displace."""
    out = {}
    for name in names:
        lv = registry.logicalVolumeDict[name]
        net = _solid_volume_mm3(lv.solid) - sum(
            _solid_volume_mm3(d.logicalVolume.solid) for d in lv.daughterVolumes
        )
        out[name] = net / 1000.0 * float(lv.material.density) / 1000.0
    return out


def load(gdml_path, root: str = ARGON_TREE) -> tuple[list[dict], dict[str, float]]:
    """The placements of the argon tree, and the mass of each target volume."""
    registry = pyg4ometry.gdml.Reader(str(gdml_path)).getRegistry()
    placed = placements(registry, root)
    # The two argons are different targets: the underground argon holds the detectors, the
    # atmospheric argon is the rest of the cryostat.  Label them apart.
    for place in placed:
        if place["material"] == "liquidargon":
            place["material"] = place["name"]
    germanium = [p["name"] for p in placed if p["material"] == "EnrichedGermanium0.900"]
    mass = masses_kg(registry, ["liquid_argon_underground", "liquid_argon_atmospheric"])
    mass["germanium"] = sum(masses_kg(registry, germanium[:1]).values()) * len(germanium)
    return placed, mass


if __name__ == "__main__":
    import json
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from config import load as load_config

    paths = load_config()["paths"]
    _, mass = load(paths["geometry"])
    # FLUKA merges the two argons into one region, so its target is their sum.
    masses = {"germanium": mass["germanium"],
              "argon_underground": mass["liquid_argon_underground"],
              "argon_atmospheric": mass["liquid_argon_atmospheric"],
              "argon": mass["liquid_argon_underground"] + mass["liquid_argon_atmospheric"]}
    paths["masses"].write_text(json.dumps(masses, indent=2) + "\n")
    for name, value in masses.items():
        print(f"  {name:20s} {value:12.2f} kg")
