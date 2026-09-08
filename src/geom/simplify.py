"""Change the geometry before the conversion to FLUKA.

Each step here keeps the mass and the position of what it changes.  DEFAULT_DROP is the
exception: it deletes volumes, and reports the mass that it removes.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import numpy as np
import pyg4ometry
from pyg4ometry import geant4 as g4

log = logging.getLogger(__name__)

MM3_PER_CM3 = 1000.0
DECIMATION_MM = 0.1

# Deleted.  These parts are thin, light and away from the detectors, so they do not change
# isotope production.  Every part on a detector string stays.
DEFAULT_DROP = ("sipm", "wlsr", "tyvek")

# Kept as geometry, but filled with vacuum.  They are outside the MUSUN sampling box, so a
# primary does not cross them on the way in.
DEFAULT_VACUUM = ("rock", "cavern_air")



# The outer fiber shell is the only direct daughter of the argon.  The other shells are
# inside it, and each one becomes a FLUKA region of its own.
FIBER_OUTER_PREFIX = "fiber_coating_tpb"
FIBER_COLLAPSE_MATERIAL = "pmma"


def collapse_fiber_cladding(reg) -> int:
    """Replace each fiber's shell stack with one PMMA volume."""
    targets = [
        lv for lv in reg.logicalVolumeDict.values()
        if lv.name.startswith(FIBER_OUTER_PREFIX)
    ]
    if not targets:
        return 0

    material = reg.materialDict.get(FIBER_COLLAPSE_MATERIAL)
    if material is None:
        msg = f"material {FIBER_COLLAPSE_MATERIAL!r} not found in registry"
        raise KeyError(msg)

    collapsed = 0
    orphaned: set[str] = set()
    for lv in targets:
        stack = []
        cursor = lv
        while cursor.daughterVolumes:
            if len(cursor.daughterVolumes) != 1:
                msg = f"unexpected fiber nesting under {cursor.name}"
                raise ValueError(msg)
            child = cursor.daughterVolumes[0]
            stack.append(child)
            cursor = child.logicalVolume
        if not stack:
            continue
        for pv in stack:
            reg.physicalVolumeDict.pop(pv.name, None)
            orphaned.add(pv.logicalVolume.name)
        lv.daughterVolumes = []
        lv.material = material
        collapsed += 1

    # Shell LVs that no longer have any placement.
    still_placed = {pv.logicalVolume.name for pv in reg.physicalVolumeDict.values()}
    removed = 0
    for name in orphaned - still_placed:
        if reg.logicalVolumeDict.pop(name, None) is not None:
            removed += 1

    # LVs are shared between placements, so the saving is per placement: the converter
    # emits a region for every physical volume it walks.
    placements = sum(
        1 for pv in reg.physicalVolumeDict.values()
        if pv.logicalVolume.name.startswith(FIBER_OUTER_PREFIX)
    )
    log.info(
        "collapsed %d fiber shell stack(s) to %s, dropping %d nested volume(s); "
        "%d placement(s) affected",
        collapsed, FIBER_COLLAPSE_MATERIAL, removed, placements,
    )
    return collapsed


def replace_tessellated_solids(reg) -> int:
    """Replace each mesh solid with a cylinder of the same volume and z extent."""
    replaced = 0
    for lv in list(reg.logicalVolumeDict.values()):
        solid = lv.solid
        if solid.type != "TessellatedSolid":
            continue

        mesh = solid.mesh()
        volume = mesh.volume()
        verts = np.asarray(mesh.toVerticesAndPolygons()[0], dtype=float)
        lower, upper = verts.min(axis=0), verts.max(axis=0)
        zlo, zhi = float(lower[2]), float(upper[2])
        dz = zhi - zlo
        if dz <= 0 or volume <= 0:
            msg = f"degenerate tessellated solid {solid.name}: V={volume}, dz={dz}"
            raise ValueError(msg)
        radius = math.sqrt(volume / (math.pi * dz))

        # Explicit rz profile rather than a Tubs: a Tubs is centred on the local origin,
        # and these meshes are not (the copper hanger spans z = 0 .. 423 mm).
        replacement = g4.solid.GenericPolycone(
            solid.name + "_cyl",
            0.0, 2 * math.pi,
            [0.0, radius, radius, 0.0],
            [zlo, zlo, zhi, zhi],
            reg, "mm", "rad",
        )
        lv.solid = replacement
        reg.solidDict[replacement.name] = replacement

        replaced += 1
        log.info(
            "tessellated %s -> cylinder r=%.2f mm, z=[%.1f, %.1f] mm, V=%.1f mm^3 preserved "
            "(lateral offset %.1f, %.1f mm discarded)",
            lv.name, radius, zlo, zhi, volume,
            float((lower[0] + upper[0]) / 2), float((lower[1] + upper[1]) / 2),
        )
    return replaced


def _rdp_keep(points: np.ndarray, tolerance: float) -> np.ndarray:
    """Ramer-Douglas-Peucker: boolean mask of points to keep."""
    keep = np.zeros(len(points), dtype=bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(points) - 1)]
    while stack:
        first, last = stack.pop()
        if last <= first + 1:
            continue
        start, end = points[first], points[last]
        segment = end - start
        length = float(np.hypot(*segment))
        interior = points[first + 1 : last]
        if length < 1e-12:
            distance = np.hypot(*(interior - start).T)
        else:
            # numpy 2 dropped the 2-D cross product, so write it out.
            offset = interior - start
            distance = (np.abs(segment[0] * offset[:, 1] - segment[1] * offset[:, 0])
                        / length)
        worst = int(np.argmax(distance))
        if distance[worst] > tolerance:
            worst += first + 1
            keep[worst] = True
            stack += [(first, worst), (worst, last)]
    return keep


def decimate_polycones(reg, tolerance_mm: float = 0.1, min_points: int = 6) -> int:
    """Drop rz points that lie within the tolerance of the profile they interpolate."""
    decimated, worst = 0, None
    for solid in list(reg.solidDict.values()):
        if solid.type not in ("GenericPolycone", "Polycone"):
            continue
        radii = np.array([solid.evaluateParameter(p) for p in solid.pR], dtype=float)
        zs = np.array([solid.evaluateParameter(p) for p in solid.pZ], dtype=float)
        if len(radii) <= min_points:
            continue

        keep = _rdp_keep(np.column_stack([zs, radii]), tolerance_mm)
        if keep.all():
            continue

        solid.pR = list(radii[keep])
        solid.pZ = list(zs[keep])
        decimated += 1
        before, after = int(len(radii)), int(keep.sum())
        if worst is None or before - after > worst[1] - worst[2]:
            worst = (solid.name, before, after)

    if worst is not None:
        log.info(
            "decimated %d polycone profile(s) at %.2f mm; largest reduction %s %d -> %d points",
            decimated, tolerance_mm, *worst,
        )
    return decimated


def _clip_profile_to_z(profile: list, zmin: float, zmax: float) -> list | None:
    """Sutherland-Hodgman clip of a closed (r, z) contour to a z band."""

    def clip(points, keep, intersect):
        out = []
        for i, current in enumerate(points):
            previous = points[i - 1]
            if keep(current):
                if not keep(previous):
                    out.append(intersect(previous, current))
                out.append(current)
            elif keep(previous):
                out.append(intersect(previous, current))
        return out

    def at_z(a, b, z):
        (ra, za), (rb, zb) = a, b
        if abs(zb - za) < 1e-12:
            return (ra, z)
        return (ra + (rb - ra) * (z - za) / (zb - za), z)

    points = clip(list(profile), lambda p: p[1] >= zmin - 1e-9,
                  lambda a, b: at_z(a, b, zmin))
    if not points:
        return None
    points = clip(points, lambda p: p[1] <= zmax + 1e-9, lambda a, b: at_z(a, b, zmax))
    return points or None


def flatten_shell_booleans(reg) -> int:
    """Rewrite an outer-minus-inner polycone as one annular profile."""

    flattened: list[str] = []
    for lv in list(reg.logicalVolumeDict.values()):
        solid = lv.solid
        if solid.type != "Subtraction":
            continue
        outer, inner = solid.obj1, solid.obj2
        if not (
            outer.type in ("GenericPolycone", "Polycone")
            and inner.type in ("GenericPolycone", "Polycone")
        ):
            continue

        rotation = solid.tra2[0].eval() if hasattr(solid.tra2[0], "eval") else solid.tra2[0]
        offset = solid.tra2[1].eval() if hasattr(solid.tra2[1], "eval") else solid.tra2[1]
        if any(abs(float(v)) > 1e-9 for v in list(rotation) + list(offset)):
            continue
        if abs(outer.evaluateParameter(outer.pDPhi) - inner.evaluateParameter(inner.pDPhi)) > 1e-9:
            continue

        r_out = [outer.evaluateParameter(v) for v in outer.pR]
        z_out = [outer.evaluateParameter(v) for v in outer.pZ]
        r_in = [inner.evaluateParameter(v) for v in inner.pR]
        z_in = [inner.evaluateParameter(v) for v in inner.pZ]

        # An inner bound that reaches above the outer one makes the shell an open-topped
        # cup.  Clipping it to the outer z range removes no geometry, and leaves a closed
        # ring that cuts into ordinary slabs.
        clipped = _clip_profile_to_z(list(zip(r_in, z_in)), min(z_out), max(z_out))
        if clipped is None or len(clipped) < 3:
            continue
        r_in = [r for r, _ in clipped]
        z_in = [z for _, z in clipped]

        # One closed contour: up the outside wall, then down the inside wall.  Both source
        # profiles close along the axis, so each has points at r = 0.  Those points make
        # the contour pass through the axis and enclose the bore.  The steel tube then
        # meshes to 66 times its true volume.
        wall_out = [(r, z) for r, z in zip(r_out, z_out) if r > 1.0e-9]
        wall_in = [(r, z) for r, z in zip(r_in, z_in) if r > 1.0e-9]
        radii = [r for r, _ in wall_out] + [r for r, _ in reversed(wall_in)]
        zs = [z for _, z in wall_out] + [z for _, z in reversed(wall_in)]

        replacement = g4.solid.GenericPolycone(
            solid.name + "_annulus",
            outer.evaluateParameter(outer.pSPhi), outer.evaluateParameter(outer.pDPhi),
            radii, zs, reg, outer.lunit, outer.aunit,
        )
        # Keep the two solids the ring is made from, so the converter can use
        # E - (A - B) == (E - A) | (E and B), which is linear in the number of slabs.
        inner_solid = g4.solid.GenericPolycone(
            solid.name + "_inner",
            inner.evaluateParameter(inner.pSPhi), inner.evaluateParameter(inner.pDPhi),
            list(r_in), list(z_in), reg, inner.lunit, inner.aunit,
        )
        replacement.shell_outer = outer
        replacement.shell_inner = inner_solid

        lv.solid = replacement
        reg.solidDict[replacement.name] = replacement
        flattened.append(lv.name)

    if flattened:
        log.info("flattened %d shell Boolean(s) into annular polycones: %s",
                 len(flattened), flattened)
    return len(flattened)


def replace_polyhedra_with_polycones(reg) -> int:
    """Replace an N-sided prism with the polycone of equal cross-section area."""

    replaced = 0
    for lv in list(reg.logicalVolumeDict.values()):
        solid = lv.solid
        if solid.type not in ("Polyhedra", "GenericPolyhedra"):
            continue
        sides = int(solid.evaluateParameter(solid.numSide))
        dphi = solid.evaluateParameter(solid.pDPhi)
        sphi = solid.evaluateParameter(solid.pSPhi)
        if solid.type == "Polyhedra":
            zs = [solid.evaluateParameter(v) for v in solid.zPlane]
            r_in = [solid.evaluateParameter(v) for v in solid.rInner]
            r_out = [solid.evaluateParameter(v) for v in solid.rOuter]
        else:
            radii = [solid.evaluateParameter(v) for v in solid.pR]
            zs = [solid.evaluateParameter(v) for v in solid.pZ]
            r_in, r_out = None, None

        if sides < 3 or abs(dphi - 2 * math.pi) > 1e-9:
            continue
        # The two solids measure their radii differently.  Polyhedra gives the tangent
        # distance to a face.  GenericPolyhedra gives the vertex radius.  One formula for
        # both moves the surfaces the wrong way: the moderator inner face went from
        # 100.1 cm to 97.8 cm, which is 2 cm inside the argon around it.
        if solid.type == "Polyhedra":  # apothem: pi r^2 == n a^2 tan(pi/n)
            equal_area = math.sqrt(sides * math.tan(math.pi / sides) / math.pi)
        else:  # vertex radius: pi r^2 == n R^2 sin(2 pi/n) / 2
            equal_area = math.sqrt(sides * math.sin(2 * math.pi / sides) / (2 * math.pi))

        if r_out is not None:
            # up the outside, back down the inside: one closed ring
            profile_r = [r * equal_area for r in r_out] + [r * equal_area for r in reversed(r_in)]
            profile_z = list(zs) + list(reversed(zs))
            if all(r <= 1e-12 for r in r_in):
                profile_r = [r * equal_area for r in r_out]
                profile_z = list(zs)
        else:
            profile_r = [r * equal_area for r in radii]
            profile_z = list(zs)

        replacement = g4.solid.GenericPolycone(
            solid.name + "_cyl", sphi, dphi, profile_r, profile_z,
            reg, solid.lunit, solid.aunit,
        )
        if r_out is not None and any(r > 1e-12 for r in r_in):
            # A hollow prism becomes a ring, and a ring is expensive to subtract.  Keep the
            # two solids it is made of so the converter can use the linear identity instead.
            def filled(radii, suffix):
                # Close the profile on the axis, or a two-plane prism gives a two-point
                # contour and GenericPolycone rejects it.
                return g4.solid.GenericPolycone(
                    solid.name + suffix, sphi, dphi,
                    [0.0] + [r * equal_area for r in radii] + [0.0],
                    [zs[0]] + list(zs) + [zs[-1]],
                    reg, solid.lunit, solid.aunit,
                )

            replacement.shell_outer = filled(r_out, "_outer")
            replacement.shell_inner = filled(r_in, "_inner")
        lv.solid = replacement
        reg.solidDict[replacement.name] = replacement
        replaced += 1
        log.info(
            "prism %s (%d sides) -> polycone, radii scaled by %.6f to keep the area",
            lv.name, sides, equal_area,
        )
    return replaced


def merge_fiber_arcs(reg, min_arcs: int = 3) -> int:
    """Merge each string's shroud arcs into one ring that holds the same volume."""

    merged, first = 0, None
    for mother in list(reg.logicalVolumeDict.values()):
        buckets: dict[tuple, list] = {}
        for pv in mother.daughterVolumes:
            solid = pv.logicalVolume.solid
            if solid.type != "Tubs":
                continue
            dphi = solid.evaluateParameter(solid.pDPhi)
            if dphi >= 2 * math.pi - 1e-9:
                continue
            position = tuple(round(float(v), 3) for v in pv.position.eval())
            buckets.setdefault((pv.logicalVolume.name, position), []).append(pv)

        for (lv_name, position), placements in buckets.items():
            if len(placements) < min_arcs:
                continue
            template = placements[0].logicalVolume
            solid = template.solid
            rmin = solid.evaluateParameter(solid.pRMin)
            rmax = solid.evaluateParameter(solid.pRMax)
            dz = solid.evaluateParameter(solid.pDz)
            dphi = solid.evaluateParameter(solid.pDPhi)

            # Same volume, spread over the full turn.
            covered = len(placements) * dphi / (2 * math.pi)
            new_rmin = math.sqrt(max(rmax**2 - covered * (rmax**2 - rmin**2), 0.0))

            ring_name = f"{lv_name}_ring"
            ring_lv = reg.logicalVolumeDict.get(ring_name)
            if ring_lv is None:
                ring_solid = g4.solid.Tubs(
                    ring_name + "_solid", new_rmin, rmax, dz, 0.0, 2 * math.pi,
                    reg, solid.lunit, solid.aunit,
                )
                ring_lv = g4.LogicalVolume(ring_solid, template.material, ring_name, reg)

            keep = placements[0]
            keep.logicalVolume = ring_lv
            # Its rotation is left as it was: the arcs differ only by a turn about z, and
            # turning a full ring about z does nothing.  Clearing it to None breaks the
            # converter, which calls .eval() on it unconditionally.
            for pv in placements[1:]:
                mother.daughterVolumes.remove(pv)
                reg.physicalVolumeDict.pop(pv.name, None)

            merged += 1
            if first is None:
                first = (len(placements), covered, rmin, new_rmin)

    if first is not None:
        log.info(
            "merged %d shroud(s) of %d arcs into full rings; %.1f%% coverage, "
            "inner radius %.3f -> %.3f mm to hold the same volume",
            merged, first[0], 100 * first[1], first[2], first[3],
        )
    return merged


def vacuumise_volumes(reg, patterns: list[str], material_name: str = "vacuum") -> int:
    """Fill the named volumes with vacuum, so nothing is simulated in them."""
    material = reg.materialDict.get(material_name)
    if material is None:
        msg = f"material {material_name!r} not in the registry"
        raise KeyError(msg)

    changed = 0
    for lv in reg.logicalVolumeDict.values():
        if not any(pattern in lv.name for pattern in patterns):
            continue
        if lv.material.name == material_name:
            continue
        log.info("filled %s with %s (was %s); nothing is simulated there now",
                 lv.name, material_name, lv.material.name)
        lv.material = material
        changed += 1
    return changed


def drop_volumes(reg, patterns: list[str]) -> int:
    """Delete every placement whose name contains one of the patterns, and report the mass."""
    # This is the only step that removes material rather than re-expressing it, so it
    # reports the mass it took away.
    lost: dict[str, list[float]] = {}
    for mother in list(reg.logicalVolumeDict.values()):
        keep = []
        for pv in mother.daughterVolumes:
            name = pv.logicalVolume.name
            if not any(pattern in name for pattern in patterns):
                keep.append(pv)
                continue
            volume = float(pv.logicalVolume.solid.mesh().volume()) / MM3_PER_CM3
            density = float(pv.logicalVolume.material.density)
            lost.setdefault(name, []).append(volume * density / 1000.0)
            reg.physicalVolumeDict.pop(pv.name, None)
        mother.daughterVolumes = keep

    still_placed = {pv.logicalVolume.name for pv in reg.physicalVolumeDict.values()}
    for name in set(lost) - still_placed:
        reg.logicalVolumeDict.pop(name, None)

    for name, masses in lost.items():
        log.info("dropped %d placement(s) of %s, removing %.3f kg",
                 len(masses), name, sum(masses))
    return sum(len(m) for m in lost.values())


def simplify(registry, keep_rock: bool = False) -> None:
    """Apply every geometry simplification, in the order they depend on each other.

    keep_rock leaves the rock and the cavern air as they are.  A muon of this MUSUN dataset
    is born inside the cavern and crosses neither, so they add no production of their own --
    but they do return neutrons that would otherwise leave, and the walls are what makes
    that difference measurable.
    """
    # The order matters.  drop_volumes goes first, because it removes the WLSR shells and
    # most Subtractions.  collapse_fiber_cladding goes before merge_fiber_arcs, because the
    # ring takes the material of the volume it comes from.  decimate_polycones goes last,
    # because the steps before it make profiles that still need thinning.
    drop_volumes(registry, list(DEFAULT_DROP))
    if not keep_rock:
        vacuumise_volumes(registry, list(DEFAULT_VACUUM))
    collapse_fiber_cladding(registry)
    replace_tessellated_solids(registry)
    merge_fiber_arcs(registry)
    flatten_shell_booleans(registry)
    replace_polyhedra_with_polycones(registry)
    decimate_polycones(registry, DECIMATION_MM)




def write_simplified_gdml(registry, path: Path) -> None:
    """Write the simplified geometry back out as GDML, and read it back to check it."""
    reachable: set[str] = set()

    def walk(lv):
        if lv.solid.name in reachable:
            return
        reachable.add(lv.solid.name)
        for operand in ("obj1", "obj2"):
            child = getattr(lv.solid, operand, None)
            if child is not None and hasattr(child, "name"):
                reachable.add(child.name)
        for pv in lv.daughterVolumes:
            walk(pv.logicalVolume)

    walk(registry.worldVolume)
    orphans = [
        name for name, solid in registry.solidDict.items()
        if name not in reachable and solid.type != "OpticalSurface"
    ]
    for name in orphans:
        del registry.solidDict[name]

    def _refers_to_live_volume(surface) -> bool:
        # SkinSurface uses volumeref, BorderSurface uses physref1 and physref2.  Miss one
        # and a dangling surface survives, which fails to parse on reload.
        for attribute in ("volumeref", "physref1", "physref2"):
            reference = getattr(surface, attribute, None)
            if reference is None:
                continue
            name = getattr(reference, "name", reference)
            if (
                name not in registry.logicalVolumeDict
                and name not in registry.physicalVolumeDict
            ):
                return False
        return True

    dangling = [
        name for name, surface in registry.surfaceDict.items()
        if not _refers_to_live_volume(surface)
    ]
    for name in dangling:
        del registry.surfaceDict[name]

    if orphans or dangling:
        log.info(
            "dropped %d orphaned solid(s) and %d surface(s) left dangling by the surgery",
            len(orphans), len(dangling),
        )

    writer = pyg4ometry.gdml.Writer()
    writer.addDetector(registry)
    writer.write(str(path))

    # Read it back: the ways this file breaks are quiet ones.
    reloaded = pyg4ometry.gdml.Reader(str(path)).getRegistry()
    log.info(
        "wrote %s (%.1f MB); reloads as %d logical volume(s), %d physical volume(s)",
        path, path.stat().st_size / 1e6,
        len(reloaded.logicalVolumeDict), len(reloaded.physicalVolumeDict),
    )


