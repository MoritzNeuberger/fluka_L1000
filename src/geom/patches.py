"""Correct or replace parts of the pyg4ometry converter, before it runs.

Each function here replaces one function of pyg4ometry.convert.geant42Fluka.  They must run
before geant4Reg2FlukaReg.
"""

from __future__ import annotations

import logging

import numpy as np
from pyg4ometry.gdml import Units as _Units

from deck import MAX_TERMS_PER_ZONE
from envelopes import subtraction_factor

log = logging.getLogger(__name__)


def patch_elliptical_tube_radius_bug() -> None:
    """GDML eltube dx/dy are semi-axes already.  pyg4ometry halves them again."""
    from pyg4ometry.convert import geant42Fluka as g2f

    def _fixed(
        flukaNameCount, solid,
        mtra=g2f._np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]),
        tra=g2f._np.array([0, 0, 0]),
        flukaRegistry=None, addRegistry=True, commentName="", bakeTransform=False,
    ):

        name = format(flukaNameCount, "04")
        rotation = g2f._transformation.matrix2tbxyz(mtra)
        transform = g2f._rotoTranslationFromTra2(
            "T" + name, [rotation, tra], flukaregistry=flukaRegistry
        )

        uval = _Units.unit(solid.lunit) / 10
        pDx = solid.evaluateParameter(solid.pDx) * uval
        pDy = solid.evaluateParameter(solid.pDy) * uval
        pDz = solid.evaluateParameter(solid.pDz) * uval

        if not bakeTransform:
            fbody1 = g2f._fluka.REC(
                "B" + name + "01", [0, 0, -pDz], [0, 0, 2 * pDz], [pDx, 0, 0], [0, pDy, 0],
                transform=transform, flukaregistry=flukaRegistry, comment=commentName,
            )
        else:
            fbody1 = g2f._fluka.REC(
                "B" + name + "01",
                mtra @ g2f._np.array([0, 0, -pDz]) + tra / 10,
                mtra @ g2f._np.array([0, 0, 2 * pDz]),
                mtra @ g2f._np.array([pDx, 0, 0]),
                mtra @ g2f._np.array([0, pDy, 0]),
                transform=None, flukaregistry=flukaRegistry, comment=commentName,
            )

        fzone = g2f._fluka.Zone()
        fzone.addIntersection(fbody1)
        fregion = g2f._fluka.Region("R" + name)
        fregion.addZone(fzone)
        return fregion, flukaNameCount + 1

    g2f.geant4EllipticalTube2Fluka = _fixed


def patch_tessellated_solid_guard() -> None:
    """Make a solid pyg4ometry cannot convert a hard error, not an empty region."""
    from pyg4ometry.convert import geant42Fluka as g2f

    original = g2f.geant4Solid2FlukaRegion

    def _guarded(flukaNameCount, solid, *args, **kwargs):
        region, count = original(flukaNameCount, solid, *args, **kwargs)
        if not region.zones:
            msg = (
                f"solid {solid.name!r} of type {solid.type!r} produced an empty FLUKA "
                f"region; pyg4ometry has no converter for it. Replace the solid in "
                f"simplify() before conversion."
            )
            raise NotImplementedError(msg)
        return region, count

    g2f.geant4Solid2FlukaRegion = _guarded


def patch_daughter_subtraction_pruning() -> dict:
    """Skip a subtraction whose operand cannot reach the zone it is subtracted from."""
    from pyg4ometry.fluka.region import Subtraction, Zone
    from pyg4ometry.fluka.vector import AABB

    stats = {"considered": 0, "pruned": 0, "failed": 0}
    body_cache: dict[str, AABB | None] = {}

    def body_aabb(body):
        name = getattr(body, "name", None)
        if name is not None and name in body_cache:
            return body_cache[name]
        try:
            box = AABB.fromMesh(body.mesh())
        except Exception:
            # Infinite bodies (PLA, XYP, QUA, ...) and degenerate meshes: no usable bound,
            # so never prune against them.
            box = None
        if name is not None:
            body_cache[name] = box
        return box

    def zone_aabb(zone, depth=0):
        if depth > 8 or not zone.intersections:
            return None
        bound = None
        for boolean in zone.intersections:
            operand = boolean.body
            box = zone_aabb(operand, depth + 1) if isinstance(operand, Zone) else body_aabb(operand)
            if box is None:
                return None
            if bound is None:
                bound = box
                continue
            lower = [max(a, b) for a, b in zip(bound.lower, box.lower)]
            upper = [min(a, b) for a, b in zip(bound.upper, box.upper)]
            if any(lo >= hi for lo, hi in zip(lower, upper)):
                return None  # empty intersection; leave the subtraction in place
            bound = AABB(lower, upper)
        return bound

    def add_subtraction(self, body):
        stats["considered"] += 1
        mother = zone_aabb(self)
        if mother is not None:
            other = zone_aabb(body) if isinstance(body, Zone) else body_aabb(body)
            if other is not None and not mother.intersects(other):
                stats["pruned"] += 1
                return
            if other is None:
                stats["failed"] += 1
        else:
            stats["failed"] += 1
        self.subtractions.append(Subtraction(body))

    Zone.addSubtraction = add_subtraction
    return stats


def patch_polycone_slabs(max_slab_cm: float = 20.0) -> dict:
    """Cut a polycone into one z-slab per profile step, each slab a single cone."""
    from pyg4ometry.convert import geant42Fluka as g2f

    original = g2f.geant4Polycone2Fluka
    stats = {"slabbed": 0, "fallback": 0}

    def _crossings(profile, z):
        """Radii where the horizontal line at `z` crosses the closed rz profile."""
        out = []
        n = len(profile)
        for i in range(n):
            z0, r0 = profile[i]
            z1, r1 = profile[(i + 1) % n]
            if z0 == z1:
                continue
            if min(z0, z1) <= z <= max(z0, z1):
                out.append(r0 + (r1 - r0) * (z - z0) / (z1 - z0))
        return sorted(out)

    def _snap(zs, tolerance=1.0e-3):
        """Collapse profile steps thinner than the tolerance onto one plane."""
        # The reentrance tube steps its inner wall 6 mm across 1 um of z.  That slab is a
        # cone of 1 um height, and a stack of such wedges does not tile the annulus.  It
        # leaves a void, and FLUKA aborts on it.
        levels = sorted(set(zs))
        snapped, keep = {}, levels[0]
        for z in levels:
            if z - keep >= tolerance:
                keep = z
            snapped[z] = keep
        return [snapped[z] for z in zs]

    def _slabs(zs, rs):
        """Return the rings of each z-slab, as (zlo, zhi, inner and outer radii)."""
        zs = _snap(zs)
        profile = list(zip(zs, rs))
        levels = sorted(set(zs))
        slabs = []
        if max_slab_cm > 0:
            # Cutting a slab is exact, and it lets the pruning spread a mother's
            # daughters over several zones instead of piling them into one.  Every
            # polycone is cut, daughters included.  Restricting this to mothers changes
            # the deck: the 42 copper hangers drop from 3 slabs to 1.
            subdivided = []
            for zlo, zhi in zip(levels[:-1], levels[1:]):
                subdivided.append(zlo)
                steps = int((zhi - zlo) / max_slab_cm)
                for k in range(1, steps + 1):
                    cut = zlo + k * max_slab_cm
                    if cut < zhi - 1e-6:
                        subdivided.append(cut)
            subdivided.append(levels[-1])
            levels = sorted(set(subdivided))

        for zlo, zhi in zip(levels[:-1], levels[1:]):
            height = zhi - zlo
            if height < 1e-9:
                continue
            eps = 1e-7 * height
            lo, hi = _crossings(profile, zlo + eps), _crossings(profile, zhi - eps)
            if len(lo) != len(hi) or len(lo) % 2:
                return None
            if not lo:
                continue  # empty slab
            scale = height / (height - 2 * eps)
            rings = []
            for k in range(0, len(lo), 2):
                ring = []
                for a, b in ((lo[k], hi[k]), (lo[k + 1], hi[k + 1])):
                    # linear extrapolation back to the slab faces (segments are straight)
                    ring += [a - (b - a) * eps / (height - 2 * eps) * 1.0,
                             b + (b - a) * eps / (height - 2 * eps) * 1.0]
                rings.append((ring[0], ring[1], ring[2], ring[3]))
            slabs.append((zlo, zhi, rings))
        return slabs or None

    def slabbed(flukaNameCount, solid, mtra=None, tra=None, flukaRegistry=None,
                addRegistry=True, commentName="", bakeTransform=False):
        if mtra is None:
            mtra = g2f._np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if tra is None:
            tra = g2f._np.array([0, 0, 0])

        unit = _Units.unit(solid.lunit) / 10.0
        try:
            rs = [solid.evaluateParameter(p) * unit for p in solid.pR]
            zs = [solid.evaluateParameter(p) * unit for p in solid.pZ]
            dphi = solid.evaluateParameter(solid.pDPhi)
        except Exception:
            stats["fallback"] += 1
            return original(flukaNameCount, solid, mtra, tra, flukaRegistry,
                            addRegistry, commentName, bakeTransform)

        slabs = _slabs(zs, rs) if abs(dphi - 2 * np.pi) < 1e-9 else None
        if slabs is None:
            stats["fallback"] += 1
            return original(flukaNameCount, solid, mtra, tra, flukaRegistry,
                            addRegistry, commentName, bakeTransform)

        name = format(flukaNameCount, "04")
        rotation = g2f._transformation.matrix2tbxyz(mtra)
        transform = g2f._rotoTranslationFromTra2(
            "T" + name, [rotation, tra], flukaregistry=flukaRegistry
        )

        def cone(index, zlo, zhi, rlo, rhi):
            face = [0, 0, zlo]
            direction = [0, 0, zhi - zlo]
            if bakeTransform:
                return g2f._fluka.TRC(
                    f"B{name}{index:02d}",
                    mtra @ np.array(face) + np.asarray(tra) / 10.0,
                    mtra @ np.array(direction), rlo, rhi,
                    transform=None, flukaregistry=flukaRegistry, comment=commentName,
                )
            return g2f._fluka.TRC(
                f"B{name}{index:02d}", face, direction, rlo, rhi,
                transform=transform, flukaregistry=flukaRegistry, comment=commentName,
            )

        region = g2f._fluka.Region("R" + name)
        index = 0
        for zlo, zhi, rings in slabs:
            for r_in_lo, r_in_hi, r_out_lo, r_out_hi in rings:
                if max(r_out_lo, r_out_hi) <= 1e-9:
                    continue
                zone = g2f._fluka.Zone()
                zone.addIntersection(
                    cone(index, zlo, zhi, max(r_out_lo, 1e-9), max(r_out_hi, 1e-9))
                )
                index += 1
                if max(r_in_lo, r_in_hi) > 1e-9:
                    # A plain body subtraction, not a parenthesised group: costs nothing
                    # inside this region, and nothing when it is subtracted elsewhere.
                    zone.addSubtraction(
                        cone(index, zlo, zhi, max(r_in_lo, 1e-9), max(r_in_hi, 1e-9))
                    )
                    index += 1
                region.addZone(zone)

        if not region.zones:
            stats["fallback"] += 1
            return original(flukaNameCount, solid, mtra, tra, flukaRegistry,
                            addRegistry, commentName, bakeTransform)

        stats["slabbed"] += 1
        return region, flukaNameCount + 1

    original_tubs = g2f.geant4Tubs2Fluka

    def slabbed_tubs(flukaNameCount, solid, mtra=None, tra=None, flukaRegistry=None,
                     addRegistry=True, commentName="", bakeTransform=False):
        """Convert a full-turn tube as one cone, minus one more if it is hollow."""
        if mtra is None:
            mtra = g2f._np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
        if tra is None:
            tra = g2f._np.array([0, 0, 0])
        try:
            if abs(solid.evaluateParameter(solid.pDPhi) - 2 * np.pi) > 1e-9:
                raise ValueError("phi cut: not a solid of revolution")
            unit = _Units.unit(solid.lunit) / 10.0
            rmin = solid.evaluateParameter(solid.pRMin) * unit
            rmax = solid.evaluateParameter(solid.pRMax) * unit
            half = solid.evaluateParameter(solid.pDz) * unit / 2.0
        except Exception:
            stats["tube_fallback"] = stats.get("tube_fallback", 0) + 1
            return original_tubs(flukaNameCount, solid, mtra, tra, flukaRegistry,
                                 addRegistry, commentName, bakeTransform)

        name = format(flukaNameCount, "04")
        rotation = g2f._transformation.matrix2tbxyz(mtra)
        transform = g2f._rotoTranslationFromTra2(
            "T" + name, [rotation, tra], flukaregistry=flukaRegistry
        )

        def cone(index, radius):
            face, direction = [0, 0, -half], [0, 0, 2 * half]
            if bakeTransform:
                return g2f._fluka.TRC(
                    f"B{name}{index:02d}",
                    mtra @ np.array(face) + np.asarray(tra) / 10.0,
                    mtra @ np.array(direction), radius, radius,
                    transform=None, flukaregistry=flukaRegistry, comment=commentName,
                )
            return g2f._fluka.TRC(
                f"B{name}{index:02d}", face, direction, radius, radius,
                transform=transform, flukaregistry=flukaRegistry, comment=commentName,
            )

        zone = g2f._fluka.Zone()
        zone.addIntersection(cone(0, rmax))
        if rmin > 1e-9:
            zone.addSubtraction(cone(1, rmin))
        region = g2f._fluka.Region("R" + name)
        region.addZone(zone)
        stats["tubes"] = stats.get("tubes", 0) + 1
        return region, flukaNameCount + 1

    g2f.geant4Tubs2Fluka = slabbed_tubs
    g2f.geant4Polycone2Fluka = slabbed
    return stats


# comlat/dnrset.f dimensions mbody at 400, so a region referring to more bodies than that
# aborts the run with an out-of-bounds index part way through the Dnear setup.
