"""Wrap a costly daughter in one body, and fill the gap it leaves.

pyg4ometry writes a daughter that needs more than one body as a group in parentheses, and
FLUKA multiplies out these groups.  A daughter inside one bounding body costs its mother a
single term.  The gap between the body and the daughter becomes a region of its own, with
the material of the mother.
"""

from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)

def operand_aabb(operand, cache: dict | None = None):
    """Return the bounding box of a body or a zone, in cm, or None."""
    # A zone box ignores the subtractions.  Subtractions only shrink the zone, so the box
    # stays an over-estimate.  Only an over-estimate is safe to prune with.
    from pyg4ometry.fluka.region import Zone
    from pyg4ometry.fluka.vector import AABB

    if cache is None:
        cache = {}

    if isinstance(operand, Zone):
        boxes = [operand_aabb(b.body, cache) for b in operand.intersections]
        boxes = [b for b in boxes if b is not None]
        if not boxes:
            return None
        lower = [max(b.lower[i] for b in boxes) for i in range(3)]
        upper = [min(b.upper[i] for b in boxes) for i in range(3)]
        if any(lo >= hi for lo, hi in zip(lower, upper)):
            return None
        return AABB(lower, upper)

    name = getattr(operand, "name", None)
    if name in cache:
        return cache[name]
    try:
        box = AABB.fromMesh(operand.mesh())
    except Exception:
        box = None  # infinite bodies (PLA, QUA) have no mesh; never prune against them
    if name:
        cache[name] = box
    return box


def subtraction_factor(region_or_zones) -> int:
    """Return how much subtracting this region multiplies a mother's expansion."""
    from pyg4ometry.fluka.region import Zone

    def zone_cost(zone):
        booleans = list(zone.intersections) + list(zone.subtractions)
        cost = len(booleans) if len(booleans) > 1 else 1
        for boolean in booleans:
            if isinstance(boolean.body, Zone):
                cost *= zone_cost(boolean.body)
        return cost

    zones = getattr(region_or_zones, "zones", region_or_zones)
    total = 1
    for zone in zones:
        total *= zone_cost(zone)
    return total


def patch_daughter_envelopes(max_factor: int = 1, min_fill: float = 0.1) -> dict:
    """Wrap a costly daughter in one body, so its mother never opens a parenthesis."""
    from pyg4ometry.convert import geant42Fluka as g2f
    from pyg4ometry.fluka import RCC, RPP

    _fluka_RCC = RCC
    from pyg4ometry.fluka.region import Region, Zone

    stats = {"wrapped": 0, "left_alone": 0, "unbounded": 0, "too_hollow": 0,
             "outside_mother": 0, "records": []}
    original = g2f.geant4PhysicalVolume2Fluka

    # The converter recurses mother -> daughter without passing the mother down, so keep
    # the chain here: while a volume's daughters are being converted this holds that
    # volume, which is exactly their mother.
    ancestry: list[tuple] = []
    mother_meshes: dict[int, object] = {}

    def _vertices(physicalVolume, mtra, tra):
        """Return the daughter's mesh vertices in FLUKA coordinates, in cm."""
        try:
            local = np.asarray(
                physicalVolume.logicalVolume.solid.mesh().toVerticesAndPolygons()[0],
                dtype=float,
            )
        except Exception:
            return None
        if local.size == 0:
            return None
        return (np.asarray(mtra) @ (local.reshape(-1, 3) / 10.0).T).T + np.asarray(tra) / 10.0

    def _fill_fraction(physicalVolume, vertices):
        """How much of its own bounding cylinder the daughter actually occupies."""
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        centre = 0.5 * (lower + upper)
        radius = float(np.hypot(vertices[:, 0] - centre[0], vertices[:, 1] - centre[1]).max())
        height = float(upper[2] - lower[2])
        if radius <= 0 or height <= 0:
            return 0.0
        try:
            volume = float(physicalVolume.logicalVolume.solid.mesh().volume()) / 1000.0
        except Exception:
            return 0.0
        return volume / (np.pi * radius**2 * height)

    def _envelope_body(name, vertices, flukaRegistry):
        """Return the tighter of a z-cylinder and a box around the daughter."""
        # No outward pad.  A daughter box touches the mother surface where the two share
        # one, so a pad puts the envelope outside the mother.  The filler then claims the
        # space of a neighbour.  The vertices reach the true extent already.
        lower, upper = vertices.min(axis=0), vertices.max(axis=0)
        centre = 0.5 * (lower + upper)
        radius = float(np.hypot(vertices[:, 0] - centre[0], vertices[:, 1] - centre[1]).max())
        box_volume = float(np.prod(upper - lower))
        cyl_volume = float(np.pi * radius**2 * (upper[2] - lower[2]))

        if cyl_volume <= box_volume:
            return RCC(
                name,
                [centre[0], centre[1], lower[2]],
                [0.0, 0.0, upper[2] - lower[2]],
                radius,
                flukaregistry=flukaRegistry,
            )
        return RPP(
            name, lower[0], upper[0], lower[1], upper[1], lower[2], upper[2],
            flukaregistry=flukaRegistry,
        )

    def _split_shell(physicalVolume, mtra, tra, flukaRegistry, bakeTransforms, name_count):
        """Convert a shell daughter as its two solid parts, which cost far less."""
        solid = physicalVolume.logicalVolume.solid
        if not hasattr(solid, "shell_outer") and solid.type != "Subtraction":
            return None, name_count
        if hasattr(solid, "shell_outer"):
            # A ring that flatten_shell_booleans built, with its parts kept.
            outer_solid, inner_solid = solid.shell_outer, solid.shell_inner
        elif solid.type == "Subtraction":
            rotation = [
                float(v) for v in
                (solid.tra2[0].eval() if hasattr(solid.tra2[0], "eval") else solid.tra2[0])
            ]
            offset = [
                float(v) for v in
                (solid.tra2[1].eval() if hasattr(solid.tra2[1], "eval") else solid.tra2[1])
            ]
            if any(abs(v) > 1e-9 for v in rotation + offset):
                return None, name_count  # B is displaced; the identity no longer applies
            outer_solid, inner_solid = solid.obj1, solid.obj2
        try:
            outer_region, _ = g2f.geant4Solid2FlukaRegion(
                name_count, outer_solid, mtra, tra, flukaRegistry,
                addRegistry=True, commentName=physicalVolume.name,
                bakeTransforms=bakeTransforms,
            )
            inner_region, _ = g2f.geant4Solid2FlukaRegion(
                name_count + 1, inner_solid, mtra, tra, flukaRegistry,
                addRegistry=True, commentName=physicalVolume.name,
                bakeTransforms=bakeTransforms,
            )
        except Exception:
            log.exception("could not split shell %s into its parts", physicalVolume.name)
            return None, name_count
        # The parts must be cheap, not free.  The filler pays their factor once, against
        # the 2**n of the ring itself.  A smaller budget sends a shell back to that form.
        budget = 20000
        if subtraction_factor(outer_region) > budget or subtraction_factor(inner_region) > budget:
            return None, name_count
        # Two names consumed, and they must come from the converter's own counter.  An
        # offset such as 999000 makes names longer than the 8 characters FLUKA keeps, and
        # the truncated names then collide.
        return {"outer": outer_region, "inner": inner_region}, name_count + 2

    def _fits_inside_mother(vertices, mother):
        """Return True if the envelope this daughter would get stays inside its mother."""
        mother_pv, mother_mtra, mother_tra = mother
        key = id(mother_pv)
        if key not in mother_meshes:
            try:
                # Cached in cm, once per mother: scale() mutates in place and returns
                # nothing useful, and rescaling per daughter would mesh it hundreds of
                # times.
                scaled = mother_pv.logicalVolume.solid.mesh().clone()
                scaled.scale(0.1, 0.1, 0.1)
                mother_meshes[key] = scaled
            except Exception:
                mother_meshes[key] = None
        mother_mesh = mother_meshes[key]
        if mother_mesh is None:
            return False  # cannot tell, so do not wrap

        # global cm -> mother-local mm
        rotation = np.asarray(mother_mtra)
        offset = np.asarray(mother_tra) / 10.0
        local = ((vertices - offset) @ rotation) * 10.0

        lower, upper = local.min(axis=0), local.max(axis=0)
        centre = 0.5 * (lower + upper)
        radius = float(np.hypot(local[:, 0] - centre[0], local[:, 1] - centre[1]).max())
        if radius <= 0 or upper[2] - lower[2] <= 0:
            return False
        try:
            probe = _fluka_RCC(
                "Cprobe", [centre[0] / 10.0, centre[1] / 10.0, lower[2] / 10.0],
                [0.0, 0.0, (upper[2] - lower[2]) / 10.0], radius / 10.0,
            )
            outside = probe.mesh().subtract(mother_mesh)
            # A little slack: the bounding cylinder touches the mother's surface by
            # construction, and the meshes are faceted.
            return outside.volume() < 1e-3 * probe.mesh().volume()
        except Exception:
            return False

    def wrapped(physicalVolume, mtra=None, tra=None, flukaRegistry=None,
                flukaNameCount=0, bakeTransforms=False):
        kwargs = {"flukaRegistry": flukaRegistry, "flukaNameCount": flukaNameCount,
                  "bakeTransforms": bakeTransforms}
        ancestry.append((physicalVolume, mtra, tra))
        try:
            outer, count = original(physicalVolume, mtra, tra, **kwargs)
        finally:
            ancestry.pop()

        if subtraction_factor(outer) <= max_factor:
            stats["left_alone"] += 1
            return outer, count

        vertices = _vertices(physicalVolume, mtra, tra)
        if vertices is None:
            stats["unbounded"] += 1
            return outer, count

        if _fill_fraction(physicalVolume, vertices) < min_fill:
            stats["too_hollow"] += 1
            return outer, count

        if ancestry and not _fits_inside_mother(vertices, ancestry[-1]):
            stats["outside_mother"] += 1
            return outer, count

        shell, count = _split_shell(
            physicalVolume, mtra, tra, flukaRegistry, bakeTransforms, count
        )
        body = _envelope_body(f"E{count:06d}", vertices, flukaRegistry)
        # What the mother subtracts: one zone, one body, and nothing added to it later.
        # The filler must be a different object.  They were one object once, so every
        # subtraction on the filler also appeared in the mother expression.
        envelope = Region(f"E{count:04d}")
        outer_zone = Zone()
        outer_zone.addIntersection(body)
        envelope.addZone(outer_zone)
        count += 1

        stats["wrapped"] += 1
        stats["records"].append({
            "body": body,
            "envelope_region": envelope,
            "daughter_outer": outer,
            "daughter_name": physicalVolume.name,
            "factor": subtraction_factor(outer),
            "shell": shell,
        })
        return envelope, count

    g2f.geant4PhysicalVolume2Fluka = wrapped
    return stats


def _conflicting_siblings(envelope_body, operands, cache: dict) -> list:
    """Return the mother daughters that the envelope of one daughter overlaps."""
    # An envelope holds its own daughter only.  The gap around it belongs to the mother,
    # and the filler claims that gap.  The gap can also hold a different daughter.  The
    # moderator is a 10 cm shell at r = 171 cm.  Its bounding cylinder holds the whole
    # inner argon volume, so the filler put argon on top of argon.
    # The box is an over-estimate, so it can only shortlist.  The meshes decide, because a
    # hollow shell has a box that touches everything and a solid that touches almost
    # nothing.
    box = operand_aabb(envelope_body, cache)
    if box is None:
        return list(operands)  # cannot tell where the envelope is, so keep out of all of them

    shortlist = []
    for operand in operands:
        if operand is envelope_body:
            continue
        if any(b.body is envelope_body for b in getattr(operand, "intersections", ())):
            continue  # this is the mother's subtraction of the envelope itself
        other = operand_aabb(operand, cache)
        if other is None or box.intersects(other):
            shortlist.append(operand)
    if not shortlist:
        return []

    try:
        mesh = envelope_body.mesh()
    except Exception:
        return shortlist

    conflicts = []
    for operand in shortlist:
        try:
            # Zone.mesh() applies the subtractions, so a ring stays a ring instead of
            # turning back into the cylinder it was cut from.
            if mesh.intersect(operand.mesh()).volume() > 1e-6:
                conflicts.append(operand)
        except Exception:
            conflicts.append(operand)
    return conflicts


def region_volume_cm3(region) -> float:
    """The volume a filler region actually occupies, in cm^3.

    FLUKA bodies are in cm, so the mesh is too.  A filler is a body less a handful of
    daughters, so meshing it is cheap -- and it is the only way to get the volume right,
    because the mother it was cut out of no longer holds that space.
    """
    try:
        return float(region.mesh().volume())
    except Exception:
        return 0.0


def build_envelope_regions(fluka_registry, stats) -> int:
    """Fill the gap between each envelope and its daughter with the mother's material."""
    from pyg4ometry.fluka.region import Region, Zone

    # A mother subtracts the envelope as a zone -- the converter passes whole zones to
    # addSubtraction -- so unwrap a single-body zone to find the body it stands for.
    body_to_region: dict[str, str] = {}
    for name, region in fluka_registry.regionDict.items():
        for zone in region.zones:
            for boolean in zone.subtractions:
                target = boolean.body
                if isinstance(target, Zone):
                    if len(target.intersections) == 1 and not target.subtractions:
                        inner = target.intersections[0].body
                        if not isinstance(inner, Zone):
                            body_to_region.setdefault(inner.name, name)
                else:
                    body_to_region.setdefault(target.name, name)

    # Every distinct operand a region subtracts, so a filler can be kept out of the space
    # its siblings already hold.
    mother_operands: dict[str, list] = {}
    for name, region in fluka_registry.regionDict.items():
        seen: set[int] = set()
        operands = mother_operands.setdefault(name, [])
        for zone in region.zones:
            for boolean in zone.subtractions:
                if id(boolean.body) not in seen:
                    seen.add(id(boolean.body))
                    operands.append(boolean.body)

    built = 0
    displaced = 0
    # The gap each filler took out of its mother.  write_volumes moves the volume across,
    # so a merged piece gets a real volume instead of the 1 cm^3 fallback.
    gaps = stats.setdefault("gaps", {})
    orphaned: list[str] = []
    box_cache: dict = {}
    for record in stats["records"]:
        mother = body_to_region.get(record["body"].name)
        if mother is None:
            orphaned.append(record["daughter_name"])
            continue

        filler = Region(record["envelope_region"].name + "F")
        seed = Zone()
        seed.addIntersection(record["body"])
        filler.addZone(seed)
        shell = record.get("shell")
        if shell is not None:
            # E - (A - B) == (E - A) | (E and B).  Intersecting with E rather than adding B
            # outright matters: the envelope is sized from the shell, so where B pokes past
            # the shell it is not inside E and must be clipped.
            import copy as _copy

            for zone in filler.zones:
                for outer_zone in shell["outer"].zones:
                    zone.addSubtraction(outer_zone)
            for inner_zone in shell["inner"].zones:
                clipped = _copy.deepcopy(inner_zone)
                clipped.addIntersection(record["body"])
                filler.addZone(clipped)
        else:
            for zone in filler.zones:
                for daughter_zone in record["daughter_outer"].zones:
                    zone.addSubtraction(daughter_zone)

        # Last, once every filler zone exists: the gap is the mother's, but only where no
        # other daughter of the mother is already sitting in it.
        siblings = _conflicting_siblings(record["body"], mother_operands.get(mother, ()), box_cache)
        displaced += len(siblings)
        for zone in filler.zones:
            for sibling in siblings:
                zone.addSubtraction(sibling)

        fluka_registry.addRegion(filler)
        gaps[filler.name] = {"mother": mother, "volume_cm3": region_volume_cm3(filler)}
        material = fluka_registry.assignmas.get(mother)
        if material is not None:
            fluka_registry.assignmas[filler.name] = material
        built += 1

    if orphaned:
        log.warning(
            "%d envelope(s) are subtracted by no region and were dropped, e.g. %s -- their "
            "daughters are now missing from their mother",
            len(orphaned), orphaned[:5],
        )
    log.info(
        "built %d envelope filler region(s), %d sibling subtraction(s) to keep them out of "
        "their neighbours", built, displaced,
    )
    return built


# comlat/rp2exp.f sizes its plus and minus arrays at 1000.  A zone with more subtractions
# than that aborts the run with a bad index, and not with a message.
