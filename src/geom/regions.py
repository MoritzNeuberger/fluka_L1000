"""Change the FLUKA regions after the conversion.

FLUKA limits how many bodies one region can name, and how much a region can expand.  These
steps keep the geometry and change only the way the deck writes it.
"""

from __future__ import annotations

import collections
import logging

import numpy as np

from deck import MAX_BODIES_PER_REGION
from envelopes import operand_aabb, region_volume_cm3

log = logging.getLogger(__name__)



def _region_bodies(zones) -> set:
    from pyg4ometry.fluka.region import Zone

    names = set()

    def walk(zone):
        for boolean in list(zone.intersections) + list(zone.subtractions):
            body = boolean.body
            if isinstance(body, Zone):
                walk(body)
            else:
                names.add(body.name)

    for zone in zones:
        walk(zone)
    return names


def split_regions_over_body_limit(fluka_registry, limit: int = MAX_BODIES_PER_REGION) -> dict:
    """Split a region that names more bodies than FLUKA holds.

    Returns the pieces each split region became, so its volume can be shared out.
    """
    split = {}
    for name in list(fluka_registry.regionDict):
        region = fluka_registry.regionDict[name]
        if len(_region_bodies(region.zones)) <= limit:
            continue

        groups, current, current_bodies = [], [], set()
        for zone in region.zones:
            zone_bodies = _region_bodies([zone])
            if current and len(current_bodies | zone_bodies) > limit:
                groups.append(current)
                current, current_bodies = [], set()
            current.append(zone)
            current_bodies |= zone_bodies
        if current:
            groups.append(current)

        if len(groups) < 2:
            log.warning(
                "region %s names %d bodies but has a single zone that cannot be split",
                name, len(_region_bodies(region.zones)),
            )
            continue

        material = fluka_registry.assignmas.get(name)
        del fluka_registry.regionDict[name]
        fluka_registry.assignmas.pop(name, None)

        pieces = []
        for index, zones in enumerate(groups):
            piece = type(region)(f"{name}S{index:02d}"[:8])
            for zone in zones:
                piece.addZone(zone)
            fluka_registry.regionDict[piece.name] = piece
            if material is not None:
                fluka_registry.assignmas[piece.name] = material
            pieces.append(piece.name)

        split[name] = pieces
        log.info("split %s (%d bodies) into %d regions: %s",
                 name, len(_region_bodies(region.zones)), len(pieces), pieces)
    return split




def group_dense_daughters(
    fluka_registry,
    limit: int = MAX_BODIES_PER_REGION,
    tolerance_cm: float = 8.0,
    min_group: int = 4,
) -> dict:
    """Wrap each cluster of daughters in one cylinder, not one cylinder each.

    Returns the gap each filler took out of its mother, for the volume pass.
    """
    from pyg4ometry.fluka import RCC
    from pyg4ometry.fluka.region import Region, Subtraction, Zone
    from pyg4ometry.fluka.vector import AABB

    box_cache: dict = {}
    gaps: dict = {}

    def probe_cylinder(cx, cy, zlo, zhi, radius):
        """The proposed cylinder, unregistered -- wanted only for its mesh."""
        return RCC("Gprobe", [cx, cy, zlo], [0.0, 0.0, zhi - zlo], radius)

    def really_intersects(candidate, suspects):
        try:
            mesh = candidate.mesh()
        except Exception:
            return True  # cannot tell, so do not risk it
        for entry in suspects:
            operand = entry["operand"]
            try:
                # Zone.mesh() applies the subtractions too.  Meshing only
                # intersections[0] turns a ring back into the cylinder it was cut from,
                # and every group is then rejected.
                other = operand.mesh()
                if mesh.intersect(other).volume() > 1e-6:
                    return True
            except Exception:
                return True
        return False

    grouped = 0
    for region_name in list(fluka_registry.regionDict):
        region = fluka_registry.regionDict[region_name]
        if len(_region_bodies(region.zones)) <= limit:
            continue

        # Every distinct operand this region subtracts, and where it appears.
        operands: dict[int, dict] = {}
        for zone in region.zones:
            for boolean in zone.subtractions:
                key = id(boolean.body)
                entry = operands.setdefault(
                    key, {"operand": boolean.body, "zones": [], "aabb": operand_aabb(boolean.body, box_cache)}
                )
                entry["zones"].append(zone)

        placed = [e for e in operands.values() if e["aabb"] is not None]
        if not placed:
            continue

        centres = np.array([[e["aabb"].centre.x, e["aabb"].centre.y] for e in placed])
        clusters: list[list[int]] = []
        anchors: list[np.ndarray] = []
        for index, centre in enumerate(centres):
            for cluster, anchor in zip(clusters, anchors):
                if float(np.hypot(*(centre - anchor))) < tolerance_cm:
                    cluster.append(index)
                    break
            else:
                clusters.append([index])
                anchors.append(centre)

        made = 0
        rejected = collections.Counter()
        log.info(
            "%s: %d subtracted operand(s), %d locatable, %d cluster(s) at %.0f cm; "
            "largest holds %d",
            region_name, len(operands), len(placed), len(clusters), tolerance_cm,
            max((len(c) for c in clusters), default=0),
        )
        for members in clusters:
            if len(members) < min_group:
                rejected["too small"] += 1
                continue
            boxes = [placed[i]["aabb"] for i in members]
            lower = [min(b.lower[i] for b in boxes) for i in range(3)]
            upper = [max(b.upper[i] for b in boxes) for i in range(3)]
            cx, cy = 0.5 * (lower[0] + upper[0]), 0.5 * (lower[1] + upper[1])
            # The distance to the farthest *corner*, not the farthest face.  Taking the
            # larger of |dx| and |dy| leaves the corners of the member boxes outside the
            # cylinder by up to a factor sqrt(2) -- and a member that pokes out of the
            # cylinder replacing it is a member the mother no longer subtracts anywhere.
            radius = max(
                float(np.hypot(dx, dy))
                for b in boxes
                for dx in (b.lower[0] - cx, b.upper[0] - cx)
                for dy in (b.lower[1] - cy, b.upper[1] - cy)
            ) * 1.0001
            envelope_box = AABB(
                [cx - radius, cy - radius, lower[2]], [cx + radius, cy + radius, upper[2]]
            )

            member_ids = {id(placed[i]["operand"]) for i in members}
            # A bounding-box test alone rejects every group here: the WLSR is a thin annulus
            # whose box spans the whole argon, so it appears to touch every string.  Use the
            # box only to shortlist, then settle it on the meshes.
            suspects = [
                e for e in placed
                if id(e["operand"]) not in member_ids and envelope_box.intersects(e["aabb"])
            ]
            if suspects and really_intersects(
                probe_cylinder(cx, cy, lower[2], upper[2], radius), suspects
            ):
                rejected["meets a non-member"] += 1
                continue  # the cylinder would swallow something outside the group

            body = RCC(
                f"G{len(fluka_registry.bodyDict):06d}",
                [cx, cy, lower[2]], [0.0, 0.0, upper[2] - lower[2]], radius,
                flukaregistry=fluka_registry,
            )

            for i in members:
                for zone in placed[i]["zones"]:
                    zone.subtractions = [
                        s for s in zone.subtractions if id(s.body) not in member_ids
                    ]

            # Every zone the cylinder reaches has to subtract it, not just the zones that
            # held one of its members.  A zone the cylinder merely passes through would
            # otherwise keep that space while the filler claims it too -- and since the
            # filler carries the mother's material, the two end up as overlapping pieces of
            # the same material once the regions are merged.
            group_zone = Zone()
            group_zone.addIntersection(body)
            for zone in region.zones:
                zone_box = operand_aabb(zone, box_cache)
                if zone_box is None or zone_box.intersects(envelope_box):
                    zone.subtractions.append(Subtraction(group_zone))

            filler = Region(f"G{made:04d}{region_name[-2:]}"[:8])
            seed = Zone()
            seed.addIntersection(body)
            for i in members:
                seed.addSubtraction(placed[i]["operand"])
            filler.addZone(seed)
            fluka_registry.addRegion(filler)
            gaps[filler.name] = {
                "mother": region_name,
                "volume_cm3": region_volume_cm3(filler),
            }
            material = fluka_registry.assignmas.get(region_name)
            if material is not None:
                fluka_registry.assignmas[filler.name] = material
            made += 1

        if rejected:
            log.info("%s: groups rejected -- %s", region_name, dict(rejected))
        if made:
            grouped += made
            log.info(
                "grouped %s into %d string envelope(s); it now names %d bodies",
                region_name, made, len(_region_bodies(region.zones)),
            )
    return gaps



def merge_all_materials(fluka_registry, keep_separate=("germanium",)) -> dict[str, dict]:
    """Fuse each material's regions into as few as the body limit allows.

    Returns the regions each merged piece is made of, so the volume pass can give it a real
    volume.  Without that a merged piece falls back to 1 cm^3, and the nuclei per cm^3 that
    FLUKA then prints for it are really nuclei per primary.
    """
    # A region is a union of zones, so this is exact.  FLUKA takes about 1000 regions and
    # the deck has far more, most of them envelope fillers.  Only the germanium stays per
    # volume, because its 336 regions are 336 real detectors; post_proc.py sums them.
    #
    # Two details decide the deck and must not be "tidied": piece names are
    # f"M{index:02d}{piece:02d}" with index counting every material, skipped ones
    # included, and targets are a substring match over assignmas in its own order.
    long_names = {short: long for long, short in fluka_registry.materialShortName.items()}
    by_material: dict[str, list[str]] = {}
    for name, assignment in fluka_registry.assignmas.items():
        by_material.setdefault(assignment[0], []).append(name)

    merged, made, materials = 0, 0, 0
    merged_from: dict[str, dict[str, str]] = {}
    for index, (short, regions) in enumerate(sorted(by_material.items())):
        long_name = long_names.get(short, short)
        if len(regions) < 2 or any(k in long_name.lower() for k in keep_separate):
            continue
        materials += 1

        needle = long_name.lower()
        targets = [
            name for name, assignment in fluka_registry.assignmas.items()
            if needle in long_names.get(assignment[0], "").lower()
        ]
        if len(targets) < 2:
            made += len(targets)
            continue

        material = fluka_registry.assignmas[targets[0]]
        pieces, current, bodies = [], None, set()
        for name in targets:
            region = fluka_registry.regionDict[name]
            region_bodies = _region_bodies(region.zones)
            if current is None or len(bodies | region_bodies) > MAX_BODIES_PER_REGION:
                current = type(region)(f"M{index:02d}{len(pieces):02d}")
                pieces.append(current)
                bodies = set()
            for zone in region.zones:
                current.addZone(zone)
            # The comment holds the GDML volume this region came from; a filler has none.
            # The volume pass resolves both, so record the region name either way.
            merged_from.setdefault(current.name, {})[name] = (
                region.comment.split()[0] if region.comment else ""
            )
            bodies |= region_bodies
            del fluka_registry.regionDict[name]
            fluka_registry.assignmas.pop(name, None)

        for piece in pieces:
            fluka_registry.regionDict[piece.name] = piece
            fluka_registry.assignmas[piece.name] = material

        log.info("merged %d %s region(s) into %d: %s",
                 len(targets), long_name, len(pieces), [p.name for p in pieces])
        merged += len(targets)
        made += len(pieces)

    log.info("merged %d region(s) of %d material(s) down to %d", merged, materials, made)
    return merged_from


def material_names(fluka_registry) -> dict:
    """Map each short FLUKA material name back to its GDML name."""
    # pyg4ometry renames materials to fit FLUKA's 8 characters (M000, M001, ...).  The deck
    # does not carry the mapping, and the numbering moves whenever the GDML changes, so
    # scripts/project.py reads it from region_report.json.
    return {short: long for long, short in fluka_registry.materialShortName.items()}
