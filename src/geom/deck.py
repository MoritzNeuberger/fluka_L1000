"""Clean up the deck that pyg4ometry writes, and check it.

FLUKA reads a fixed format that the pyg4ometry writer does not always keep to.  The checks
find the faults that stop FLUKA loading the deck.  They do not find an overlap or a gap:
only FLUKA finds those.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

log = logging.getLogger(__name__)

MAX_BODIES_PER_REGION = 400

# comlat/rp2exp.f sizes its plus and minus arrays at 1000.  A zone with more subtractions
# than that aborts the run with a bad index, and not with a message.
MAX_TERMS_PER_ZONE = 1000

# comlat/rp2exp.f sizes its plus and minus arrays at 1000.  A zone with more subtractions
# than that aborts the run with a bad index, and not with a message.

# ===================================================== deck text clean-up


def sanitize_material_cards(path: Path) -> int:
    """Correct the field placement pyg4ometry writes on a MATERIAL card."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = 0
    context = None

    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("* element-simple:"):
            context = "element-simple"
            continue
        if stripped.startswith("* isotope:"):
            context = "isotope"
            continue
        if not stripped.startswith("MATERIAL"):
            continue

        parts = [p.strip() for p in line.rstrip("\n").split(",")]
        parts.extend([""] * max(0, 8 - len(parts)))

        if context == "element-simple":
            if parts[2] != "":
                parts[2] = ""
                changed += 1
            if parts[6] not in ("0", ""):
                parts[6] = "0"
                changed += 1
        elif context == "isotope" and parts[2] != "":
            parts[2] = ""
            changed += 1

        for j, value in enumerate(parts):
            if "nan" in value:
                parts[j] = value.replace("nan", "0.0")
                changed += 1

        if parts[2]:
            try:
                value = float(parts[2])
            except ValueError:
                pass
            else:
                if value > 0:
                    parts[2] = f"-{abs(value)}"
                    changed += 1

        lines[i] = ", ".join(parts) + "\n"
        context = None

    if changed:
        path.write_text("".join(lines), encoding="utf-8")
    return changed


def relocate_material_cards(path: Path) -> int:
    """Move the MATERIAL cards above GEOBEGIN, where FLUKA can read them."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)

    materials: list[str] = []
    seen: set[str] = set()
    kept: list[str] = []
    for line in lines:
        if line.lstrip().upper().startswith("MATERIAL"):
            if line not in seen:
                materials.append(line)
                seen.add(line)
            continue
        kept.append(line)

    if not materials:
        return 0

    insert_at = next(
        (i for i, line in enumerate(kept) if line.strip().upper().startswith("GEOBEGIN")), 0
    )
    kept[insert_at:insert_at] = materials
    path.write_text("".join(kept), encoding="utf-8")
    return len(materials)


BODY_KEYWORDS = (
    "RPP", "SPH", "RCC", "REC", "TRC", "XYP", "XZP", "YZP", "PLA", "BOX",
    "ZCC", "XCC", "YCC", "ZEC", "QUA", "ELL", "WED", "RAW", "ARB",
)


def compact_body_cards(path: Path, width: int = 132) -> int:
    """Shorten body cards that run past FLUKA's 132-column record."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    changed = 0
    for i, line in enumerate(lines):
        stripped = line.rstrip("\n")
        if len(stripped) <= width:
            continue
        fields = stripped.split()
        if not fields or fields[0].upper() not in BODY_KEYWORDS:
            continue
        for digits in (12, 11, 10, 9):
            rewritten = [fields[0], fields[1]]
            for field in fields[2:]:
                try:
                    rewritten.append(f"{float(field):.{digits}g}")
                except ValueError:
                    rewritten.append(field)
            candidate = " ".join(rewritten)
            if len(candidate) <= width:
                lines[i] = candidate + "\n"
                changed += 1
                break
        else:
            # A QUA carries ten coefficients and will not fit at any useful precision.
            # FLUKA reads a body as a name followed by its numbers and does not care where
            # the line breaks fall (verified against this build), so wrap instead.
            wrapped = [f"{fields[0]} {fields[1]}"]
            for field in rewritten[2:]:
                if len(wrapped[-1]) + 1 + len(field) > width:
                    wrapped.append("      " + field)
                else:
                    wrapped[-1] += " " + field
            lines[i] = "\n".join(wrapped) + "\n"
            changed += 1

    if changed:
        path.write_text("".join(lines), encoding="utf-8")
    return changed


def sanitize_geometry_cards(path: Path) -> int:
    """Replace a NaN normal on a PLA card with the nearest valid normal."""
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    pattern = re.compile(r"^\s*PLA\s+B(\d+)\s+(\S+)\s+(\S+)\s+(\S+)\b", re.IGNORECASE)

    entries = []
    for index, line in enumerate(lines):
        match = pattern.match(line)
        if match:
            entries.append((index, int(match.group(1)), *match.group(2, 3, 4)))

    valid = [e for e in entries if not any("nan" in v for v in e[2:])]
    changed = 0
    for index, body_id, nx, ny, nz in entries:
        if not any("nan" in v for v in (nx, ny, nz)):
            continue
        nearest = min(valid, key=lambda e: abs(e[1] - body_id)) if valid else None
        replacement = nearest[2:] if nearest else ("0.0", "0.0", "1.0")
        parts = lines[index].split()
        if len(parts) >= 5:
            parts[2], parts[3], parts[4] = replacement
            lines[index] = " ".join(parts) + "\n"
            changed += 1

    if changed:
        path.write_text("".join(lines), encoding="utf-8")
    return changed


# ===================================================== deck checking

# Regions are R0001, envelopes E0001 and their fillers E0001F, plus BLKHOLE; bodies are
# B... and E....  Anchoring these to "R" and "B" alone made the checker report every
# envelope as an undefined region and every envelope body as unused.
REGION_HEADER = re.compile(r"^([A-Z][A-Z0-9_]*)\s+(\d+)\s+([|+-].*)$")
ASSIGNMA = re.compile(r"^\s*ASSIGNMA\s+(\S+)\s+(\S+)", re.IGNORECASE)


def _parse_region_section(lines: list[str]) -> tuple[dict, dict]:
    """Return each region's expression and the GDML name commented above it."""
    ends = [i for i, line in enumerate(lines) if line.strip() == "END"]
    if len(ends) < 2:
        msg = f"expected two END cards delimiting the region section, found {len(ends)}"
        raise ValueError(msg)

    blocks: dict[str, str] = {}
    names: dict[str, str] = {}
    current, pending = None, None
    for line in lines[ends[0] + 1 : ends[1]]:
        stripped = line.strip()
        if stripped.startswith("*"):
            pending = stripped.lstrip("* ").strip()
            continue
        match = REGION_HEADER.match(line)
        if match:
            current = match.group(1)
            blocks[current] = match.group(3)
            if pending:
                names[current] = pending
            pending = None
        elif current is not None:
            blocks[current] += " " + stripped
    return blocks, names


# FLUKA rewrites "-( t1 ... tk )" as a union of k alternatives.  The groups in one zone
# multiply.  FLUKA refuses a region above this budget, or spends the run in it.  The first
# deck had a region at 3e14.
EXPANSION_BUDGET = 20000


def _split_groups(expr: str) -> list[str]:
    """The top-level items of one zone: plain terms, and whole parenthesised groups."""
    items, depth, current = [], 0, []
    for token in re.findall(r"[+-]\s*\(|\)|[+-]\s*\w+", expr):
        if token.endswith("("):
            if depth == 0 and current:
                items.append(" ".join(current))
                current = []
            depth += 1
            current.append(token)
        elif token == ")":
            depth -= 1
            current.append(token)
            if depth == 0:
                items.append(" ".join(current))
                current = []
        elif depth:
            current.append(token)
        else:
            items.append(token)
    if current:
        items.append(" ".join(current))
    return items


def _expansion(expr: str) -> float:
    """Return the number of zones that FLUKA expands this expression into."""
    # The written size is not the cost.  A zone with four groups of ten terms is short, and
    # expands to ten thousand.  The FLUKA limits apply to this number.
    total = 0.0
    for zone in re.split(r"\|(?![^()]*\))", expr):
        if not zone.strip():
            continue  # pyg4ometry writes the first zone with a leading "|"
        product = 1.0
        for item in _split_groups(zone):
            if not item.startswith(("+(", "-(", "+ (", "- (")):
                continue
            inner = item[item.index("(") + 1 : item.rindex(")")]
            # Each alternative of the group is one term of it; a nested group contributes
            # its own expansion rather than one.
            product *= max(1.0, sum(
                _expansion(sub) if sub.lstrip().startswith(("+(", "-(")) else 1.0
                for sub in _split_groups(inner)
            ))
        total += product
    return total


def validate_deck(path: Path) -> tuple[list[str], dict]:
    """Check the deck for the structural faults that stop FLUKA loading it."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    problems: list[str] = []

    blocks, names = _parse_region_section(lines)

    empty = sorted(name for name, expr in blocks.items() if not expr.strip().lstrip("|").strip())
    if empty:
        problems.append(f"{len(empty)} region(s) with an empty expression: {empty[:5]}")

    body_card = (
        r"^\s*(?:RPP|SPH|RCC|REC|TRC|XYP|XZP|YZP|PLA|BOX|ZCC|XCC|YCC|ZEC|QUA|ELL|WED|RAW|ARB)"
        r"\s+(\S+)"
    )
    defined = set(re.findall(body_card, text, re.M))
    used = set()
    for expr in blocks.values():
        used |= set(re.findall(r"[+-]\s*([A-Za-z]\w*)", expr))
    if used - defined:
        problems.append(f"{len(used - defined)} body(s) referenced but never defined: {sorted(used - defined)[:5]}")
    if defined - used:
        problems.append(f"{len(defined - used)} body(s) defined but never used: {sorted(defined - used)[:5]}")

    assigned: dict[str, int] = {}
    for line in lines:
        match = ASSIGNMA.match(line)
        if match:
            assigned[match.group(2)] = assigned.get(match.group(2), 0) + 1
    missing = sorted(set(blocks) - set(assigned))
    duplicated = sorted(r for r, n in assigned.items() if n > 1)
    orphan = sorted(set(assigned) - set(blocks))
    if missing:
        problems.append(f"{len(missing)} region(s) without ASSIGNMA: {missing[:5]}")
    if duplicated:
        problems.append(f"{len(duplicated)} region(s) with several ASSIGNMA: {duplicated[:5]}")
    if orphan:
        problems.append(f"{len(orphan)} ASSIGNMA for undefined region(s): {orphan[:5]}")

    body_heavy = []
    for name, expr in blocks.items():
        bodies = set(re.findall(r"[+-]\s*([A-Za-z]\w*)", expr))
        if len(bodies) > MAX_BODIES_PER_REGION:
            body_heavy.append((name, len(bodies)))
    if body_heavy:
        problems.append(
            f"{len(body_heavy)} region(s) naming more than "
            f"{MAX_BODIES_PER_REGION} bodies, which overruns FLUKA's dnrset "
            f"arrays: {body_heavy[:5]}"
        )

    crowded = []
    for name, expr in blocks.items():
        for zone in expr.split("|"):
            if max(zone.count("+"), zone.count("-")) > MAX_TERMS_PER_ZONE:
                crowded.append((name, zone.count("-")))
                break
    if crowded:
        problems.append(
            f"{len(crowded)} region(s) with a zone over "
            f"{MAX_TERMS_PER_ZONE} terms, which overruns FLUKA's rp2exp "
            f"arrays: {crowded[:5]}"
        )

    expansions = sorted(
        ((name, _expansion(expr)) for name, expr in blocks.items()),
        key=lambda row: row[1], reverse=True,
    )
    over = [row for row in expansions if row[1] > EXPANSION_BUDGET]
    if over:
        problems.append(
            f"{len(over)} region(s) expand past {EXPANSION_BUDGET} zones: "
            f"{[(n, f'{v:.4g}') for n, v in over[:5]]}"
        )
    log.info(
        "expansion: %.6g zone(s) in total; worst %s",
        sum(v for _, v in expansions),
        ", ".join(f"{n} -> {v:.4g}" for n, v in expansions[:3]),
    )

    truncated: dict[str, list[str]] = {}
    for name in defined:
        truncated.setdefault(name[:8], []).append(name)
    collisions = {k: v for k, v in truncated.items() if len(v) > 1}
    if collisions:
        problems.append(
            f"{len(collisions)} body name(s) collide once FLUKA truncates them to 8 "
            f"characters: {list(collisions.items())[:3]}"
        )

    if "nan" in text.lower():
        bad = [i + 1 for i, line in enumerate(lines) if "nan" in line.lower()]
        problems.append(f"{len(bad)} line(s) still contain 'nan', first at line {bad[0]}")

    # Only cards matter: FLUKA ignores a comment past column 132.
    too_long = [
        i + 1 for i, line in enumerate(lines)
        if len(line.rstrip()) > 132 and not line.lstrip().startswith("*")
    ]
    if too_long:
        problems.append(f"{len(too_long)} card(s) exceed 132 columns, first at line {too_long[0]}")

    return problems, names


