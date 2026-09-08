#!/usr/bin/env python3
"""Read config.yaml and make its paths absolute."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _resolve(value):
    """A path from config.yaml, taken from the project folder unless it is absolute."""
    return Path(value) if str(value).startswith("/") else ROOT / value


def load() -> dict:
    """Return the settings, with every path resolved and the output folder in place."""
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings["paths"] = {name: _resolve(value) for name, value in settings["paths"].items()}
    # An empty library means the one the remage package ships, so leave it empty.
    settings["libraries"] = {name: str(_resolve(value)) if value else ""
                             for name, value in settings["libraries"].items()}
    # gen/ is not in the repository, and every task writes into it.
    settings["paths"]["deck"].parent.mkdir(parents=True, exist_ok=True)
    return settings
