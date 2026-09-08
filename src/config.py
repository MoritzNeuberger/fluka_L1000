#!/usr/bin/env python3
"""Read config.yaml and make its paths absolute."""

from __future__ import annotations

from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load() -> dict:
    """Return the settings, with every entry under paths taken from the project folder."""
    settings = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    settings["paths"] = {name: Path(value) if str(value).startswith("/") else ROOT / value
                         for name, value in settings["paths"].items()}
    return settings
