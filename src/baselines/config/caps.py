"""Loader of config/caps.yaml, the single source of the per-family export caps; falls back to a line parser when PyYAML is absent (login nodes)."""
from __future__ import annotations

import os
import re
from typing import Optional, Tuple

CAPS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "caps.yaml")
Caps = Tuple[Optional[int], Optional[int], Optional[int]]
_LINE = re.compile(r"^\s+(?P<family>\w+):\s*\[(?P<values>[^\]]*)\]\s*$")


def _as_caps(family: str, values: list) -> Caps:
    if len(values) != 3:
        raise ValueError(f"{CAPS_PATH}: caps of {family!r} need (train, val, test), got {values!r}")
    return tuple(None if v is None else int(v) for v in values)  # type: ignore[return-value]


def _parse_lines(text: str) -> dict[str, list]:
    out: dict[str, list] = {}
    for line in text.splitlines():
        m = _LINE.match(line)
        if m:
            out[m["family"]] = [None if v.strip() in ("null", "~", "") else v.strip() for v in m["values"].split(",")]
    return out


def load_caps(path: str = CAPS_PATH) -> dict[str, Caps]:
    with open(path) as f:
        text = f.read()
    try:
        import yaml
    except ImportError:
        raw = _parse_lines(text)
    else:
        raw = (yaml.safe_load(text) or {}).get("caps", {})
    return {family: _as_caps(family, list(values)) for family, values in raw.items()}
