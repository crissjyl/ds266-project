"""YAML config loading with single inheritance via an `extends:` key.

A config may name a parent file (relative to its own directory) under `extends`.
The child is deep-merged over the parent: nested dicts merge key by key, every other
value (including lists) is replaced.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path, _seen: frozenset[Path] = frozenset()) -> dict[str, Any]:
    path = Path(path).resolve()
    if path in _seen:
        raise ValueError(f"circular 'extends' chain at {path}")
    with path.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: top level must be a mapping")
    parent = cfg.pop("extends", None)
    if parent is None:
        return cfg
    return deep_merge(load_config(path.parent / parent, _seen | {path}), cfg)
