"""config.yaml reader.

Every threshold / weight / hyper-parameter / path is declared in config.yaml;
this module is the single access point (``from config import CFG``).

No magic numbers are allowed in the modelling scripts.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import yaml

ROOT: Path = Path(__file__).resolve().parent


def _to_namespace(obj: Any) -> Any:
    """Recursively turn mappings into attribute-accessible namespaces.

    Args:
        obj: Parsed YAML node (dict / list / scalar).

    Returns:
        The same data with dicts replaced by ``SimpleNamespace``.
    """
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(v) for v in obj]
    return obj


def _load_config(path: Path) -> SimpleNamespace:
    """Read a YAML file into a namespace.

    Args:
        path: Absolute path of the YAML file.

    Returns:
        Namespace view of the configuration.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        yaml.YAMLError: If the file is not valid YAML.
    """
    if not path.exists():
        raise FileNotFoundError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    return _to_namespace(raw)


CFG: SimpleNamespace = _load_config(ROOT / "config.yaml")


def path(key: str) -> Path:
    """Resolve a configured relative path against the project root.

    Args:
        key: Dotted path under ``CFG.paths`` (e.g. ``q1_data``).

    Returns:
        Absolute ``Path``; parent directories are created when needed.

    Raises:
        AttributeError: If ``key`` is not defined under ``CFG.paths``.
    """
    rel = getattr(CFG.paths, key)
    target = ROOT / rel
    if key.endswith("_dir"):
        target.mkdir(parents=True, exist_ok=True)
    else:
        target.parent.mkdir(parents=True, exist_ok=True)
    return target


__all__ = ["CFG", "ROOT", "path"]
