from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def resolve_path(path: str | Path) -> Path:
    """Resolve project-relative paths against the repository root."""
    path_obj = Path(path)
    if path_obj.is_absolute():
        return path_obj
    return PROJECT_ROOT / path_obj


def ensure_dir(path: str | Path) -> Path:
    """Create a directory if needed and return its resolved path."""
    path_obj = resolve_path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file from an absolute or project-relative path."""
    with resolve_path(path).open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must contain a mapping: {path}")
    return data


def project_path(*parts: str) -> Path:
    """Build a path inside the project root."""
    return PROJECT_ROOT.joinpath(*parts)

