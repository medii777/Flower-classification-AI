"""Configuration loader and path resolution utilities."""

from pathlib import Path
from typing import Any, Dict

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Load YAML configuration and return as a dictionary."""
    resolved = Path(config_path) if config_path else PROJECT_ROOT / "config" / "config.yaml"
    with resolved.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_path(relative_or_abs: str | Path) -> Path:
    """Resolve a path relative to the project root."""
    path = Path(relative_or_abs)
    return path if path.is_absolute() else PROJECT_ROOT / path
