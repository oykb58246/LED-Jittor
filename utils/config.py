"""YAML configuration helpers with project-relative path handling."""

from pathlib import Path
from typing import Any, Dict, Union

import yaml


PathLike = Union[str, Path]


def load_config(path: PathLike) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Configuration root must be a mapping: {path}")
    config["_config_path"] = str(path.resolve())
    return config


def resolve_project_path(project_root: PathLike, value: PathLike) -> Path:
    path = Path(value)
    return path if path.is_absolute() else Path(project_root) / path


def require_section(config: Dict[str, Any], name: str) -> Dict[str, Any]:
    section = config.get(name)
    if not isinstance(section, dict):
        raise ValueError(f"Configuration requires a '{name}' mapping")
    return section
