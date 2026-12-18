"""YAML-only command-line helpers for project scripts."""

from __future__ import annotations

import argparse
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml


class ConfigNamespace(dict):
    """A recursive mapping that also exposes keys as attributes."""

    def __init__(self, mapping: Mapping[str, Any]) -> None:
        super().__init__((str(key), _wrap(value)) for key, value in mapping.items())

    def __getattribute__(self, name: str) -> Any:
        if not name.startswith("__"):
            try:
                return dict.__getitem__(self, name)
            except KeyError:
                pass
        return dict.__getattribute__(self, name)

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = _wrap(value)

    def to_dict(self) -> dict[str, Any]:
        """Return this configuration as plain Python containers."""
        return _unwrap(self)


def _wrap(value: Any) -> Any:
    if isinstance(value, ConfigNamespace):
        return value
    if isinstance(value, Mapping):
        return ConfigNamespace(value)
    if isinstance(value, list):
        return [_wrap(item) for item in value]
    return value


def _unwrap(value: Any) -> Any:
    if isinstance(value, ConfigNamespace):
        return {key: _unwrap(item) for key, item in dict.items(value)}
    if isinstance(value, list):
        return [_unwrap(item) for item in value]
    return value


def parse_config_path(
    argv: list[str] | None = None,
    *,
    description: str | None = None,
) -> Path:
    """Parse exactly one positional YAML config path."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("config_path", type=Path)
    args = parser.parse_args(argv)
    return args.config_path


def load_yaml_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and require its document root to be a mapping."""
    config_path = Path(path)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ValueError(f"{config_path} must contain a YAML mapping")
    return dict(payload)


def load_cli_config(
    argv: list[str] | None = None,
    *,
    description: str | None = None,
    defaults: Mapping[str, Any] | None = None,
    include_config_path: bool = False,
    path_fields: set[str] | frozenset[str] | tuple[str, ...] = (),
    required_fields: set[str] | frozenset[str] | tuple[str, ...] = (),
) -> ConfigNamespace:
    """Parse one positional YAML path and return its mapping as a namespace."""
    config_path = parse_config_path(argv, description=description)
    payload = dict(defaults or {})
    payload.update(load_yaml_mapping(config_path))
    missing = [field for field in required_fields if payload.get(field) is None]
    if missing:
        joined = ", ".join(sorted(missing))
        raise ValueError(f"{config_path} missing required config key(s): {joined}")
    for field in path_fields:
        value = payload.get(field)
        if value is not None:
            if isinstance(value, list):
                payload[field] = [Path(str(item)) for item in value]
            else:
                payload[field] = Path(str(value))
    if include_config_path:
        payload.setdefault("config_path", str(config_path))
    return ConfigNamespace(payload)
