import yaml
from pathlib import Path


def load_config(config_path: str | Path, overrides: dict | None = None) -> dict:
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    if overrides:
        for key, val in overrides.items():
            if val is not None:
                keys = key.split(".")
                d = cfg
                for k in keys[:-1]:
                    d = d.setdefault(k, {})
                d[keys[-1]] = val
    return cfg
