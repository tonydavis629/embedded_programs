from __future__ import annotations

from pathlib import Path

import pytest

from embedded_programs.config.cli import (
    ConfigNamespace,
    load_cli_config,
    load_yaml_mapping,
    parse_config_path,
)


def test_parse_config_path_accepts_exactly_one_yaml_path(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("value: 3\n", encoding="utf-8")

    assert parse_config_path([str(config_path)]) == config_path


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["one.yaml", "two.yaml"],
        ["--config", "one.yaml"],
        ["--device", "cuda:0", "one.yaml"],
    ],
)
def test_parse_config_path_rejects_missing_extra_or_named_args(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        parse_config_path(argv)


def test_load_cli_config_returns_dict_and_namespace_access(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "output_dir: /tmp/run",
                "nested:",
                "  batch_size: 4",
                "items:",
                "  - name: first",
            ]
        ),
        encoding="utf-8",
    )

    cfg = load_cli_config([str(config_path)])

    assert isinstance(cfg, ConfigNamespace)
    assert cfg["output_dir"] == "/tmp/run"
    assert cfg.nested.batch_size == 4
    assert cfg.items[0].name == "first"
    assert cfg.to_dict() == {
        "output_dir": "/tmp/run",
        "nested": {"batch_size": 4},
        "items": [{"name": "first"}],
    }


def test_load_cli_config_applies_defaults_paths_and_required_keys(
    tmp_path: Path,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("output: out.json\n", encoding="utf-8")

    cfg = load_cli_config(
        [str(config_path)],
        defaults={"device": "cuda:0", "optional_path": None},
        path_fields={"output", "optional_path"},
        required_fields={"output"},
    )

    assert cfg.device == "cuda:0"
    assert cfg.output == Path("out.json")
    assert cfg.optional_path is None


def test_load_cli_config_rejects_missing_required_keys(tmp_path: Path) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="missing required config key"):
        load_cli_config([str(config_path)], required_fields={"output"})


@pytest.mark.parametrize("yaml_text", ["", "[]\n", "- value\n", "3\n"])
def test_load_yaml_mapping_rejects_non_mapping_yaml(
    tmp_path: Path,
    yaml_text: str,
) -> None:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml_text, encoding="utf-8")

    with pytest.raises(ValueError, match="YAML mapping"):
        load_yaml_mapping(config_path)
