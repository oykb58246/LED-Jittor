from pathlib import Path

import pytest

from utils.config import load_config, resolve_project_path


def test_load_config_requires_mapping_at_root(tmp_path: Path) -> None:
    path = tmp_path / "bad.yaml"
    path.write_text("- one\n- two\n", encoding="utf-8")
    with pytest.raises(ValueError, match="mapping"):
        load_config(path)


def test_resolve_project_path_keeps_absolute_and_resolves_relative(tmp_path: Path) -> None:
    assert resolve_project_path(tmp_path, "artifacts/run") == tmp_path / "artifacts/run"
    absolute = Path("/tmp/led-test")
    assert resolve_project_path(tmp_path, absolute) == absolute
