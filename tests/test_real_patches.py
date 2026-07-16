from pathlib import Path
import subprocess
import sys

import numpy as np

from scripts.make_real_patches import _read_manifest
from utils import training


def test_patch_coordinates_match_official_nonoverlapping_grid() -> None:
    coordinates = training.patch_coordinates(
        height=1424,
        width=2128,
        crop_size=512,
        step=512,
        threshold=512,
    )

    assert len(coordinates) == 8
    assert coordinates[0] == (0, 0)
    assert coordinates[-1] == (512, 1536)


def test_save_packed_patches_writes_official_cache_keys(tmp_path) -> None:
    packed = np.arange(4 * 4 * 4, dtype=np.uint16).reshape(4, 4, 4)
    paths = training.save_packed_patches(
        packed,
        output_dir=tmp_path,
        source_stem="sample",
        wb=np.ones(4, dtype=np.float32),
        ccm=np.eye(3, dtype=np.float32),
        black_level=np.full(4, 512, dtype=np.float32),
        white_level=np.full(4, 16383, dtype=np.float32),
        crop_size=2,
        step=2,
        threshold=2,
    )

    assert len(paths) == 4
    with np.load(paths[0], allow_pickle=False) as cache:
        assert set(cache.files) == {"im", "black_level", "white_level", "wb", "ccm"}
        assert cache["im"].shape == (4, 2, 2)
        assert cache["im"].dtype == np.uint16


def test_real_patch_script_runs_as_a_direct_cli() -> None:
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts/make_real_patches.py"),
            "--help",
        ],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_read_manifest_selects_unique_pair_column(tmp_path: Path) -> None:
    manifest = tmp_path / "train.txt"
    manifest.write_text(
        "./short/a.ARW ./long/a.ARW\n"
        "./short/b.ARW ./long/a.ARW\n"
        "./short/c.ARW ./long/c.ARW\n",
        encoding="utf-8",
    )

    entries = _read_manifest(manifest, column=1, unique=True)

    assert entries == ["./long/a.ARW", "./long/c.ARW"]
