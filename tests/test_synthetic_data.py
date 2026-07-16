from pathlib import Path
import subprocess
import sys

from data.dataset import load_npz_raw, read_pair_list
from scripts.make_synthetic_data import build_synthetic_dataset


def test_synthetic_builder_creates_official_style_two_pair_dataset(tmp_path: Path) -> None:
    outputs = build_synthetic_dataset(tmp_path, image_size=32, seed=11)

    records = read_pair_list(outputs["pair_file"], outputs["data_root"])
    clean_paths = sorted(outputs["clean_dir"].glob("*.npz"))
    assert len(records) == 2
    assert len(clean_paths) == 5
    assert {record.ratio for record in records} == {100.0, 250.0}
    for record in records:
        assert record.lq_path.exists()
        assert record.gt_path.exists()
        assert load_npz_raw(record.lq_path).image.shape == (4, 32, 32)
        assert load_npz_raw(record.gt_path).image.shape == (4, 32, 32)


def test_synthetic_script_runs_as_a_direct_cli(tmp_path: Path) -> None:
    project_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        [
            sys.executable,
            str(project_root / "scripts/make_synthetic_data.py"),
            "--output",
            str(tmp_path / "cli_data"),
            "--image-size",
            "16",
        ],
        cwd=project_root,
        text=True,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (tmp_path / "cli_data/two_pair.txt").exists()
