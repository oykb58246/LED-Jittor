import json
from pathlib import Path

import pytest

from scripts.summarize_ablation import (
    build_summary,
    load_metrics,
    metric_paths_for_set,
    render_markdown,
)


def test_load_metrics_requires_expected_count(tmp_path: Path) -> None:
    path = tmp_path / "metrics.json"
    path.write_text(
        json.dumps({"count": 29, "psnr": 31.5, "ssim": 0.8}),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="expected 35"):
        load_metrics(path, expected_count=35)


def test_build_summary_calculates_module_gains() -> None:
    metrics = {
        "E0": {
            "100": {"count": 29, "psnr": 30.0, "ssim": 0.70},
            "250": {"count": 29, "psnr": 28.0, "ssim": 0.60},
            "300": {"count": 35, "psnr": 26.0, "ssim": 0.50},
        },
        "E1": {
            "100": {"count": 29, "psnr": 31.0, "ssim": 0.72},
            "250": {"count": 29, "psnr": 29.5, "ssim": 0.63},
            "300": {"count": 35, "psnr": 27.0, "ssim": 0.54},
        },
        "E2": {
            "100": {"count": 29, "psnr": 31.4, "ssim": 0.73},
            "250": {"count": 29, "psnr": 30.0, "ssim": 0.65},
            "300": {"count": 35, "psnr": 27.8, "ssim": 0.57},
        },
    }

    summary = build_summary(metrics)

    assert summary["gains"]["CSA"]["100"]["psnr"] == pytest.approx(1.0)
    assert summary["gains"]["OMNR"]["250"]["ssim"] == pytest.approx(0.02)
    assert summary["models"]["E2"]["weighted"]["count"] == 93
    assert summary["models"]["E2"]["weighted"]["psnr"] == pytest.approx(
        (29 * 31.4 + 29 * 30.0 + 35 * 27.8) / 93
    )


def test_render_markdown_contains_models_and_gains() -> None:
    summary = {
        "models": {
            "E0": {"100": {"psnr": 30.0, "ssim": 0.7}},
            "E1": {"100": {"psnr": 31.0, "ssim": 0.72}},
            "E2": {"100": {"psnr": 31.4, "ssim": 0.73}},
        },
        "gains": {
            "CSA": {"100": {"psnr": 1.0, "ssim": 0.02}},
            "OMNR": {"100": {"psnr": 0.4, "ssim": 0.01}},
        },
    }

    markdown = render_markdown(summary, ratios=("100",))

    assert "| E0 | 30.0000 | 0.7000 |" in markdown
    assert "| CSA：E1-E0 | 1.0000 | 0.0200 |" in markdown
    assert "| OMNR：E2-E1 | 0.4000 | 0.0100 |" in markdown


def test_render_markdown_labels_paper_scale_results() -> None:
    summary = {
        "models": {
            name: {"100": {"psnr": 30.0, "ssim": 0.7}}
            for name in ("E0", "E1", "E2")
        },
        "gains": {
            "CSA": {"100": {"psnr": 0.0, "ssim": 0.0}},
            "OMNR": {"100": {"psnr": 0.0, "ssim": 0.0}},
        },
    }

    markdown = render_markdown(
        summary,
        ratios=("100",),
        setting_label="论文尺度设置",
    )

    assert "# LED E0-E2 消融实验结果" in markdown
    assert "CSA 在论文尺度设置下" in markdown


def test_metric_paths_for_official_noise_use_separate_outputs() -> None:
    paths = metric_paths_for_set("official_ptrqc")

    assert paths["E0"]["100"].name == "official_e0_100_metrics.json"
    assert paths["E2"]["300"].name == "official_e2_300_metrics.json"


def test_metric_paths_for_paper_long_use_dedicated_directory() -> None:
    paths = metric_paths_for_set("paper_long")

    assert paths["E0"]["100"].as_posix().endswith(
        "artifacts/paper_long/logs/e0_100_metrics.json"
    )
    assert paths["E2"]["300"].as_posix().endswith(
        "artifacts/paper_long/logs/e2_300_metrics.json"
    )


def test_metric_paths_reject_unknown_set() -> None:
    with pytest.raises(ValueError, match="Unknown metric set"):
        metric_paths_for_set("missing")
