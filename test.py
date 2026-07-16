"""Evaluate a Jittor checkpoint on paired RAW data."""

import argparse
import json
from pathlib import Path

import jittor as jt
import numpy as np

from data.dataset import PairedRawDataset
from utils.checkpoint import load_checkpoint
from utils.config import load_config, require_section, resolve_project_path
from utils.metrics import calculate_psnr, calculate_ssim
from utils.model_factory import build_model, forward_model
from utils.runtime import configure_runtime
from utils.visualize import save_comparison


PROJECT_ROOT = Path(__file__).resolve().parent


def run(config_path: Path) -> dict:
    config = load_config(config_path)
    runtime = require_section(config, "runtime")
    model_config = require_section(config, "model")
    data_config = require_section(config, "data")
    evaluation = require_section(config, "evaluation")
    configure_runtime(runtime)
    model, kind = build_model(model_config)
    load_checkpoint(model, resolve_project_path(PROJECT_ROOT, evaluation["checkpoint"]))
    model.eval()

    dataset = PairedRawDataset(
        pair_file=resolve_project_path(PROJECT_ROOT, data_config["pair_file"]),
        data_root=resolve_project_path(PROJECT_ROOT, data_config["data_root"]),
        crop_size=int(data_config["crop_size"]) if data_config.get("crop_size") is not None else None,
        training=False,
        seed=int(runtime.get("seed", 2022)),
        clip_zero=bool(data_config.get("clip_zero", False)),
    )
    psnr_values = []
    ssim_values = []
    first_result = None
    for index in range(len(dataset)):
        sample = dataset[index]
        prediction = forward_model(
            model,
            kind,
            jt.array(sample["lq"][None, ...]),
            branch=-1,
            fused=kind != "unet",
        ).numpy()[0]
        prediction = np.clip(prediction, 0.0, 1.0)
        psnr_values.append(calculate_psnr(prediction, sample["gt"]))
        ssim_values.append(calculate_ssim(prediction, sample["gt"]))
        if first_result is None:
            first_result = (sample["lq"], prediction, sample["gt"])

    metrics = {
        "count": len(dataset),
        "psnr": float(np.mean(psnr_values)),
        "ssim": float(np.mean(ssim_values)),
        "checkpoint": str(evaluation["checkpoint"]),
    }
    metrics_path = resolve_project_path(PROJECT_ROOT, evaluation["metrics"])
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    if first_result is not None and evaluation.get("preview"):
        save_comparison(*first_result, resolve_project_path(PROJECT_ROOT, evaluation["preview"]))
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Jittor LED checkpoint")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
