"""Fuse RepNR branches and save an ordinary U-Net checkpoint."""

import argparse
from pathlib import Path

import jittor as jt
import numpy as np

from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import load_config, require_section, resolve_project_path
from utils.model_factory import build_model, forward_model
from utils.runtime import configure_runtime


PROJECT_ROOT = Path(__file__).resolve().parent


def run(config_path: Path) -> Path:
    config = load_config(config_path)
    runtime = require_section(config, "runtime")
    model_config = require_section(config, "model")
    deploy_config = require_section(config, "deploy")
    configure_runtime(runtime)
    model, kind = build_model(model_config)
    load_checkpoint(model, resolve_project_path(PROJECT_ROOT, deploy_config["checkpoint"]))
    model.eval()

    if kind == "unet":
        deployed = model
        max_error = 0.0
    else:
        deployed = model.to_deploy(branch=-1)
        size = int(deploy_config.get("verify_size", 32))
        sample = jt.rand((1, int(model_config.get("in_channels", 4)), size, size))
        before = forward_model(model, kind, sample, branch=-1, fused=True).numpy()
        after = deployed(sample).numpy()
        max_error = float(np.max(np.abs(before - after)))
        tolerance = float(deploy_config.get("tolerance", 1e-5))
        if max_error >= tolerance:
            raise RuntimeError(f"Deployment equivalence failed: {max_error} >= {tolerance}")

    output_path = resolve_project_path(PROJECT_ROOT, deploy_config["output"])
    save_checkpoint(
        deployed,
        output_path,
        metadata={"source_kind": kind, "max_abs_error": max_error, "config": str(config_path)},
    )
    print(f"deployed checkpoint: {output_path}")
    print(f"max absolute error: {max_error:.8g}")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Fuse a Jittor LED RepNR checkpoint")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
