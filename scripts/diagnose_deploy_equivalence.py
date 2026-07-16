from pathlib import Path
import sys

import jittor as jt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from utils.checkpoint import load_checkpoint
from utils.config import load_config
from utils.model_factory import build_model, forward_model
from utils.runtime import configure_runtime


def main() -> None:
    config_path = PROJECT_ROOT / "configs/paper_long/e2_repnr.yaml"
    config = load_config(config_path)
    configure_runtime(config["runtime"])
    model, kind = build_model(config["model"])
    load_checkpoint(model, PROJECT_ROOT / config["deploy"]["checkpoint"])
    model.eval()
    deployed = model.to_deploy(branch=-1)
    deployed.eval()

    for size in (32, 64, 128, 256, 512):
        np.random.seed(2022 + size)
        sample = jt.array(np.random.random((1, 4, size, size)).astype(np.float32))
        before = forward_model(model, kind, sample, branch=-1, fused=True).numpy()
        after = deployed(sample).numpy()
        difference = np.abs(before - after)
        print(
            f"size={size} max_abs={difference.max():.9g} "
            f"mean_abs={difference.mean():.9g} "
            f"output_max={np.abs(before).max():.9g}"
        )


if __name__ == "__main__":
    main()
