"""Deterministic Jittor runtime setup."""

from typing import Dict

import jittor as jt
import numpy as np


def configure_runtime(config: Dict) -> np.random.Generator:
    seed = int(config.get("seed", 2022))
    request_cuda = bool(config.get("use_cuda", False))
    if request_cuda and not jt.has_cuda:
        raise RuntimeError(
            "CUDA was requested but this Jittor process has no CUDA backend. "
            "Run with `$env:LED_USE_CUDA='1'` after GPU initialization."
        )
    jt.flags.use_cuda = int(request_cuda)
    jt.set_global_seed(seed)
    np.random.seed(seed)
    return np.random.default_rng(seed)
