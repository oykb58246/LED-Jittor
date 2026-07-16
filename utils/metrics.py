"""PSNR and SSIM for normalized linear packed RAW tensors."""

import math
from typing import Iterable

import numpy as np
from skimage.metrics import structural_similarity


def _as_matching_float_arrays(prediction: np.ndarray, target: np.ndarray) -> tuple:
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(f"Metric inputs must have the same shape: {prediction.shape} != {target.shape}")
    return prediction, target


def calculate_psnr(prediction: np.ndarray, target: np.ndarray, *, data_range: float = 1.0) -> float:
    prediction, target = _as_matching_float_arrays(prediction, target)
    mse = float(np.mean((prediction - target) ** 2))
    if mse == 0.0:
        return math.inf
    return float(10.0 * math.log10((data_range * data_range) / mse))


def _single_ssim(prediction: np.ndarray, target: np.ndarray, data_range: float) -> float:
    if prediction.ndim == 3:
        minimum_side = min(prediction.shape[-2:])
        win_size = min(7, minimum_side if minimum_side % 2 == 1 else minimum_side - 1)
        if win_size < 3:
            raise ValueError("SSIM requires RAW patches at least 3x3")
        return float(
            structural_similarity(
                prediction,
                target,
                data_range=data_range,
                channel_axis=0,
                win_size=win_size,
            )
        )
    if prediction.ndim == 2:
        return float(structural_similarity(prediction, target, data_range=data_range))
    raise ValueError(f"SSIM expects HW, CHW, or NCHW input, got {prediction.shape}")


def calculate_ssim(prediction: np.ndarray, target: np.ndarray, *, data_range: float = 1.0) -> float:
    prediction, target = _as_matching_float_arrays(prediction, target)
    if prediction.ndim == 4:
        values: Iterable[float] = (
            _single_ssim(prediction[index], target[index], data_range)
            for index in range(prediction.shape[0])
        )
        return float(np.mean(list(values)))
    return _single_ssim(prediction, target, data_range)
