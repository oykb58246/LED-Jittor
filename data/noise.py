"""A small Poisson-Gaussian proxy for five virtual cameras.

This module is for pipeline smoke tests and reduced pretraining only. The
paper's reported numbers use calibrated virtual-camera parameters and the
official pretrained noise generator, which are not replaced by these values.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple
import zipfile

import numpy as np


@dataclass(frozen=True)
class VirtualCameraProfile:
    name: str
    shot_scale: float
    read_sigma: float


DEFAULT_VIRTUAL_CAMERAS: Tuple[VirtualCameraProfile, ...] = (
    VirtualCameraProfile("virtual_camera_0", shot_scale=2.0e-4, read_sigma=5.0e-4),
    VirtualCameraProfile("virtual_camera_1", shot_scale=4.0e-4, read_sigma=1.0e-3),
    VirtualCameraProfile("virtual_camera_2", shot_scale=8.0e-4, read_sigma=2.0e-3),
    VirtualCameraProfile("virtual_camera_3", shot_scale=1.6e-3, read_sigma=4.0e-3),
    VirtualCameraProfile("virtual_camera_4", shot_scale=3.2e-3, read_sigma=8.0e-3),
)


@dataclass(frozen=True)
class OfficialVirtualCameraProfile:
    name: str
    tukey_lambda: float
    read_slope: float
    read_bias: float
    read_sigma: float
    row_slope: float
    row_bias: float
    row_sigma: float
    color_biases: np.ndarray


def load_official_virtual_camera_profiles(path: Path) -> Tuple[OfficialVirtualCameraProfile, ...]:
    """Read the eight tensors in the official PyTorch noise-generator checkpoint."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Official noise checkpoint not found: {path}")
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Official noise checkpoint is not a PyTorch zip archive: {path}")

    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())

        def read_storage(index: int, count: int) -> np.ndarray:
            suffix = f"/data/{index}"
            matches = [name for name in names if name.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"{path} must contain one storage ending in '{suffix}'")
            values = np.frombuffer(archive.read(matches[0]), dtype="<f4").copy()
            if values.size != count:
                raise ValueError(
                    f"Storage {index} in {path} contains {values.size} floats; expected {count}"
                )
            return values

        tukey_lambdas = read_storage(0, 5)
        read_slopes = read_storage(1, 5)
        read_biases = read_storage(2, 5)
        read_sigmas = read_storage(3, 5)
        row_slopes = read_storage(4, 5)
        row_biases = read_storage(5, 5)
        row_sigmas = read_storage(6, 5)
        color_biases = read_storage(7, 5 * 16 * 4).reshape(5, 16, 4)

    return tuple(
        OfficialVirtualCameraProfile(
            name=f"official_virtual_camera_{index}",
            tukey_lambda=float(tukey_lambdas[index]),
            read_slope=float(read_slopes[index]),
            read_bias=float(read_biases[index]),
            read_sigma=float(read_sigmas[index]),
            row_slope=float(row_slopes[index]),
            row_bias=float(row_biases[index]),
            row_sigma=float(row_sigmas[index]),
            color_biases=np.ascontiguousarray(color_biases[index]),
        )
        for index in range(5)
    )


def _tukey_lambda_noise(
    shape: tuple,
    scale: float,
    tukey_lambda: float,
    rng: np.random.Generator,
) -> np.ndarray:
    if tukey_lambda == 0.0:
        raise ValueError("Tukey lambda must be non-zero")
    epsilon = np.finfo(np.float32).eps
    uniform = rng.uniform(epsilon, 1.0 - epsilon, size=shape)
    noise = (uniform**tukey_lambda - (1.0 - uniform) ** tukey_lambda)
    return np.asarray(noise * (scale / tukey_lambda), dtype=np.float32)


def _packed_row_noise(
    height: int,
    width: int,
    scale: float,
    rng: np.random.Generator,
) -> np.ndarray:
    raw_rows = rng.normal(0.0, scale, size=(height * 2, 1)).astype(np.float32)
    even_rows = np.repeat(raw_rows[0::2], width, axis=1)
    odd_rows = np.repeat(raw_rows[1::2], width, axis=1)
    return np.stack((even_rows, even_rows, odd_rows, odd_rows), axis=0)


def add_official_virtual_camera_noise(
    clean: np.ndarray,
    sensor_scale: np.ndarray,
    profile: OfficialVirtualCameraProfile,
    rng: np.random.Generator,
    *,
    ratio: int,
) -> tuple:
    """Apply the official ELD ptrqc noise process to normalized packed RAW."""
    clean = np.asarray(clean, dtype=np.float32)
    if clean.ndim != 3 or clean.shape[0] != 4:
        raise ValueError(f"Expected normalized packed RAW (4, H, W), got {clean.shape}")
    if np.any((clean < 0.0) | (clean > 1.0)):
        raise ValueError("Clean RAW values must be in [0, 1]")
    if not 1 <= int(ratio):
        raise ValueError("ratio must be positive")
    if profile.tukey_lambda == 0.0:
        raise ValueError("Tukey lambda must be non-zero")

    scale = np.asarray(sensor_scale, dtype=np.float32).reshape(4, 1, 1)
    if np.any(scale <= 0.0):
        raise ValueError("sensor_scale must be positive")

    img_gt = np.clip(clean, 0.0, 1.0)
    sensor_clean = img_gt * scale / float(ratio)
    log_k = rng.uniform(np.log(0.1), np.log(30.0))
    overall_system_gain = float(np.exp(log_k))

    shot = (
        rng.poisson(sensor_clean / overall_system_gain).astype(np.float32)
        * overall_system_gain
        - sensor_clean
    )
    read_scale = float(
        np.exp(rng.normal(log_k * profile.read_slope + profile.read_bias, profile.read_sigma))
    )
    read = _tukey_lambda_noise(
        sensor_clean.shape, read_scale, profile.tukey_lambda, rng
    )
    row_scale = float(
        np.exp(rng.normal(log_k * profile.row_slope + profile.row_bias, profile.row_sigma))
    )
    row = _packed_row_noise(sensor_clean.shape[1], sensor_clean.shape[2], row_scale, rng)
    quant = rng.uniform(-0.5, 0.5, size=sensor_clean.shape).astype(np.float32)

    color_bin_width = (30.0 - 0.1) / profile.color_biases.shape[0]
    color_index = int((overall_system_gain - 0.1) // color_bin_width)
    color_index = min(max(color_index, 0), profile.color_biases.shape[0] - 1)
    color_bias = profile.color_biases[color_index].reshape(4, 1, 1)

    noisy = (sensor_clean + shot + read + row + quant + color_bias) / scale
    noisy = np.minimum(noisy * float(ratio), 1.0)
    metadata = {
        "ratio": int(ratio),
        "overall_system_gain": overall_system_gain,
        "read_scale": read_scale,
        "row_scale": row_scale,
        "color_bias_index": color_index,
    }
    return np.ascontiguousarray(noisy.astype(np.float32)), metadata


def add_virtual_camera_noise(
    clean: np.ndarray,
    profile: VirtualCameraProfile,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample signal-dependent shot noise plus signal-independent read noise."""
    clean = np.asarray(clean, dtype=np.float32)
    if clean.ndim != 3 or clean.shape[0] != 4:
        raise ValueError(f"Expected normalized packed RAW (4, H, W), got {clean.shape}")
    if np.any((clean < 0.0) | (clean > 1.0)):
        raise ValueError("Clean RAW values must be in [0, 1]")
    variance = clean * profile.shot_scale + profile.read_sigma**2
    noise = rng.normal(0.0, np.sqrt(variance), size=clean.shape).astype(np.float32)
    return np.ascontiguousarray(np.clip(clean + noise, 0.0, 1.0).astype(np.float32))
