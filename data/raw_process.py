"""RAW/Bayer preprocessing shared by training, evaluation, and tests.

The packed channel order follows the official LED implementation: R, G1, B,
G2. Sensor values stay linear; gamma correction belongs only in previews.
"""

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Sequence, Union

import numpy as np


PathLike = Union[str, Path]
_EXPOSURE_PATTERN = re.compile(r"_(\d+(?:\.\d+)?)s(?:\.|$)", re.IGNORECASE)


@dataclass(frozen=True)
class RawSample:
    image: np.ndarray
    wb: np.ndarray
    ccm: np.ndarray
    black_level: np.ndarray
    white_level: np.ndarray


def _validate_bayer_pattern(pattern: np.ndarray) -> np.ndarray:
    pattern = np.asarray(pattern)
    if pattern.shape != (2, 2):
        raise ValueError(f"Bayer pattern must have shape (2, 2), got {pattern.shape}")
    if set(pattern.reshape(-1).tolist()) != {0, 1, 2, 3}:
        raise ValueError("Bayer pattern must contain rawpy color ids 0, 1, 2, and 3")
    return pattern


def pack_bayer(raw: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Pack a 2D Bayer mosaic into CHW channels ordered as R, G1, B, G2."""
    raw = np.asarray(raw)
    pattern = _validate_bayer_pattern(pattern)
    if raw.ndim != 2:
        raise ValueError(f"RAW mosaic must be 2D, got shape {raw.shape}")

    height = raw.shape[0] - raw.shape[0] % 2
    width = raw.shape[1] - raw.shape[1] % 2
    raw = raw[:height, :width]
    channels = []
    for color_id in (0, 1, 2, 3):
        row, column = np.argwhere(pattern == color_id)[0]
        channels.append(raw[row::2, column::2])
    return np.ascontiguousarray(np.stack(channels, axis=0))


def depack_bayer(packed: np.ndarray, pattern: np.ndarray) -> np.ndarray:
    """Restore a packed R/G1/B/G2 tensor to a 2D Bayer mosaic."""
    packed = np.asarray(packed)
    pattern = _validate_bayer_pattern(pattern)
    if packed.ndim != 3 or packed.shape[0] != 4:
        raise ValueError(f"Packed RAW must have shape (4, H, W), got {packed.shape}")

    output = np.empty((packed.shape[1] * 2, packed.shape[2] * 2), dtype=packed.dtype)
    for channel, color_id in enumerate((0, 1, 2, 3)):
        row, column = np.argwhere(pattern == color_id)[0]
        output[row::2, column::2] = packed[channel]
    return output


def _reshape_sensor_levels(levels: Sequence[float], name: str) -> np.ndarray:
    values = np.asarray(levels, dtype=np.float32)
    if values.size == 1:
        values = np.repeat(values.reshape(1), 4)
    if values.size != 4:
        raise ValueError(f"{name} must contain one or four values, got shape {values.shape}")
    return values.reshape(4, 1, 1)


def normalize_packed_raw(
    packed: np.ndarray,
    black_level: Sequence[float],
    white_level: Sequence[float],
    *,
    clip: bool = False,
) -> np.ndarray:
    """Apply per-channel black/white-level normalization in linear RAW space."""
    packed = np.asarray(packed, dtype=np.float32)
    if packed.ndim != 3 or packed.shape[0] != 4:
        raise ValueError(f"Packed RAW must have shape (4, H, W), got {packed.shape}")
    black = _reshape_sensor_levels(black_level, "black level")
    white = _reshape_sensor_levels(white_level, "white level")
    if np.any(white <= black):
        raise ValueError("white level must be greater than black level in every channel")

    normalized = (packed - black) / (white - black)
    if clip:
        normalized = np.clip(normalized, 0.0, 1.0)
    return np.ascontiguousarray(normalized.astype(np.float32, copy=False))


def exposure_seconds_from_name(path: PathLike) -> float:
    match = _EXPOSURE_PATTERN.search(Path(path).name)
    if match is None:
        raise ValueError(f"Cannot parse exposure time from SID filename: {path}")
    exposure = float(match.group(1))
    if exposure <= 0:
        raise ValueError(f"Exposure time must be positive: {path}")
    return exposure


def exposure_ratio_from_names(
    lq_path: PathLike,
    gt_path: PathLike,
    *,
    max_ratio: float = 300.0,
) -> float:
    ratio = exposure_seconds_from_name(gt_path) / exposure_seconds_from_name(lq_path)
    return float(min(ratio, max_ratio))


def _camera_color_matrix(raw) -> np.ndarray:
    if hasattr(raw, "rgb_camera_matrix"):
        matrix = raw.rgb_camera_matrix
    elif hasattr(raw, "rgb_xyz_matrix"):
        matrix = raw.rgb_xyz_matrix
    else:
        raise AttributeError("rawpy does not expose rgb_camera_matrix or rgb_xyz_matrix")

    matrix = np.asarray(matrix, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] < 3 or matrix.shape[1] < 3:
        raise ValueError(f"Camera color matrix must contain a 3x3 block, got {matrix.shape}")
    matrix = matrix[:3, :3]
    if not np.all(np.isfinite(matrix)):
        raise ValueError("Camera color matrix contains non-finite values")
    return np.ascontiguousarray(matrix)


def read_raw(path: PathLike, *, clip: bool = False) -> RawSample:
    """Read one camera RAW file with rawpy and return normalized packed data."""
    import rawpy

    with rawpy.imread(str(path)) as raw:
        mosaic = raw.raw_image_visible.copy()
        pattern = raw.raw_pattern.copy()
        black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
        camera_white = raw.camera_white_level_per_channel
        if camera_white is None or any(value is None for value in camera_white):
            white = np.repeat(np.float32(raw.white_level), 4)
        else:
            white = np.asarray(camera_white, dtype=np.float32)
        wb = np.asarray(raw.camera_whitebalance, dtype=np.float32)
        wb = wb / wb[1]
        ccm = _camera_color_matrix(raw)

    packed = pack_bayer(mosaic, pattern)
    image = normalize_packed_raw(packed, black, white, clip=clip)
    return RawSample(
        image=image,
        wb=np.ascontiguousarray(wb),
        ccm=np.ascontiguousarray(ccm),
        black_level=_reshape_sensor_levels(black, "black level"),
        white_level=_reshape_sensor_levels(white, "white level"),
    )
