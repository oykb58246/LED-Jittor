"""Fast previews for packed RAW tensors and denoising comparisons."""

from pathlib import Path
from typing import Optional, Union

import numpy as np
from PIL import Image


PathLike = Union[str, Path]


def packed_raw_to_rgb(packed: np.ndarray, *, gamma: Optional[float] = 2.2) -> np.ndarray:
    """Create a half-resolution RGB preview without claiming full ISP output."""
    packed = np.asarray(packed, dtype=np.float32)
    if packed.ndim != 3 or packed.shape[0] != 4:
        raise ValueError(f"Packed RAW preview expects (4, H, W), got {packed.shape}")
    green = (packed[1] + packed[3]) * 0.5
    rgb = np.stack([packed[0], green, packed[2]], axis=-1)
    rgb = np.clip(rgb, 0.0, 1.0)
    if gamma is not None:
        if gamma <= 0:
            raise ValueError("gamma must be positive or None")
        rgb = np.power(rgb, 1.0 / gamma)
    return np.ascontiguousarray(rgb.astype(np.float32, copy=False))


def _to_uint8(preview: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(preview, 0.0, 1.0) * 255.0).astype(np.uint8)


def save_comparison(
    noisy: np.ndarray,
    prediction: np.ndarray,
    target: np.ndarray,
    output_path: PathLike,
    *,
    gamma: Optional[float] = 2.2,
) -> Path:
    """Save noisy/prediction/target as three horizontal preview panels."""
    panels = [packed_raw_to_rgb(image, gamma=gamma) for image in (noisy, prediction, target)]
    if not all(panel.shape == panels[0].shape for panel in panels):
        raise ValueError("All comparison panels must have the same shape")
    canvas = np.concatenate([_to_uint8(panel) for panel in panels], axis=1)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, mode="RGB").save(output_path)
    return output_path
