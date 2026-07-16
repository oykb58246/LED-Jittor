"""Shared patch sampling and JSONL logging for the training entry points."""

import json
from pathlib import Path
from typing import Iterable, Sequence, Tuple

import numpy as np

from data.dataset import augment_pair, load_npz_raw, paired_random_crop


def learning_rate_for_step(step: int, schedule: dict) -> float:
    """Return the LR used by a one-based step, matching official HandieLR timing."""
    if step <= 0:
        raise ValueError("step must be positive")
    initial = float(schedule["initial"])
    milestones = [int(value) for value in schedule.get("milestones", [])]
    values = [float(value) for value in schedule.get("values", [])]
    if len(milestones) != len(values):
        raise ValueError("learning-rate milestones and values must have equal length")
    if milestones != sorted(milestones):
        raise ValueError("learning-rate milestones must be sorted")
    learning_rate = initial
    for milestone, value in zip(milestones, values):
        if step > milestone:
            learning_rate = value
    return learning_rate


def patch_coordinates(
    *,
    height: int,
    width: int,
    crop_size: int,
    step: int,
    threshold: int,
) -> Sequence[Tuple[int, int]]:
    if crop_size <= 0 or step <= 0 or threshold < 0:
        raise ValueError("crop_size and step must be positive; threshold must be non-negative")
    if crop_size > height or crop_size > width:
        raise ValueError(
            f"crop_size={crop_size} does not fit packed RAW shape ({height}, {width})"
        )

    def axis_positions(length: int) -> list:
        positions = list(range(0, length - crop_size + 1, step))
        if length - (positions[-1] + crop_size) > threshold:
            positions.append(length - crop_size)
        return positions

    return [
        (top, left)
        for top in axis_positions(height)
        for left in axis_positions(width)
    ]


def save_packed_patches(
    packed: np.ndarray,
    *,
    output_dir: Path,
    source_stem: str,
    wb: np.ndarray,
    ccm: np.ndarray,
    black_level: np.ndarray,
    white_level: np.ndarray,
    crop_size: int,
    step: int,
    threshold: int,
) -> Sequence[Path]:
    packed = np.asarray(packed)
    if packed.ndim != 3 or packed.shape[0] != 4:
        raise ValueError(f"Packed RAW must have shape (4, H, W), got {packed.shape}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    coordinates = patch_coordinates(
        height=packed.shape[1],
        width=packed.shape[2],
        crop_size=crop_size,
        step=step,
        threshold=threshold,
    )
    for index, (top, left) in enumerate(coordinates, start=1):
        patch = np.ascontiguousarray(
            packed[:, top : top + crop_size, left : left + crop_size]
        )
        path = output_dir / f"{Path(source_stem).stem}_s{index:03d}.npz"
        np.savez(
            path,
            im=patch,
            black_level=np.asarray(black_level),
            white_level=np.asarray(white_level),
            wb=np.asarray(wb),
            ccm=np.asarray(ccm),
        )
        paths.append(path)
    return paths


def discover_clean_caches(directory: Path) -> Sequence[Path]:
    paths = sorted(Path(directory).glob("*.npz"))
    if not paths:
        raise FileNotFoundError(
            f"No clean .npz caches found in {directory}. Run scripts/make_synthetic_data.py "
            "or prepare real long-exposure RAW caches first."
        )
    return paths


def sample_clean_patch(
    paths: Sequence[Path],
    crop_size: int,
    rng: np.random.Generator,
) -> np.ndarray:
    clean, _ = sample_clean_patch_with_metadata(paths, crop_size, rng)
    return clean


def sample_clean_patch_with_metadata(
    paths: Sequence[Path],
    crop_size: int,
    rng: np.random.Generator,
) -> tuple:
    path = paths[int(rng.integers(0, len(paths)))]
    sample = load_npz_raw(path)
    clean = np.clip(sample.image, 0.0, 1.0)
    sensor_scale = np.ascontiguousarray(
        sample.white_level - sample.black_level, dtype=np.float32
    )
    if crop_size < min(clean.shape[-2:]):
        clean, _ = paired_random_crop(clean, clean, crop_size, rng)
    elif crop_size > min(clean.shape[-2:]):
        raise ValueError(f"crop_size={crop_size} is larger than {path} with shape {clean.shape}")
    clean, _ = augment_pair(
        clean,
        clean,
        hflip=bool(rng.integers(0, 2)),
        vflip=bool(rng.integers(0, 2)),
        transpose=bool(rng.integers(0, 2)),
    )
    return clean, sensor_scale


def append_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
