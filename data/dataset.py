"""Small, explicit datasets for LED pretraining and two-pair finetuning."""

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np

from data.raw_process import RawSample, exposure_ratio_from_names, normalize_packed_raw, read_raw


PathLike = Union[str, Path]


@dataclass(frozen=True)
class PairRecord:
    lq_path: Path
    gt_path: Path
    ratio: float


def read_pair_list(pair_file: PathLike, data_root: PathLike) -> List[PairRecord]:
    """Read official-style `short_path long_path` lines."""
    pair_file = Path(pair_file)
    data_root = Path(data_root)
    records: List[PairRecord] = []
    for line_number, line in enumerate(pair_file.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if len(fields) < 2:
            raise ValueError(f"{pair_file}:{line_number} must contain LQ and GT paths")
        lq_path = data_root / fields[0]
        gt_path = data_root / fields[1]
        records.append(
            PairRecord(
                lq_path=lq_path,
                gt_path=gt_path,
                ratio=exposure_ratio_from_names(lq_path, gt_path),
            )
        )
    if not records:
        raise ValueError(f"No valid pairs found in {pair_file}")
    return records


def load_npz_raw(path: PathLike, *, clip: bool = False) -> RawSample:
    """Load an official LED `.npz` cache containing im/levels/wb/ccm."""
    with np.load(path, allow_pickle=False) as data:
        required = {"im", "black_level", "white_level", "wb", "ccm"}
        missing = required.difference(data.files)
        if missing:
            raise KeyError(f"{path} is missing official cache keys: {sorted(missing)}")
        packed = np.ascontiguousarray(data["im"].astype(np.float32, copy=False))
        black = np.ascontiguousarray(data["black_level"].astype(np.float32, copy=False))
        white = np.ascontiguousarray(data["white_level"].astype(np.float32, copy=False))
        wb = np.ascontiguousarray(data["wb"].astype(np.float32, copy=False))
        ccm = np.ascontiguousarray(data["ccm"].astype(np.float32, copy=False))
    return RawSample(
        image=normalize_packed_raw(packed, black, white, clip=clip),
        wb=wb,
        ccm=ccm,
        black_level=black.reshape(4, 1, 1),
        white_level=white.reshape(4, 1, 1),
    )


def load_raw_sample(path: PathLike, *, clip: bool = False) -> RawSample:
    path = Path(path)
    return load_npz_raw(path, clip=clip) if path.suffix.lower() == ".npz" else read_raw(path, clip=clip)


def paired_random_crop(
    lq: np.ndarray,
    gt: np.ndarray,
    crop_size: int,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    if lq.shape != gt.shape or lq.ndim != 3:
        raise ValueError(f"Aligned CHW arrays are required, got {lq.shape} and {gt.shape}")
    _, height, width = lq.shape
    if crop_size <= 0 or crop_size > min(height, width):
        raise ValueError(f"crop_size={crop_size} does not fit image shape {lq.shape}")
    top = int(rng.integers(0, height - crop_size + 1))
    left = int(rng.integers(0, width - crop_size + 1))
    return (
        np.ascontiguousarray(lq[:, top : top + crop_size, left : left + crop_size]),
        np.ascontiguousarray(gt[:, top : top + crop_size, left : left + crop_size]),
    )


def augment_pair(
    lq: np.ndarray,
    gt: np.ndarray,
    *,
    hflip: bool,
    vflip: bool,
    transpose: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    if lq.shape != gt.shape:
        raise ValueError("LQ and GT must have identical shapes before augmentation")

    def transform(image: np.ndarray) -> np.ndarray:
        if hflip:
            image = image[:, :, ::-1]
        if vflip:
            image = image[:, ::-1, :]
        if transpose:
            image = image.transpose(0, 2, 1)
        return np.ascontiguousarray(image)

    return transform(lq), transform(gt)


class PairedRawDataset:
    """Indexable NumPy dataset used by the lightweight Jittor training loop."""

    def __init__(
        self,
        pair_file: PathLike,
        data_root: PathLike,
        *,
        crop_size: Optional[int],
        training: bool,
        seed: int = 2022,
        clip_zero: bool = False,
    ) -> None:
        self.records = read_pair_list(pair_file, data_root)
        self.crop_size = crop_size
        self.training = training
        self.rng = np.random.default_rng(seed)
        self.clip_zero = clip_zero

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> dict:
        record = self.records[index % len(self.records)]
        lq = load_raw_sample(record.lq_path).image
        gt_sample = load_raw_sample(record.gt_path)
        gt = gt_sample.image
        if self.crop_size is not None:
            lq, gt = paired_random_crop(lq, gt, self.crop_size, self.rng)
        if self.training:
            lq, gt = augment_pair(
                lq,
                gt,
                hflip=bool(self.rng.integers(0, 2)),
                vflip=bool(self.rng.integers(0, 2)),
                transpose=bool(self.rng.integers(0, 2)),
            )
        lower = 0.0 if self.clip_zero else None
        lq = np.clip(lq * record.ratio, lower, 1.0).astype(np.float32, copy=False)
        gt = np.clip(gt, 0.0, 1.0).astype(np.float32, copy=False)
        return {
            "lq": np.ascontiguousarray(lq),
            "gt": np.ascontiguousarray(gt),
            "ratio": np.float32(record.ratio),
            "wb": gt_sample.wb,
            "ccm": gt_sample.ccm,
            "lq_path": str(record.lq_path),
            "gt_path": str(record.gt_path),
        }
