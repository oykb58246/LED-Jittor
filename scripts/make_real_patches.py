"""Convert selected long-exposure SID RAW files to official-style NPZ patches."""

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.raw_process import _camera_color_matrix, pack_bayer
from utils.training import save_packed_patches


def _sensor_levels(raw) -> tuple:
    black = np.asarray(raw.black_level_per_channel, dtype=np.float32)
    camera_white = raw.camera_white_level_per_channel
    if camera_white is None or any(value is None for value in camera_white):
        white = np.repeat(np.float32(raw.white_level), 4)
    else:
        white = np.asarray(camera_white, dtype=np.float32)
    return black, white


def _read_unscaled_raw(path: Path) -> tuple:
    import rawpy

    with rawpy.imread(str(path)) as raw:
        packed = pack_bayer(raw.raw_image_visible.copy(), raw.raw_pattern.copy())
        black, white = _sensor_levels(raw)
        wb = np.asarray(raw.camera_whitebalance, dtype=np.float32)
        wb = wb / wb[1]
        ccm = _camera_color_matrix(raw)
    return packed, wb, ccm, black, white


def _read_manifest(
    path: Path,
    *,
    column: int = None,
    unique: bool = False,
) -> list:
    entries = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        fields = line.split()
        if column is None:
            if len(fields) != 1:
                raise ValueError(f"{path} must contain one clean RAW path per line")
            entry = fields[0]
        else:
            if column < 0 or column >= len(fields):
                raise ValueError(
                    f"{path} line has {len(fields)} fields; cannot select column {column}"
                )
            entry = fields[column]
        entries.append(entry)
    if not entries:
        raise ValueError(f"No RAW paths found in {path}")
    return list(dict.fromkeys(entries)) if unique else entries


def run(
    manifest: Path,
    data_root: Path,
    output_dir: Path,
    *,
    crop_size: int,
    step: int,
    threshold: int,
    manifest_column: int = None,
    unique: bool = False,
) -> int:
    entries = _read_manifest(manifest, column=manifest_column, unique=unique)
    total = 0
    for index, relative in enumerate(entries, start=1):
        raw_path = data_root / relative.removeprefix("./")
        if not raw_path.exists():
            raise FileNotFoundError(f"RAW file not found: {raw_path}")
        packed, wb, ccm, black, white = _read_unscaled_raw(raw_path)
        paths = save_packed_patches(
            packed,
            output_dir=output_dir,
            source_stem=raw_path.stem,
            wb=wb,
            ccm=ccm,
            black_level=black,
            white_level=white,
            crop_size=crop_size,
            step=step,
            threshold=threshold,
        )
        total += len(paths)
        print(f"[{index}/{len(entries)}] {raw_path.name}: {len(paths)} patches")
    print(f"output_dir: {output_dir}")
    print(f"total_patches: {total}")
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--crop-size", type=int, default=512)
    parser.add_argument("--step", type=int, default=512)
    parser.add_argument("--threshold", type=int, default=512)
    parser.add_argument(
        "--manifest-column",
        type=int,
        default=None,
        help="Zero-based field index for pair lists; omit for one-path-per-line manifests.",
    )
    parser.add_argument("--unique", action="store_true")
    args = parser.parse_args()
    run(
        args.manifest,
        args.data_root,
        args.output_dir,
        crop_size=args.crop_size,
        step=args.step,
        threshold=args.threshold,
        manifest_column=args.manifest_column,
        unique=args.unique,
    )


if __name__ == "__main__":
    main()
