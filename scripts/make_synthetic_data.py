"""Create tiny official-format RAW caches for smoke tests only."""

import argparse
from pathlib import Path
import sys
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data.noise import DEFAULT_VIRTUAL_CAMERAS, add_virtual_camera_noise


BLACK_LEVEL = np.full((4, 1, 1), 512.0, dtype=np.float32)
WHITE_LEVEL = np.full((4, 1, 1), 16383.0, dtype=np.float32)
WHITE_BALANCE = np.array([2.0, 1.0, 1.5, 1.0], dtype=np.float32)
COLOR_MATRIX = np.eye(3, dtype=np.float32)


def _clean_pattern(index: int, image_size: int) -> np.ndarray:
    y, x = np.mgrid[0:image_size, 0:image_size].astype(np.float32)
    x /= max(image_size - 1, 1)
    y /= max(image_size - 1, 1)
    wave = 0.08 * np.sin((index + 1) * np.pi * x) * np.cos((index + 2) * np.pi * y)
    base = np.clip(0.08 + 0.65 * x + 0.18 * y + wave, 0.0, 1.0)
    image = np.stack(
        [
            np.clip(base * (0.85 + index * 0.02), 0.0, 1.0),
            np.clip(base * 0.95 + 0.02 * y, 0.0, 1.0),
            np.clip(base * (1.05 - index * 0.01), 0.0, 1.0),
            np.clip(base * 0.97 + 0.02 * x, 0.0, 1.0),
        ],
        axis=0,
    )
    return np.ascontiguousarray(image.astype(np.float32))


def _save_official_npz(path: Path, normalized_image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sensor_values = normalized_image * (WHITE_LEVEL - BLACK_LEVEL) + BLACK_LEVEL
    np.savez(
        path,
        im=np.ascontiguousarray(sensor_values.astype(np.float32)),
        black_level=BLACK_LEVEL,
        white_level=WHITE_LEVEL,
        wb=WHITE_BALANCE,
        ccm=COLOR_MATRIX,
    )


def build_synthetic_dataset(output_root: Path, *, image_size: int = 64, seed: int = 2022) -> Dict[str, Path]:
    if image_size < 16:
        raise ValueError("image_size must be at least 16")
    output_root = Path(output_root)
    clean_dir = output_root / "clean"
    data_root = output_root / "two_pair"
    pair_file = output_root / "two_pair.txt"
    rng = np.random.default_rng(seed)

    clean_images = []
    for index in range(5):
        clean = _clean_pattern(index, image_size)
        clean_images.append(clean)
        _save_official_npz(clean_dir / f"clean_{index:02d}.npz", clean)

    pair_specs = (
        ("00001_00_0.10s.ARW.npz", "00001_00_10s.ARW.npz", 100.0),
        ("00002_00_0.04s.ARW.npz", "00002_00_10s.ARW.npz", 250.0),
    )
    lines = []
    for index, (short_name, long_name, ratio) in enumerate(pair_specs):
        clean = clean_images[index]
        short = add_virtual_camera_noise(clean / ratio, DEFAULT_VIRTUAL_CAMERAS[-1], rng)
        short_path = data_root / "short" / short_name
        long_path = data_root / "long" / long_name
        _save_official_npz(short_path, short)
        _save_official_npz(long_path, clean)
        lines.append(f"short/{short_name} long/{long_name}")
    pair_file.parent.mkdir(parents=True, exist_ok=True)
    pair_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {"clean_dir": clean_dir, "data_root": data_root, "pair_file": pair_file}


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description="Create tiny synthetic RAW data for LED smoke tests")
    parser.add_argument("--output", type=Path, default=Path("artifacts/synthetic"))
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=2022)
    args = parser.parse_args()
    outputs = build_synthetic_dataset(args.output, image_size=args.image_size, seed=args.seed)
    for name, path in outputs.items():
        print(f"{name}: {path}")


if __name__ == "__main__":
    main()
