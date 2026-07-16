from pathlib import Path

import numpy as np
from PIL import Image

from utils.visualize import packed_raw_to_rgb, save_comparison


def test_packed_raw_preview_maps_r_g_b_channels() -> None:
    packed = np.stack(
        [
            np.full((4, 5), 0.25, dtype=np.float32),
            np.full((4, 5), 0.4, dtype=np.float32),
            np.full((4, 5), 0.75, dtype=np.float32),
            np.full((4, 5), 0.6, dtype=np.float32),
        ]
    )
    rgb = packed_raw_to_rgb(packed, gamma=None)
    np.testing.assert_allclose(rgb[0, 0], [0.25, 0.5, 0.75])
    assert rgb.shape == (4, 5, 3)


def test_save_comparison_writes_three_equal_panels(tmp_path: Path) -> None:
    packed = np.full((4, 6, 7), 0.5, dtype=np.float32)
    output = tmp_path / "comparison.png"
    save_comparison(packed, packed, packed, output)
    with Image.open(output) as image:
        assert image.size == (7 * 3, 6)
