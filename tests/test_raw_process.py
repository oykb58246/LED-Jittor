from pathlib import Path

import numpy as np
import pytest

from data import raw_process
from data.raw_process import (
    depack_bayer,
    exposure_ratio_from_names,
    normalize_packed_raw,
    pack_bayer,
)


RGGB_PATTERN = np.array([[0, 1], [3, 2]], dtype=np.uint8)


def test_pack_bayer_uses_rgbg_channel_order() -> None:
    raw = np.array(
        [
            [10, 20, 11, 21],
            [40, 30, 41, 31],
            [12, 22, 13, 23],
            [42, 32, 43, 33],
        ],
        dtype=np.uint16,
    )

    packed = pack_bayer(raw, RGGB_PATTERN)

    expected = np.array(
        [
            [[10, 11], [12, 13]],
            [[20, 21], [22, 23]],
            [[30, 31], [32, 33]],
            [[40, 41], [42, 43]],
        ],
        dtype=np.uint16,
    )
    np.testing.assert_array_equal(packed, expected)


def test_pack_and_depack_crop_odd_edges_consistently() -> None:
    raw = np.arange(35, dtype=np.uint16).reshape(5, 7)

    packed = pack_bayer(raw, RGGB_PATTERN)
    restored = depack_bayer(packed, RGGB_PATTERN)

    assert packed.shape == (4, 2, 3)
    np.testing.assert_array_equal(restored, raw[:4, :6])


def test_normalize_packed_raw_uses_per_channel_levels_and_clips() -> None:
    packed = np.array([0.0, 12.0, 40.0, 50.0], dtype=np.float32).reshape(4, 1, 1)
    black = np.array([0.0, 2.0, 20.0, 40.0], dtype=np.float32)
    white = np.array([10.0, 22.0, 60.0, 50.0], dtype=np.float32)

    normalized = normalize_packed_raw(packed, black, white, clip=True)

    np.testing.assert_allclose(normalized[:, 0, 0], [0.0, 0.5, 0.5, 1.0])
    assert normalized.dtype == np.float32


def test_normalize_rejects_invalid_sensor_levels() -> None:
    with pytest.raises(ValueError, match="white level"):
        normalize_packed_raw(
            np.zeros((4, 2, 2), dtype=np.float32),
            [10, 10, 10, 10],
            [10, 20, 20, 20],
        )


def test_exposure_ratio_parses_sid_names_and_caps_at_300() -> None:
    lq = Path("Sony/short/00001_00_0.01s.ARW")
    gt = Path("Sony/long/00001_00_10s.ARW")

    assert exposure_ratio_from_names(lq, gt) == 300.0
    assert exposure_ratio_from_names("a_0.04s.ARW", "b_10s.ARW") == 250.0


def test_camera_color_matrix_falls_back_to_standard_rawpy_metadata() -> None:
    class StandardRaw:
        rgb_xyz_matrix = np.array(
            [
                [0.58, -0.14, -0.02],
                [-0.35, 1.15, 0.23],
                [-0.07, 0.19, 0.58],
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float32,
        )

    matrix = raw_process._camera_color_matrix(StandardRaw())

    np.testing.assert_allclose(matrix, StandardRaw.rgb_xyz_matrix[:3, :3])
