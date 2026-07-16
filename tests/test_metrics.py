import math

import numpy as np
import pytest

from utils.metrics import calculate_psnr, calculate_ssim


def test_psnr_is_infinite_for_identical_images() -> None:
    image = np.full((4, 8, 8), 0.5, dtype=np.float32)
    assert math.isinf(calculate_psnr(image, image))


def test_psnr_matches_known_mse() -> None:
    prediction = np.zeros((4, 8, 8), dtype=np.float32)
    target = np.full_like(prediction, 0.1)
    assert calculate_psnr(prediction, target) == pytest.approx(20.0, abs=1e-5)


def test_ssim_is_one_for_identical_packed_raw() -> None:
    rng = np.random.default_rng(7)
    image = rng.random((4, 16, 16), dtype=np.float32)
    assert calculate_ssim(image, image) == pytest.approx(1.0, abs=1e-6)
