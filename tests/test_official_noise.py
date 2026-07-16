from pathlib import Path
import zipfile

import numpy as np
import pytest

from data.noise import (
    OfficialVirtualCameraProfile,
    add_official_virtual_camera_noise,
    load_official_virtual_camera_profiles,
)
from utils.training import sample_clean_patch_with_metadata
from train_pretrain import synthesize_pretrain_pair


def _write_noise_checkpoint(path: Path) -> None:
    values = [
        np.linspace(-0.2, 0.2, 5, dtype=np.float32),
        np.linspace(0.4, 0.8, 5, dtype=np.float32),
        np.linspace(-0.1, 1.5, 5, dtype=np.float32),
        np.linspace(0.2, 0.4, 5, dtype=np.float32),
        np.linspace(0.3, 0.7, 5, dtype=np.float32),
        np.linspace(-1.8, -0.6, 5, dtype=np.float32),
        np.linspace(0.2, 0.3, 5, dtype=np.float32),
        np.arange(5 * 16 * 4, dtype=np.float32).reshape(5, 16, 4),
    ]
    with zipfile.ZipFile(path, "w") as archive:
        for index, value in enumerate(values):
            archive.writestr(f"noise_g/data/{index}", value.tobytes())


def test_load_official_virtual_camera_profiles_from_torch_archive(tmp_path: Path) -> None:
    checkpoint = tmp_path / "noise.pth"
    _write_noise_checkpoint(checkpoint)

    profiles = load_official_virtual_camera_profiles(checkpoint)

    assert len(profiles) == 5
    assert profiles[0].name == "official_virtual_camera_0"
    assert profiles[0].tukey_lambda == pytest.approx(-0.2)
    assert profiles[-1].read_slope == pytest.approx(0.8)
    assert profiles[2].color_biases.shape == (16, 4)
    np.testing.assert_array_equal(
        profiles[2].color_biases,
        np.arange(5 * 16 * 4, dtype=np.float32).reshape(5, 16, 4)[2],
    )


def test_official_noise_is_seeded_and_preserves_shape() -> None:
    profile = OfficialVirtualCameraProfile(
        name="test",
        tukey_lambda=-0.1,
        read_slope=0.5,
        read_bias=0.2,
        read_sigma=0.1,
        row_slope=0.4,
        row_bias=-1.0,
        row_sigma=0.1,
        color_biases=np.zeros((16, 4), dtype=np.float32),
    )
    clean = np.full((4, 32, 32), 0.1, dtype=np.float32)
    scale = np.full((4, 1, 1), 15000.0, dtype=np.float32)

    first, first_meta = add_official_virtual_camera_noise(
        clean, scale, profile, np.random.default_rng(7), ratio=200
    )
    second, second_meta = add_official_virtual_camera_noise(
        clean, scale, profile, np.random.default_rng(7), ratio=200
    )

    np.testing.assert_array_equal(first, second)
    assert first_meta == second_meta
    assert first.shape == clean.shape
    assert first.dtype == np.float32
    assert first.max() <= 1.0
    assert first_meta["ratio"] == 200
    assert 0.1 <= first_meta["overall_system_gain"] <= 30.0
    assert not np.array_equal(first, clean)


def test_official_noise_rejects_zero_tukey_lambda() -> None:
    profile = OfficialVirtualCameraProfile(
        name="invalid",
        tukey_lambda=0.0,
        read_slope=0.5,
        read_bias=0.2,
        read_sigma=0.1,
        row_slope=0.4,
        row_bias=-1.0,
        row_sigma=0.1,
        color_biases=np.zeros((16, 4), dtype=np.float32),
    )

    with pytest.raises(ValueError, match="Tukey lambda"):
        add_official_virtual_camera_noise(
            np.full((4, 4, 4), 0.1, dtype=np.float32),
            np.full((4, 1, 1), 15000.0, dtype=np.float32),
            profile,
            np.random.default_rng(1),
            ratio=100,
        )


def test_sample_clean_patch_with_metadata_returns_sensor_scale(tmp_path: Path) -> None:
    path = tmp_path / "patch.npz"
    np.savez(
        path,
        im=np.full((4, 8, 8), 2000, dtype=np.uint16),
        black_level=np.array([500, 510, 520, 530], dtype=np.float32),
        white_level=np.array([15000, 15100, 15200, 15300], dtype=np.float32),
        wb=np.ones(4, dtype=np.float32),
        ccm=np.eye(3, dtype=np.float32),
    )

    clean, scale = sample_clean_patch_with_metadata(
        [path], crop_size=4, rng=np.random.default_rng(3)
    )

    assert clean.shape == (4, 4, 4)
    assert scale.shape == (4, 1, 1)
    np.testing.assert_array_equal(
        scale[:, 0, 0],
        np.array([14500, 14590, 14680, 14770], dtype=np.float32),
    )


def test_synthesize_pretrain_pair_uses_official_ratio_range() -> None:
    profile = OfficialVirtualCameraProfile(
        name="test",
        tukey_lambda=-0.1,
        read_slope=0.5,
        read_bias=0.2,
        read_sigma=0.1,
        row_slope=0.4,
        row_bias=-1.0,
        row_sigma=0.1,
        color_biases=np.zeros((16, 4), dtype=np.float32),
    )

    noisy, metadata = synthesize_pretrain_pair(
        clean=np.full((4, 8, 8), 0.1, dtype=np.float32),
        sensor_scale=np.full((4, 1, 1), 15000.0, dtype=np.float32),
        branch=0,
        rng=np.random.default_rng(5),
        noise_model="official_ptrqc",
        official_profiles=(profile,),
        ratio_range=(250, 250),
    )

    assert noisy.shape == (4, 8, 8)
    assert metadata["ratio"] == 250


def test_synthesize_pretrain_pair_rejects_unknown_noise_model() -> None:
    with pytest.raises(ValueError, match="Unknown pretraining noise model"):
        synthesize_pretrain_pair(
            clean=np.full((4, 4, 4), 0.1, dtype=np.float32),
            sensor_scale=np.full((4, 1, 1), 15000.0, dtype=np.float32),
            branch=0,
            rng=np.random.default_rng(1),
            noise_model="unknown",
            official_profiles=(),
            ratio_range=(100, 300),
        )
