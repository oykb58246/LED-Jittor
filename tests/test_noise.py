import numpy as np

from data.noise import DEFAULT_VIRTUAL_CAMERAS, add_virtual_camera_noise


def test_five_virtual_camera_profiles_are_defined() -> None:
    assert len(DEFAULT_VIRTUAL_CAMERAS) == 5
    assert len({profile.name for profile in DEFAULT_VIRTUAL_CAMERAS}) == 5


def test_virtual_camera_noise_is_seeded_and_clipped() -> None:
    clean = np.full((4, 32, 32), 0.2, dtype=np.float32)
    profile = DEFAULT_VIRTUAL_CAMERAS[2]

    first = add_virtual_camera_noise(clean, profile, np.random.default_rng(9))
    second = add_virtual_camera_noise(clean, profile, np.random.default_rng(9))

    np.testing.assert_array_equal(first, second)
    assert first.shape == clean.shape
    assert first.dtype == np.float32
    assert 0.0 <= first.min() <= first.max() <= 1.0
    assert not np.array_equal(first, clean)


def test_stronger_profile_has_more_average_error() -> None:
    clean = np.full((4, 128, 128), 0.1, dtype=np.float32)
    low = add_virtual_camera_noise(clean, DEFAULT_VIRTUAL_CAMERAS[0], np.random.default_rng(3))
    high = add_virtual_camera_noise(clean, DEFAULT_VIRTUAL_CAMERAS[-1], np.random.default_rng(3))
    low_mse = np.mean((low - clean) ** 2)
    high_mse = np.mean((high - clean) ** 2)
    assert high_mse > low_mse
