from pathlib import Path

import numpy as np

from data.dataset import augment_pair, load_npz_raw, paired_random_crop, read_pair_list


def test_read_pair_list_resolves_paths_and_exposure_ratio(tmp_path: Path) -> None:
    pair_file = tmp_path / "pairs.txt"
    pair_file.write_text(
        "# two-pair example\nshort/a_0.04s.ARW long/a_10s.ARW\n\n",
        encoding="utf-8",
    )

    pairs = read_pair_list(pair_file, tmp_path / "dataset")

    assert len(pairs) == 1
    assert pairs[0].lq_path == tmp_path / "dataset/short/a_0.04s.ARW"
    assert pairs[0].gt_path == tmp_path / "dataset/long/a_10s.ARW"
    assert pairs[0].ratio == 250.0


def test_paired_crop_keeps_lq_and_gt_spatially_aligned() -> None:
    lq = np.arange(4 * 8 * 8, dtype=np.float32).reshape(4, 8, 8)
    gt = lq + 1000.0

    lq_patch, gt_patch = paired_random_crop(lq, gt, 4, np.random.default_rng(3))

    assert lq_patch.shape == (4, 4, 4)
    np.testing.assert_array_equal(gt_patch - lq_patch, 1000.0)


def test_augmentation_applies_the_same_transform_to_both_images() -> None:
    lq = np.arange(4 * 5 * 6, dtype=np.float32).reshape(4, 5, 6)
    gt = lq + 17.0

    aug_lq, aug_gt = augment_pair(lq, gt, hflip=True, vflip=True, transpose=True)

    np.testing.assert_array_equal(aug_gt - aug_lq, 17.0)
    assert aug_lq.flags.c_contiguous
    assert aug_gt.flags.c_contiguous


def test_load_npz_raw_matches_official_cache_keys(tmp_path: Path) -> None:
    path = tmp_path / "sample.npz"
    image = np.stack([np.full((3, 4), value, dtype=np.float32) for value in [15, 30, 45, 60]])
    np.savez(
        path,
        im=image,
        black_level=np.array([5, 10, 15, 20], dtype=np.float32).reshape(4, 1, 1),
        white_level=np.array([25, 50, 75, 100], dtype=np.float32).reshape(4, 1, 1),
        wb=np.array([2.0, 1.0, 1.5, 1.0], dtype=np.float32),
        ccm=np.eye(3, dtype=np.float32),
    )

    sample = load_npz_raw(path)

    np.testing.assert_allclose(sample.image, 0.5)
    np.testing.assert_array_equal(sample.wb, [2.0, 1.0, 1.5, 1.0])
    np.testing.assert_array_equal(sample.ccm, np.eye(3, dtype=np.float32))
