import json
import numpy as np
import jittor as jt
import yaml

from models.unet import UNet
from train_pretrain import run as run_pretrain
from utils.checkpoint import load_training_state, save_training_state
from utils.training import learning_rate_for_step


def _optimizer(model, learning_rate=1.0e-4):
    return jt.optim.Adam(list(model.parameters()), lr=learning_rate)


def test_training_state_restores_model_adam_and_rng(tmp_path) -> None:
    model = UNet(channels=2)
    optimizer = _optimizer(model)
    rng = np.random.default_rng(2022)

    sample = jt.array(rng.random((1, 4, 32, 32), dtype=np.float32))
    optimizer.step(jt.abs(model(sample) - sample).mean())
    expected_parameter = np.array(next(iter(model.state_dict().values())).numpy(), copy=True)
    expected_m = np.array(optimizer.param_groups[0]["m"][0].numpy(), copy=True)
    expected_values = np.array(optimizer.param_groups[0]["values"][0].numpy(), copy=True)

    state_path = tmp_path / "training.pkl"
    save_training_state(
        model,
        optimizer,
        rng,
        state_path,
        step=17,
        elapsed_seconds=12.5,
        metadata={"stage": "pretrain"},
    )
    expected_next_random = rng.random(4)

    restored_model = UNet(channels=2)
    restored_optimizer = _optimizer(restored_model, learning_rate=9.0e-4)
    restored_rng = np.random.default_rng(1)
    restored = load_training_state(
        restored_model,
        restored_optimizer,
        restored_rng,
        state_path,
    )

    assert restored["step"] == 17
    assert restored["elapsed_seconds"] == 12.5
    assert restored["metadata"] == {"stage": "pretrain"}
    assert restored_optimizer.n_step == 1
    assert restored_optimizer.lr == 1.0e-4
    np.testing.assert_allclose(
        next(iter(restored_model.state_dict().values())).numpy(), expected_parameter
    )
    np.testing.assert_allclose(restored_optimizer.param_groups[0]["m"][0].numpy(), expected_m)
    np.testing.assert_allclose(
        restored_optimizer.param_groups[0]["values"][0].numpy(), expected_values
    )
    np.testing.assert_allclose(restored_rng.random(4), expected_next_random)


def test_training_state_contains_only_materialized_optimizer_arrays(tmp_path) -> None:
    model = UNet(channels=2)
    optimizer = _optimizer(model)
    state_path = tmp_path / "materialized-training.pkl"

    save_training_state(
        model,
        optimizer,
        np.random.default_rng(2022),
        state_path,
        step=0,
    )
    saved = jt.load(str(state_path))

    assert all(isinstance(value, np.ndarray) for value in saved["model"].values())
    for group in saved["optimizer"]["param_groups"]:
        assert all(isinstance(value, np.ndarray) for value in group["m"])
        assert all(isinstance(value, np.ndarray) for value in group["values"])


def test_paper_learning_rate_changes_after_each_milestone() -> None:
    schedule = {
        "initial": 1.0e-4,
        "milestones": [128800, 231840],
        "values": [5.0e-5, 1.0e-5],
    }

    assert learning_rate_for_step(1, schedule) == 1.0e-4
    assert learning_rate_for_step(128800, schedule) == 1.0e-4
    assert learning_rate_for_step(128801, schedule) == 5.0e-5
    assert learning_rate_for_step(231840, schedule) == 5.0e-5
    assert learning_rate_for_step(231841, schedule) == 1.0e-5


def _write_pretrain_config(tmp_path, name, iterations):
    clean_dir = tmp_path / "clean"
    clean_dir.mkdir(exist_ok=True)
    clean_path = clean_dir / "sample.npz"
    if not clean_path.exists():
        np.savez(
            clean_path,
            im=np.random.default_rng(7).random((4, 32, 32), dtype=np.float32),
            black_level=np.zeros(4, dtype=np.float32),
            white_level=np.ones(4, dtype=np.float32),
            wb=np.ones(4, dtype=np.float32),
            ccm=np.eye(3, dtype=np.float32),
        )
    config = {
        "runtime": {"seed": 2022, "use_cuda": False},
        "model": {"kind": "unet", "channels": 2},
        "data": {"clean_dir": str(clean_dir)},
        "train": {
            "iterations": iterations,
            "crop_size": 32,
            "learning_rate": 1.0e-4,
            "noise_model": "proxy",
            "log_every": 10,
            "save_every": 1,
        },
        "output": {
            "checkpoint": str(tmp_path / f"{name}.pkl"),
            "log": str(tmp_path / f"{name}.jsonl"),
            "pretrain_state": str(tmp_path / f"{name}.training.pkl"),
        },
    }
    config_path = tmp_path / f"{name}.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path


def test_pretrain_resume_matches_uninterrupted_training(tmp_path) -> None:
    uninterrupted_config = _write_pretrain_config(tmp_path, "uninterrupted", 4)
    uninterrupted_checkpoint = run_pretrain(uninterrupted_config)

    resumed_config = _write_pretrain_config(tmp_path, "resumed", 2)
    run_pretrain(resumed_config)
    resumed_config = _write_pretrain_config(tmp_path, "resumed", 4)
    state_path = tmp_path / "resumed.training.pkl"
    resumed_checkpoint = run_pretrain(resumed_config, resume_path=state_path)

    uninterrupted = jt.load(str(uninterrupted_checkpoint))
    resumed = jt.load(str(resumed_checkpoint))
    assert uninterrupted.keys() == resumed.keys()
    for name in uninterrupted:
        np.testing.assert_allclose(uninterrupted[name], resumed[name], rtol=0, atol=0)

    records = [
        json.loads(line)
        for line in (tmp_path / "resumed.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [record["step"] for record in records if record.get("stage") == "pretrain"] == [
        1,
        2,
        3,
        4,
    ]
