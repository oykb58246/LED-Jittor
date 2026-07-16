"""Model checkpoints and resumable training-state helpers."""

import json
from pathlib import Path
from typing import Dict, Optional, Union

import jittor as jt
import numpy as np


PathLike = Union[str, Path]


def _materialize_model_state(model) -> Dict[str, np.ndarray]:
    return {
        name: np.array(parameter.numpy(), copy=True)
        for name, parameter in model.state_dict().items()
    }


def _restore_model_state(model, saved: Dict) -> None:
    current = model.state_dict()
    missing = sorted(set(current) - set(saved))
    unexpected = sorted(set(saved) - set(current))
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint keys do not match the model: missing={missing}, unexpected={unexpected}"
        )

    values = {}
    shape_errors = []
    for name, target in current.items():
        value = saved[name]
        if isinstance(value, jt.Var):
            source = value
        elif hasattr(value, "detach"):
            source = jt.array(value.detach().cpu().numpy())
        else:
            source = jt.array(value)
        if tuple(source.shape) != tuple(target.shape):
            shape_errors.append(f"{name}: expected {target.shape}, got {source.shape}")
        values[name] = source
    if shape_errors:
        raise ValueError("Checkpoint parameter shapes do not match:\n" + "\n".join(shape_errors))

    for name, target in current.items():
        target.update(values[name])
        target.sync(False, False)


def save_checkpoint(model, path: PathLike, metadata: Optional[Dict] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = _materialize_model_state(model)
    jt.save(state, str(path))
    if metadata is not None:
        path.with_suffix(path.suffix + ".json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return path


def load_checkpoint(model, path: PathLike) -> None:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    _restore_model_state(model, jt.load(str(path)))


def _materialize_optimizer_state(optimizer) -> Dict:
    groups = []
    for group in optimizer.param_groups:
        groups.append(
            {
                "parameter_shapes": [tuple(parameter.shape) for parameter in group["params"]],
                "m": [np.array(value.numpy(), copy=True) for value in group["m"]],
                "values": [np.array(value.numpy(), copy=True) for value in group["values"]],
                "options": {
                    key: group[key]
                    for key in ("lr", "eps", "betas", "weight_decay")
                    if key in group
                },
            }
        )
    return {
        "lr": float(optimizer.lr),
        "n_step": int(optimizer.n_step),
        "eps": float(optimizer.eps),
        "betas": tuple(float(value) for value in optimizer.betas),
        "weight_decay": float(optimizer.weight_decay),
        "param_sync_iter": int(optimizer.param_sync_iter),
        "param_groups": groups,
    }


def _restore_optimizer_state(optimizer, saved: Dict) -> None:
    saved_groups = saved["param_groups"]
    if len(saved_groups) != len(optimizer.param_groups):
        raise ValueError(
            "Optimizer parameter-group count does not match: "
            f"expected {len(optimizer.param_groups)}, got {len(saved_groups)}"
        )

    optimizer.lr = float(saved["lr"])
    optimizer.n_step = int(saved["n_step"])
    optimizer.eps = float(saved["eps"])
    optimizer.betas = tuple(saved["betas"])
    optimizer.weight_decay = float(saved["weight_decay"])
    optimizer.param_sync_iter = int(saved["param_sync_iter"])

    for group_index, (target_group, saved_group) in enumerate(
        zip(optimizer.param_groups, saved_groups)
    ):
        expected_shapes = [tuple(parameter.shape) for parameter in target_group["params"]]
        saved_shapes = [tuple(shape) for shape in saved_group["parameter_shapes"]]
        if expected_shapes != saved_shapes:
            raise ValueError(
                f"Optimizer parameter shapes do not match in group {group_index}: "
                f"expected {expected_shapes}, got {saved_shapes}"
            )
        for key in ("m", "values"):
            target_values = target_group[key]
            saved_values = saved_group[key]
            if len(target_values) != len(saved_values):
                raise ValueError(
                    f"Optimizer state '{key}' count does not match in group {group_index}"
                )
            for target, value in zip(target_values, saved_values):
                source = jt.array(value).stop_grad()
                if tuple(source.shape) != tuple(target.shape):
                    raise ValueError(
                        f"Optimizer state '{key}' shape does not match in group {group_index}"
                    )
                target.update(source)
                target.sync(False, False)
        target_group.update(saved_group.get("options", {}))


def save_training_state(
    model,
    optimizer,
    rng: np.random.Generator,
    path: PathLike,
    *,
    step: int,
    elapsed_seconds: float = 0.0,
    metadata: Optional[Dict] = None,
) -> Path:
    """Atomically save everything needed to continue a deterministic training run."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "format_version": 1,
        "step": int(step),
        "elapsed_seconds": float(elapsed_seconds),
        "model": _materialize_model_state(model),
        "optimizer": _materialize_optimizer_state(optimizer),
        "rng_state": rng.bit_generator.state,
        "metadata": dict(metadata or {}),
    }
    temporary = path.with_suffix(path.suffix + ".tmp")
    jt.save(state, str(temporary))
    temporary.replace(path)
    return path


def load_training_state(
    model,
    optimizer,
    rng: np.random.Generator,
    path: PathLike,
) -> Dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Training state not found: {path}")
    saved = jt.load(str(path))
    if int(saved.get("format_version", 0)) != 1:
        raise ValueError(f"Unsupported training-state format: {saved.get('format_version')}")
    _restore_model_state(model, saved["model"])
    _restore_optimizer_state(optimizer, saved["optimizer"])
    rng.bit_generator.state = saved["rng_state"]
    return {
        "step": int(saved["step"]),
        "elapsed_seconds": float(saved.get("elapsed_seconds", 0.0)),
        "metadata": dict(saved.get("metadata", {})),
    }
