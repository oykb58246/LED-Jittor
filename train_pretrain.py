"""Reduced LED pretraining on clean RAW caches and five virtual cameras."""

import argparse
from pathlib import Path
import time

import jittor as jt

from data.noise import (
    DEFAULT_VIRTUAL_CAMERAS,
    add_official_virtual_camera_noise,
    add_virtual_camera_noise,
    load_official_virtual_camera_profiles,
)
from utils.checkpoint import load_training_state, save_checkpoint, save_training_state
from utils.config import load_config, require_section, resolve_project_path
from utils.model_factory import build_model, forward_model, pretrain_parameters
from utils.runtime import configure_runtime
from utils.training import (
    append_jsonl,
    discover_clean_caches,
    learning_rate_for_step,
    sample_clean_patch_with_metadata,
)
from utils.visualize import save_comparison


PROJECT_ROOT = Path(__file__).resolve().parent


def synthesize_pretrain_pair(
    *,
    clean,
    sensor_scale,
    branch: int,
    rng,
    noise_model: str,
    official_profiles,
    ratio_range,
) -> tuple:
    noise_model = str(noise_model).lower()
    if noise_model == "proxy":
        return (
            add_virtual_camera_noise(clean, DEFAULT_VIRTUAL_CAMERAS[branch], rng),
            {"noise_model": "proxy"},
        )
    if noise_model == "official_ptrqc":
        if not official_profiles:
            raise ValueError("official_ptrqc requires official virtual-camera profiles")
        ratio_min, ratio_max = (int(value) for value in ratio_range)
        if ratio_min <= 0 or ratio_max < ratio_min:
            raise ValueError(f"Invalid ratio_range: {ratio_range}")
        ratio = int(rng.integers(ratio_min, ratio_max + 1))
        noisy, metadata = add_official_virtual_camera_noise(
            clean,
            sensor_scale,
            official_profiles[branch],
            rng,
            ratio=ratio,
        )
        metadata["noise_model"] = "official_ptrqc"
        return noisy, metadata
    raise ValueError(
        f"Unknown pretraining noise model '{noise_model}', choose proxy/official_ptrqc"
    )


def run(config_path: Path, resume_path: Path = None) -> Path:
    config = load_config(config_path)
    runtime = require_section(config, "runtime")
    model_config = require_section(config, "model")
    data_config = require_section(config, "data")
    train_config = require_section(config, "train")
    output_config = require_section(config, "output")
    rng = configure_runtime(runtime)

    model, kind = build_model(model_config)
    model.train()
    parameters = pretrain_parameters(model, kind)
    initial_learning_rate = float(train_config.get("learning_rate", 1e-4))
    optimizer = jt.optim.Adam(parameters, lr=initial_learning_rate)

    clean_dir = resolve_project_path(PROJECT_ROOT, data_config["clean_dir"])
    clean_paths = discover_clean_caches(clean_dir)
    iterations = int(train_config.get("iterations", 1000))
    crop_size = int(train_config.get("crop_size", 256))
    log_every = max(1, int(train_config.get("log_every", 20)))
    log_path = resolve_project_path(
        PROJECT_ROOT, output_config.get("pretrain_log", output_config["log"])
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    state_value = output_config.get("pretrain_state")
    state_path = resolve_project_path(PROJECT_ROOT, state_value) if state_value else None
    save_every = max(0, int(train_config.get("save_every", 0)))
    learning_rate_schedule = dict(train_config.get("lr_schedule", {}))
    learning_rate_schedule.setdefault("initial", initial_learning_rate)

    noise_model = str(train_config.get("noise_model", "proxy")).lower()
    ratio_range = tuple(train_config.get("ratio_range", (100, 300)))
    official_profiles = ()
    if noise_model == "official_ptrqc":
        checkpoint_value = data_config.get("noise_checkpoint")
        if not checkpoint_value:
            raise ValueError("official_ptrqc requires data.noise_checkpoint")
        official_profiles = load_official_virtual_camera_profiles(
            resolve_project_path(PROJECT_ROOT, checkpoint_value)
        )
        camera_count = len(official_profiles)
    elif noise_model == "proxy":
        camera_count = len(DEFAULT_VIRTUAL_CAMERAS)
    else:
        raise ValueError(
            f"Unknown pretraining noise model '{noise_model}', choose proxy/official_ptrqc"
        )

    if kind != "unet" and model.branch_num != camera_count:
        raise ValueError("LED pretraining expects five CSA branches for five virtual cameras")

    start_step = 0
    previous_elapsed = 0.0
    if resume_path is not None:
        resume_path = resolve_project_path(PROJECT_ROOT, resume_path)
        restored = load_training_state(model, optimizer, rng, resume_path)
        start_step = restored["step"]
        previous_elapsed = restored["elapsed_seconds"]
        restored_metadata = restored["metadata"]
        expected_metadata = {
            "kind": kind,
            "noise_model": noise_model,
            "crop_size": crop_size,
        }
        for key, expected in expected_metadata.items():
            actual = restored_metadata.get(key)
            if actual != expected:
                raise ValueError(
                    f"Resume state {key} mismatch: expected {expected!r}, got {actual!r}"
                )
        if start_step > iterations:
            raise ValueError(
                f"Resume state is already at step {start_step}, beyond iterations={iterations}"
            )
        append_jsonl(
            log_path,
            {"stage": "resume", "step": start_step, "state": str(resume_path)},
        )
        print(f"resume: {resume_path} at step {start_step}")
    else:
        log_path.write_text("", encoding="utf-8")

    started = time.perf_counter() - previous_elapsed
    last_batch = None
    training_metadata = {
        "kind": kind,
        "noise_model": noise_model,
        "crop_size": crop_size,
        "config": str(config_path),
    }
    for step in range(start_step + 1, iterations + 1):
        learning_rate = learning_rate_for_step(step, learning_rate_schedule)
        optimizer.lr = learning_rate
        for parameter_group in optimizer.param_groups:
            if "lr" in parameter_group:
                parameter_group["lr"] = learning_rate
        branch = (
            int(rng.integers(0, camera_count))
            if noise_model == "official_ptrqc"
            else (step - 1) % camera_count
        )
        clean, sensor_scale = sample_clean_patch_with_metadata(clean_paths, crop_size, rng)
        noisy, noise_metadata = synthesize_pretrain_pair(
            clean=clean,
            sensor_scale=sensor_scale,
            branch=branch,
            rng=rng,
            noise_model=noise_model,
            official_profiles=official_profiles,
            ratio_range=ratio_range,
        )
        lq = jt.array(noisy[None, ...])
        gt = jt.array(clean[None, ...])
        prediction = forward_model(model, kind, lq, branch=branch)
        loss = jt.abs(prediction - gt).mean()
        optimizer.step(loss)
        loss_value = float(loss.item())
        elapsed = time.perf_counter() - started
        record = {
            "step": step,
            "stage": "pretrain",
            "branch": branch,
            "loss": loss_value,
            "seconds": elapsed,
            "learning_rate": learning_rate,
        }
        record.update(noise_metadata)
        append_jsonl(log_path, record)
        if step == 1 or step % log_every == 0 or step == iterations:
            print(f"[pretrain] step={step}/{iterations} branch={branch} loss={loss_value:.6f}")
        if state_path is not None and save_every and step % save_every == 0:
            save_training_state(
                model,
                optimizer,
                rng,
                state_path,
                step=step,
                elapsed_seconds=elapsed,
                metadata=training_metadata,
            )
        last_batch = (noisy, prediction.numpy()[0], clean)

    if state_path is not None:
        save_training_state(
            model,
            optimizer,
            rng,
            state_path,
            step=iterations,
            elapsed_seconds=time.perf_counter() - started,
            metadata=training_metadata,
        )

    checkpoint_path = resolve_project_path(
        PROJECT_ROOT, output_config.get("pretrain_checkpoint", output_config["checkpoint"])
    )
    save_checkpoint(
        model,
        checkpoint_path,
        metadata={"kind": kind, "iterations": iterations, "config": str(config_path)},
    )
    preview_value = output_config.get("pretrain_preview", output_config.get("preview"))
    if last_batch is not None and preview_value:
        save_comparison(
            *last_batch,
            resolve_project_path(PROJECT_ROOT, preview_value),
        )
    print(f"checkpoint: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Reduced Jittor LED pretraining")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    run(args.config, resume_path=args.resume)


if __name__ == "__main__":
    main()
