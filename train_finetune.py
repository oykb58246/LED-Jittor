"""Two-stage few-shot finetuning: target CSA first, OMNR second."""

import argparse
from pathlib import Path
import time
from typing import Optional, Tuple

import jittor as jt

from data.dataset import PairedRawDataset
from utils.checkpoint import load_checkpoint, save_checkpoint
from utils.config import load_config, require_section, resolve_project_path
from utils.model_factory import (
    alignment_parameters,
    auxiliary_parameters,
    build_model,
    forward_model,
)
from utils.runtime import configure_runtime
from utils.training import append_jsonl
from utils.visualize import save_comparison


PROJECT_ROOT = Path(__file__).resolve().parent


def _run_stage(
    model,
    kind: str,
    dataset: PairedRawDataset,
    parameters,
    *,
    stage: str,
    iterations: int,
    learning_rate: float,
    log_every: int,
    log_path: Path,
    global_step: int,
) -> Tuple[int, Optional[tuple]]:
    if iterations == 0:
        return global_step, None
    if not parameters:
        raise ValueError(f"Stage '{stage}' has iterations but no trainable parameters")
    optimizer = jt.optim.Adam(parameters, lr=learning_rate)
    started = time.perf_counter()
    last_batch = None
    for local_step in range(1, iterations + 1):
        sample = dataset[(global_step + local_step - 1) % len(dataset)]
        lq = jt.array(sample["lq"][None, ...])
        gt = jt.array(sample["gt"][None, ...])
        prediction = forward_model(model, kind, lq, branch=-1)
        loss = jt.abs(prediction - gt).mean()
        optimizer.step(loss)
        loss_value = float(loss.item())
        step = global_step + local_step
        append_jsonl(
            log_path,
            {"step": step, "stage": stage, "loss": loss_value, "seconds": time.perf_counter() - started},
        )
        if local_step == 1 or local_step % log_every == 0 or local_step == iterations:
            print(f"[{stage}] step={local_step}/{iterations} loss={loss_value:.6f}")
        last_batch = (sample["lq"], prediction.numpy()[0], sample["gt"])
    return global_step + iterations, last_batch


def run(config_path: Path) -> Path:
    config = load_config(config_path)
    runtime = require_section(config, "runtime")
    model_config = require_section(config, "model")
    data_config = require_section(config, "data")
    train_config = require_section(config, "train")
    output_config = require_section(config, "output")
    configure_runtime(runtime)

    model, kind = build_model(model_config)
    pretrained = resolve_project_path(PROJECT_ROOT, train_config["pretrained"])
    load_checkpoint(model, pretrained)
    if kind != "unet":
        model.generalize_target()
    model.train()

    dataset = PairedRawDataset(
        pair_file=resolve_project_path(PROJECT_ROOT, data_config["pair_file"]),
        data_root=resolve_project_path(PROJECT_ROOT, data_config["data_root"]),
        crop_size=int(data_config["crop_size"]) if data_config.get("crop_size") is not None else None,
        training=True,
        seed=int(runtime.get("seed", 2022)),
        clip_zero=bool(data_config.get("clip_zero", False)),
    )
    log_path = resolve_project_path(
        PROJECT_ROOT, output_config.get("finetune_log", output_config["log"])
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text("", encoding="utf-8")
    log_every = max(1, int(train_config.get("log_every", 20)))

    align_iterations = int(train_config.get("align_iterations", 1000))
    aux_iterations = int(train_config.get("aux_iterations", 500))
    if kind != "repnr" and aux_iterations:
        raise ValueError("Only E2/repnr has an OMNR stage; set aux_iterations to zero")

    step, last_batch = _run_stage(
        model,
        kind,
        dataset,
        alignment_parameters(model, kind),
        stage="target_csa" if kind != "unet" else "baseline_finetune",
        iterations=align_iterations,
        learning_rate=float(train_config.get("align_learning_rate", 1e-4)),
        log_every=log_every,
        log_path=log_path,
        global_step=0,
    )
    step, aux_batch = _run_stage(
        model,
        kind,
        dataset,
        auxiliary_parameters(model, kind),
        stage="omnr",
        iterations=aux_iterations,
        learning_rate=float(train_config.get("aux_learning_rate", 1e-5)),
        log_every=log_every,
        log_path=log_path,
        global_step=step,
    )
    last_batch = aux_batch or last_batch

    checkpoint_path = resolve_project_path(
        PROJECT_ROOT, output_config.get("finetune_checkpoint", output_config["checkpoint"])
    )
    save_checkpoint(
        model,
        checkpoint_path,
        metadata={
            "kind": kind,
            "align_iterations": align_iterations,
            "aux_iterations": aux_iterations,
            "config": str(config_path),
        },
    )
    preview_value = output_config.get("finetune_preview", output_config.get("preview"))
    if last_batch is not None and preview_value:
        save_comparison(*last_batch, resolve_project_path(PROJECT_ROOT, preview_value))
    print(f"checkpoint: {checkpoint_path}")
    return checkpoint_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Jittor LED two-pair finetuning")
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    run(args.config)


if __name__ == "__main__":
    main()
