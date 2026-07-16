#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_DIR="${LED_VENV:-/root/autodl-tmp/led-jittor-venv}"
MODE="${1:-full}"

if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  echo "Run scripts/bootstrap_autodl.sh first." >&2
  exit 1
fi
source "${VENV_DIR}/bin/activate"
export use_cutlass=0
cd "${PROJECT_ROOT}"

run_pretrain() {
  local config="$1"
  local state="$2"
  local args=(python train_pretrain.py --config "${config}")
  if [[ -f "${state}" ]]; then
    args+=(--resume "${state}")
  fi
  "${args[@]}"
}

if [[ "${MODE}" == "smoke" ]]; then
  rm -rf artifacts/paper_long/cloud_smoke
  run_pretrain \
    configs/paper_long/cloud_smoke.yaml \
    artifacts/paper_long/cloud_smoke/latest.pkl
  echo "Cloud smoke passed. Review the 10 losses before starting full training."
  exit 0
fi

if [[ "${MODE}" != "full" ]]; then
  echo "Usage: bash scripts/run_paper_long.sh [smoke|full]" >&2
  exit 2
fi

mkdir -p artifacts/paper_long/logs
exec > >(tee -a artifacts/paper_long/logs/autodl_console.log) 2>&1

echo "=== E0 pretraining ==="
run_pretrain \
  configs/paper_long/e0_unet.yaml \
  artifacts/paper_long/training_states/e0_pretrain.latest.pkl
python train_finetune.py --config configs/paper_long/e0_unet.yaml

echo "=== Shared CSA/RepNR pretraining ==="
run_pretrain \
  configs/paper_long/repnr_shared_pretrain.yaml \
  artifacts/paper_long/training_states/repnr_shared_pretrain.latest.pkl
python train_finetune.py --config configs/paper_long/e1_csa.yaml
python train_finetune.py --config configs/paper_long/e2_repnr.yaml

for model in e0 e1 e2; do
  for ratio in 100 250 300; do
    python test.py --config "configs/paper_long/eval/${model}_${ratio}.yaml"
  done
done

python deploy.py --config configs/paper_long/e2_repnr.yaml
python scripts/summarize_ablation.py --metric-set paper_long
echo "Paper-scale E0/E1/E2 run completed."

