#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PACKAGE_ROOT="$(cd "${PROJECT_ROOT}/.." && pwd)"
VENV_DIR="${LED_VENV:-/root/autodl-tmp/led-jittor-venv}"

echo "[1/6] Uploaded files"
if [[ -f "${PACKAGE_ROOT}/SHA256SUMS.txt" ]]; then
  (cd "${PACKAGE_ROOT}" && sha256sum --check SHA256SUMS.txt)
else
  echo "SHA256SUMS.txt not found; continuing outside the packaged layout."
fi

echo "[2/6] GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader
if command -v nvcc >/dev/null 2>&1; then
  nvcc --version | tail -n 1
else
  echo "nvcc is missing. Choose an AutoDL CUDA devel image before training." >&2
  exit 1
fi

echo "[3/6] Python environment: ${VENV_DIR}"
if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
  python3 -m venv "${VENV_DIR}"
fi
source "${VENV_DIR}/bin/activate"

echo "[4/6] Dependencies"
python -m pip install --upgrade pip wheel setuptools
python -m pip install -r "${PROJECT_ROOT}/requirements.txt"

echo "[5/6] Jittor CUDA smoke"
export use_cutlass=0
python "${PROJECT_ROOT}/scripts/check_env.py"

echo "[6/6] Unit tests"
cd "${PROJECT_ROOT}"
pytest -q
echo "AutoDL environment is ready. Do not start the full run until cloud_smoke passes."
