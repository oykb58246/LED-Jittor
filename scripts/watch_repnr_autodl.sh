#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/root/autodl-tmp/LED_AutoDL/03_Jittor复现"
CONFIG="configs/paper_long/repnr_shared_pretrain.yaml"
STATE="artifacts/paper_long/training_states/repnr_shared_pretrain.latest.pkl"
TRAIN_LOG="artifacts/paper_long/logs/repnr_shared_pretrain.jsonl"
CONSOLE_LOG="artifacts/paper_long/logs/autodl_repnr_console.log"
WATCHDOG_LOG="artifacts/paper_long/logs/autodl_repnr_watchdog.log"
TOTAL_STEPS=257600
STALL_SECONDS=1800
PERSIST_INTERVAL=5000
LIVE_BACKUP_DIR="/root/autodl-fs/LED_RepNR_live"

export PATH="/root/autodl-tmp/led-jittor-venv/bin:/root/miniconda3/bin:/usr/local/cuda-11.8/bin:/usr/bin:/bin"
export CUDA_HOME="/usr/local/cuda-11.8"
export python_config_path="/usr/bin/python3.10-config"
export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libstdc++.so.6"
export use_cutlass=0

cd "${PROJECT_ROOT}"
mkdir -p artifacts/paper_long/{logs,training_states,checkpoints}
exec 9>artifacts/paper_long/repnr_watchdog.lock
flock -n 9 || exit 0

log() {
  printf '[%s] %s\n' "$(date '+%F %T')" "$*" >> "${WATCHDOG_LOG}"
}

latest_step() {
  if [[ ! -s "${TRAIN_LOG}" ]]; then
    echo 0
    return
  fi
  tail -n 1 "${TRAIN_LOG}" | python -c 'import json,sys; print(int(json.load(sys.stdin)["step"]))' 2>/dev/null || echo 0
}

training_pids() {
  pgrep -f '^python train_pretrain.py --config configs/paper_long/repnr_shared_pretrain.yaml' || true
}

start_training() {
  local args=(python train_pretrain.py --config "${CONFIG}")
  if [[ -f "${STATE}" ]]; then
    args+=(--resume "${STATE}")
    log "Restarting from ${STATE}; recorded step $(latest_step)."
  else
    log "Starting RepNR pretraining without a checkpoint."
  fi
  nohup "${args[@]}" >> "${CONSOLE_LOG}" 2>&1 < /dev/null 9>&- &
  log "Training PID $! launched."
}

backup_checkpoint() {
  local step="$1"
  local backup_step_file="${LIVE_BACKUP_DIR}/BACKUP_STEP.txt"
  local backed_up=0
  if [[ -f "${backup_step_file}" ]]; then
    backed_up="$(cat "${backup_step_file}" 2>/dev/null || echo 0)"
  fi
  if [[ ! -f "${STATE}" ]] || (( step < PERSIST_INTERVAL )) || (( step / PERSIST_INTERVAL <= backed_up / PERSIST_INTERVAL )); then
    return
  fi

  mkdir -p "${LIVE_BACKUP_DIR}"
  cp "${STATE}" "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.latest.pkl.tmp"
  mv -f "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.latest.pkl.tmp" \
    "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.latest.pkl"
  cp "${TRAIN_LOG}" "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.jsonl.tmp"
  mv -f "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.jsonl.tmp" \
    "${LIVE_BACKUP_DIR}/repnr_shared_pretrain.jsonl"
  printf '%s\n' "${step}" > "${backup_step_file}.tmp"
  mv -f "${backup_step_file}.tmp" "${backup_step_file}"
  sync
  log "Persisted live checkpoint at step ${step}."
}

persist_and_shutdown() {
  local result_dir="/root/autodl-fs/LED_RepNR_result"
  local archive="/root/autodl-fs/LED_RepNR_result.tar"
  log "Training reached ${TOTAL_STEPS}; persisting results."
  rm -rf "${result_dir}"
  mkdir -p "${result_dir}"
  cp -a artifacts/paper_long/checkpoints "${result_dir}/"
  cp -a artifacts/paper_long/training_states "${result_dir}/"
  cp -a artifacts/paper_long/logs "${result_dir}/"
  cp -a configs/paper_long "${result_dir}/configs"
  date -Iseconds > "${result_dir}/COMPLETED_AT.txt"
  tar -cf "${archive}" -C /root/autodl-fs LED_RepNR_result
  sha256sum "${archive}" > "${archive}.sha256"
  sync
  log "Results persisted to ${archive}; shutting down to stop billing."
  shutdown -h now
}

log "Watchdog started."
while true; do
  step="$(latest_step)"
  if (( step >= TOTAL_STEPS )); then
    persist_and_shutdown
    exit 0
  fi

  backup_checkpoint "${step}"

  mapfile -t pids < <(training_pids)
  if (( ${#pids[@]} == 0 )); then
    start_training
    sleep 120
    continue
  fi

  if [[ -f "${TRAIN_LOG}" ]]; then
    now="$(date +%s)"
    modified="$(stat -c %Y "${TRAIN_LOG}")"
    if (( now - modified > STALL_SECONDS )); then
      log "No log progress for $((now - modified)) seconds at step ${step}; restarting."
      kill "${pids[@]}" 2>/dev/null || true
      sleep 30
      start_training
      sleep 120
      continue
    fi
  fi

  log "Healthy at step ${step}; PIDs ${pids[*]}."
  sleep 60
done
