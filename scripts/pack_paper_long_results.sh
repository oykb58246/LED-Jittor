#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${PROJECT_ROOT}"

OUTPUT="${1:-paper_long_results.tar.gz}"
tar -czf "${OUTPUT}" \
  artifacts/paper_long/checkpoints \
  artifacts/paper_long/logs \
  ../07_结果图
sha256sum "${OUTPUT}" > "${OUTPUT}.sha256"
echo "Results: ${PROJECT_ROOT}/${OUTPUT}"
echo "SHA256:  ${PROJECT_ROOT}/${OUTPUT}.sha256"

