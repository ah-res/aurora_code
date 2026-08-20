#!/usr/bin/env bash
set -euo pipefail

# Final production launcher.
#
# Defaults:
#   - H2_1..H2_4 use molecule-aware/adaptive MKCT-NQS only.
#   - N2/O2/C2/NH3/H2O/H2S/C2H4O/C6H6 run both old and adaptive MKCT-NQS.
#   - Exact MKCT-ELPH is produced with and without phonon encoding.
#   - ELPH VMC is produced with and without phonon encoding, without supervised
#     exact-init warm start unless ELPH_VMC_EXACT_INIT_EPOCHS is set.
#   - CUDA is requested for Torch NQS/VMC, CuPy KPM moment export, CuPy exact
#     MKCT sparse solves/Lanczos, CuPy exact ELPH solves, CuPy encoder
#     optimization, and GPU4PySCF-enabled molecular PySCF stages when available.
#   - Each job logs independently; failures are reported in the manifest and do
#     not prevent later molecules from running.
#
# Common overrides:
#   NQS_TRAIN_EPOCHS=1000 ELPH_VMC_TRAIN_EPOCHS=1000 bash py_scripts/run_final_production_suite.sh
#   ELPH_VMC_EXACT_INIT_EPOCHS=1000 bash py_scripts/run_final_production_suite.sh
#   INCLUDE_H2_CHAIN=0 RESULT_ROOT=result/final_no_h2 bash py_scripts/run_final_production_suite.sh
#   NQS_MOMENTS_DEVICE=torch_cpu bash py_scripts/run_final_production_suite.sh
#   MKCT_BACKEND=scipy bash py_scripts/run_final_production_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/aurora/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/final_production_suite_tight}"
LOG_ROOT="${LOG_ROOT:-result/logs/final_production_suite_tight}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_final_production_suite.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
