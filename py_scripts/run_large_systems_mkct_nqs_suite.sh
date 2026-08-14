#!/usr/bin/env bash
set -euo pipefail

# Large-system pi-active MKCT-NQS-only launcher.
#
# Defaults:
#   - Molecules: C10H8, C14H10, C14H10_2, xanthone.
#   - Active spaces keep only pi electrons and pi orbitals.
#   - Runs electronic MKCT-NQS spectra only.
#   - Exact MKCT, all ELPH stages, and NAQS joint-correction ELPH are disabled.
#   - Electronic NQS is retrained by default; set RETRAIN_NQS=0 to reuse caches.
#
# Common overrides:
#   NQS_PROFILES=adaptive bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   RETRAIN_NQS=0 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   RESULT_ROOT=result/large_systems_mkct_nqs_retry bash py_scripts/run_large_systems_mkct_nqs_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/large_systems_mkct_nqs}"
LOG_ROOT="${LOG_ROOT:-result/logs/large_systems_mkct_nqs}"

export RETRAIN_NQS="${RETRAIN_NQS:-1}"
export RETRAIN_ELPH_NQS=0
export RUN_NAQS_JOINT_ELPH=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_large_systems_mkct_nqs_suite.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
