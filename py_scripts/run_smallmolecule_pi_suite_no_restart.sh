#!/usr/bin/env bash
set -euo pipefail

# Optimized small-molecule pi-active production launcher.
#
# Defaults:
#   - Molecules: C10H8, C14H10, C14H10_2, xanthone.
#   - Active spaces keep only pi electrons and pi orbitals.
#   - Existing NQS and ELPH-NQS artifacts are reused when present.
#   - VMC stages use 1000 supervised exact-init warmstart epochs by default.
#   - NAQS joint-correction ELPH is always disabled.
#
# Common overrides:
#   NQS_PROFILES=adaptive bash py_scripts/run_smallmolecule_pi_suite_no_restart.sh
#   RETRAIN_NQS=1 RETRAIN_ELPH_NQS=1 bash py_scripts/run_smallmolecule_pi_suite_no_restart.sh
#   RESULT_ROOT=result/large_systems_retry bash py_scripts/run_smallmolecule_pi_suite_no_restart.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/large_systems}"
LOG_ROOT="${LOG_ROOT:-result/logs/large_systems}"

export RETRAIN_NQS="${RETRAIN_NQS:-0}"
export RETRAIN_ELPH_NQS="${RETRAIN_ELPH_NQS:-0}"
export ELPH_VMC_EXACT_INIT_EPOCHS="${ELPH_VMC_EXACT_INIT_EPOCHS:-1000}"
export RUN_NAQS_JOINT_ELPH=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_smallmolecule_pi_suite_no_restart.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
