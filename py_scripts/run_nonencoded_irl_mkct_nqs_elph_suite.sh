#!/usr/bin/env bash
set -euo pipefail

# Non-encoded IRL MKCT-NQS-ELPH suite for H2O, NH3, N2, and H2S.
# The Python runner launches one fresh no-warm-start benchmark per molecule
# and CF-MKCT convergence tolerance, appending both tolerances to each
# molecule-wise log.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/aurora/bin/python}"
export PYTHONPATH="${PYTHONPATH:-${REPO_ROOT}}"
export RESULT_ROOT="${RESULT_ROOT:-${REPO_ROOT}/result/nonencoded_irl_mkct_nqs_elph_3000}"
export LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/result/logs/nonencoded_irl_mkct_nqs_elph_3000}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${REPO_ROOT}/.cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"
export TORCH_HOME="${TORCH_HOME:-${REPO_ROOT}/.cache/torch}"
export TMPDIR="${TMPDIR:-${RESULT_ROOT}/.tmp}"
export TEMP="${TEMP:-${TMPDIR}}"
export TMP="${TMP:-${TMPDIR}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${TMPDIR}"

exec "${PYTHON_BIN}" -u "${SCRIPT_DIR}/run_nonencoded_irl_mkct_nqs_elph_suite.py" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
