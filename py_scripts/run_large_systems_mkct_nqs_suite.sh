#!/usr/bin/env bash
set -euo pipefail

# Large-system pi-active matrix-free MKCT-NQS-only launcher.
#
# Defaults:
#   - Molecules: C10H8, C14H10, C14H10_2, xanthone.
#   - Active spaces keep only pi electrons and pi orbitals.
#   - Runs electronic MKCT-NQS spectra only.
#   - Uses matrix-free Pauli matvecs; it does not run the full NQS ham_sp export.
#   - Matrix-free MKCT matvecs run on CuPy/CUDA by default.
#   - Runs molecule-aware/adaptive NQS only.
#   - Exact MKCT, all ELPH stages, and NAQS joint-correction ELPH are disabled.
#   - Electronic NQS is retrained by default; set RETRAIN_NQS=0 to reuse caches.
#   - Electronic NQS sampling defaults to the original reference-code values:
#     n_samps=1e5, n_samps_max=1e10, n_unq_samps_min=1e4,
#     n_unq_samps_max=1e5.
#   - Electronic NQS lr_lut defaults to 1e-3, matching small-molecule production.
#   - Electronic NQS training logs every 100 epochs.
#   - MKCT_NQS_CUTOFF fixes the matrix-free Lanczos cutoff.
#   - MKCT_NQS_MAX_CUTOFF caps the auto-selected matrix-free Lanczos cutoff
#     and defaults to 50 for large-system memory control.
#   - MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL defaults to 1, clearing unused CuPy
#     memory-pool blocks after each Lanczos step.
#   - MKCT_NQS_PSI_BATCH_SIZE defaults to 50000 for full-basis NQS psi0 evaluation.
#   - PySCF temporary out-of-core files are written under RESULT_ROOT/.tmp,
#     not /tmp, to avoid small root tmpfs failures on large AO2MO transforms.
#
# Common overrides:
#   NQS_PROFILES=old,adaptive bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   RETRAIN_NQS=0 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_LR_LUT=0.001 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_OUTPUT_FREQ=100 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_CUTOFF=30 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_MATRIX_FREE_DEVICE=cpu bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL=0 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_PSI_BATCH_SIZE=10000 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_CAPPED_SAMPLING=1 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   MKCT_NQS_CAPPED_SAMPLING=1 MKCT_NQS_N_SAMPS=10000 MKCT_NQS_N_SAMPS_MAX=100000 bash py_scripts/run_large_systems_mkct_nqs_suite.sh
#   RESULT_ROOT=result/large_systems_mkct_nqs_retry bash py_scripts/run_large_systems_mkct_nqs_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/large_systems_mkct_nqs}"
LOG_ROOT="${LOG_ROOT:-result/logs/large_systems_mkct_nqs}"

export RETRAIN_NQS="${RETRAIN_NQS:-1}"
export NQS_PROFILES="${NQS_PROFILES:-adaptive}"
export RETRAIN_ELPH_NQS=0
export RUN_NAQS_JOINT_ELPH=0
export MKCT_NQS_MAX_CUTOFF="${MKCT_NQS_MAX_CUTOFF:-50}"
export MKCT_NQS_MATRIX_FREE_DEVICE="${MKCT_NQS_MATRIX_FREE_DEVICE:-cupy}"
export MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL="${MKCT_NQS_CLEAR_GPU_CACHE_INTERVAL:-1}"
export MKCT_NQS_PSI_BATCH_SIZE="${MKCT_NQS_PSI_BATCH_SIZE:-50000}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export TMPDIR="${TMPDIR:-${RESULT_ROOT}/.tmp}"
export TEMP="${TEMP:-${TMPDIR}}"
export TMP="${TMP:-${TMPDIR}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}" "${TMPDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_large_systems_mkct_nqs_suite.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
