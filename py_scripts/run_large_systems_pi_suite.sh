#!/usr/bin/env bash
set -euo pipefail

# Optimized large-system pi-active production launcher.
#
# Defaults:
#   - Molecules: C10H8, C14H10, C14H10_2, xanthone.
#   - Active spaces keep only pi electrons and pi orbitals.
#   - Existing electronic NQS export artifacts are reused to avoid rewriting
#     huge electronic ham_sp files.
#   - ELPH-NQS/VMC artifacts are forcibly retrained.
#   - Huang-Rhys mode cutoff defaults to 0.2.
#   - Supervised exact-init warmstart is disabled by default.
#   - Encoded phonons default to 4 levels after an 8-level source space.
#   - Identity phonon encoding skips SVD encoder optimization for these spaces.
#     This means the encoded basis is the fixed |0>..|3> low-Fock truncation;
#     VMC still trains amplitudes in that basis, but the basis is not optimized.
#     SVD was disabled because C10H8 needs about 199 GiB for the half-encoded
#     exact sparse problem used by the SVD encoder workflow.
#   - Unencoded VMC ELPH is skipped because the large unencoded spaces are too large.
#   - Electronic MKCT-NQS spectrum output is produced from existing NQS artifacts.
#   - Exact MKCT and exact qubit ELPH stages are skipped for these large spaces.
#   - NAQS joint-correction ELPH is always disabled.
#
# Common overrides:
#   NQS_PROFILES=adaptive bash py_scripts/run_large_systems_pi_suite.sh
#   RETRAIN_NQS=0 RETRAIN_ELPH_NQS=0 bash py_scripts/run_large_systems_pi_suite.sh
#   RESULT_ROOT=result/large_systems_retry bash py_scripts/run_large_systems_pi_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/large_systems}"
LOG_ROOT="${LOG_ROOT:-result/logs/large_systems}"

export RETRAIN_NQS="${RETRAIN_NQS:-0}"
export RETRAIN_ELPH_NQS="${RETRAIN_ELPH_NQS:-1}"
export ELPH_VMC_EXACT_INIT_EPOCHS="${ELPH_VMC_EXACT_INIT_EPOCHS:-0}"
export PHONON_CUTOFFS="${PHONON_CUTOFFS:-7}"
export ENCODED_FULL_PHONON_LEVELS="${ENCODED_FULL_PHONON_LEVELS:-8}"
export ENCODED_PHONON_LEVELS="${ENCODED_PHONON_LEVELS:-4}"
export ELPH_ENCODER_STRATEGY="${ELPH_ENCODER_STRATEGY:-identity}"
export RUN_NAQS_JOINT_ELPH=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_large_systems_pi_suite.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  "$@"
