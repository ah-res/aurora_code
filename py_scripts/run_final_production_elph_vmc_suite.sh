#!/usr/bin/env bash
set -euo pipefail

# Run the final production molecule list with the ELPH-NQS backend fixed to VMC.
# The molecule order and active spaces are owned by run_final_production_suite.py.
#
# Common overrides:
#   NQS_PROFILES=adaptive bash py_scripts/run_final_production_elph_vmc_suite.sh
#   INCLUDE_H2_CHAIN=0 bash py_scripts/run_final_production_elph_vmc_suite.sh
#   NQS_TRAIN_EPOCHS=1000 ELPH_VMC_TRAIN_EPOCHS=1000 bash py_scripts/run_final_production_elph_vmc_suite.sh
#
# This launcher intentionally disables supervised ELPH VMC exact-init warmstart.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/mkct/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/final_production_elph_vmc_suite}"
LOG_ROOT="${LOG_ROOT:-result/logs/final_production_elph_vmc_suite}"
RUN_LABEL_PREFIX="${RUN_LABEL_PREFIX:-final_prod_elph_vmc}"

export ELPH_NQS_BACKEND="vmc"
export ELPH_VMC_EXACT_INIT_EPOCHS=0
export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

exec "${PYTHON_BIN}" -u py_scripts/run_final_production_suite.py \
  --python-bin "${PYTHON_BIN}" \
  --result-root "${RESULT_ROOT}" \
  --log-root "${LOG_ROOT}" \
  --run-label-prefix "${RUN_LABEL_PREFIX}" \
  --elph-nqs-backend vmc \
  --elph-vmc-exact-init-epochs 0 \
  "$@"
