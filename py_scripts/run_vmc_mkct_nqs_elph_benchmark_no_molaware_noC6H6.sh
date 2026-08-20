#!/usr/bin/env bash
set -euo pipefail

# Re-run the no-C6H6 VMC/MKCT-NQS-ELPH benchmark with the historical
# non-molecule-aware sampling profile while keeping outputs separate.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
AURORA_ROOT="${AURORA_ROOT:-${REPO_ROOT}}"
PATH_ROOT="${PATH_ROOT:-${AURORA_ROOT}/molecules}"
RESULT_ROOT="${RESULT_ROOT:-${AURORA_ROOT}/result/vmc_mkct_nqs_elph_spectra_3000_no_molaware_noC6H6}"
LOG_ROOT="${LOG_ROOT:-${AURORA_ROOT}/result/logs/vmc_mkct_nqs_elph_spectra_3000_no_molaware_noC6H6}"

export PYTHONPATH="${PYTHONPATH:-${AURORA_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${AURORA_ROOT}/.cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${AURORA_ROOT}/.cache}"
export TORCH_HOME="${TORCH_HOME:-${AURORA_ROOT}/.cache/torch}"
export TMPDIR="${TMPDIR:-${RESULT_ROOT}/.tmp}"
export TEMP="${TEMP:-${TMPDIR}}"
export TMP="${TMP:-${TMPDIR}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"

mkdir -p "${PATH_ROOT}" "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${TMPDIR}"

DATASETS=(
  H2_1_sto3g_2_2_pyscf
  H2_2_sto3g_4_4_pyscf
  H2O_sto3g_8_6_pyscf
  H2S_sto3g_8_6_pyscf
  NH3_sto3g_8_7_pyscf
  N2_sto3g_10_8_pyscf
  O2_sto3g_12_8_pyscf
  C2_sto3g_8_8_pyscf
)

COMMON_ARGS=(
  --path-root "${PATH_ROOT}"
  --result-root "${RESULT_ROOT}"
  --methods irl
  --sampling-profiles old
  --phonon-variants svd-qubit
  --svd-full-phonon-levels "${SVD_FULL_PHONON_LEVELS:-8}"
  --svd-encoded-phonon-levels "${SVD_ENCODED_PHONON_LEVELS:-4}"
  --svd-macroiterations "${SVD_MACROITERATIONS:-10}"
  --svd-backend "${SVD_BACKEND:-auto}"
  --hr-relative-cutoff "${HR_RELATIVE_CUTOFF:-0.01}"
  --train-epochs "${TRAIN_EPOCHS:-3000}"
  --output-freq "${OUTPUT_FREQ:-100}"
  --phonon-cutoffs "${PHONON_CUTOFFS:-1}"
  --n-points "${N_POINTS:-1000}"
  --cutoff-tolerance "${CUTOFF_TOLERANCE:-1e-3}"
  --xlim "${XLIM:-50}"
  --max-export-dim "${MAX_EXPORT_DIM:-1000000000}"
  --training-device "${TRAINING_DEVICE:-cuda}"
)

SUITE_MANIFEST="${LOG_ROOT}/suite_status.csv"
printf 'dataset,status,exit_code,log_file,start_time,end_time\n' > "${SUITE_MANIFEST}"

run_dataset() {
  local dataset="$1"
  local log_file="${LOG_ROOT}/${dataset}.log"
  local start_time
  local end_time
  local status
  start_time="$(date -Is)"

  {
    echo "[${start_time}] Starting ${dataset}"
    printf 'Command:'
    printf ' %q' "${PYTHON_BIN}" -u "${AURORA_ROOT}/py_scripts/benchmark_irl_mkct_nqs_elph_spectra.py" --data-names "${dataset}" "${COMMON_ARGS[@]}" "$@"
    printf '\n'
  } | tee "${log_file}"

  set +e
  "${PYTHON_BIN}" -u "${AURORA_ROOT}/py_scripts/benchmark_irl_mkct_nqs_elph_spectra.py" \
    --data-names "${dataset}" "${COMMON_ARGS[@]}" "$@" >> "${log_file}" 2>&1
  status="$?"
  set -e

  end_time="$(date -Is)"
  if [[ "${status}" -eq 0 ]]; then
    echo "[${end_time}] Finished ${dataset}" | tee -a "${log_file}"
    printf '%s,ok,%s,%s,%s,%s\n' "${dataset}" "${status}" "${log_file}" "${start_time}" "${end_time}" >> "${SUITE_MANIFEST}"
  else
    echo "[${end_time}] FAILED ${dataset}; exit_code=${status}" | tee -a "${log_file}"
    printf '%s,failed,%s,%s,%s,%s\n' "${dataset}" "${status}" "${log_file}" "${start_time}" "${end_time}" >> "${SUITE_MANIFEST}"
    if [[ "${KEEP_GOING:-1}" == "0" ]]; then
      exit "${status}"
    fi
  fi
}

if [[ "$#" -gt 0 && "$1" == "--datasets" ]]; then
  shift
  DATASETS=("$@")
  set --
fi

for dataset in "${DATASETS[@]}"; do
  run_dataset "${dataset}" "$@"
done

echo "Results: ${RESULT_ROOT}"
echo "Per-molecule logs: ${LOG_ROOT}"
echo "Suite manifest: ${SUITE_MANIFEST}"
