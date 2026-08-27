#!/usr/bin/env bash
set -euo pipefail

# Non-encoded IRL MKCT-NQS-ELPH launcher with phonon defaults matching the
# current H2 dense FCI reference convention: HR mode selection at 0.01 and
# local phonon occupations n=0..7.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/aurora/bin/python}"
PATH_ROOT="${PATH_ROOT:-${REPO_ROOT}/molecules}"
RESULT_ROOT="${RESULT_ROOT:-${REPO_ROOT}/result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent}"
LOG_ROOT="${LOG_ROOT:-${REPO_ROOT}/result/logs/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent}"

DATASETS=(
  H2_1_sto3g_2_2_pyscf
  H2O_sto3g_8_6_pyscf
  NH3_sto3g_8_7_pyscf
  N2_sto3g_10_8_pyscf
  H2S_sto3g_8_6_pyscf
)

TOLERANCES=(1e-6 1e-3)

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${REPO_ROOT}/.cache/matplotlib"

export PYTHONPATH="${PYTHONPATH:-${REPO_ROOT}}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${REPO_ROOT}/.cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${REPO_ROOT}/.cache}"
export TORCH_HOME="${TORCH_HOME:-${REPO_ROOT}/.cache/torch}"
export TMPDIR="${TMPDIR:-${RESULT_ROOT}/.tmp}"
export TEMP="${TEMP:-${TMPDIR}}"
export TMP="${TMP:-${TMPDIR}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.90}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}" "${TORCH_HOME}" "${TMPDIR}"

for dataset in "${DATASETS[@]}"; do
  log_file="${LOG_ROOT}/${dataset}.log"
  : > "${log_file}"
  for tol in "${TOLERANCES[@]}"; do
    tol_label="${tol//-/_}"
    start_time="$(date '+%Y-%m-%dT%H:%M:%S%z')"
    {
      echo "[${start_time}] Starting ${dataset}, cutoff_tolerance=${tol}"
      echo "Mode: non-encoded, no SVD, no warm-start, HR cutoff 0.01, phonon occupations 0..7."
    } >> "${log_file}"

    "${PYTHON_BIN}" -u "${SCRIPT_DIR}/benchmark_irl_mkct_nqs_elph_spectra.py" \
      --data-names "${dataset}" \
      --path-root "${PATH_ROOT}" \
      --result-root "${RESULT_ROOT}" \
      --methods irl \
      --sampling-profiles molecule-aware \
      --phonon-variants qubit \
      --artifact-label "nonencoded_no_warmstart_phcut7_tol_${tol_label}" \
      --train-epochs 3000 \
      --training-device cuda \
      --phonon-cutoffs 7 \
      --hr-relative-cutoff 0.01 \
      --n-points 1000 \
      --xlim 50.0 \
      --output-freq 100 \
      --hidden-size 16 \
      --lr 0.001 \
      --seed 0 \
      --irl-krylov-dim 6 \
      --irl-krylov-every 10 \
      --irl-overlap-eps 1e-7 \
      --irl-distill-steps 30 \
      --irl-distill-lr 0.0005 \
      --max-export-dim 1000000000 \
      --keep-going 2>&1 | tee -a "${log_file}"

    exit_code="${PIPESTATUS[0]}"
    end_time="$(date '+%Y-%m-%dT%H:%M:%S%z')"
    echo "[${end_time}] exit_code=${exit_code}, ${dataset}, cutoff_tolerance=${tol}" \
      >> "${log_file}"
    if [[ "${exit_code}" -ne 0 ]]; then
      exit "${exit_code}"
    fi
  done
done

echo "Results: ${RESULT_ROOT}"
echo "Logs: ${LOG_ROOT}"
