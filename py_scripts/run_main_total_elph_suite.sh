#!/usr/bin/env bash
set -euo pipefail

# Run main_total for the requested molecular suite with:
#   MKCT, MKCT-NQS, exact MKCT-ELPH, exact encoded MKCT-ELPH,
#   and encoded MKCT-NQS-ELPH with and without the VMC backend.
# Each molecule is run for both EPH coupling models by default. Electronic-only
# MKCT/MKCT-NQS are run on the first coupling/backend pass only because they are
# independent of the EPH coupling tensor. Exact ELPH spectra are run on the
# first ELPH-NQS backend for each coupling model.
#
# Defaults are conservative command-line defaults; override from the environment,
# for example:
#   NQS_TRAIN_EPOCHS=500 ELPH_VMC_TRAIN_EPOCHS=500 bash py_scripts/run_main_total_elph_suite.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/mkct/bin/python}"
BASIS="${BASIS:-sto-3g}"
BACKEND="${BACKEND:-pyscf}"
RESULT_ROOT="${RESULT_ROOT:-result/main_total_elph_suite}"
LOG_ROOT="${LOG_ROOT:-result/logs/main_total_elph_suite}"
RUN_LABEL_PREFIX="${RUN_LABEL_PREFIX:-mkct_elph_suite}"

NQS_DEVICE="${NQS_DEVICE:-cuda}"
NQS_TRAIN_EPOCHS="${NQS_TRAIN_EPOCHS:-3000}"
NQS_SEED="${NQS_SEED:-111}"
NQS_LR="${NQS_LR:-0.001}"

# Run encoded ELPH-NQS once with VMC and once with the deterministic enumerated backend.
ELPH_NQS_BACKENDS="${ELPH_NQS_BACKENDS:-vmc enumerated}"
ELPH_NQS_TRAIN_EPOCHS="${ELPH_NQS_TRAIN_EPOCHS:-500}"
ELPH_VMC_TRAIN_EPOCHS="${ELPH_VMC_TRAIN_EPOCHS:-500}"
ELPH_NQS_INIT_EPOCHS="${ELPH_NQS_INIT_EPOCHS:-0}"
ELPH_VMC_EXACT_INIT_EPOCHS="${ELPH_VMC_EXACT_INIT_EPOCHS:-1000}"
ELPH_VMC_OPTIMIZER="${ELPH_VMC_OPTIMIZER:-adam}"
ELPH_VMC_SR_DAMPING="${ELPH_VMC_SR_DAMPING:-1e-3}"
ELPH_VMC_SR_MAX_UPDATE_NORM="${ELPH_VMC_SR_MAX_UPDATE_NORM:-10.0}"
ELPH_VMC_PHONON_PARAMETERIZATION="${ELPH_VMC_PHONON_PARAMETERIZATION:-modewise}"
ELPH_VMC_MAX_EXPORT_DIM="${ELPH_VMC_MAX_EXPORT_DIM:-200000}"

ELPH_COUPLING_MODELS="${ELPH_COUPLING_MODELS:-diagonal full-one-body}"
ELPH_MODE_HR_CUTOFF="${ELPH_MODE_HR_CUTOFF:-0.01}"
PHONON_CUTOFFS="${PHONON_CUTOFFS:-7}"
ENCODED_FULL_PHONON_LEVELS="${ENCODED_FULL_PHONON_LEVELS:-8}"
ENCODED_PHONON_LEVELS="${ENCODED_PHONON_LEVELS:-4}"
ELPH_ENCODER_STRATEGY="${ELPH_ENCODER_STRATEGY:-svd}"
ELPH_ENCODER_BACKEND="${ELPH_ENCODER_BACKEND:-cupy}"
ELPH_ENCODER_MACROITERATIONS="${ELPH_ENCODER_MACROITERATIONS:-50}"
ELPH_QUBIT_GROUND_BACKEND="${ELPH_QUBIT_GROUND_BACKEND:-auto}"
ELPH_QUBIT_MKCT_CUTOFF="${ELPH_QUBIT_MKCT_CUTOFF:-70}"
ELPH_QUBIT_PAULI_MATERIALIZER="${ELPH_QUBIT_PAULI_MATERIALIZER:-direct}"
ELPH_QUBIT_PAULI_CHUNK_SIZE="${ELPH_QUBIT_PAULI_CHUNK_SIZE:-auto}"
ELPH_QUBIT_PAULI_MEMORY_FRACTION="${ELPH_QUBIT_PAULI_MEMORY_FRACTION:-0.10}"
ELPH_QUBIT_PAULI_MEMORY_LIMIT_GB="${ELPH_QUBIT_PAULI_MEMORY_LIMIT_GB:-8.0}"

XLIM="${XLIM:-50}"
N_POINTS="${N_POINTS:-1000}"
SPECTRAL_CONVERGENCE="${SPECTRAL_CONVERGENCE:-0.001}"
FAIL_FAST="${FAIL_FAST:-1}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

MOLECULES=(
  "H2_1 2 2"
 # "H2_2 4 4"
 # "N2 10 8"
 # "NH3 8 7"
 # "C2H4O 18 16"
 # "H2O 8 6"
 # "H2S 8 6"
 # "C6H6 30 30"
)

failures=()
run_index=0
for entry in "${MOLECULES[@]}"; do
  read -r mol_name active_electrons active_orbitals <<< "${entry}"
  safe_mol="${mol_name//[^A-Za-z0-9_.-]/_}"
  for coupling_model in ${ELPH_COUPLING_MODELS}; do
    for elph_nqs_backend in ${ELPH_NQS_BACKENDS}; do
      run_index=$((run_index + 1))
      safe_coupling="${coupling_model//[^A-Za-z0-9_.-]/_}"
      safe_backend="${elph_nqs_backend//[^A-Za-z0-9_.-]/_}"
      run_label="${RUN_LABEL_PREFIX}_${safe_coupling}_${safe_backend}_${safe_mol}_${active_electrons}e_${active_orbitals}o"
      log_file="${LOG_ROOT}/$(printf '%02d' "${run_index}")_${run_label}.log"

      electronic_flags=(--no-run-mkct --no-run-mkct-nqs)
      if [[ "${coupling_model}" == "${ELPH_COUPLING_MODELS%% *}" && "${elph_nqs_backend}" == "${ELPH_NQS_BACKENDS%% *}" ]]; then
        electronic_flags=(--run-mkct --run-mkct-nqs)
      fi

      exact_elph_flags=(--no-run-mkct-elph-qubit --no-run-mkct-elph-qubit-encoded)
      if [[ "${elph_nqs_backend}" == "${ELPH_NQS_BACKENDS%% *}" ]]; then
        exact_elph_flags=(--run-mkct-elph-qubit --run-mkct-elph-qubit-encoded)
      fi

      cmd=(
        "${PYTHON_BIN}" -u py_scripts/main_total.py
        --mol-name "${mol_name}"
        --basis "${BASIS}"
        --active-electrons "${active_electrons}"
        --active-orbitals "${active_orbitals}"
        --backend "${BACKEND}"
        --result-root "${RESULT_ROOT}"
        --run-label "${run_label}"
        --xlim "${XLIM}"
        --n-points "${N_POINTS}"
        --spectral-convergence "${SPECTRAL_CONVERGENCE}"
        "${electronic_flags[@]}"
        "${exact_elph_flags[@]}"
        --no-run-mkct-nqs-elph
        --run-mkct-nqs-elph-encoded
        --nqs-device "${NQS_DEVICE}"
        --nqs-train-epochs "${NQS_TRAIN_EPOCHS}"
        --nqs-seed "${NQS_SEED}"
        --nqs-lr "${NQS_LR}"
        --elph-coupling-model "${coupling_model}"
        --elph-mode-hr-cutoff "${ELPH_MODE_HR_CUTOFF}"
        --phonon-cutoffs "${PHONON_CUTOFFS}"
        --elph-nqs-backend "${elph_nqs_backend}"
        --elph-nqs-qubit-phonons
        --elph-nqs-train-epochs "${ELPH_NQS_TRAIN_EPOCHS}"
        --elph-vmc-train-epochs "${ELPH_VMC_TRAIN_EPOCHS}"
        --elph-nqs-init-epochs "${ELPH_NQS_INIT_EPOCHS}"
        --elph-vmc-exact-init-epochs "${ELPH_VMC_EXACT_INIT_EPOCHS}"
        --elph-vmc-optimizer "${ELPH_VMC_OPTIMIZER}"
        --elph-vmc-sr-damping "${ELPH_VMC_SR_DAMPING}"
        --elph-vmc-sr-max-update-norm "${ELPH_VMC_SR_MAX_UPDATE_NORM}"
        --elph-vmc-phonon-parameterization "${ELPH_VMC_PHONON_PARAMETERIZATION}"
        --elph-vmc-max-export-dim "${ELPH_VMC_MAX_EXPORT_DIM}"
        --encoded-full-phonon-levels "${ENCODED_FULL_PHONON_LEVELS}"
        --encoded-phonon-levels "${ENCODED_PHONON_LEVELS}"
        --elph-encoder-strategy "${ELPH_ENCODER_STRATEGY}"
        --elph-encoder-backend "${ELPH_ENCODER_BACKEND}"
        --elph-encoder-macroiterations "${ELPH_ENCODER_MACROITERATIONS}"
        --elph-qubit-ground-backend "${ELPH_QUBIT_GROUND_BACKEND}"
        --elph-qubit-mkct-cutoff "${ELPH_QUBIT_MKCT_CUTOFF}"
        --elph-qubit-pauli-materializer "${ELPH_QUBIT_PAULI_MATERIALIZER}"
        --elph-qubit-pauli-chunk-size "${ELPH_QUBIT_PAULI_CHUNK_SIZE}"
        --elph-qubit-pauli-memory-fraction "${ELPH_QUBIT_PAULI_MEMORY_FRACTION}"
        --elph-qubit-pauli-memory-limit-gb "${ELPH_QUBIT_PAULI_MEMORY_LIMIT_GB}"
      )

      echo "[$(date --iso-8601=seconds)] Running ${run_label}; log=${log_file}"
      {
        echo "[$(date --iso-8601=seconds)] molecule=${mol_name}, active=${active_electrons}e/${active_orbitals}o, coupling=${coupling_model}, elph_nqs_backend=${elph_nqs_backend}"
        echo "Results root: ${RESULT_ROOT}"
        printf 'Command:'
        printf ' %q' "${cmd[@]}"
        printf '\n'
      } > "${log_file}"

      if ! "${cmd[@]}" "$@" >> "${log_file}" 2>&1; then
        echo "[$(date --iso-8601=seconds)] FAILED ${run_label}; see ${log_file}" >&2
        tail -80 "${log_file}" >&2 || true
        failures+=("${run_label}")
        if [[ "${FAIL_FAST}" != "0" ]]; then
          exit 1
        fi
      else
        echo "[$(date --iso-8601=seconds)] Finished ${run_label}"
      fi
    done
  done
done

if ((${#failures[@]} > 0)); then
  printf 'Completed with failures:'
  printf ' %s' "${failures[@]}"
  printf '\nLogs: %s\n' "${LOG_ROOT}"
  exit 1
fi

echo "Suite complete. Results: ${RESULT_ROOT}; logs: ${LOG_ROOT}"
