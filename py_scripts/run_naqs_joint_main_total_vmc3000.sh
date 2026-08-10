#!/usr/bin/env bash
set -euo pipefail

# Run only the NAQS joint-correction ELPH VMC stage in main_total.py.
# Defaults: 3000 VMC epochs, no exact-supervised ELPH pretraining.
# To test the literature-style Adam variant:
#   ELPH_VMC_OPTIMIZER=amsgrad bash py_scripts/run_naqs_joint_main_total_vmc3000.sh

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

PYTHON_BIN="${PYTHON_BIN:-/home/ah494165/miniforge3/envs/KPNQS/bin/python}"
BASIS="${BASIS:-sto-3g}"
BACKEND="${BACKEND:-pyscf}"
RESULT_ROOT="${RESULT_ROOT:-result/naqs_joint_main_total_vmc3000}"
LOG_ROOT="${LOG_ROOT:-result/logs/naqs_joint_main_total_vmc3000}"
RUN_LABEL_PREFIX="${RUN_LABEL_PREFIX:-naqs_joint_vmc3000}"

NQS_DEVICE="${NQS_DEVICE:-auto}"
ELPH_VMC_TRAINING_DEVICE="${ELPH_VMC_TRAINING_DEVICE:-auto}"
PHONON_CUTOFFS="${PHONON_CUTOFFS:-7}"
ELPH_COUPLING_MODEL="${ELPH_COUPLING_MODEL:-diagonal}"
ELPH_MODE_HR_CUTOFF="${ELPH_MODE_HR_CUTOFF:-0.01}"
ELPH_NQS_HIDDEN_SIZE="${ELPH_NQS_HIDDEN_SIZE:-16}"
ELPH_NQS_LR="${ELPH_NQS_LR:-0.001}"
ELPH_NQS_SEED="${ELPH_NQS_SEED:-0}"
ELPH_VMC_OPTIMIZER="${ELPH_VMC_OPTIMIZER:-adam}"
ELPH_VMC_TRAIN_EPOCHS="${ELPH_VMC_TRAIN_EPOCHS:-3000}"
ELPH_VMC_EXACT_INIT_EPOCHS="${ELPH_VMC_EXACT_INIT_EPOCHS:-0}"
ELPH_VMC_OUTPUT_FREQ="${ELPH_VMC_OUTPUT_FREQ:-50}"
ELPH_VMC_MAX_EXPORT_DIM="${ELPH_VMC_MAX_EXPORT_DIM:-200000}"

XLIM="${XLIM:-50}"
N_POINTS="${N_POINTS:-1000}"
SPECTRAL_CONVERGENCE="${SPECTRAL_CONVERGENCE:-0.001}"
FAIL_FAST="${FAIL_FAST:-1}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-${RESULT_ROOT}/.matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${RESULT_ROOT}" "${LOG_ROOT}" "${MPLCONFIGDIR}"

MOLECULES=(
  "H2_1 2 2"
  "H2_2 4 4"
  "N2 10 8"
)

failures=()
run_index=0
for entry in "${MOLECULES[@]}"; do
  read -r mol_name active_electrons active_orbitals <<< "${entry}"
  run_index=$((run_index + 1))
  safe_mol="${mol_name//[^A-Za-z0-9_.-]/_}"
  run_label="${RUN_LABEL_PREFIX}_${safe_mol}_${active_electrons}e_${active_orbitals}o"
  log_file="${LOG_ROOT}/$(printf '%02d' "${run_index}")_${run_label}.log"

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
    --no-run-mkct
    --no-run-mkct-nqs
    --no-run-mkct-elph-qubit
    --no-run-mkct-elph-qubit-encoded
    --no-run-mkct-nqs-elph
    --no-run-mkct-nqs-elph-encoded
    --run-naqs-joint-elph
    --nqs-device "${NQS_DEVICE}"
    --elph-vmc-training-device "${ELPH_VMC_TRAINING_DEVICE}"
    --phonon-cutoffs "${PHONON_CUTOFFS}"
    --elph-coupling-model "${ELPH_COUPLING_MODEL}"
    --elph-mode-hr-cutoff "${ELPH_MODE_HR_CUTOFF}"
    --elph-nqs-hidden-size "${ELPH_NQS_HIDDEN_SIZE}"
    --elph-nqs-lr "${ELPH_NQS_LR}"
    --elph-nqs-seed "${ELPH_NQS_SEED}"
    --elph-vmc-train-epochs "${ELPH_VMC_TRAIN_EPOCHS}"
    --naqs-joint-elph-train-epochs "${ELPH_VMC_TRAIN_EPOCHS}"
    --elph-vmc-exact-init-epochs "${ELPH_VMC_EXACT_INIT_EPOCHS}"
    --naqs-joint-elph-exact-init-epochs "${ELPH_VMC_EXACT_INIT_EPOCHS}"
    --elph-vmc-optimizer "${ELPH_VMC_OPTIMIZER}"
    --elph-vmc-output-freq "${ELPH_VMC_OUTPUT_FREQ}"
    --elph-vmc-max-export-dim "${ELPH_VMC_MAX_EXPORT_DIM}"
  )

  if (($# > 0)); then
    cmd+=("$@")
  fi

  {
    echo "[$(date -Is)] Starting ${run_label}"
    echo "Result root: ${RESULT_ROOT}"
    printf 'Command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}"
    echo "[$(date -Is)] Finished ${run_label}"
  } > "${log_file}" 2>&1 || {
    status=$?
    echo "[$(date -Is)] FAILED ${run_label}; see ${log_file}" >&2
    failures+=("${run_label}:${status}")
    if [[ "${FAIL_FAST}" == "1" ]]; then
      exit "${status}"
    fi
  }

  echo "[$(date -Is)] Done ${run_label}; log=${log_file}"
done

if ((${#failures[@]} > 0)); then
  printf 'Completed with failures:\n' >&2
  printf '  %s\n' "${failures[@]}" >&2
  exit 1
fi

echo "NAQS joint VMC suite complete. Results: ${RESULT_ROOT}; logs: ${LOG_ROOT}"
