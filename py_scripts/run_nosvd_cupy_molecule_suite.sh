#!/usr/bin/env bash
set -euo pipefail

# Run the full MKCT/MKCT-NQS/MKCT-NQS-ELPH workflow for the standard molecule
# suite, using variational phonon encoding with the CuPy eigensolver backend.

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-/home/ubuntu/miniconda3/envs/mkct/bin/python}"
RESULT_ROOT="${RESULT_ROOT:-result/svd_debug}"
RUN_LABEL="${RUN_LABEL:-variational_cupy_vmc_cuda}"
BASIS="${BASIS:-sto-3g}"
BACKEND="${BACKEND:-pyscf}"

NQS_DEVICE="${NQS_DEVICE:-cuda}"
ELPH_ENCODER_BACKEND="${ELPH_ENCODER_BACKEND:-cupy}"
ELPH_ENCODER_STRATEGY="${ELPH_ENCODER_STRATEGY:-svd}"
ELPH_NQS_BACKEND="${ELPH_NQS_BACKEND:-vmc}"

NQS_TRAIN_EPOCHS="${NQS_TRAIN_EPOCHS:-3000}"
ELPH_NQS_TRAIN_EPOCHS="${ELPH_NQS_TRAIN_EPOCHS:-3000}"
ELPH_NQS_INIT_EPOCHS="${ELPH_NQS_INIT_EPOCHS:-100}"
NQS_SEED="${NQS_SEED:-111}"
ELPH_NQS_SEED="${ELPH_NQS_SEED:-0}"
ELPH_VMC_MAX_EXPORT_DIM="${ELPH_VMC_MAX_EXPORT_DIM:-200000}"

PHONON_CUTOFFS="${PHONON_CUTOFFS:-7}"
ENCODED_FULL_PHONON_LEVELS="${ENCODED_FULL_PHONON_LEVELS:-8}"
ENCODED_PHONON_LEVELS="${ENCODED_PHONON_LEVELS:-4}"
ELPH_ENCODER_MACROITERATIONS="${ELPH_ENCODER_MACROITERATIONS:-50}"

SPECTRAL_CONVERGENCE="${SPECTRAL_CONVERGENCE:-0.001}"
XLIM="${XLIM:-50}"
N_POINTS="${N_POINTS:-1000}"

export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/matplotlib}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "$RESULT_ROOT/logs"

MOLECULES=(
  "H2_1 2 2"
  "H2_2 4 4"
  "N2 10 8"
  "O2 12 8"
  "NH3 8 7"
)

run_one() {
  local index="$1"
  local mol_name="$2"
  local active_electrons="$3"
  local active_orbitals="$4"
  local safe_mol="${mol_name//[^A-Za-z0-9_.-]/_}"
  local log_file="$RESULT_ROOT/logs/${safe_mol}_${RUN_LABEL}.log"

  local cmd=(
    "$PYTHON" -u py_scripts/main_total.py
    --mol-name "$mol_name"
    --basis "$BASIS"
    --backend "$BACKEND"
    --active-electrons "$active_electrons"
    --active-orbitals "$active_orbitals"
    --result-root "$RESULT_ROOT"
    --run-label "$RUN_LABEL"
    --xlim "$XLIM"
    --n-points "$N_POINTS"
    --spectral-convergence "$SPECTRAL_CONVERGENCE"
    --nqs-device "$NQS_DEVICE"
    --nqs-train-epochs "$NQS_TRAIN_EPOCHS"
    --nqs-seed "$NQS_SEED"
    --elph-nqs-backend "$ELPH_NQS_BACKEND"
    --elph-nqs-qubit-phonons
    --elph-nqs-train-epochs "$ELPH_NQS_TRAIN_EPOCHS"
    --elph-nqs-init-epochs "$ELPH_NQS_INIT_EPOCHS"
    --elph-nqs-seed "$ELPH_NQS_SEED"
    --elph-vmc-max-export-dim "$ELPH_VMC_MAX_EXPORT_DIM"
    --phonon-cutoffs "$PHONON_CUTOFFS"
    --encoded-full-phonon-levels "$ENCODED_FULL_PHONON_LEVELS"
    --encoded-phonon-levels "$ENCODED_PHONON_LEVELS"
    --elph-encoder-strategy "$ELPH_ENCODER_STRATEGY"
    --elph-encoder-backend "$ELPH_ENCODER_BACKEND"
    --elph-encoder-macroiterations "$ELPH_ENCODER_MACROITERATIONS"
  )

  if (($# > 4)); then
    cmd+=("${@:5}")
  fi

  {
    echo "[$(date -Is)] Starting ${mol_name} (${active_electrons}e, ${active_orbitals}o)"
    echo "Result folder: ${RESULT_ROOT}/<data-name>/${RUN_LABEL}"
    printf 'Command:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
  } | tee "$log_file"

  set +e
  "${cmd[@]}" 2>&1 | tee -a "$log_file"
  local status="${PIPESTATUS[0]}"
  set -e

  if [[ "$status" -ne 0 ]]; then
    echo "[$(date -Is)] FAILED ${mol_name}; see ${log_file}" | tee -a "$log_file"
    exit "$status"
  fi
  echo "[$(date -Is)] Finished ${mol_name}; log: ${log_file}" | tee -a "$log_file"
}

index=1
for entry in "${MOLECULES[@]}"; do
  read -r mol_name active_electrons active_orbitals <<< "$entry"
  run_one "$index" "$mol_name" "$active_electrons" "$active_orbitals" "$@"
  index=$((index + 1))
done

echo "All molecule runs completed. Logs are in ${RESULT_ROOT}/logs."
