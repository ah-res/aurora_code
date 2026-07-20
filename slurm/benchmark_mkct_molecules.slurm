#!/bin/bash
#SBATCH --job-name=mkct_benchmark
#SBATCH -N 1
#SBATCH -p v100-af
#SBATCH -q gpu
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err
#SBATCH --mem=8G
#SBATCH --array=0-7

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$DEFAULT_REPO_ROOT}}"
if [[ ! -f "${REPO_ROOT}/py_scripts/main.py" ]]; then
  REPO_ROOT="$DEFAULT_REPO_ROOT"
fi
PYTHON="${PYTHON:-python}"

if [[ -n "${CONDA_SH:-}" || -n "${CONDA_ENV:-}" ]]; then
  if [[ -z "${CONDA_SH:-}" ]]; then
    CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
  fi
  if [[ ! -f "$CONDA_SH" ]]; then
    echo "CONDA_SH=${CONDA_SH} does not exist." >&2
    exit 2
  fi
  # Optional conda activation keeps this script portable across clusters.
  source "$CONDA_SH"
  conda activate "${CONDA_ENV:-KPNQS}"
fi

# One benchmark invocation handles one molecule.  The Slurm array selects one
# row from this table per task: "package_molecule_key basis active_e active_o".
# The package stores Na2CO3 geometry under CNa2O3.
BENCHMARK_SPECS=(
  "H2O sto-3g 8 6"
  "NH3 sto-3g 8 7"
  "C2 sto-3g 8 8"
  "N2 sto-3g 10 8"
  "O2 sto-3g 12 8"
  "H2S sto-3g 8 9"
  "C2H4O sto-3g 14 17"
  "CNa2O3 sto-3g 28 34"
)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
if (( TASK_ID < 0 || TASK_ID >= ${#BENCHMARK_SPECS[@]} )); then
  echo "Invalid SLURM_ARRAY_TASK_ID=${TASK_ID}; expected 0-$(( ${#BENCHMARK_SPECS[@]} - 1 ))." >&2
  exit 2
fi
read -r MOL_NAME BASIS_SET N_ELEC N_ORB <<< "${BENCHMARK_SPECS[$TASK_ID]}"

cd "$REPO_ROOT"
mkdir -p slurm/logs result

# Matplotlib tries to write under ~/.config by default on this system.
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"

RETRAIN_FLAG=()
if [[ "${RETRAIN_NQS:-0}" == "1" ]]; then
  RETRAIN_FLAG=(--retrain-nqs)
fi

COMMAND=(
  "$PYTHON" py_scripts/main.py
  --mol-name "$MOL_NAME"
  --basis "$BASIS_SET"
  --active-electrons "$N_ELEC"
  --active-orbitals "$N_ORB"
  --methods MKCT-NQS MKCT FCI
  "${RETRAIN_FLAG[@]}"
)

echo "Starting MKCT workflow benchmark"
echo "repo_root=${REPO_ROOT}"
echo "python=${PYTHON}"
echo "task_id=${TASK_ID}"
echo "molecule=${MOL_NAME} basis=${BASIS_SET} active_electrons=${N_ELEC} active_orbitals=${N_ORB}"
echo "Na2CO3 is submitted as package key CNa2O3."
echo "methods=MKCT-NQS MKCT FCI"
echo "retrain_nqs=${RETRAIN_NQS:-0}"
printf 'command='
printf ' %q' "${COMMAND[@]}"
printf '\n'

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  echo "DRY_RUN=1; command was not executed."
  exit 0
fi

"${COMMAND[@]}"

echo "Finished MKCT workflow benchmark for ${MOL_NAME}"
