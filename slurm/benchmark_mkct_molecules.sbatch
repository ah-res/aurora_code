#!/usr/bin/env bash
#SBATCH --job-name=mkct-bench
#SBATCH --array=0-9%2
#SBATCH --time=24:00:00
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=slurm/logs/%x_%A_%a.out
#SBATCH --error=slurm/logs/%x_%A_%a.err

set -euo pipefail

REPO_ROOT="/home/ah494165/KPNQS"
PYTHON="/home/ah494165/miniforge3/envs/KPNQS/bin/python"

# Package molecule keys.  The package stores Na2CO3 geometry under CNa2O3.
MOLECULES=(
  "H2O"
  "NH3"
  "C2"
  "N2"
  "O2"
  "H2S"
  "C2H4O"
  "Li2CO3"
  "C6H8"
  "CNa2O3"
)

BASIS=(
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
  "sto-3g"
)

# Keep active spaces explicit so output dataset names are predictable.
# Adjust these entries before submission if a different active space is desired.
ACTIVE_ELECTRONS=(
  8
  8
  12
  8
  8
  8
  8
  8
  8
  8
)

ACTIVE_ORBITALS=(
  6
  7
  10
  7
  7
  7
  7
  7
  7
  7
)

TASK_ID="${SLURM_ARRAY_TASK_ID:-0}"
MOL_NAME="${MOLECULES[$TASK_ID]}"
BASIS_SET="${BASIS[$TASK_ID]}"
N_ELEC="${ACTIVE_ELECTRONS[$TASK_ID]}"
N_ORB="${ACTIVE_ORBITALS[$TASK_ID]}"

cd "$REPO_ROOT"
mkdir -p slurm/logs result

# Matplotlib tries to write under ~/.config by default on this system.
export MPLCONFIGDIR="${SLURM_TMPDIR:-/tmp}/matplotlib-${SLURM_JOB_ID:-manual}-${TASK_ID}"
mkdir -p "$MPLCONFIGDIR"

echo "Starting CF-MKCT benchmark"
echo "molecule=${MOL_NAME} basis=${BASIS_SET} active_electrons=${N_ELEC} active_orbitals=${N_ORB}"
echo "Na2CO3 is submitted as package key CNa2O3."
echo "generation_backend=auto"

"$PYTHON" py_scripts/benchmark_mkct_convergence.py \
  --mol-name "$MOL_NAME" \
  --basis "$BASIS_SET" \
  --active-electrons "$N_ELEC" \
  --active-orbitals "$N_ORB" \
  --generation-backend auto

echo "Finished CF-MKCT benchmark for ${MOL_NAME}"
