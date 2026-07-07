#!/bin/bash
#SBATCH --job-name=mkct_benchmark
#SBATCH -N 1
#SBATCH -p v100-af
#SBATCH -q gpu 
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --gres=gpu:1
#SBATCH --output=%j.out
#SBATCH --error=%j.err
#SBATCH --mem=8G
#SBATCH --array=0-7

eval "$(~/miniconda3/bin/conda shell.bash hook)"
conda activate MKCTNQS
module load cuda/12.9

set -euo pipefail

REPO_ROOT="/home/douwenjieLab/hexinchen5001/KPNQS"
PYTHON="${HOME}/miniconda3/envs/MKCTNQS/bin/python"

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
