# Readme

This folder contains benchmark result for the MKCT spectral generation method, comparing against FCI, using the code ```py_scripts/benchmark_mkct_convergence.py```

```python
"""Benchmark CF-MKCT convergence tolerances against a saved FCI spectrum."""

import argparse
import csv
import gc
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

parser = argparse.ArgumentParser(
    description="Benchmark CF-MKCT convergence tolerances against saved FCI."
)
parser.add_argument(
    "--data-name",
    default=None,
    help=(
        "Qualified molecular dataset name. If omitted, it is built from "
        "--mol-name, --basis, and the active-space arguments."
    ),
)
parser.add_argument(
    "--mol-name",
    default="NH3",
    help="Molecule name used to build the default dataset name (default: NH3).",
)
parser.add_argument(
    "--basis",
    default="sto-3g",
    help="Basis set used to build the default dataset name (default: sto-3g).",
)
parser.add_argument(
    "--active-electrons",
    type=int,
    default=8,
    help="Active electrons used to build the default dataset name (default: 8).",
)
parser.add_argument(
    "--active-orbitals",
    type=int,
    default=7,
    help="Active spatial orbitals used to build the default dataset name (default: 7).",
)
parser.add_argument(
    "--generation-backend",
    choices=("auto", "pyscf", "psi4"),
    default="auto",
    help=(
        "Molecular-data backend when generation is needed. 'auto' uses "
        "PySCF/GPU4PySCF when CUDA is available and falls back to Psi4 "
        "(default: auto)."
    ),
)
parser.add_argument(
    "--path-root",
    default="./molecules",
    help="Molecular dataset root (default: ./molecules).",
)
parser.add_argument("--xlim", type=float, default=50.0)
parser.add_argument("--broadening-ev", type=float, default=0.136)
parser.add_argument(
    "--use-nqs",
    action="store_true",
    help="Benchmark CF-MKCT using the exported neural quantum state.",
)
parser.add_argument(
    "--output",
    type=Path,
    default=None,
    help="Output CSV path; defaults to result/<data-name>_mkct_benchmark.csv.",
)
parser.add_argument(
    "--plot-output",
    type=Path,
    default=None,
    help="Comparison plot path; defaults to the benchmark CSV path with .png.",
)
args = parser.parse_args()

import matplotlib.pyplot as plt
import numpy as np

from snqs_kpm import FCI_AS, generate_mol_data, molecule_basis_name
from snqs_kpm.mkct import MKCT_AS


TOLERANCES = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6)
N_REPEATS = 5


def gpu4pyscf_cuda_available() -> bool:
    """Return whether PySCF can use GPU4PySCF on a visible CUDA device."""
    try:
        import cupy
        import gpu4pyscf  # noqa: F401 - importing registers PySCF GPU hooks.
    except (ImportError, ModuleNotFoundError):
        return False
    try:
        return cupy.cuda.runtime.getDeviceCount() > 0
    except Exception:
        return False


def resolve_generation_backend() -> str:
    """Select the molecular-data backend used for automatic generation."""
    if args.generation_backend != "auto":
        return args.generation_backend
    # Prefer PySCF only when GPU4PySCF can actually use CUDA; otherwise retain
    # the established Psi4 generation path for this benchmark.
    return "pyscf" if gpu4pyscf_cuda_available() else "psi4"


def resolve_data_name() -> str:
    """Use the explicit dataset stem, or build the repository-standard one."""
    if args.data_name is not None:
        return args.data_name
    return molecule_basis_name(
        args.mol_name,
        args.basis,
        args.active_electrons,
        args.active_orbitals,
        backend=resolve_generation_backend(),
    )


def molecular_dataset_ready(data_name: str, path_root: str, use_nqs: bool) -> bool:
    """Return whether the saved operators needed by this benchmark are present."""
    dataset = Path(path_root) / data_name
    prefix = dataset / data_name
    required_paths = [
        prefix.with_name(f"{data_name}.hdf5"),
        prefix.with_name(f"{data_name}_ham_sp.pkl"),
        prefix.with_name(f"{data_name}_dip_sp_XYZ.pkl"),
        prefix.with_name(f"{data_name}_active_space.json"),
    ]
    if use_nqs:
        required_paths.extend([
            prefix.with_name(f"{data_name}_NN_ham_sp.pkl"),
            prefix.with_name(f"{data_name}_NN_dip_sp_XYZ.pkl"),
            prefix.with_name(f"{data_name}_NN_psi0.npy"),
            prefix.with_name(f"{data_name}_NN_e_gs_HSC_NOM.npy"),
        ])
    return all(path.is_file() for path in required_paths)


def generate_missing_molecular_dataset(data_name: str) -> None:
    """Generate the molecular dataset when the requested automatic stem is absent."""
    backend = resolve_generation_backend()
    print(f"Using {backend} for molecular-data generation.")
    generated_name = generate_mol_data(
        args.mol_name,
        path_root=args.path_root,
        basis=args.basis,
        active_electrons=args.active_electrons,
        active_orbitals=args.active_orbitals,
        run_ccsd=False,
        run_ccsd_t=False,
        run_fci=True,
        use_cache=True,
        backend=backend,
    )
    if generated_name != data_name:
        raise RuntimeError(
            f"Molecular-data generation produced {generated_name}, but the "
            f"benchmark requested {data_name}. Omit --data-name or make the "
            "molecule, basis, active-space, and backend settings consistent."
        )


def ensure_molecular_dataset(data_name: str) -> None:
    """Create missing molecular inputs before spectrum generation starts."""
    if molecular_dataset_ready(data_name, args.path_root, args.use_nqs):
        return
    print(f"Molecular dataset {data_name} is unavailable; generating it now.")
    generate_missing_molecular_dataset(data_name)
    if not molecular_dataset_ready(data_name, args.path_root, args.use_nqs):
        raise FileNotFoundError(
            f"Molecular dataset {data_name} is still incomplete after generation."
        )


def load_saved_fci(data_name: str, path_root: str):
    """Load a persisted FCI spectrum without launching an FCI calculation."""
    dataset = Path(path_root) / data_name
    energy_path = dataset / f"{data_name}_energy_fci.npy"
    intensity_path = dataset / f"{data_name}_intensity_fci.npy"
    if not energy_path.is_file() or not intensity_path.is_file():
        return None
    energy = np.asarray(np.load(energy_path), dtype=float).reshape(-1)
    intensity = np.asarray(np.load(intensity_path), dtype=float).reshape(-1)
    if energy.size != intensity.size or not np.all(np.isfinite(energy)):
        raise ValueError("Saved FCI energy and intensity arrays are incompatible.")
    if not np.all(np.isfinite(intensity)):
        raise ValueError("Saved FCI intensity contains non-finite values.")
    return energy, intensity


def main() -> None:
    data_name = resolve_data_name()
    output = args.output
    if output is None:
        output = Path("result") / f"{data_name}_mkct_benchmark.csv"
    plot_output = args.plot_output or output.with_suffix(".png")

    ensure_molecular_dataset(data_name)
    fci_spectrum = load_saved_fci(data_name, args.path_root)
    if fci_spectrum is None:
        print(
            f"Saved FCI spectrum unavailable for {data_name}; "
            "computing the FCI reference spectrum now."
        )
        FCI_AS(
            data_name,
            XLIM=args.xlim,
            SAVE=True,
            path_root=args.path_root,
            broadening_eV=args.broadening_ev,
        )
        fci_spectrum = load_saved_fci(data_name, args.path_root)
        if fci_spectrum is None:
            raise FileNotFoundError(
                f"FCI reference spectrum for {data_name} was not saved."
            )
    print(f"Using dataset {data_name}.")
    print("Using FCI reference spectrum.")

    # Plot one mean spectrum per tolerance while releasing the large Krylov work
    # arrays between independent benchmark repeats.
    figure, axis = plt.subplots(dpi=200)
    fci_energy, fci_intensity = fci_spectrum
    axis.plot(
        fci_energy,
        fci_intensity,
        "--",
        color="black",
        linewidth=1.5,
        zorder=10,
        label="FCI reference",
    )

    rows = []
    for tolerance in TOLERANCES:
        elapsed_repeats = []
        mae_repeats = []
        max_error_repeats = []
        selected_cutoffs = []
        mean_intensity = None
        energy = None
        for repeat in range(N_REPEATS):
            start = time.perf_counter()
            repeat_energy, repeat_intensity, info = MKCT_AS(
                data_name,
                N_cutoff=None,
                XLIM=args.xlim,
                SAVE=False,
                path_root=args.path_root,
                broadening_eV=args.broadening_ev,
                cutoff_tolerance=tolerance,
                use_nqs=args.use_nqs,
                return_info=True,
            )
            elapsed_repeats.append(time.perf_counter() - start)

            reference = np.interp(
                repeat_energy, fci_energy, fci_intensity
            )
            difference = np.abs(repeat_intensity - reference)
            mae_repeats.append(float(np.mean(difference)))
            max_error_repeats.append(float(np.max(difference)))
            selected_cutoffs.append(info["N_cutoff"])

            # Accumulate only the mean spectrum instead of retaining all five
            # full arrays while subsequent Krylov calculations are running.
            if mean_intensity is None:
                energy = repeat_energy.copy()
                mean_intensity = np.zeros_like(repeat_intensity, dtype=float)
            else:
                np.testing.assert_allclose(repeat_energy, energy)
            mean_intensity += repeat_intensity / N_REPEATS
            del repeat_energy, repeat_intensity, info
            gc.collect()

        if len(set(selected_cutoffs)) != 1:
            raise RuntimeError(
                f"Tolerance {tolerance:.1e} selected inconsistent cutoffs "
                f"across repeats: {selected_cutoffs}"
            )

        rows.append({
            "convergence_tolerance": tolerance,
            "selected_cutoff": selected_cutoffs[0],
            "repeats": N_REPEATS,
            "mean_time_seconds": float(np.mean(elapsed_repeats)),
            "mean_fci_mae": float(np.mean(mae_repeats)),
            "mean_fci_max_error": float(np.mean(max_error_repeats)),
        })
        axis.plot(
            energy,
            mean_intensity,
            linewidth=1.0,
            label=f"CF-MKCT tolerance={tolerance:.0e}",
        )
        # High-cutoff Lanczos runs retain large Krylov bases temporarily; force
        # their release before timing the next independent convergence target.
        del energy, mean_intensity
        gc.collect()

    headings = (
        "tolerance",
        "cutoff",
        "repeats",
        "mean time (s)",
        "mean FCI MAE",
        "mean FCI max",
    )
    print("\n" + " | ".join(f"{heading:>14s}" for heading in headings))
    print("-" * 105)
    for row in rows:
        print(
            f"{row['convergence_tolerance']:14.1e} | "
            f"{row['selected_cutoff']:14d} | "
            f"{row['repeats']:14d} | "
            f"{row['mean_time_seconds']:14.3f} | "
            f"{row['mean_fci_mae']:14.6e} | "
            f"{row['mean_fci_max_error']:14.6e}"
        )

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved benchmark results to {output}")

    axis.set_xlim(0.0, args.xlim)
    axis.set_xlabel("Energy (eV)")
    axis.set_ylabel("Normalized intensity (a.u.)")
    axis.set_title(f"{data_name} CF-MKCT convergence benchmark")
    axis.legend(fontsize="small")
    figure.tight_layout()
    plot_output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(plot_output, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved benchmark spectra comparison to {plot_output}")


if __name__ == "__main__":
    main()

```

All the geometries were used from pubchem directly without further optimisation. Each molecule was repeated for 5 times. Job was submitted as

```bash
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

```