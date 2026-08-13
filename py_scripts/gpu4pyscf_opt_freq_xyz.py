"""Batch GPU4PySCF geometry optimization and harmonic frequency analysis.

Each input ``.xyz`` file is optimized independently and written to a matching
subdirectory under the output root. The default method is HF/STO-3G.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
os.chdir(REPO_ROOT)


def parse_key_value_comment(comment):
    """Read optional charge/spin metadata from the XYZ comment line."""
    metadata = {}
    for token in comment.replace(",", " ").split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        metadata[key.strip().lower()] = value.strip()
    return metadata


def read_xyz(path):
    """Return ``(atom_string, comment, metadata)`` for one XYZ file."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path} is not a valid XYZ file.")
    try:
        natoms = int(lines[0].strip())
    except ValueError as error:
        raise ValueError(f"{path} first line must be the atom count.") from error
    atom_lines = [line.strip() for line in lines[2 : 2 + natoms] if line.strip()]
    if len(atom_lines) != natoms:
        raise ValueError(f"{path} contains {len(atom_lines)} atoms, expected {natoms}.")
    return "\n".join(atom_lines), lines[1].strip(), parse_key_value_comment(lines[1])


def write_xyz(path, mol, comment):
    """Write a PySCF molecule as an XYZ file in Angstrom."""
    coords = mol.atom_coords(unit="Angstrom")
    with path.open("w", encoding="utf-8") as stream:
        stream.write(f"{mol.natm}\n")
        stream.write(f"{comment}\n")
        for atom_index in range(mol.natm):
            x, y, z = coords[atom_index]
            stream.write(
                f"{mol.atom_symbol(atom_index):2s} "
                f"{x: .12f} {y: .12f} {z: .12f}\n"
            )


def gpu4pyscf_available():
    """Return whether GPU4PySCF can access a CUDA device."""
    try:
        import cupy
        import gpu4pyscf  # noqa: F401 - import registers PySCF GPU methods.

        return cupy.cuda.runtime.getDeviceCount() > 0
    except (ImportError, ModuleNotFoundError):
        return False
    except Exception as error:
        warnings.warn(
            f"GPU4PySCF CUDA detection failed: {error}",
            RuntimeWarning,
        )
        return False


def build_hf_method(mol, args, use_gpu):
    """Construct RHF/UHF, optionally moving the method to GPU4PySCF."""
    from pyscf import scf

    method = scf.UHF(mol) if mol.spin else scf.RHF(mol)
    method.conv_tol = args.conv_tol
    method.max_cycle = args.max_cycle
    method.verbose = args.verbose
    if args.density_fit:
        method = method.density_fit()
    if use_gpu:
        method = method.to_gpu()
    return method


def as_numpy(array):
    """Transfer a completed GPU array to host memory when needed."""
    return array.get() if hasattr(array, "get") else np.asarray(array)


def signed_frequencies(frequencies):
    """Represent complex imaginary frequencies as negative real values."""
    frequencies = np.asarray(frequencies, dtype=complex)
    imaginary = np.abs(frequencies.imag) > np.abs(frequencies.real)
    signed = frequencies.real.copy()
    signed[imaginary] = -np.abs(frequencies.imag[imaginary])
    return signed, imaginary


def run_one_xyz(xyz_path, output_root, args, have_gpu):
    """Optimize one XYZ geometry and save frequency-analysis artifacts."""
    from pyscf import gto
    from pyscf.data import nist
    from pyscf.geomopt.geometric_solver import optimize
    from pyscf.hessian import thermo

    atom, comment, metadata = read_xyz(xyz_path)
    charge = int(metadata.get("charge", args.charge))
    spin = int(metadata.get("spin", args.spin))
    molecule_output = output_root / xyz_path.stem
    molecule_output.mkdir(parents=True, exist_ok=True)

    mol = gto.M(
        atom=atom,
        basis=args.basis,
        charge=charge,
        spin=spin,
        unit="Angstrom",
        symmetry=False,
        verbose=args.verbose,
    )

    use_gpu = have_gpu
    opt_used_gpu = False
    freq_used_gpu = False
    start_time = time.time()

    try:
        opt_method = build_hf_method(mol, args, use_gpu)
        opt_used_gpu = use_gpu
        opt_mol = optimize(opt_method, maxsteps=args.maxsteps)
    except Exception as error:
        if not (use_gpu and args.allow_cpu_fallback):
            raise
        warnings.warn(
            f"{xyz_path.name}: GPU geometry optimization failed; retrying on CPU: "
            f"{error}",
            RuntimeWarning,
        )
        opt_used_gpu = False
        opt_method = build_hf_method(mol, args, False)
        opt_mol = optimize(opt_method, maxsteps=args.maxsteps)

    try:
        freq_method = build_hf_method(opt_mol, args, use_gpu)
        freq_used_gpu = use_gpu
        energy = freq_method.kernel()
        if not freq_method.converged:
            raise RuntimeError("HF calculation did not converge.")
        # GPU4PySCF Hessians may be CuPy arrays; harmonic_analysis runs on CPU.
        hessian = as_numpy(freq_method.Hessian().kernel())
    except Exception as error:
        if not (use_gpu and args.allow_cpu_fallback):
            raise
        warnings.warn(
            f"{xyz_path.name}: GPU Hessian/frequency step failed; retrying on CPU: "
            f"{error}",
            RuntimeWarning,
        )
        freq_used_gpu = False
        freq_method = build_hf_method(opt_mol, args, False)
        energy = freq_method.kernel()
        if not freq_method.converged:
            raise RuntimeError("HF calculation did not converge.")
        hessian = as_numpy(freq_method.Hessian().kernel())

    analysis = thermo.harmonic_analysis(opt_mol, hessian)
    frequencies, imaginary = signed_frequencies(analysis["freq_wavenumber"])
    reduced_masses = np.asarray(analysis["reduced_mass"], dtype=float)
    force_constants = np.asarray(analysis["force_const_dyne"], dtype=float)
    normal_modes = np.asarray(analysis["norm_mode"], dtype=float)
    zpe = float(np.sum(frequencies[~imaginary]) / (2.0 * nist.HARTREE2WAVENUMBER))
    elapsed = time.time() - start_time

    write_xyz(
        molecule_output / "optimized.xyz",
        opt_mol,
        f"HF/{args.basis} E={float(energy):.12f} Eh",
    )
    np.save(molecule_output / "hessian.npy", hessian)
    np.save(molecule_output / "normal_modes.npy", normal_modes)

    with (molecule_output / "frequencies.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "mode",
                "frequency_cm^-1",
                "imaginary",
                "reduced_mass_amu",
                "force_constant_mdyne_angstrom",
            ]
        )
        for mode_index, frequency in enumerate(frequencies):
            writer.writerow(
                [
                    mode_index,
                    float(frequency),
                    bool(imaginary[mode_index]),
                    float(reduced_masses[mode_index]),
                    float(force_constants[mode_index]),
                ]
            )

    result = {
        "input_xyz": str(xyz_path),
        "basis": args.basis,
        "method": "UHF" if spin else "RHF",
        "charge": charge,
        "spin": spin,
        "comment": comment,
        "energy_hartree": float(energy),
        "zero_point_energy_hartree": zpe,
        "n_imaginary_modes": int(np.count_nonzero(imaginary)),
        "optimization_gpu_accelerated": bool(opt_used_gpu),
        "frequency_gpu_accelerated": bool(freq_used_gpu),
        "elapsed_seconds": elapsed,
        "frequencies_cm1": frequencies.tolist(),
    }
    with (molecule_output / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")

    return xyz_path.name, result


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Optimize all XYZ files in a directory and run harmonic frequency "
            "analysis with GPU4PySCF-backed HF. Defaults: HF/STO-3G, charge=0, "
            "spin=0. The XYZ comment line may override defaults with "
            "'charge=<int> spin=<2S>'."
        )
    )
    parser.add_argument("xyz_dir", type=Path, help="Directory containing .xyz files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("pyscf_standard/gpu4pyscf_opt_freq"),
        help="Output root for optimized geometries and frequencies.",
    )
    parser.add_argument("--basis", default="sto-3g", help="Basis set.")
    parser.add_argument("--charge", type=int, default=0, help="Default charge.")
    parser.add_argument(
        "--spin",
        type=int,
        default=0,
        help="Default PySCF spin, equal to 2S. Closed-shell singlet is 0.",
    )
    parser.add_argument("--maxsteps", type=int, default=100)
    parser.add_argument("--max-cycle", type=int, default=100)
    parser.add_argument("--conv-tol", type=float, default=1e-10)
    parser.add_argument("--verbose", type=int, default=4)
    parser.add_argument(
        "--no-density-fit",
        dest="density_fit",
        action="store_false",
        help="Disable density fitting for HF calculations.",
    )
    parser.add_argument(
        "--allow-cpu-fallback",
        action="store_true",
        help="Retry failed GPU4PySCF steps with CPU PySCF.",
    )
    parser.set_defaults(density_fit=True)
    args = parser.parse_args()

    if not args.xyz_dir.is_dir():
        parser.error(f"{args.xyz_dir} is not a directory.")
    xyz_files = sorted(args.xyz_dir.glob("*.xyz"))
    print(xyz_files)
    return 0
    if not xyz_files:
        parser.error(f"No .xyz files found in {args.xyz_dir}.")

    have_gpu = gpu4pyscf_available()
    if not have_gpu and not args.allow_cpu_fallback:
        raise RuntimeError(
            "GPU4PySCF with a usable CUDA device is required. Re-run with "
            "--allow-cpu-fallback to use CPU PySCF when CUDA is unavailable."
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    for xyz_path in xyz_files:
        print(f"\n=== {xyz_path.name} ===")
        name, result = run_one_xyz(xyz_path, args.output_dir, args, have_gpu)
        summary_rows.append(
            {
                "input_xyz": name,
                "energy_hartree": result["energy_hartree"],
                "zero_point_energy_hartree": result["zero_point_energy_hartree"],
                "n_imaginary_modes": result["n_imaginary_modes"],
                "optimization_gpu_accelerated": result[
                    "optimization_gpu_accelerated"
                ],
                "frequency_gpu_accelerated": result["frequency_gpu_accelerated"],
                "elapsed_seconds": result["elapsed_seconds"],
            }
        )
        print(
            f"{name}: E={result['energy_hartree']:.12f} Eh, "
            f"imaginary_modes={result['n_imaginary_modes']}, "
            f"opt_gpu={result['optimization_gpu_accelerated']}, "
            f"freq_gpu={result['frequency_gpu_accelerated']}"
        )

    with (args.output_dir / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=summary_rows[0].keys())
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()
