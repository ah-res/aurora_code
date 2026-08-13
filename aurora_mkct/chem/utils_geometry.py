import pickle
import os
import json
import math
import warnings
import hashlib
import h5py
from aurora_mkct.filenames import basis_tag, molecule_basis_name
from aurora_mkct.chem import (run_psi4,
                           run_pyscf,
                           run_pyscf_pbc,
                           geometry_from_pubchem,
                           get_H2_chains,
                           MolecularData,
                           dipole_moments,
                           active_space,
                           atomic_numbers,
                           basis_sets)
from aurora_mkct.transforms import get_fermion_operator, jordan_wigner
from aurora_mkct.logo import success
import numpy as np

MOLECULE_LIST = np.array([
    "H2O", "NH3", "C2", "N2", "O2", "H2S", "C2H4O", "Li2CO3", "C6H8",
    "CNa2O3", "C10H8", "C14H10", "C14H10_2", "xanthone",
])
OPTIMIZED_XYZ_GEOMETRY_ROOT = os.path.join(
    "pyscf_standard", "gpu4pyscf_opt_freq"
)

H2_CHAINS_LIST = np.array(["H2_1", "H2_2", "H2_3", "H2_4", "H2_5","H2_6", "H2_7", "H2_8", "H2_9", "H2_10", 
                  "H2_11", "H2_12", "H2_13", "H2_14", "H2_15"])

SHELL_ORBITAL_COUNTS = {
    "S": 1,
    "P": 3,
    "D": 5,
    "F": 7,
    "G": 9,
    "H": 11,
    "I": 13,
}


def spatial_orbitals_for_shell(shell_label):
    """Return the number of spatial orbitals represented by one basis shell."""
    shell_label = str(shell_label).upper()
    if not shell_label:
        raise ValueError("Basis shell label cannot be empty.")
    count = 0
    for label in shell_label:
        if label not in SHELL_ORBITAL_COUNTS:
            raise ValueError(f"Unsupported basis shell label: {shell_label}")
        count += SHELL_ORBITAL_COUNTS[label]
    return count


def count_basis_spatial_orbitals(symbols, basis):
    """Count spatial basis orbitals for atom symbols in a supported basis."""
    basis_key = str(basis).lower()
    total = 0
    for symbol in symbols:
        if basis_key in basis_sets and symbol in basis_sets[basis_key]:
            basis_data = basis_sets[basis_key][symbol]
            total += sum(
                spatial_orbitals_for_shell(shell)
                for shell in basis_data["orbitals"]
            )
            continue

        # The embedded tables cover H--Ne. PySCF's parsed basis representation
        # supplies heavier elements used by the package without string parsing.
        from pyscf import gto

        for contracted_shell in gto.basis.load(basis, symbol):
            angular_momentum = int(contracted_shell[0])
            contraction_count = len(contracted_shell[1]) - 1
            total += (2 * angular_momentum + 1) * contraction_count
    return total


def resolve_active_space_convention(
    mol_name,
    basis,
    active_electrons=None,
    reference_active_orbitals=None,
    convention="sto3g_equivalent",
    reference_basis="sto-3g",
    H2_CHAINS_LIST=H2_CHAINS_LIST,
    MOLECULE_LIST=MOLECULE_LIST,
):
    """Resolve a conventional active-space request to integer orbital counts."""
    if convention != "sto3g_equivalent":
        raise ValueError("Only convention='sto3g_equivalent' is currently supported.")

    if mol_name in H2_CHAINS_LIST:
        print(f"Generating structure for (H2)_{int(mol_name[3:]) * 2}")
        geometry = get_H2_chains(int(mol_name[3:]) * 2)
    else:
        geometry = get_geometry(mol_name, MOLECULE_LIST)
    symbols = [atom[0] for atom in geometry]
    total_electrons = sum(atomic_numbers[symbol] for symbol in symbols)
    if active_electrons is None:
        resolved_active_electrons = total_electrons
    else:
        resolved_active_electrons = int(active_electrons)
    if resolved_active_electrons <= 0 or resolved_active_electrons > total_electrons:
        raise ValueError(
            "active_electrons must be positive and cannot exceed the total "
            f"electron count ({total_electrons})."
        )
    if (total_electrons - resolved_active_electrons) % 2:
        raise ValueError("Frozen-core active electron count must leave paired core electrons.")

    core_orbitals = (total_electrons - resolved_active_electrons) // 2
    reference_total_orbitals = count_basis_spatial_orbitals(symbols, reference_basis)
    target_total_orbitals = count_basis_spatial_orbitals(symbols, basis)
    if reference_active_orbitals is None:
        reference_active_orbitals = reference_total_orbitals - core_orbitals
    else:
        reference_active_orbitals = int(reference_active_orbitals)
    if reference_active_orbitals <= 0:
        raise ValueError("Reference active orbital count must be positive.")
    if reference_active_orbitals > reference_total_orbitals - core_orbitals:
        raise ValueError(
            "Reference active orbital count exceeds the non-core orbitals "
            "available in the reference basis."
        )

    # Preserve the STO-3G active-space label by carrying over how many external
    # reference-basis virtual orbitals were excluded, then apply that cutoff in
    # the larger target basis.
    external_orbitals = (
        reference_total_orbitals - core_orbitals - reference_active_orbitals
    )
    active_orbitals = target_total_orbitals - core_orbitals - external_orbitals
    if active_orbitals <= 0:
        raise ValueError(
            "The resolved active space contains no active orbitals after "
            "freezing core orbitals."
        )
    if active_orbitals > target_total_orbitals - core_orbitals:
        raise ValueError(
            "Reference-basis active orbital count exceeds the non-core orbitals "
            "available in the target basis."
        )

    return {
        "convention": convention,
        "basis": basis,
        "reference_basis": reference_basis,
        "total_electrons": int(total_electrons),
        "active_electrons": int(resolved_active_electrons),
        "core_orbitals": int(core_orbitals),
        "reference_active_orbitals": int(reference_active_orbitals),
        "external_orbitals": int(external_orbitals),
        "active_orbitals": int(active_orbitals),
        "total_orbitals": int(target_total_orbitals),
        "reference_total_orbitals": int(reference_total_orbitals),
        "virtual_truncated": bool(
            active_orbitals < target_total_orbitals - core_orbitals
        ),
    }


def _resolve_generate_active_space(
    mol_name,
    basis,
    active_electrons,
    active_orbitals,
    H2_CHAINS_LIST,
    MOLECULE_LIST,
):
    if active_orbitals is None:
        return active_electrons, active_orbitals, None
    if isinstance(active_orbitals, (int, np.integer)):
        if basis_tag(basis) == basis_tag("sto-3g"):
            return active_electrons, active_orbitals, None
        resolved = resolve_active_space_convention(
            mol_name,
            basis,
            active_electrons=active_electrons,
            reference_active_orbitals=active_orbitals,
            H2_CHAINS_LIST=H2_CHAINS_LIST,
            MOLECULE_LIST=MOLECULE_LIST,
        )
        return (
            resolved["active_electrons"],
            resolved["active_orbitals"],
            resolved,
        )
    if isinstance(active_orbitals, str):
        resolved = resolve_active_space_convention(
            mol_name,
            basis,
            active_electrons=active_electrons,
            convention=active_orbitals,
            H2_CHAINS_LIST=H2_CHAINS_LIST,
            MOLECULE_LIST=MOLECULE_LIST,
        )
        return (
            resolved["active_electrons"],
            resolved["active_orbitals"],
            resolved,
        )
    raise TypeError("active_orbitals must be None, an integer, or a convention string.")


def _normalise_pbc_lattice(lattice):
    """Return a validated 3x3 periodic lattice in Angstrom."""
    lattice = np.asarray(lattice, dtype=float)
    if lattice.shape != (3, 3):
        raise ValueError("pbc_lattice must be a 3x3 array in Angstrom.")
    if not np.isfinite(lattice).all():
        raise ValueError("pbc_lattice contains non-finite values.")
    if abs(np.linalg.det(lattice)) < 1e-12:
        raise ValueError("pbc_lattice must have non-zero cell volume.")
    return lattice


def _compatible_molecule_cache(path, data_name, basis, backend,
                               requested_calculations, dft_request=None,
                               pbc_request=None):
    """Return whether a complete cache matches the requested calculation."""
    required_paths = [
        os.path.join(path, f"{data_name}.hdf5"),
        os.path.join(path, f"{data_name}_active_electrons.npy"),
        os.path.join(path, f"{data_name}_active_space.json"),
        os.path.join(path, f"{data_name}_qubit_hamiltonian.pkl"),
        os.path.join(path, f"{data_name}_qubit_dipole_series.pkl"),
    ]
    if not all(os.path.isfile(filename) for filename in required_paths):
        return False
    if not h5py.is_hdf5(required_paths[0]):
        return False

    try:
        with open(required_paths[2]) as metadata_file:
            metadata = json.load(metadata_file)
    except (OSError, ValueError, TypeError):
        return False

    required_metadata = {
        "basis", "total_electrons", "total_orbitals",
        "active_electrons", "active_orbitals",
    }
    if not required_metadata.issubset(metadata):
        return False
    if str(metadata.get("basis", "")).lower() != str(basis).lower():
        return False
    # Metadata written before backend selection was introduced is Psi4 data.
    if str(metadata.get("electronic_structure_backend", "psi4")).lower() != backend:
        return False
    pbc_request = pbc_request or {"periodic_boundary": False}
    if bool(metadata.get("periodic_boundary", False)) != bool(
        pbc_request.get("periodic_boundary", False)
    ):
        return False
    if pbc_request.get("periodic_boundary", False):
        if int(metadata.get("pbc_dimension", -1)) != int(
            pbc_request.get("pbc_dimension", 3)
        ):
            return False
        try:
            stored_lattice = np.asarray(metadata["pbc_lattice"], dtype=float)
            requested_lattice = _normalise_pbc_lattice(
                pbc_request["pbc_lattice"]
            )
        except (KeyError, TypeError, ValueError):
            return False
        if stored_lattice.shape != (3, 3):
            return False
        if not np.allclose(stored_lattice, requested_lattice, atol=1e-10, rtol=0):
            return False
    if dft_request is not None:
        stored_dft = metadata.get("dft_calculation", {})
        if stored_dft.get("backend", "psi4").lower() != dft_request["backend"]:
            return False
        if (
            stored_dft.get("functional", "").lower()
            != dft_request["functional"].lower()
        ):
            return False
        if (
            dft_request["reoptimise_geometry"]
            and not stored_dft.get("geometry_optimised")
        ):
            return False
        if (
            dft_request["generate_vibrational_data"]
            and not stored_dft.get("vibrational_data_generated")
        ):
            return False

    def has_finite_result(value):
        value = np.asarray(value)
        return (
            value.size == 1
            and value.dtype.kind in "iufc"
            and np.isfinite(value).all()
        )

    stored_geometry_optimization = None
    stored_vibrational_data = None
    try:
        with h5py.File(required_paths[0], "r") as molecule_file:
            stored_results = {
                method: (
                    molecule_file[dataset][...]
                    if dataset in molecule_file else None
                )
                for method, dataset in {
                    "scf": "hf_energy",
                    "mp2": "mp2_energy",
                    "cisd": "cisd_energy",
                    "ccsd": "ccsd_energy",
                    "fci": "fci_energy",
                }.items()
            }
            if "vibrational_data" in molecule_file:
                vibration_value = molecule_file["vibrational_data"][...]
                if vibration_value.dtype.num != 0:
                    stored_vibrational_data = json.loads(
                        vibration_value.tobytes().decode("utf-8")
                    )
            if "geometry_optimization" in molecule_file:
                optimization_value = molecule_file["geometry_optimization"][...]
                if optimization_value.dtype.num != 0:
                    stored_geometry_optimization = json.loads(
                        optimization_value.tobytes().decode("utf-8")
                    )
    except (OSError, KeyError, ValueError):
        return False

    if dft_request is not None:
        if dft_request["reoptimise_geometry"]:
            if not isinstance(stored_geometry_optimization, dict):
                return False
            optimized_geometry = stored_geometry_optimization.get(
                "geometry_angstrom"
            )
            if optimized_geometry is None:
                return False
            try:
                optimized_coordinates = np.asarray(
                    [atom[1] for atom in optimized_geometry], dtype=float
                )
            except (TypeError, ValueError, IndexError):
                return False
            if not np.isfinite(optimized_coordinates).all():
                return False
        if dft_request["generate_vibrational_data"]:
            if not isinstance(stored_vibrational_data, dict):
                return False
            frequencies = stored_vibrational_data.get("frequencies_cm1")
            try:
                frequencies = np.asarray(frequencies, dtype=float)
            except (TypeError, ValueError):
                return False
            if not np.isfinite(frequencies).all():
                return False

    # Active-space references supersede full-space HDF5 values where present.
    stored_results["ccsd"] = metadata.get(
        "active_ccsd_energy", stored_results["ccsd"]
    )
    stored_results["ccsd_t"] = metadata.get("active_ccsd_t_energy")
    stored_results["fci"] = metadata.get(
        "active_fci_energy", stored_results["fci"]
    )
    for method, requested in requested_calculations.items():
        # Requested flags alone are insufficient: require an actual finite result.
        if requested and not has_finite_result(stored_results.get(method)):
            return False
    return True


def _signed_frequencies(frequencies):
    """Represent complex imaginary frequencies as negative real values."""
    frequencies = np.asarray(frequencies, dtype=complex)
    imaginary = np.abs(frequencies.imag) > np.abs(frequencies.real)
    signed = frequencies.real.copy()
    signed[imaginary] = -np.abs(frequencies.imag[imaginary])
    return signed, imaginary


def _run_psi4_dft_geometry_and_vibrations(
    geometry,
    basis,
    functional,
    reoptimise_geometry,
    generate_vibrational_data,
    charge=0,
    multiplicity=1,
):
    """Run optional Psi4 DFT geometry optimization and harmonic analysis."""
    import psi4

    from aurora_mkct.chem._run_psi4 import create_geometry_string

    method = f"{functional}/{basis}"
    psi4.set_options({
        "basis": basis,
        "scf_type": "df",
        "e_convergence": 1e-10,
        "d_convergence": 1e-8,
    })
    psi4_molecule = psi4.geometry(create_geometry_string(geometry))
    psi4_molecule.set_molecular_charge(charge)
    psi4_molecule.set_multiplicity(multiplicity)

    optimization_data = None
    if reoptimise_geometry:
        optimization_energy, optimization_wfn = psi4.optimize(
            method, molecule=psi4_molecule, return_wfn=True
        )
        psi4_molecule = optimization_wfn.molecule()
        coordinates = (
            np.asarray(psi4_molecule.geometry()) * psi4.constants.bohr2angstroms
        )
        geometry = [
            (psi4_molecule.symbol(index), coordinates[index].tolist())
            for index in range(psi4_molecule.natom())
        ]
        optimization_data = {
            "backend": "psi4",
            "functional": str(functional),
            "basis": str(basis),
            "energy_hartree": float(optimization_energy),
            "gpu_accelerated": False,
            "geometry_angstrom": [
                [symbol, list(atom_coordinates)]
                for symbol, atom_coordinates in geometry
            ],
        }

    vibrational_data = None
    if generate_vibrational_data:
        frequency_energy, frequency_wfn = psi4.frequency(
            method, molecule=psi4_molecule, return_wfn=True
        )
        analysis = frequency_wfn.frequency_analysis
        frequencies, imaginary = _signed_frequencies(analysis["omega"].data)
        normal_modes = np.asarray(analysis["x"].data)
        # Psi4 stores modes in columns; expose one (atom, xyz) array per mode.
        normal_modes = normal_modes.T.reshape((-1, len(geometry), 3))
        if "TRV" in analysis:
            mode_types = np.asarray(analysis["TRV"].data).astype(str)
            vibration_mask = mode_types == "V"
            frequencies = frequencies[vibration_mask]
            imaginary = imaginary[vibration_mask]
            normal_modes = normal_modes[vibration_mask]
        vibrational_data = {
            "backend": "psi4",
            "functional": str(functional),
            "basis": str(basis),
            "energy_hartree": float(frequency_energy),
            "gpu_accelerated": False,
            "frequencies_cm1": frequencies.tolist(),
            "imaginary_modes": imaginary.tolist(),
            "normal_modes": normal_modes.tolist(),
            "normal_mode_units": analysis["x"].units,
            "zero_point_energy_hartree": float(
                np.sum(frequencies[~imaginary])
                / (2 * psi4.constants.hartree2wavenumbers)
            ),
        }
        if "IR_intensity" in analysis:
            intensities = np.asarray(
                analysis["IR_intensity"].data, dtype=float
            )
            if "TRV" in analysis:
                intensities = intensities[vibration_mask]
            vibrational_data["ir_intensities_km_mol"] = intensities.tolist()
        mode_properties = {
            "mu": "reduced_masses_amu",
            "k": "force_constants_mdyne_angstrom",
            "degeneracy": "degeneracies",
            "gamma": "irreducible_representations",
        }
        for analysis_key, output_key in mode_properties.items():
            if analysis_key in analysis:
                values = np.asarray(analysis[analysis_key].data)
                if "TRV" in analysis:
                    values = values[vibration_mask]
                vibrational_data[output_key] = values.tolist()

    return geometry, optimization_data, vibrational_data


def _build_pyscf_dft_method(molecule, functional, use_gpu):
    """Build a density-fitted PySCF DFT method, optionally on a CUDA GPU."""
    from pyscf import dft

    method_class = dft.UKS if molecule.spin else dft.RKS
    cpu_method = method_class(molecule)
    cpu_method.xc = str(functional)
    cpu_method.conv_tol = 1e-10
    cpu_method.verbose = 0
    cpu_method = cpu_method.density_fit()
    if use_gpu:
        try:
            return cpu_method.to_gpu(), True
        except Exception as error:
            warnings.warn(
                f"GPU4PySCF DFT setup failed; using CPU PySCF: {error}",
                RuntimeWarning,
            )
    return cpu_method, False


def _run_pyscf_dft_geometry_and_vibrations(
    geometry,
    basis,
    functional,
    reoptimise_geometry,
    generate_vibrational_data,
    charge=0,
    multiplicity=1,
):
    """Run PySCF DFT geometry optimization and harmonic analysis."""
    from pyscf import gto
    from pyscf.data import nist
    from pyscf.hessian import thermo

    from aurora_mkct.chem._run_pyscf import _gpu4pyscf_is_available

    pyscf_molecule = gto.M(
        atom=geometry,
        basis=basis,
        spin=multiplicity - 1,
        charge=charge,
        unit="Angstrom",
        symmetry=False,
        verbose=0,
    )
    use_gpu = _gpu4pyscf_is_available()
    print(
        "PySCF DFT execution device preference: {}.".format(
            "CUDA (GPU4PySCF)" if use_gpu else "CPU"
        )
    )
    optimization_used_gpu = False

    if reoptimise_geometry:
        try:
            from pyscf.geomopt.geometric_solver import optimize
        except ImportError as error:
            raise ImportError(
                "PySCF geometry optimization requires geomeTRIC; install "
                "the 'geometric' package or update the KPNQS environment."
            ) from error

        optimization_method, optimization_used_gpu = _build_pyscf_dft_method(
            pyscf_molecule, functional, use_gpu
        )
        try:
            pyscf_molecule = optimize(optimization_method)
        except Exception as error:
            if not optimization_used_gpu:
                raise
            warnings.warn(
                f"GPU4PySCF geometry optimization failed; retrying on CPU: {error}",
                RuntimeWarning,
            )
            optimization_method, optimization_used_gpu = _build_pyscf_dft_method(
                pyscf_molecule, functional, False
            )
            pyscf_molecule = optimize(optimization_method)
        print(
            "PySCF DFT geometry optimization execution device: {}.".format(
                "CUDA (GPU4PySCF)" if optimization_used_gpu else "CPU"
            )
        )

    dft_method, calculation_used_gpu = _build_pyscf_dft_method(
        pyscf_molecule, functional, use_gpu
    )
    hessian = None
    try:
        dft_method.kernel()
        if not dft_method.converged:
            raise RuntimeError("The PySCF DFT calculation did not converge.")
        if generate_vibrational_data:
            hessian = dft_method.Hessian().kernel()
    except Exception as error:
        if not calculation_used_gpu:
            raise
        warnings.warn(
            f"GPU4PySCF DFT derivatives failed; retrying on CPU: {error}",
            RuntimeWarning,
        )
        dft_method, calculation_used_gpu = _build_pyscf_dft_method(
            pyscf_molecule, functional, False
        )
        dft_method.kernel()
        if not dft_method.converged:
            raise RuntimeError("The PySCF DFT calculation did not converge.")
        if generate_vibrational_data:
            hessian = dft_method.Hessian().kernel()
    print(
        "PySCF DFT energy{} execution device: {}.".format(
            " and Hessian" if generate_vibrational_data else "",
            "CUDA (GPU4PySCF)" if calculation_used_gpu else "CPU",
        )
    )

    coordinates = pyscf_molecule.atom_coords(unit="Angstrom")
    geometry = [
        (pyscf_molecule.atom_symbol(index), coordinates[index].tolist())
        for index in range(pyscf_molecule.natm)
    ]
    optimization_data = None
    if reoptimise_geometry:
        optimization_data = {
            "backend": "pyscf",
            "functional": str(functional),
            "basis": str(basis),
            "energy_hartree": float(dft_method.e_tot),
            "gpu_accelerated": bool(optimization_used_gpu),
            "geometry_angstrom": [
                [symbol, list(atom_coordinates)]
                for symbol, atom_coordinates in geometry
            ],
        }

    vibrational_data = None
    if generate_vibrational_data:
        # GPU4PySCF Hessians are CuPy arrays; only the small completed Hessian
        # is transferred before PySCF's CPU harmonic-analysis utility runs.
        if hasattr(hessian, "get"):
            hessian = hessian.get()
        analysis = thermo.harmonic_analysis(pyscf_molecule, hessian)
        frequencies, imaginary = _signed_frequencies(
            analysis["freq_wavenumber"]
        )
        vibrational_data = {
            "backend": "pyscf",
            "functional": str(functional),
            "basis": str(basis),
            "energy_hartree": float(dft_method.e_tot),
            "gpu_accelerated": bool(calculation_used_gpu),
            "frequencies_cm1": frequencies.tolist(),
            "imaginary_modes": imaginary.tolist(),
            "normal_modes": np.asarray(
                analysis["norm_mode"], dtype=float
            ).tolist(),
            "normal_mode_units": "normalized_cartesian",
            "zero_point_energy_hartree": float(
                np.sum(frequencies[~imaginary])
                / (2 * nist.HARTREE2WAVENUMBER)
            ),
            "reduced_masses_amu": np.asarray(
                analysis["reduced_mass"], dtype=float
            ).tolist(),
            "force_constants_mdyne_angstrom": np.asarray(
                analysis["force_const_dyne"], dtype=float
            ).tolist(),
        }

    return geometry, optimization_data, vibrational_data


def _run_dft_geometry_and_vibrations(
    geometry,
    basis,
    functional,
    reoptimise_geometry,
    generate_vibrational_data,
    dft_backend="psi4",
    charge=0,
    multiplicity=1,
):
    """Dispatch optional DFT geometry and vibration work to a backend."""
    runners = {
        "psi4": _run_psi4_dft_geometry_and_vibrations,
        "pyscf": _run_pyscf_dft_geometry_and_vibrations,
    }
    dft_backend = str(dft_backend).lower()
    if dft_backend not in runners:
        raise ValueError("dft_backend must be either 'psi4' or 'pyscf'.")
    return runners[dft_backend](
        geometry,
        basis,
        functional,
        reoptimise_geometry,
        generate_vibrational_data,
        charge=charge,
        multiplicity=multiplicity,
    )


def _read_xyz_geometry(path):
    """Read a standard XYZ file and return MolecularData-style geometry."""
    with open(path, "r", encoding="utf-8") as stream:
        lines = stream.read().splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path} is not a valid XYZ file.")
    try:
        natoms = int(lines[0].strip())
    except ValueError as error:
        raise ValueError(f"{path} first line must be the atom count.") from error
    atom_lines = [line.split() for line in lines[2 : 2 + natoms] if line.strip()]
    if len(atom_lines) != natoms:
        raise ValueError(f"{path} contains {len(atom_lines)} atoms, expected {natoms}.")
    geometry = []
    for index, fields in enumerate(atom_lines, start=1):
        if len(fields) != 4:
            raise ValueError(f"{path} atom line {index} must have 4 fields.")
        geometry.append(
            (
                fields[0],
                [float(fields[1]), float(fields[2]), float(fields[3])],
            )
        )
    return geometry


def _optimized_xyz_geometry_path(molecule_name):
    """Return a local GPU4PySCF optimized XYZ path for a named molecule."""
    root = OPTIMIZED_XYZ_GEOMETRY_ROOT
    candidates = [str(molecule_name)]
    if not str(molecule_name).endswith("_init"):
        candidates.append(f"{molecule_name}_init")
    for candidate in candidates:
        path = os.path.join(root, candidate, "optimized.xyz")
        if os.path.isfile(path):
            return path
    return None


def get_geometry(molecule_name, MOLECULE_LIST=MOLECULE_LIST, verbose=True):
    optimized_xyz_path = _optimized_xyz_geometry_path(molecule_name)
    if optimized_xyz_path is not None:
        if verbose:
            print(f"Using optimized geometry from {optimized_xyz_path}.")
        return _read_xyz_geometry(optimized_xyz_path)

    if verbose and (molecule_name not in MOLECULE_LIST):
        print(
            f"Warning: {molecule_name} is not one of the built-in reference "
            "molecules. Provide a geometry to avoid using a fallback structure."
        )
        
    if molecule_name=="H2O":
        geometry = [('O', [0, 0, 0]), ('H', [0.2774, 0.8929, 0.2544]), ('H', [0.6068, -0.2383, -0.7169])]

    elif molecule_name=="NH3":
        geometry = [('N', [0, 0, 0]),
                    ('H', [-0.4417, 0.2906, 0.8711]),
                    ('H', [0.7256, 0.6896, -0.1907]),
                    ('H', [0.4875, -0.8701, 0.2089])]

    elif molecule_name=="N2":
        geometry = [('N', [-0.556, 0, 0]), ('N', [0.556, 0, 0])]

    elif molecule_name=="O2":
        geometry = [('O', [-0.616, 0, 0]), ('O', [0.616, 0, 0])]

    elif molecule_name=="H2S":
        geometry = [('S', [0, 0, 0]), ('H', [0.4855, 1.2232, 0.2576]), ('H', [0.8868, -0.2325, -0.9787])]

    elif molecule_name=="C2":
        geometry = [('C', [0.0, 0.0, 0.0]), ('C', [0.0, 0.0, 1.26])]

    elif molecule_name=="CNa2O3":
        geometry = [('Na', [5.4641, 0.25, 0.0]),
                    ('Na', [2.0, 0.25, 0.0]),
                    ('O', [4.5981, 0.75, 0.0]),
                    ('O', [2.866, 0.75, 0.0]),
                    ('O', [3.732, -0.75, 0.0]),
                    ('C', [3.732, 0.25, 0.0])]

    elif molecule_name=="C2H4O":
        geometry = [('O', [4.269, 0.2915, 0.0]),
                    ('C', [2.5369, 0.2915, 0.0]),
                    ('C', [3.403, -0.2085, 0.0]),
                    ('H', [2.0, 0.6015, 0.0]),
                    ('H', [2.8469, 0.8285, 0.0]),
                    ('H', [2.2269, -0.2454, 0.0]),
                    ('H', [3.403, -0.8285, 0.0])]
    elif molecule_name == "C6H6" or molecule_name == "benzene":
        geometry = [
            ('C', [-3.9532880652,  1.8301215323,  0.0000000000]),
            ('C', [-3.9430240362,  0.4208782744,  0.0000000000]),
            ('C', [-2.7177157754, -0.2752596254,  0.0000000000]),
            ('C', [-1.5026609772,  0.4386080008,  0.0000000000]),
            ('C', [-1.5129432942,  1.8478512705,  0.0000000000]),
            ('C', [-2.7382426047,  2.5440056801,  0.0000000000]),
            ('H', [-2.7462194674,  3.6423838586,  0.0000000000]),
            ('H', [-4.9085820560,  2.3722342543,  0.0000000000]),
            ('H', [-0.5473666797, -0.1035052898,  0.0000000000]),
            ('H', [-0.5656388107,  2.4038060965,  0.0000000000]),
            ('H', [-4.8903289505, -0.1350769506,  0.0000000000]),
            ('H', [-2.7097391290, -1.3736369270,  0.0000000000]),
        ]
    else:
        print("Molecular Data Unavailable!")
    return geometry

def generate_mol_data(mol_name,
                      path_root="./molecules",
                      H2_CHAINS_LIST=H2_CHAINS_LIST, 
                      MOLECULE_LIST=MOLECULE_LIST,
                      basis='sto-3g',
                      active_electrons=None,
                      active_orbitals="sto3g_equivalent",
                      run_scf=True, 
                      run_mp2=False, 
                      run_cisd=False, 
                      run_ccsd=True, 
                      run_ccsd_t=False,
                      run_fci=True,
                      use_cache=True,
                      backend="pyscf",
                      reoptimise_geometry=False,
                      generate_vibrational_data=False,
                      dft_functional=None,
                      dft_backend="psi4",
                      periodic_boundary=False,
                      pbc_lattice=None,
                      pbc_geometry=None,
                      pbc_label=None,
                      pbc_dimension=3):
    """Generate electronic data and optional DFT geometry/vibration data.

    For non-STO-3G bases, an integer ``active_orbitals`` is interpreted as a
    STO-3G reference active-space label and converted to the target basis. Pass
    ``active_orbitals=None`` to keep every orbital in the requested basis.

    ``dft_functional`` is required when geometry optimization or harmonic
    vibrational analysis is requested. ``dft_backend`` selects Psi4 or PySCF
    for these operations before the selected electronic backend is run. The
    PySCF path uses GPU4PySCF automatically when it detects a working CUDA GPU.
    """
    backend = str(backend).lower()
    if backend not in {"psi4", "pyscf"}:
        raise ValueError("backend must be either 'psi4' or 'pyscf'.")
    if periodic_boundary and backend != "pyscf":
        raise ValueError("periodic_boundary currently requires backend='pyscf'.")
    pbc_request = None
    if periodic_boundary:
        if pbc_lattice is None:
            raise ValueError("pbc_lattice must be supplied when periodic_boundary=True.")
        if dft_functional is not None:
            raise NotImplementedError("DFT geometry/vibration generation is molecular only.")
        if isinstance(active_orbitals, str) and pbc_geometry is not None:
            raise ValueError(
                "String active_orbitals conventions require a named molecular "
                "geometry; pass an integer or None for custom periodic cells."
            )
        pbc_lattice = _normalise_pbc_lattice(pbc_lattice)
        pbc_request = {
            "periodic_boundary": True,
            "pbc_lattice": pbc_lattice,
            "pbc_dimension": int(pbc_dimension),
        }
        if pbc_label is None:
            structure_payload = {
                "lattice": np.round(pbc_lattice, 12).tolist(),
                "geometry": pbc_geometry,
                "dimension": int(pbc_dimension),
            }
            structure_hash = hashlib.sha1(
                json.dumps(structure_payload, sort_keys=True).encode("utf-8")
            ).hexdigest()[:10]
            pbc_label = f"cell{structure_hash}"
    structure_name = str(pbc_label) if periodic_boundary and pbc_geometry is not None else mol_name
    pbc_suffix = None if structure_name != mol_name else pbc_label
    dft_backend = str(dft_backend).lower()
    if dft_backend not in {"psi4", "pyscf"}:
        raise ValueError("dft_backend must be either 'psi4' or 'pyscf'.")
    if (reoptimise_geometry or generate_vibrational_data) and not dft_functional:
        raise ValueError(
            "dft_functional must be specified when requesting geometry "
            "optimization or vibrational data."
        )
    if dft_functional is not None and not (
        reoptimise_geometry or generate_vibrational_data
    ):
        raise ValueError(
            "dft_functional was specified without requesting geometry "
            "optimization or vibrational data."
        )
    active_electrons, active_orbitals, resolved_active_space = (
        _resolve_generate_active_space(
            mol_name,
            basis,
            active_electrons,
            active_orbitals,
            H2_CHAINS_LIST,
            MOLECULE_LIST,
        )
    )
    
    # A basis-qualified stem prevents calculations in different bases from
    # silently overwriting or reloading one another.
    data_name = molecule_basis_name(
        structure_name, basis, active_electrons, active_orbitals, backend=backend,
        dft_functional=dft_functional,
        reoptimise_geometry=reoptimise_geometry,
        generate_vibrational_data=generate_vibrational_data,
        dft_backend=dft_backend,
        periodic_boundary=periodic_boundary,
        pbc_label=pbc_suffix,
    )
    path = path_root + "/" + data_name

    requested_calculations = {
        "scf": run_scf,
        "mp2": run_mp2,
        "cisd": run_cisd,
        "ccsd": run_ccsd,
        "ccsd_t": run_ccsd_t,
        "fci": run_fci,
    }
    dft_request = None if dft_functional is None else {
        "backend": dft_backend,
        "functional": str(dft_functional),
        "reoptimise_geometry": bool(reoptimise_geometry),
        "generate_vibrational_data": bool(generate_vibrational_data),
    }
    if use_cache and _compatible_molecule_cache(
        path, data_name, basis, backend, requested_calculations, dft_request,
        pbc_request,
    ):
        print(f"Using cached molecular data from {path}")
        # AURORA-owned workflows begin after molecular data is available.
        success()
        return data_name

    if not os.path.exists(path):
        os.makedirs(path)
    else:
        pass

    if mol_name in H2_CHAINS_LIST:
        geometry = get_H2_chains(int(mol_name[3:]) * 2)
    else:
        geometry = get_geometry(mol_name,MOLECULE_LIST)
    if periodic_boundary and pbc_geometry is not None:
        geometry = pbc_geometry

    geometry_optimization = None
    vibrational_data = None
    if dft_request is not None:
        geometry, geometry_optimization, vibrational_data = (
            _run_dft_geometry_and_vibrations(
                geometry,
                basis,
                dft_functional,
                reoptimise_geometry,
                generate_vibrational_data,
                dft_backend=dft_backend,
            )
        )

    symbols = [atom[0] for atom in geometry]
    coordinates = np.array([atom[1] for atom in geometry])
    molecule = MolecularData(
                path=path,
                geometry=geometry,
                basis=basis,
                multiplicity=1,
                charge=0,
                filename=data_name)
    
    if periodic_boundary:
        molecule = run_pyscf_pbc(
            molecule,
            lattice=pbc_lattice,
            dimension=pbc_dimension,
            run_scf=run_scf,
            run_mp2=run_mp2,
            run_cisd=run_cisd,
            run_ccsd=run_ccsd,
            run_ccsd_t=run_ccsd_t,
            run_fci=run_fci,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
        )
    else:
        backend_runner = run_psi4 if backend == "psi4" else run_pyscf
        molecule = backend_runner(
            molecule,
            run_scf=run_scf,
            run_mp2=run_mp2,
            run_cisd=run_cisd,
            run_ccsd=run_ccsd,
            run_ccsd_t=run_ccsd_t,
            run_fci=run_fci,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
        )
    
    
    core, active = active_space(molecule.n_electrons, 
                                molecule.n_orbitals, 
                                active_electrons=active_electrons, 
                                active_orbitals=active_orbitals)

    n_active_electrons = molecule.n_electrons - 2 * len(core)
    if active_electrons is not None and n_active_electrons != active_electrons:
        raise ValueError("The resolved active electron count is inconsistent.")
    if molecule.multiplicity != 1 or n_active_electrons % 2:
        raise NotImplementedError(
            "Molecular-data generation currently supports closed-shell active spaces."
        )
    n_alpha = n_beta = n_active_electrons // 2

    np.save(path + f"/{data_name}_active_electrons.npy", n_active_electrons)
    
    molecule.n_qubits = len(active) * 2
    
    hamiltonian = molecule.get_molecular_hamiltonian(
        occupied_indices=core,
        active_indices=active,
    )
    
    dipole = dipole_moments(path=path,
                            symbols=molecule.symbols, 
                            coordinates=molecule.coordinates.flatten(),
                            core=core,
                            active=active, 
                            charge=0,
                            basis=basis,
                            dipole_integrals=molecule._dipole_integrals_mo)
    
    fermion_hamiltonian = get_fermion_operator(hamiltonian)
    qubit_hamiltonian = jordan_wigner(fermion_hamiltonian)
    mol_dipole_series = [component for component in dipole if component.terms]

    # With real molecular integrals, coefficients of Hermitian Pauli strings
    # must be real.  Psi4 symmetry-block transformations can leave numerical
    # imaginary noise at roughly SCF convergence tolerance.
    for operator_name, operator in [
        ("Hamiltonian", qubit_hamiltonian),
        *[("dipole", component) for component in mol_dipole_series],
    ]:
        max_imaginary = max(
            (abs(complex(value).imag) for value in operator.terms.values()),
            default=0.0,
        )
        if max_imaginary > 1e-6:
            raise ValueError(
                f"{operator_name} has non-negligible imaginary Pauli "
                f"coefficients ({max_imaginary:.3e})."
            )
        for term, value in operator.terms.items():
            operator.terms[term] = float(np.real(value))
        operator.compress()

    metadata = {
        "basis": basis,
        "electronic_structure_backend": backend,
        "orbital_basis": "canonical_mo",
        "total_electrons": int(molecule.n_electrons),
        "total_orbitals": int(molecule.n_orbitals),
        "core_orbitals": [int(index) for index in core],
        "active_orbitals": [int(index) for index in active],
        "active_electrons": int(n_active_electrons),
        "n_alpha": int(n_alpha),
        "n_beta": int(n_beta),
        "sector_dimension": int(
            math.comb(len(active), n_alpha) * math.comb(len(active), n_beta)
        ),
        "structure_name": str(structure_name),
        "periodic_boundary": bool(periodic_boundary),
    }
    if periodic_boundary:
        metadata.update({
            "molecular_geometry_name": str(mol_name),
            "pbc_label": str(pbc_label),
            "pbc_lattice": pbc_lattice.tolist(),
            "pbc_dimension": int(pbc_dimension),
            "pbc_gamma_point": True,
            "pbc_dipole_convention": "gamma_cell_int1e_r_position",
        })
    if dft_request is not None:
        metadata["dft_calculation"] = {
            "backend": dft_backend,
            "functional": str(dft_functional),
            "basis": str(basis),
            "geometry_optimised": bool(reoptimise_geometry),
            "vibrational_data_generated": bool(generate_vibrational_data),
        }
    if resolved_active_space is not None:
        metadata["active_space_convention"] = resolved_active_space
    if run_ccsd and molecule.ccsd_energy is not None:
        metadata["active_ccsd_energy"] = float(molecule.ccsd_energy)
    if run_ccsd_t and hasattr(molecule, "_ccsd_t_energy"):
        metadata["active_ccsd_t_energy"] = float(molecule._ccsd_t_energy)

    if run_fci or run_scf:
        sector_dimension = math.comb(len(active), n_alpha) * math.comb(len(active), n_beta)
        if sector_dimension > 5000 or 2 * len(active) > 20:
            warnings.warn(
                "Skipping explicit active-space reference diagonalization: "
                f"sector dimension is {sector_dimension}."
            )
        else:
            import netket as nk
            from aurora_mkct.ops import PauliStrings

            hi = nk.hilbert.Fock(n_max=1, N=2 * len(active))
            states = np.asarray(hi.all_states())
            mask = (
                (states[:, 0::2].sum(axis=1) == n_alpha)
                & (states[:, 1::2].sum(axis=1) == n_beta)
            )
            sector_states = states[mask]
            sector_indices = np.asarray(
                hi.states_to_numbers(sector_states), dtype=np.intp
            )
            full_hamiltonian = PauliStrings.from_aurora_mkct(
                hi, qubit_hamiltonian
            ).to_sparse()
            sector_hamiltonian = full_hamiltonian[sector_indices][:, sector_indices]
            if np.max(np.abs(
                (sector_hamiltonian - sector_hamiltonian.getH()).data
            ), initial=0.0) > 1e-10:
                raise ValueError("The generated active-space Hamiltonian is not Hermitian.")

            sector_dipoles = []
            for component in mol_dipole_series:
                full_dipole = PauliStrings.from_aurora_mkct(
                    hi, component
                ).to_sparse()
                sector_dipole = full_dipole[sector_indices][:, sector_indices]
                if np.max(np.abs(
                    (sector_dipole - sector_dipole.getH()).data
                ), initial=0.0) > 1e-10:
                    raise ValueError("A generated active-space dipole is not Hermitian.")
                sector_dipoles.append(sector_dipole)

            hf_state = np.zeros(2 * len(active), dtype=int)
            hf_state[0:2*n_alpha] = 1
            hf_index = int(np.asarray(
                hi.states_to_numbers(hf_state[None, :])
            )[0])
            operator_hf_energy = float(np.real(full_hamiltonian[hf_index, hf_index]))
            metadata["operator_hf_energy"] = operator_hf_energy
            if not np.isclose(operator_hf_energy, molecule.hf_energy, atol=1e-8, rtol=0):
                raise ValueError(
                    "Generated active-space Hamiltonian failed the HF consistency "
                    f"check: operator={operator_hf_energy:.12f}, "
                    f"{backend}={molecule.hf_energy:.12f}."
                )

            if run_fci:
                if sector_dimension <= 2000:
                    active_fci_energy = float(np.linalg.eigvalsh(
                        sector_hamiltonian.toarray()
                    )[0])
                else:
                    import scipy.sparse.linalg as spla
                    active_fci_energy = float(spla.eigsh(
                        sector_hamiltonian, k=1, which="SA",
                        return_eigenvectors=False
                    )[0])
                molecule.fci_energy = active_fci_energy
                metadata["active_fci_energy"] = active_fci_energy

            with open(path + f"/{data_name}_ham_sp.pkl", "wb") as matrix_file:
                pickle.dump(sector_hamiltonian, matrix_file)
            with open(path + f"/{data_name}_dip_sp_XYZ.pkl", "wb") as matrix_file:
                pickle.dump(sector_dipoles, matrix_file)

    metadata["completed_calculations"] = {
        "scf": molecule.hf_energy is not None,
        "mp2": molecule.mp2_energy is not None,
        "cisd": molecule.cisd_energy is not None,
        "ccsd": metadata.get("active_ccsd_energy") is not None,
        "ccsd_t": metadata.get("active_ccsd_t_energy") is not None,
        "fci": metadata.get("active_fci_energy") is not None,
    }

    with open(path + f"/{data_name}_active_space.json", "w") as metadata_file:
        json.dump(metadata, metadata_file, indent=2, sort_keys=True)

    with open(path+f"/{data_name}"+"_qubit_dipole_series.pkl",'wb') as f:
        pickle.dump(mol_dipole_series,f)

    with open(path+f"/{data_name}"+"_qubit_hamiltonian.pkl",'wb') as f:
        pickle.dump(qubit_hamiltonian,f)

    # Downstream NQS code derives N_alpha/N_beta from ``molecule.n_electrons``.
    # Once the core is integrated out, this must describe the active problem;
    # the original total remains available in the active-space metadata.
    molecule.n_electrons = n_active_electrons
    molecule.geometry_optimization = geometry_optimization
    molecule.vibrational_data = vibrational_data
    molecule.save()
    # AURORA-owned workflows begin after molecular data is available.
    success()
    return data_name
