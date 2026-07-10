import pickle
import os
import json
import math
import warnings
import h5py
from snqs_kpm.filenames import molecule_basis_name
from snqs_kpm.chem import (run_psi4,
                           run_pyscf,
                           geometry_from_pubchem,
                           get_H2_chains,
                           MolecularData,
                           dipole_moments,
                           active_space,
                           atomic_numbers,
                           basis_sets,
                           load_basisset)
from snqs_kpm.transforms import get_fermion_operator, jordan_wigner
import numpy as np

MOLECULE_LIST = np.array(["H2O", "NH3", "C2", "N2", "O2", "H2S", "C2H4O", "Li2CO3", "C6H8", "CNa2O3"])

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
        if basis_key in basis_sets:
            basis_data = basis_sets[basis_key][symbol]
        else:
            basis_data = load_basisset(basis, symbol)
        total += sum(
            spatial_orbitals_for_shell(shell)
            for shell in basis_data["orbitals"]
        )
    return total


def resolve_active_space_convention(
    mol_name,
    basis,
    active_electrons=None,
    convention="sto3g_equivalent",
    reference_basis="sto-3g",
    H2_CHAINS_LIST=H2_CHAINS_LIST,
    MOLECULE_LIST=MOLECULE_LIST,
):
    """Resolve a conventional active-space request to integer orbital counts."""
    if convention != "sto3g_equivalent":
        raise ValueError("Only convention='sto3g_equivalent' is currently supported.")

    if mol_name in H2_CHAINS_LIST:
        geometry = get_H2_chains(int(mol_name[3:]))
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
    active_orbitals = reference_total_orbitals - core_orbitals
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
    if active_orbitals is None or isinstance(active_orbitals, (int, np.integer)):
        return active_electrons, active_orbitals, None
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


def _compatible_molecule_cache(path, data_name, basis, backend,
                               requested_calculations):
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
    def has_finite_result(value):
        value = np.asarray(value)
        return (
            value.size == 1
            and value.dtype.kind in "iufc"
            and np.isfinite(value).all()
        )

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
    except (OSError, KeyError, ValueError):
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


def get_geometry(molecule_name, MOLECULE_LIST=MOLECULE_LIST, verbose=True):
    if verbose and (molecule_name not in MOLECULE_LIST):
        print(f"Warning: {molecule_name} is not one of the molecules used in the paper" + 
               "- that's not wrong, but just know it's not recreating the published results!")
        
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
    else:
        print("Molecular Data Unavailable!")
    return geometry

def generate_mol_data(mol_name,
                      path_root="./molecules",
                      H2_CHAINS_LIST=H2_CHAINS_LIST, 
                      MOLECULE_LIST=MOLECULE_LIST,
                      basis='sto-3g',
                      active_electrons=None,
                      active_orbitals=None,
                      run_scf=True, 
                      run_mp2=False, 
                      run_cisd=False, 
                      run_ccsd=True, 
                      run_ccsd_t=False,
                      run_fci=True,
                      use_cache=True,
                      backend="pyscf"):
    backend = str(backend).lower()
    if backend not in {"psi4", "pyscf"}:
        raise ValueError("backend must be either 'psi4' or 'pyscf'.")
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
        mol_name, basis, active_electrons, active_orbitals, backend=backend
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
    if use_cache and _compatible_molecule_cache(
        path, data_name, basis, backend, requested_calculations,
    ):
        print(f"Using cached molecular data from {path}")
        return data_name

    if not os.path.exists(path):
        os.makedirs(path)
    else:
        pass

    if mol_name in H2_CHAINS_LIST:
        geometry = get_H2_chains(int(mol_name[3:]))
    else:
        geometry = get_geometry(mol_name,MOLECULE_LIST)

    symbols = [atom[0] for atom in geometry]
    coordinates = np.array([atom[1] for atom in geometry])
    molecule = MolecularData(
                path=path,
                geometry=geometry,
                basis=basis,
                multiplicity=1,
                charge=0,
                filename=data_name)
    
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
    
    hamiltonian = molecule.get_molecular_hamiltonian(occupied_indices=core,
                                                     active_indices=active)
    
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
            from snqs_kpm.ops import PauliStrings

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
            full_hamiltonian = PauliStrings.from_snqs_kpm(
                hi, qubit_hamiltonian
            ).to_sparse()
            sector_hamiltonian = full_hamiltonian[sector_indices][:, sector_indices]
            if np.max(np.abs(
                (sector_hamiltonian - sector_hamiltonian.getH()).data
            ), initial=0.0) > 1e-10:
                raise ValueError("The generated active-space Hamiltonian is not Hermitian.")

            sector_dipoles = []
            for component in mol_dipole_series:
                full_dipole = PauliStrings.from_snqs_kpm(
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
    molecule.save()
    return data_name
