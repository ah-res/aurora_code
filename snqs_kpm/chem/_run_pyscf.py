#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

"""Driver to initialize molecular object from pyscf program."""

from __future__ import absolute_import

from functools import reduce
import warnings

import numpy
from pyscf import gto, scf, ao2mo, ci, cc, fci, mp

from snqs_kpm.chem.get_molecular_data import MolecularData
from snqs_kpm.chem._pyscf_molecular_data import PyscfMolecularData


def _gpu4pyscf_is_available():
    """Return whether GPU4PySCF can see at least one usable CUDA device."""
    try:
        import cupy
        import gpu4pyscf  # noqa: F401 - importing registers PySCF GPU methods.
        return cupy.cuda.runtime.getDeviceCount() > 0
    except (ImportError, ModuleNotFoundError):
        return False
    except Exception as error:
        # A broken CUDA runtime must not prevent the established CPU workflow.
        warnings.warn(
            f"GPU4PySCF CUDA detection failed; using CPU PySCF: {error}",
            RuntimeWarning,
        )
        return False


def _run_gpu4pyscf(cpu_method, method_name):
    """Run a supported PySCF method on CUDA and return its CPU representation."""
    try:
        gpu_method = cpu_method.to_gpu()
        gpu_method.run()
        return gpu_method.to_cpu(), True
    except Exception as error:
        # GPU4PySCF support varies by method/version; retry from the untouched
        # CPU object so optional acceleration cannot make generation unusable.
        warnings.warn(
            f"GPU4PySCF {method_name} failed; retrying on CPU: {error}",
            RuntimeWarning,
        )
        cpu_method.run()
        return cpu_method, False


def prepare_pyscf_molecule(molecule):
    """
    This function creates and saves a pyscf input file.

    Args:
        molecule: An instance of the MolecularData class.

    Returns:
        pyscf_molecule: A pyscf molecule instance.
    """
    pyscf_molecule = gto.Mole()
    pyscf_molecule.atom = molecule.geometry
    pyscf_molecule.basis = molecule.basis
    pyscf_molecule.spin = molecule.multiplicity - 1
    pyscf_molecule.charge = molecule.charge
    pyscf_molecule.symmetry = False
    pyscf_molecule.build()

    return pyscf_molecule


def compute_scf(pyscf_molecule):
    """
    Perform a Hartree-Fock calculation.

    Args:
        pyscf_molecule: A pyscf molecule instance.

    Returns:
        pyscf_scf: A PySCF "SCF" calculation object.
    """
    if pyscf_molecule.spin:
        pyscf_scf = scf.ROHF(pyscf_molecule)
    else:
        pyscf_scf = scf.RHF(pyscf_molecule)
    return pyscf_scf


def compute_integrals(pyscf_molecule, pyscf_scf):
    """
    Compute the 1-electron and 2-electron integrals.

    Args:
        pyscf_molecule: A pyscf molecule instance.
        pyscf_scf: A PySCF "SCF" calculation object.

    Returns:
        one_electron_integrals: An N by N array storing h_{pq}
        two_electron_integrals: An N by N by N by N array storing h_{pqrs}.
    """
    # Get one electrons integrals.
    n_orbitals = pyscf_scf.mo_coeff.shape[1]
    one_electron_compressed = reduce(numpy.dot, (pyscf_scf.mo_coeff.T,
                                                 pyscf_scf.get_hcore(),
                                                 pyscf_scf.mo_coeff))
    one_electron_integrals = one_electron_compressed.reshape(
        n_orbitals, n_orbitals).astype(float)

    # Get two electron integrals in compressed format.
    two_electron_compressed = ao2mo.kernel(pyscf_molecule,
                                           pyscf_scf.mo_coeff)

    two_electron_integrals = ao2mo.restore(
        1, # no permutation symmetry
        two_electron_compressed, n_orbitals)
    # See PQRS convention in OpenFermion.hamiltonians._molecular_data
    # h[p,q,r,s] = (ps|qr)
    two_electron_integrals = numpy.asarray(
        two_electron_integrals.transpose(0, 2, 3, 1), order='C')

    # Return.
    return one_electron_integrals, two_electron_integrals


def _active_space_frozen_orbitals(
        total_electrons, total_orbitals, active_electrons, active_orbitals):
    """Return core and external orbital indices excluded from CC amplitudes."""
    n_core = 0 if active_electrons is None else (
        total_electrons - active_electrons
    ) // 2
    active_stop = total_orbitals if active_orbitals is None else (
        n_core + active_orbitals
    )
    # PySCF accepts occupied and virtual indices together in ``frozen``.
    frozen = list(range(n_core)) + list(range(active_stop, total_orbitals))
    return frozen or None


def run_pyscf(molecule,
              run_scf=True,
              run_mp2=False,
              run_cisd=False,
              run_ccsd=False,
              run_ccsd_t=False,
              run_fci=False,
              verbose=False,
              active_electrons=None,
              active_orbitals=None):
    """
    This function runs a pyscf calculation.

    Args:
        molecule: An instance of the MolecularData or PyscfMolecularData class.
        run_scf: Optional boolean to run SCF calculation.
        run_mp2: Optional boolean to run MP2 calculation.
        run_cisd: Optional boolean to run CISD calculation.
        run_ccsd: Optional boolean to run CCSD calculation.
        run_ccsd_t: Optional boolean to run CCSD(T) calculation.
        run_fci: Optional boolean to FCI calculation.
        verbose: Boolean whether to print calculation results to screen.
        active_electrons: Number of correlated electrons after freezing core orbitals.
        active_orbitals: Number of retained spatial orbitals.

    Returns:
        molecule: The updated PyscfMolecularData object. Note the attributes
        of the input molecule are also updated in this function.
    """
    # Prepare pyscf molecule.
    use_gpu4pyscf = _gpu4pyscf_is_available()
    if verbose:
        print("PySCF execution device: {}.".format(
            "CUDA (GPU4PySCF)" if use_gpu4pyscf else "CPU"
        ))
    pyscf_molecule = prepare_pyscf_molecule(molecule)
    molecule.n_orbitals = int(pyscf_molecule.nao_nr())
    molecule.n_qubits = 2 * molecule.n_orbitals
    molecule.nuclear_repulsion = float(pyscf_molecule.energy_nuc())

    # Run SCF.
    pyscf_scf = compute_scf(pyscf_molecule)
    pyscf_scf.verbose = 0
    pyscf_scf.conv_tol = 1e-10
    if use_gpu4pyscf:
        pyscf_scf, _ = _run_gpu4pyscf(pyscf_scf, "SCF")
    else:
        pyscf_scf.run()
    if not pyscf_scf.converged:
        raise RuntimeError("The PySCF Hartree-Fock calculation did not converge.")
    molecule.hf_energy = float(pyscf_scf.e_tot)
    if verbose:
        print('Hartree-Fock energy for {} ({} electrons) is {}.'.format(
            molecule.name, molecule.n_electrons, molecule.hf_energy))

    # Hold pyscf data in molecule. They are required to compute density
    # matrices and other quantities.
    molecule._pyscf_data = pyscf_data = {}
    pyscf_data['mol'] = pyscf_molecule
    pyscf_data['scf'] = pyscf_scf

    # Populate fields.
    molecule.canonical_orbitals = pyscf_scf.mo_coeff.astype(float)
    molecule.orbital_energies = pyscf_scf.mo_energy.astype(float)

    # Get integrals.
    one_body_integrals, two_body_integrals = compute_integrals(
        pyscf_molecule, pyscf_scf)
    molecule.one_body_integrals = one_body_integrals
    molecule.two_body_integrals = two_body_integrals
    molecule.overlap_integrals = pyscf_scf.get_ovlp()
    dipole_ao = pyscf_molecule.intor_symmetric("int1e_r", comp=3).real
    molecule._dipole_integrals_mo = numpy.asarray([
        pyscf_scf.mo_coeff.T @ component @ pyscf_scf.mo_coeff
        for component in dipole_ao
    ])

    # Run MP2.
    if run_mp2:
        if molecule.multiplicity != 1:
            print("WARNING: RO-MP2 is not available in PySCF.")
        else:
            pyscf_mp2 = mp.MP2(pyscf_scf)
            pyscf_mp2.verbose = 0
            if use_gpu4pyscf:
                pyscf_mp2, _ = _run_gpu4pyscf(pyscf_mp2, "MP2")
            else:
                pyscf_mp2.run()
            # molecule.mp2_energy = pyscf_mp2.e_tot  # pyscf-1.4.4 or higher
            molecule.mp2_energy = pyscf_scf.e_tot + pyscf_mp2.e_corr
            pyscf_data['mp2'] = pyscf_mp2
            if verbose:
                print('MP2 energy for {} ({} electrons) is {}.'.format(
                    molecule.name, molecule.n_electrons, molecule.mp2_energy))

    # Run CISD.
    if run_cisd:
        pyscf_cisd = ci.CISD(pyscf_scf)
        pyscf_cisd.verbose = 0
        pyscf_cisd.run()
        molecule.cisd_energy = pyscf_cisd.e_tot
        pyscf_data['cisd'] = pyscf_cisd
        if verbose:
            print('CISD energy for {} ({} electrons) is {}.'.format(
                molecule.name, molecule.n_electrons, molecule.cisd_energy))

    # Run CCSD.
    if run_ccsd or run_ccsd_t:
        frozen_orbitals = _active_space_frozen_orbitals(
            molecule.n_electrons,
            molecule.n_orbitals,
            active_electrons,
            active_orbitals,
        )
        pyscf_ccsd = cc.CCSD(pyscf_scf, frozen=frozen_orbitals)
        pyscf_ccsd.verbose = 0
        if use_gpu4pyscf:
            pyscf_ccsd, _ = _run_gpu4pyscf(pyscf_ccsd, "CCSD")
        else:
            pyscf_ccsd.run()
        if not pyscf_ccsd.converged:
            raise RuntimeError("The PySCF CCSD calculation did not converge.")
        molecule.ccsd_energy = pyscf_ccsd.e_tot
        pyscf_data['ccsd'] = pyscf_ccsd
        if verbose:
            print('CCSD energy for {} ({} electrons) is {}.'.format(
                molecule.name, molecule.n_electrons, molecule.ccsd_energy))

        if run_ccsd_t:
            triples_correction = pyscf_ccsd.ccsd_t()
            molecule._ccsd_t_energy = float(
                pyscf_ccsd.e_tot + triples_correction
            )
            if verbose:
                print('CCSD(T) energy for {} ({} electrons) is {}.'.format(
                    molecule.name, molecule.n_electrons,
                    molecule._ccsd_t_energy))

    # Run FCI.
    if run_fci and active_electrons is None:
        pyscf_fci = fci.FCI(pyscf_molecule, pyscf_scf.mo_coeff)
        pyscf_fci.verbose = 0
        molecule.fci_energy = pyscf_fci.kernel()[0]
        pyscf_data['fci'] = pyscf_fci
        if verbose:
            print('FCI energy for {} ({} electrons) is {}.'.format(
                molecule.name, molecule.n_electrons, molecule.fci_energy))
    elif run_fci:
        # generate_mol_data diagonalizes the final active-space operator so the
        # reference uses exactly the same frozen-core Hamiltonian as KPM/NQS.
        molecule.fci_energy = None

    # Return updated molecule instance.
    pyscf_molecular_data = PyscfMolecularData.__new__(PyscfMolecularData)
    pyscf_molecular_data.__dict__.update(molecule.__dict__)
    pyscf_molecular_data.save()
    return pyscf_molecular_data


def generate_molecular_hamiltonian(
        geometry,
        basis,
        multiplicity,
        charge=0,
        n_active_electrons=None,
        n_active_orbitals=None):
    """Generate a molecular Hamiltonian with the given properties.

    Args:
        geometry: A list of tuples giving the coordinates of each atom.
            An example is [('H', (0, 0, 0)), ('H', (0, 0, 0.7414))].
            Distances in angstrom. Use atomic symbols to
            specify atoms.
        basis: A string giving the basis set. An example is 'cc-pvtz'.
            Only optional if loading from file.
        multiplicity: An integer giving the spin multiplicity.
        charge: An integer giving the charge.
        n_active_electrons: An optional integer specifying the number of
            electrons desired in the active space.
        n_active_orbitals: An optional integer specifying the number of
            spatial orbitals desired in the active space.

    Returns:
        The Hamiltonian as an InteractionOperator.
    """

    # Run electronic structure calculations
    molecule = run_pyscf(
            MolecularData(geometry, basis, multiplicity, charge)
    )

    # Freeze core orbitals and truncate to active space
    if n_active_electrons is None:
        n_core_orbitals = 0
        occupied_indices = None
    else:
        n_core_orbitals = (molecule.n_electrons - n_active_electrons) // 2
        occupied_indices = list(range(n_core_orbitals))

    if n_active_orbitals is None:
        active_indices = None
    else:
        active_indices = list(range(n_core_orbitals,
                                    n_core_orbitals + n_active_orbitals))

    return molecule.get_molecular_hamiltonian(
            occupied_indices=occupied_indices,
            active_indices=active_indices)
