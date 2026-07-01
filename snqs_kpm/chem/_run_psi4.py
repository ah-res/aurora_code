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

"""Functions to prepare psi4 input and run calculations."""
from __future__ import absolute_import

import os
import re
import subprocess
import warnings


def create_geometry_string(geometry):
    """This function converts MolecularData geometry to psi4 geometry.

    Args:
        geometry: A list of tuples giving the coordinates of each atom.
            example is [('H', (0, 0, 0)), ('H', (0, 0, 0.7414))]. Distances in
            angstrom. Use atomic symbols to specify atoms.

    Returns:
        geo_string: A string giving the geometry for each atom on a line, e.g.:
            H 0. 0. 0.
            H 0. 0. 0.7414
    """
    geo_string = ''
    for item in geometry:
        atom = item[0]
        coordinates = item[1]
        line = '{} {} {} {}'.format(atom,
                                    coordinates[0],
                                    coordinates[1],
                                    coordinates[2])
        if len(geo_string) > 0:
            geo_string += '\n'
        geo_string += line
    return geo_string


def generate_psi4_input(molecule,
                        run_scf,
                        run_mp2,
                        run_cisd,
                        run_ccsd,
                        run_fci,
                        verbose,
                        tolerate_error,
                        memory,
                        template_file):
    """This function creates and saves a psi4 input file.

    Args:
        molecule: An instance of the MolecularData class.
        run_scf: Boolean to run SCF calculation.
        run_mp2: Boolean to run MP2 calculation.
        run_cisd: Boolean to run CISD calculation.
        run_ccsd: Boolean to run CCSD calculation.
        run_fci: Boolean to FCI calculation.
        verbose: Boolean whether to print calculation results to screen.
        tolerate_error: Whether to fail or merely warn when Psi4 fails.
        memory: Int giving amount of memory to allocate in MB.
        template_file(str): Specify the filename of a Psi4 template

    Returns:
        input_file: A string giving the name of the saved input file.
    """
    # Create Psi4 geometry string.
    geo_string = create_geometry_string(molecule.geometry)

    # Find the psi4_directory.
    psi4_directory = os.path.dirname(os.path.realpath(__file__))

    # Parse input template.
    if template_file is None:
        template_file = psi4_directory + '/_psi4_template'
    input_template = []
    with open(template_file, 'r') as stream:
        for line in stream:
            input_template += [line]

    # Populate contents of input file based on automatic parameters.
    input_content = [re.sub('&THIS_DIRECTORY',
                            psi4_directory, line)
                     for line in input_template]

    # Populate contents of input file based on MolecularData parameters.
    input_content = [re.sub('&geometry', str(molecule.geometry), line)
                     for line in input_content]
    input_content = [re.sub('&basis', molecule.basis, line)
                     for line in input_content]
    input_content = [re.sub('&charge', str(molecule.charge), line)
                     for line in input_content]
    input_content = [re.sub('&multiplicity', str(molecule.multiplicity), line)
                     for line in input_content]
    input_content = [re.sub('&description', str(molecule.description), line)
                     for line in input_content]
    input_content = [re.sub('&mol_filename', str(molecule.filename), line)
                     for line in input_content]
    input_content = [re.sub('&geo_string', geo_string, line)
                     for line in input_content]
    
    # define save path
    input_content = [re.sub('&path', str(molecule.path), line)
                     for line in input_content]

    # Populate contents of input file based on provided calculation parameters.
    input_content = [re.sub('&run_scf', str(run_scf), line)
                     for line in input_content]
    input_content = [re.sub('&run_mp2', str(run_mp2), line)
                     for line in input_content]
    input_content = [re.sub('&run_cisd', str(run_cisd), line)
                     for line in input_content]
    input_content = [re.sub('&run_ccsd', str(run_ccsd), line)
                     for line in input_content]
    input_content = [re.sub('&run_fci', str(run_fci), line)
                     for line in input_content]
    input_content = [re.sub('&tolerate_error', str(tolerate_error), line)
                     for line in input_content]
    input_content = [re.sub('&not_tolerate_error',
                            str(not tolerate_error), line)
                     for line in input_content]
    input_content = [re.sub('&verbose', str(verbose), line)
                     for line in input_content]
    input_content = [re.sub('&memory', str(memory), line)
                     for line in input_content]

    # Write input file and return handle.
    input_file = molecule.filename + '.inp'
    with open(input_file, 'w') as stream:
        stream.write(''.join(input_content))
    return input_file


def clean_up(molecule, delete_input=True, delete_output=False):
    input_file = molecule.filename + '.inp'
    output_file = molecule.filename + '.out'
    run_directory = os.getcwd()
    for local_file in os.listdir(run_directory):
        if local_file.endswith('.clean'):
            os.remove(run_directory + '/' + local_file)
    try:
        os.remove('timer.dat')
    except:
        pass
    if delete_input:
        os.remove(input_file)
    if delete_output:
        os.remove(output_file)


def run_psi4(
    molecule,
    run_scf=True,
    run_mp2=False,
    run_cisd=False,
    run_ccsd=False,
    run_ccsd_t=False,
    run_fci=False,
    verbose=False,
    tolerate_error=False,
    delete_input=True,
    delete_output=False,
    memory=8000,
    template_file=None,
    active_electrons=None,
    active_orbitals=None,
):
    """Run a Psi4 calculation using Python API with nph extraction.

    Args:
        molecule: An instance of the MolecularData class.
        run_scf: Boolean to run SCF calculation.
        run_mp2: Boolean to run MP2 calculation.
        run_cisd: Boolean to run CISD calculation.
        run_ccsd: Boolean to run CCSD calculation.
        run_ccsd_t: Boolean to run CCSD(T) calculation.
        run_fci: Boolean to run FCI calculation.
        verbose: Boolean whether to print calculation results.
        tolerate_error: Whether to warn or raise when Psi4 fails.
        delete_input: Unused, kept for API compatibility.
        delete_output: Unused, kept for API compatibility.
        memory: Amount of memory to allocate in MB.
        template_file: Unused, kept for API compatibility.
        active_electrons: Number of correlated electrons after freezing core orbitals.
        active_orbitals: Number of retained spatial orbitals.

    Returns:
        molecule: The updated MolecularData object.

    Raises:
        psi4 errors: An error from psi4.
    """
    import warnings

    import numpy as np
    import psi4
    from snqs_kpm.ops import general_basis_change

    # ------------------------------------------------------------------
    # Psi4 setup
    # ------------------------------------------------------------------
    psi4.set_memory(memory * 1024 * 1024)
    psi4.set_options({
        "basis": molecule.basis,
        "scf_type": "pk",
        "e_convergence": 1e-10,
        "d_convergence": 1e-6,
        "print": 1 if verbose else 0,
    })

    geo_string = create_geometry_string(molecule.geometry)
    mol = psi4.geometry(geo_string)
    mol.set_molecular_charge(molecule.charge)
    mol.set_multiplicity(molecule.multiplicity)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def merge_blocks(psi4_matrix):
        """Merge irrep blocks from a Psi4 Matrix into a dense NumPy array."""
        rowdim = psi4_matrix.rowdim()
        coldim = psi4_matrix.coldim()

        nrow = 0
        ncol = 0
        for h in range(rowdim.n()):
            nrow += rowdim[h]
            ncol += coldim[h]

        result = np.zeros((nrow, ncol))

        row_offset = 0
        col_offset = 0

        for h in range(rowdim.n()):
            r = rowdim[h]
            c = coldim[h]

            if r and c:
                block = np.asarray(psi4_matrix.nph[h])
                result[row_offset:row_offset + r,
                       col_offset:col_offset + c] = block

            row_offset += r
            col_offset += c

        return result

    def merge_blocks_vector(psi4_vector):
        """Convert a Psi4 Vector into a dense 1D NumPy array."""
        return np.asarray(
            psi4_vector.to_array(copy=True, dense=True)
        ).reshape(-1)

    def run_energy(method, attr_name, return_wfn=False, options=None):
        """Run a Psi4 energy calculation and store the result on molecule."""
        if options:
            psi4.set_options(options)

        try:
            if return_wfn:
                energy, wfn = psi4.energy(method, return_wfn=True)
                setattr(molecule, attr_name, energy)
                return energy, wfn

            energy = psi4.energy(method)
            setattr(molecule, attr_name, energy)
            return energy

        except Exception as e:
            print(f"Psi4 {method.upper()} calculation failed: {e}")
            if not tolerate_error:
                raise
            return None

    def extract_one_rdm(wfn, label):
        """Extract alpha + beta one-particle density matrix."""
        try:
            opdm_a = merge_blocks(wfn.get_opdm(0, 0, "A", True))
            opdm_b = merge_blocks(wfn.get_opdm(0, 0, "B", True))
            return opdm_a + opdm_b
        except Exception as e:
            warnings.warn(f"Could not extract {label} density matrices: {e}")
            return None

    # ------------------------------------------------------------------
    # SCF
    # ------------------------------------------------------------------
    if run_scf:
        result = run_energy("scf", "hf_energy", return_wfn=True)

        if result is None:
            return molecule

        scf_energy, wfn = result

        molecule.nuclear_repulsion = mol.nuclear_repulsion_energy()

        # Orbital information
        # MintsHelper returns AO-basis integrals.  Request the MO coefficients
        # in that same AO basis; concatenating symmetry blocks from ``Ca()``
        # does not preserve the AO row basis for molecules with symmetry.
        molecule.canonical_orbitals = np.asarray(
            wfn.Ca_subset("AO", "ALL")
        )
        molecule.n_orbitals = molecule.canonical_orbitals.shape[0]
        molecule.orbital_energies = merge_blocks_vector(wfn.epsilon_a())
        molecule.fock_matrix = merge_blocks(wfn.Fa())
        molecule.overlap_integrals = merge_blocks(wfn.S())

        # AO integrals
        mints = psi4.core.MintsHelper(wfn.basisset())

        one_body_ao = (
            np.asarray(mints.ao_kinetic()) +
            np.asarray(mints.ao_potential())
        )
        molecule.one_body_integrals = general_basis_change(
            one_body_ao, molecule.canonical_orbitals, (1, 0)
        )

        n = molecule.n_orbitals
        two_body_ao = np.asarray(mints.ao_eri()).reshape(n, n, n, n)
        two_body_ao = np.einsum('psqr', two_body_ao)
        molecule.two_body_integrals = general_basis_change(
            two_body_ao, molecule.canonical_orbitals, (1, 1, 0, 0)
        )

        dipole_ao = np.asarray([
            np.asarray(component) for component in mints.ao_dipole()
        ])
        molecule._dipole_integrals_mo = np.asarray([
            general_basis_change(component, molecule.canonical_orbitals, (1, 0))
            for component in dipole_ao
        ])

        if verbose:
            print(f"SCF energy: {scf_energy}")
            print(f"Number of orbitals: {molecule.n_orbitals}")
            print(f"One-body integrals shape: {molecule.one_body_integrals.shape}")
            print(f"Two-body integrals shape: {molecule.two_body_integrals.shape}")

    # ------------------------------------------------------------------
    # MP2
    # ------------------------------------------------------------------
    if run_mp2:
        mp2_energy = run_energy("mp2", "mp2_energy")
        if mp2_energy is None:
            return molecule
        if verbose:
            print(f"MP2 energy: {mp2_energy}")

    # ------------------------------------------------------------------
    # CISD
    # ------------------------------------------------------------------
    if run_cisd:
        result = run_energy(
            "cisd",
            "cisd_energy",
            return_wfn=True,
            options={"qc_module": "detci"},
        )
        if result is None:
            return molecule
        cisd_energy, cisd_wfn = result
        cisd_rdm = extract_one_rdm(cisd_wfn, "CISD")
        if cisd_rdm is not None:
            molecule.cisd_one_rdm = cisd_rdm
        if verbose:
            print(f"CISD energy: {cisd_energy}")

    # ------------------------------------------------------------------
    # CCSD
    # ------------------------------------------------------------------
    if run_ccsd:
        if active_electrons is not None and active_orbitals is not None:
            n_core = (molecule.n_electrons - active_electrons) // 2
            if active_orbitals != molecule.n_orbitals - n_core:
                raise NotImplementedError(
                    "Psi4 active CCSD references with truncated virtual orbitals "
                    "are not implemented."
                )
        ccsd_options = {"qc_module": "ccenergy"}
        if active_electrons is not None:
            ccsd_options["freeze_core"] = True
        ccsd_energy = run_energy(
            "ccsd",
            "ccsd_energy",
            options=ccsd_options,
        )
        if ccsd_energy is None:
            return molecule
        if verbose:
            print(f"CCSD energy: {ccsd_energy}")

    if run_ccsd_t:
        if active_electrons is not None and active_orbitals is not None:
            n_core = (molecule.n_electrons - active_electrons) // 2
            if active_orbitals != molecule.n_orbitals - n_core:
                raise NotImplementedError(
                    "Psi4 active CCSD(T) references with truncated virtual "
                    "orbitals are not implemented."
                )
        ccsd_t_options = {"qc_module": "ccenergy"}
        if active_electrons is not None:
            ccsd_t_options["freeze_core"] = True
        ccsd_t_energy = run_energy(
            "ccsd(t)",
            "_ccsd_t_energy",
            options=ccsd_t_options,
        )
        if ccsd_t_energy is None:
            return molecule
        if verbose:
            print(f"CCSD(T) energy: {ccsd_t_energy}")

    # ------------------------------------------------------------------
    # FCI
    # ------------------------------------------------------------------
    if run_fci and active_electrons is None:
        result = run_energy(
            "fci",
            "fci_energy",
            return_wfn=True,
            options={"qc_module": "detci"},
        )
        if result is None:
            return molecule
        fci_energy, fci_wfn = result
        fci_rdm = extract_one_rdm(fci_wfn, "FCI")
        if fci_rdm is not None:
            molecule.fci_one_rdm = fci_rdm
        if verbose:
            print(f"FCI energy: {fci_energy}")
    elif run_fci:
        # The matching active-space FCI reference is computed from the same
        # generated Hamiltonian in ``generate_mol_data``.
        molecule.fci_energy = None

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    try:
        molecule.save()
        if verbose:
            print(f"Saved molecule data to {molecule.path}/{molecule.filename}.hdf5")
    except Exception as e:
        warnings.warn(f"Could not save molecule data: {e}")

    return molecule
