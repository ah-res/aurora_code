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

"""
sNQS-KPM
"""
import os
import subprocess


def _visible_cuda_device_indices():
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not visible or visible == "-1":
        return None
    indices = []
    for device_id in visible.split(","):
        device_id = device_id.strip()
        if not device_id:
            continue
        try:
            indices.append(int(device_id))
        except ValueError:
            return None
    return indices


def _max_gpu_memory_gib():
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError, OSError):
        return None

    totals_mib = [
        int(line.strip())
        for line in result.stdout.splitlines()
        if line.strip().isdigit()
    ]
    visible_indices = _visible_cuda_device_indices()
    if visible_indices is not None:
        totals_mib = [
            totals_mib[index]
            for index in visible_indices
            if 0 <= index < len(totals_mib)
        ]
    if not totals_mib:
        return None
    return max(totals_mib) / 1024


def _xla_memory_fraction(max_gpu_memory_gib):
    # Keep a Torch/CuPy working margin while scaling the XLA cap to the card.
    reserved_gib = min(max_gpu_memory_gib * 0.5, 12.0)
    usable_fraction = (max_gpu_memory_gib - reserved_gib) / max_gpu_memory_gib
    return min(0.85, max(0.25, usable_fraction))


# Set before any package-level JAX imports so mixed Torch/JAX CUDA workflows size
# XLA's allocator from the detected GPU instead of assuming V100-era headroom.
_max_memory_gib = _max_gpu_memory_gib()
if _max_memory_gib is not None:
    os.environ.setdefault(
        "XLA_PYTHON_CLIENT_MEM_FRACTION",
        f"{_xla_memory_fraction(_max_memory_gib):.2f}",
    )
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

from snqs_kpm.filenames import (
    active_space_tag,
    basis_tag,
    molecule_basis_name,
    nqs_artifact_name,
    nqs_tagged_stem,
)

from snqs_kpm.chem import (
    atomic_numbers,
    STO3G,
    POPLE631G,
    POPLE6311G,
    CCPVDZ,
    basis_sets,
    load_basisset,
    run_pyscf,
    run_psi4,
    PyscfMolecularData,
    meanfield,
    one_particle,
    two_particle,
    MolecularData,
    active_space,
    dipole_moments,
    get_H2_chains,
    get_n_qubits_k_terms,
    geometry_from_pubchem,
    generate_mol_data,
    get_geometry,
    count_basis_spatial_orbitals,
    resolve_active_space_convention,
    spatial_orbitals_for_shell,
    MOLECULE_LIST,
    H2_CHAINS_LIST
)

from snqs_kpm.ops import (
    FermionOperator,
    BosonOperator,
    QuadOperator,
    QubitOperator,
    MajoranaOperator,
    SymbolicOperator,
    IsingOperator,
    PolynomialTensor, 
    PolynomialTensorError, 
    general_basis_change,
    DiagonalCoulombHamiltonian,
    InteractionOperator,
    InteractionOperatorError,
    get_tensors_from_integrals,
    get_active_space_integrals,
    InteractionRDM, 
    InteractionRDMError,
    QuadraticHamiltonian,
    QuadraticHamiltonianError,
    antisymmetric_canonical_form,
    DOCIHamiltonian,
    PauliStrings,
    PauliStringsBase,
    number_operator,
    s_plus_operator,
    s_minus_operator,
    sx_operator,
    sy_operator,
    sz_operator,
    s_squared_operator
)

from snqs_kpm.transforms import (
    jordan_wigner,
    get_fermion_operator
)

from snqs_kpm.nqs import (
    run,
    run_moments
)

from snqs_kpm.kpm import (
    FCI_AS,
    KPM_AS,
    get_spe
)

from snqs_kpm.mkct import (
    MKCT,
    MKCT_AS,
)

from snqs_kpm.utils import (
    count_qubits,
    up_index, 
    down_index, 
    up_then_down
)
