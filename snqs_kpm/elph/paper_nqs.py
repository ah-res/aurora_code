"""Paper-first electron-phonon NQS helpers.

This module follows the Holstein-style Hamiltonian used in
``literature/elph_nqs.pdf`` instead of the legacy molecular ELPH helper when the
two conventions differ.  The implementation targets small reference systems,
MKCT artifact export, and exact-``phi`` variational basis-state encoder
macroiterations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math
import os
import pickle

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch

from snqs_kpm.filenames import nqs_artifact_name


def spinless_electron_basis(n_sites, n_electrons=1):
    """Return spinless electron occupation bitstrings with fixed particle count."""
    n_sites = int(n_sites)
    n_electrons = int(n_electrons)
    if n_sites <= 0:
        raise ValueError("n_sites must be positive.")
    if not 0 <= n_electrons <= n_sites:
        raise ValueError("n_electrons must be between 0 and n_sites.")
    states = np.zeros((int(math.comb(n_sites, n_electrons)), n_sites), dtype=np.int8)
    for row, occupied in enumerate(combinations(range(n_sites), n_electrons)):
        states[row, list(occupied)] = 1
    return states


def phonon_basis(phonon_cutoffs):
    """Return all phonon Fock occupations in row-major product order."""
    cutoffs = tuple(int(value) for value in np.atleast_1d(phonon_cutoffs))
    if not cutoffs:
        raise ValueError("At least one phonon mode is required.")
    if any(value < 0 for value in cutoffs):
        raise ValueError("phonon cutoffs must be non-negative.")
    return np.asarray(list(product(*[range(cutoff + 1) for cutoff in cutoffs])), dtype=np.int16)


@dataclass(frozen=True)
class ProductElectronPhononBasis:
    """Product basis metadata for electron and phonon states."""

    electron_states: np.ndarray
    phonon_states: np.ndarray

    @property
    def n_electron_states(self):
        return int(self.electron_states.shape[0])

    @property
    def n_phonon_states(self):
        return int(self.phonon_states.shape[0])

    @property
    def size(self):
        return self.n_electron_states * self.n_phonon_states

    def flat_index(self, electron_index, phonon_index):
        return int(electron_index) * self.n_phonon_states + int(phonon_index)

    def product_states(self):
        electron = np.repeat(self.electron_states, self.n_phonon_states, axis=0)
        phonon = np.tile(self.phonon_states, (self.n_electron_states, 1))
        return np.concatenate([electron, phonon], axis=1)


def phonon_displacement(cutoff):
    """Return the truncated ``b† + b`` matrix for one phonon mode."""
    cutoff = int(cutoff)
    if cutoff < 0:
        raise ValueError("phonon cutoff must be non-negative.")
    dimension = cutoff + 1
    values = np.sqrt(np.arange(1, dimension, dtype=float))
    return sp.diags(
        [values, values],
        offsets=[1, -1],
        shape=(dimension, dimension),
        dtype=np.complex128,
        format="csr",
    )


def phonon_number(cutoff):
    """Return the truncated ``b† b`` matrix for one phonon mode."""
    cutoff = int(cutoff)
    if cutoff < 0:
        raise ValueError("phonon cutoff must be non-negative.")
    return sp.diags(
        np.arange(cutoff + 1, dtype=float),
        dtype=np.complex128,
        format="csr",
    )


def _mode_operator(local_operator, mode_index, dimensions):
    result = None
    for index, dimension in enumerate(dimensions):
        factor = (
            sp.csr_matrix(local_operator, dtype=np.complex128)
            if index == mode_index
            else sp.identity(dimension, dtype=np.complex128, format="csr")
        )
        result = factor if result is None else sp.kron(result, factor, format="csr")
    return result


def _orthonormalize_columns(matrix):
    """Return a real matrix with orthonormal columns."""
    matrix = np.asarray(matrix)
    if np.iscomplexobj(matrix):
        max_imaginary = np.max(np.abs(matrix.imag), initial=0.0)
        if max_imaginary > 1e-10:
            raise ValueError(
                "real variational encoders received non-negligible imaginary "
                f"components ({max_imaginary:.3e})."
            )
        matrix = matrix.real
    matrix = np.asarray(matrix, dtype=float)
    if matrix.ndim != 2:
        raise ValueError("encoder matrix must be two-dimensional.")
    if matrix.shape[0] < matrix.shape[1]:
        raise ValueError("encoder cannot have more columns than rows.")
    q, r = np.linalg.qr(matrix)
    signs = np.sign(np.diag(r))
    signs[signs == 0] = 1.0
    return q[:, :matrix.shape[1]] * signs[:matrix.shape[1]]


def _identity_encoder(full_levels, encoded_levels):
    """Return the paper's ``C[m,n] = delta[m,n]`` initialization."""
    full_levels = int(full_levels)
    encoded_levels = int(encoded_levels)
    if full_levels <= 0 or encoded_levels <= 0:
        raise ValueError("phonon level counts must be positive.")
    if encoded_levels > full_levels:
        raise ValueError("encoded levels cannot exceed full phonon levels.")
    encoder = np.zeros((full_levels, encoded_levels), dtype=float)
    encoder[:encoded_levels, :encoded_levels] = np.eye(encoded_levels)
    return encoder


def encoder_orthonormality_error(encoder):
    """Return ``||C.T C - I||`` for one encoder matrix."""
    encoder = np.asarray(encoder, dtype=float)
    overlap = encoder.T @ encoder
    return float(np.linalg.norm(overlap - np.eye(overlap.shape[0])))


def build_paper_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    phonon_cutoffs,
):
    """Build ``H_el + Σω b†b + Σ gω n(b†+b)`` in the product basis.

    ``couplings`` are the dimensionless ``g`` values from the Holstein form in
    the paper.  The displacement coupling coefficient is therefore ``g * omega``.
    """
    electronic_hamiltonian = sp.csr_matrix(electronic_hamiltonian, dtype=np.complex128)
    if electronic_hamiltonian.shape[0] != electronic_hamiltonian.shape[1]:
        raise ValueError("electronic_hamiltonian must be square.")
    electron_states = np.asarray(electron_states, dtype=np.int8)
    if electron_states.ndim != 2:
        raise ValueError("electron_states must be a 2D array.")
    if electron_states.shape[0] != electronic_hamiltonian.shape[0]:
        raise ValueError("electron_states must match the electronic Hamiltonian.")

    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if np.any(frequencies <= 0):
        raise ValueError("phonon_frequencies must be positive.")
    if couplings.shape != (electron_states.shape[1], frequencies.size):
        raise ValueError("couplings must have shape (n_sites, n_modes).")

    cutoffs = tuple(int(value) for value in np.atleast_1d(phonon_cutoffs))
    if len(cutoffs) != frequencies.size:
        raise ValueError("phonon_cutoffs must include one cutoff per mode.")
    dimensions = tuple(cutoff + 1 for cutoff in cutoffs)
    phonon_dimension = int(np.prod(dimensions, dtype=np.int64))
    phonon_identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    electron_identity = sp.identity(
        electronic_hamiltonian.shape[0], dtype=np.complex128, format="csr"
    )

    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    for mode_index, (omega, cutoff) in enumerate(zip(frequencies, cutoffs)):
        number = _mode_operator(phonon_number(cutoff), mode_index, dimensions)
        displacement = _mode_operator(phonon_displacement(cutoff), mode_index, dimensions)
        hamiltonian += omega * sp.kron(electron_identity, number, format="csr")
        for site in range(electron_states.shape[1]):
            occupation = sp.diags(
                electron_states[:, site].astype(float),
                dtype=np.complex128,
                format="csr",
            )
            coefficient = couplings[site, mode_index] * omega
            if coefficient != 0:
                hamiltonian += coefficient * sp.kron(
                    occupation, displacement, format="csr"
                )
    return hamiltonian.tocsr()


def build_spinless_holstein_electronic_hamiltonian(
    n_sites,
    n_electrons=1,
    hopping=1.0,
    periodic=True,
):
    """Build the spinless nearest-neighbor electronic hopping Hamiltonian."""
    electron_states = spinless_electron_basis(n_sites, n_electrons=n_electrons)
    index_by_state = {tuple(state.tolist()): idx for idx, state in enumerate(electron_states)}
    electronic = sp.dok_matrix((len(electron_states), len(electron_states)), dtype=np.complex128)
    for row, state in enumerate(electron_states):
        max_site = n_sites if periodic else n_sites - 1
        for site in range(max_site):
            neighbour = (site + 1) % n_sites
            if state[site] and not state[neighbour]:
                new_state = state.copy()
                new_state[site] = 0
                new_state[neighbour] = 1
                col = index_by_state[tuple(new_state.tolist())]
                electronic[row, col] += -float(hopping)
                electronic[col, row] += -float(hopping)
    return electronic.tocsr(), electron_states


def build_spinless_holstein_hamiltonian(
    n_sites,
    phonon_cutoff,
    n_electrons=1,
    hopping=1.0,
    omega=1.0,
    coupling=1.0,
    periodic=True,
):
    """Build the paper's spinless Holstein model in an explicit Fock basis."""
    electronic, electron_states = build_spinless_holstein_electronic_hamiltonian(
        n_sites,
        n_electrons=n_electrons,
        hopping=hopping,
        periodic=periodic,
    )
    phonon_cutoffs = [int(phonon_cutoff)] * int(n_sites)
    couplings = np.eye(int(n_sites)) * float(coupling)
    frequencies = np.full(int(n_sites), float(omega))
    hamiltonian = build_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        phonon_cutoffs,
    )
    basis = ProductElectronPhononBasis(electron_states, phonon_basis(phonon_cutoffs))
    return hamiltonian, basis


def _encoded_local_operator(local_operator, encoder):
    """Encode a local phonon operator as ``C.T @ op @ C``."""
    operator = sp.csr_matrix(local_operator, dtype=np.complex128).toarray()
    encoder = np.asarray(encoder, dtype=float)
    encoded = encoder.T @ operator @ encoder
    return sp.csr_matrix(encoded, dtype=np.complex128)


def build_encoded_paper_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    encoders,
):
    """Build the paper Hamiltonian in the variationally encoded phonon basis."""
    full_levels = [np.asarray(encoder).shape[0] for encoder in encoders]
    encoded_dimensions = tuple(np.asarray(encoder).shape[1] for encoder in encoders)
    encoded_cutoffs = tuple(dimension - 1 for dimension in encoded_dimensions)
    electronic_hamiltonian = sp.csr_matrix(electronic_hamiltonian, dtype=np.complex128)
    electron_states = np.asarray(electron_states, dtype=np.int8)
    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if len(encoders) != frequencies.size:
        raise ValueError("encoders must include one matrix per phonon mode.")
    if couplings.shape != (electron_states.shape[1], frequencies.size):
        raise ValueError("couplings must have shape (n_sites, n_modes).")

    phonon_dimension = int(np.prod(encoded_dimensions, dtype=np.int64))
    phonon_identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    electron_identity = sp.identity(
        electronic_hamiltonian.shape[0], dtype=np.complex128, format="csr"
    )
    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    for mode_index, (omega, encoder, full_level) in enumerate(
        zip(frequencies, encoders, full_levels)
    ):
        encoder = _orthonormalize_columns(encoder)
        number = _mode_operator(
            _encoded_local_operator(phonon_number(full_level - 1), encoder),
            mode_index,
            encoded_dimensions,
        )
        displacement = _mode_operator(
            _encoded_local_operator(phonon_displacement(full_level - 1), encoder),
            mode_index,
            encoded_dimensions,
        )
        hamiltonian += omega * sp.kron(electron_identity, number, format="csr")
        for site in range(electron_states.shape[1]):
            occupation = sp.diags(
                electron_states[:, site].astype(float),
                dtype=np.complex128,
                format="csr",
            )
            coefficient = couplings[site, mode_index] * omega
            if coefficient != 0:
                hamiltonian += coefficient * sp.kron(
                    occupation, displacement, format="csr"
                )
    basis = ProductElectronPhononBasis(
        electron_states,
        phonon_basis(encoded_cutoffs),
    )
    return hamiltonian.tocsr(), basis


def build_half_encoded_paper_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    encoders,
    target_mode,
):
    """Build Eq. 9 ``H_tilde[l]`` with only ``target_mode`` left unencoded."""
    target_mode = int(target_mode)
    full_levels = [np.asarray(encoder).shape[0] for encoder in encoders]
    encoded_dimensions = [np.asarray(encoder).shape[1] for encoder in encoders]
    if not 0 <= target_mode < len(encoders):
        raise ValueError("target_mode is out of range.")
    dimensions = tuple(
        full_levels[index] if index == target_mode else encoded_dimensions[index]
        for index in range(len(encoders))
    )
    cutoffs = tuple(dimension - 1 for dimension in dimensions)
    electronic_hamiltonian = sp.csr_matrix(electronic_hamiltonian, dtype=np.complex128)
    electron_states = np.asarray(electron_states, dtype=np.int8)
    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if len(encoders) != frequencies.size:
        raise ValueError("encoders must include one matrix per phonon mode.")
    if couplings.shape != (electron_states.shape[1], frequencies.size):
        raise ValueError("couplings must have shape (n_sites, n_modes).")

    phonon_dimension = int(np.prod(dimensions, dtype=np.int64))
    phonon_identity = sp.identity(phonon_dimension, dtype=np.complex128, format="csr")
    electron_identity = sp.identity(
        electronic_hamiltonian.shape[0], dtype=np.complex128, format="csr"
    )
    hamiltonian = sp.kron(electronic_hamiltonian, phonon_identity, format="csr")
    for mode_index, (omega, encoder, full_level) in enumerate(
        zip(frequencies, encoders, full_levels)
    ):
        if mode_index == target_mode:
            number_local = phonon_number(full_level - 1)
            displacement_local = phonon_displacement(full_level - 1)
        else:
            encoder = _orthonormalize_columns(encoder)
            number_local = _encoded_local_operator(
                phonon_number(full_level - 1), encoder
            )
            displacement_local = _encoded_local_operator(
                phonon_displacement(full_level - 1), encoder
            )
        number = _mode_operator(number_local, mode_index, dimensions)
        displacement = _mode_operator(displacement_local, mode_index, dimensions)
        hamiltonian += omega * sp.kron(electron_identity, number, format="csr")
        for site in range(electron_states.shape[1]):
            occupation = sp.diags(
                electron_states[:, site].astype(float),
                dtype=np.complex128,
                format="csr",
            )
            coefficient = couplings[site, mode_index] * omega
            if coefficient != 0:
                hamiltonian += coefficient * sp.kron(
                    occupation, displacement, format="csr"
                )
    basis = ProductElectronPhononBasis(electron_states, phonon_basis(cutoffs))
    return hamiltonian.tocsr(), basis


def _lift_target_mode_state(encoded_state, n_electron_states, encoders, mode_index):
    """Lift only one encoded phonon mode into the half-encoded Eq. 9 basis."""
    encoded_state = np.asarray(encoded_state, dtype=np.complex128)
    encoded_dimensions = tuple(np.asarray(encoder).shape[1] for encoder in encoders)
    tensor = encoded_state.reshape((int(n_electron_states), *encoded_dimensions))
    axis = 1 + int(mode_index)
    tensor = np.tensordot(
        np.asarray(encoders[mode_index], dtype=float), tensor, axes=(1, axis)
    )
    tensor = np.moveaxis(tensor, 0, axis)
    return tensor


def _eq13_residual_matrix(
    encoded_state,
    n_electron_states,
    encoders,
    mode_index,
    half_encoded_hamiltonian,
):
    """Return the real Eq. 13 residual matrix for one encoder."""
    mode_index = int(mode_index)
    encoder = np.asarray(encoders[mode_index], dtype=float)
    full_levels, encoded_levels = encoder.shape
    half_state = _lift_target_mode_state(
        encoded_state, n_electron_states, encoders, mode_index
    )
    half_shape = half_state.shape
    response = (half_encoded_hamiltonian @ half_state.reshape(-1)).reshape(half_shape)
    bra_tensor = np.asarray(encoded_state, dtype=np.complex128).reshape(
        (int(n_electron_states), *tuple(np.asarray(c).shape[1] for c in encoders))
    )
    mode_axis = 1 + mode_index
    response_by_m = np.moveaxis(response, mode_axis, 0).reshape(full_levels, -1)
    bra_by_n = np.moveaxis(bra_tensor, mode_axis, 0).reshape(encoded_levels, -1)
    gradient = response_by_m @ bra_by_n.conj().T
    projector = encoder @ encoder.T
    # Eq. 13 projects the half-encoded response with (I - P[l]); QR later
    # restores the Eq. 3 orthonormality constraint for finite-precision roots.
    residual = gradient - projector @ gradient
    max_imaginary = np.max(np.abs(residual.imag), initial=0.0)
    if max_imaginary > 1e-9:
        raise ValueError(
            "real variational encoder Eq. 13 residual received non-negligible "
            f"imaginary components ({max_imaginary:.3e})."
        )
    return residual.real


def _dfsane_update_encoder(
    encoded_state,
    n_electron_states,
    encoders,
    mode_index,
    half_encoded_hamiltonian,
    energy_for_encoder,
    random_seed,
    maxfev=200,
):
    """Solve the paper's Eq. 13 for one encoder with DF-SANE."""
    from scipy.optimize import root

    mode_index = int(mode_index)
    current = np.asarray(encoders[mode_index], dtype=float)
    shape = current.shape
    rng = np.random.default_rng(int(random_seed))
    guesses = [
        current,
        _identity_encoder(shape[0], shape[1]),
        _orthonormalize_columns(current + 0.05 * rng.standard_normal(shape)),
    ]

    def residual(flat_encoder):
        trial_encoders = list(encoders)
        trial_encoders[mode_index] = np.asarray(flat_encoder, dtype=float).reshape(shape)
        return _eq13_residual_matrix(
            encoded_state,
            n_electron_states,
            trial_encoders,
            mode_index,
            half_encoded_hamiltonian,
        ).ravel()

    best_encoder = _orthonormalize_columns(current)
    best_energy = float(energy_for_encoder(best_encoder))
    best_residual = float(np.linalg.norm(residual(best_encoder.ravel())))
    start_residual = best_residual
    for guess in guesses:
        guess = _orthonormalize_columns(guess)
        result = root(
            residual,
            guess.ravel(),
            method="df-sane",
            options={"maxfev": int(maxfev), "fatol": 1e-8},
        )
        candidate = result.x.reshape(shape) if result.success else guess
        candidate = _orthonormalize_columns(candidate)
        candidate_energy = float(energy_for_encoder(candidate))
        candidate_residual = float(np.linalg.norm(residual(candidate.ravel())))
        if candidate_energy < best_energy:
            best_encoder = candidate
            best_energy = candidate_energy
            best_residual = candidate_residual
    return best_encoder, {
        "eq13_residual_before": start_residual,
        "eq13_residual_after": best_residual,
        "candidate_energy": best_energy,
    }


def _electron_position_dipole_for_basis(basis):
    """Use site index as a simple electronic dipole in the product basis."""
    positions = np.arange(basis.electron_states.shape[1], dtype=float)
    values = basis.electron_states @ positions
    electronic = sp.diags(values, dtype=np.complex128, format="csr")
    phonon_identity = sp.identity(
        basis.n_phonon_states, dtype=np.complex128, format="csr"
    )
    return sp.kron(electronic, phonon_identity, format="csr")


def run_variational_encoder_macroiterations(
    n_sites,
    full_phonon_levels,
    encoded_phonon_levels,
    n_electrons=1,
    hopping=1.0,
    omega=1.0,
    coupling=1.0,
    periodic=True,
    macroiterations=5,
    energy_tol=1e-10,
    c_tol=1e-8,
    dfsane_maxfev=200,
):
    """Run exact-``phi`` variational basis encoder macroiterations."""
    n_sites = int(n_sites)
    full_phonon_levels = int(full_phonon_levels)
    encoded_phonon_levels = int(encoded_phonon_levels)
    if encoded_phonon_levels > full_phonon_levels:
        raise ValueError("encoded_phonon_levels cannot exceed full_phonon_levels.")

    electronic, electron_states = build_spinless_holstein_electronic_hamiltonian(
        n_sites,
        n_electrons=n_electrons,
        hopping=hopping,
        periodic=periodic,
    )
    full_cutoffs = [full_phonon_levels - 1] * n_sites
    frequencies = np.full(n_sites, float(omega))
    couplings = np.eye(n_sites) * float(coupling)
    full_hamiltonian = build_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        full_cutoffs,
    )
    encoders = [
        _identity_encoder(full_phonon_levels, encoded_phonon_levels)
        for _ in range(n_sites)
    ]
    history = []
    previous_energy = None
    converged = False

    for macro_index in range(int(macroiterations)):
        encoded_hamiltonian, encoded_basis = build_encoded_paper_elph_hamiltonian(
            electronic,
            electron_states,
            couplings,
            frequencies,
            encoders,
        )
        energy, encoded_state = exact_ground_state(encoded_hamiltonian)
        new_encoders = []
        c_change = 0.0
        residual_before = 0.0
        residual_after = 0.0
        for mode_index in range(n_sites):
            half_encoded_hamiltonian, _ = build_half_encoded_paper_elph_hamiltonian(
                electronic,
                electron_states,
                couplings,
                frequencies,
                encoders,
                mode_index,
            )

            def energy_for_encoder(candidate, mode_index=mode_index):
                trial_encoders = list(encoders)
                trial_encoders[mode_index] = candidate
                trial_hamiltonian, _ = build_encoded_paper_elph_hamiltonian(
                    electronic,
                    electron_states,
                    couplings,
                    frequencies,
                    trial_encoders,
                )
                trial_energy, _ = exact_ground_state(trial_hamiltonian)
                return trial_energy

            updated, update_info = _dfsane_update_encoder(
                encoded_state,
                encoded_basis.n_electron_states,
                encoders,
                mode_index,
                half_encoded_hamiltonian,
                energy_for_encoder,
                random_seed=7919 * (macro_index + 1) + mode_index,
                maxfev=dfsane_maxfev,
            )
            c_change = max(c_change, float(np.linalg.norm(updated - encoders[mode_index])))
            residual_before = max(
                residual_before, float(update_info["eq13_residual_before"])
            )
            residual_after = max(
                residual_after, float(update_info["eq13_residual_after"])
            )
            new_encoders.append(updated)

        orthonormality_error = max(
            encoder_orthonormality_error(encoder) for encoder in new_encoders
        )
        energy_change = np.inf if previous_energy is None else abs(energy - previous_energy)
        history.append({
            "macroiteration": int(macro_index),
            "energy": float(energy),
            "energy_change": float(energy_change),
            "c_change": float(c_change),
            "orthonormality_error": float(orthonormality_error),
            "eq13_residual_before": float(residual_before),
            "eq13_residual_after": float(residual_after),
        })
        encoders = new_encoders
        if previous_energy is not None and energy_change < energy_tol and c_change < c_tol:
            converged = True
            break
        previous_energy = energy

    encoded_hamiltonian, encoded_basis = build_encoded_paper_elph_hamiltonian(
        electronic,
        electron_states,
        couplings,
        frequencies,
        encoders,
    )
    final_energy, encoded_state = exact_ground_state(encoded_hamiltonian)
    dipole = _electron_position_dipole_for_basis(encoded_basis)
    return {
        "hamiltonian": encoded_hamiltonian,
        "dipoles": [dipole],
        "psi0": encoded_state,
        "energy": float(final_energy),
        "basis": encoded_basis,
        "encoders": encoders,
        "history": history,
        "converged": bool(converged),
        "full_hamiltonian": full_hamiltonian,
    }


class FullProductNQS(torch.nn.Module):
    """A compact reference NQS over the full product basis.

    This is intentionally simple: it provides a trainable complex amplitude for
    every product-basis state, making it suitable for small correctness tests and
    artifact export before the autoregressive mixed-radix model is introduced.
    """

    def __init__(self, dimension, seed=0):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.logits = torch.nn.Parameter(1e-3 * torch.randn(int(dimension), generator=generator))
        self.phases = torch.nn.Parameter(1e-3 * torch.randn(int(dimension), generator=generator))

    def psi(self):
        probabilities = torch.softmax(self.logits, dim=0)
        amplitudes = torch.sqrt(probabilities)
        return torch.complex(amplitudes * torch.cos(self.phases), amplitudes * torch.sin(self.phases))


def train_full_product_nqs(hamiltonian, n_epochs=500, lr=0.05, seed=0):
    """Train the reference full-product NQS by exact expectation minimization."""
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    dense_h = torch.as_tensor(hamiltonian.toarray(), dtype=torch.complex128)
    model = FullProductNQS(hamiltonian.shape[0], seed=seed).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    history = []
    for _ in range(int(n_epochs)):
        optimizer.zero_grad()
        psi = model.psi()
        energy = torch.real(torch.vdot(psi, dense_h @ psi))
        energy.backward()
        optimizer.step()
        history.append(float(energy.detach().cpu()))
    psi = model.psi().detach().cpu().numpy().astype(np.complex128)
    energy = float(np.real(np.vdot(psi, hamiltonian @ psi)))
    return model, psi, energy, history


def exact_ground_state(hamiltonian):
    """Return the lowest eigenpair for a small or sparse Hamiltonian."""
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    if hamiltonian.shape[0] <= 64:
        values, vectors = np.linalg.eigh(hamiltonian.toarray())
        return float(values[0]), vectors[:, 0].astype(np.complex128)
    values, vectors = spla.eigsh(hamiltonian, k=1, which="SA")
    return float(values[0]), vectors[:, 0].astype(np.complex128)


def export_paper_elph_nqs_artifacts(
    data_name,
    hamiltonian,
    dipoles,
    path_root="./molecules",
    psi0=None,
    energy=None,
    train_epochs=0,
    lr=0.05,
    seed=0,
):
    """Export MKCT-compatible NQS artifacts for a paper-style elph Hamiltonian."""
    dataset_dir = os.path.join(path_root, str(data_name))
    if not os.path.isdir(dataset_dir):
        os.makedirs(dataset_dir)
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    dipoles = [sp.csr_matrix(dipole, dtype=np.complex128) for dipole in dipoles]
    if psi0 is None:
        if int(train_epochs) > 0:
            _, psi0, energy, _ = train_full_product_nqs(
                hamiltonian, n_epochs=train_epochs, lr=lr, seed=seed
            )
        else:
            energy, psi0 = exact_ground_state(hamiltonian)
    else:
        psi0 = np.asarray(psi0, dtype=np.complex128).reshape(-1)
        norm = np.linalg.norm(psi0)
        if norm == 0:
            raise ValueError("psi0 must not be zero.")
        psi0 = psi0 / norm
        if energy is None:
            energy = float(np.real(np.vdot(psi0, hamiltonian @ psi0)))

    if psi0.size != hamiltonian.shape[0]:
        raise ValueError("psi0 dimension does not match Hamiltonian.")
    if any(dipole.shape != hamiltonian.shape for dipole in dipoles):
        raise ValueError("dipole dimensions must match Hamiltonian.")

    with open(os.path.join(dataset_dir, nqs_artifact_name(data_name, "ham_sp.pkl")), "wb") as handle:
        pickle.dump(hamiltonian, handle)
    with open(os.path.join(dataset_dir, nqs_artifact_name(data_name, "dip_sp_XYZ.pkl")), "wb") as handle:
        pickle.dump(dipoles, handle)
    np.save(os.path.join(dataset_dir, nqs_artifact_name(data_name, "psi0.npy")), psi0)
    np.save(
        os.path.join(dataset_dir, nqs_artifact_name(data_name, "e_gs_HSC_NOM.npy")),
        np.asarray([energy, np.nan, 0], dtype=np.complex128),
    )
    return {
        "data_name": str(data_name),
        "energy": float(np.real(energy)),
        "dimension": int(hamiltonian.shape[0]),
    }
