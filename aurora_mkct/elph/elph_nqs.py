"""Electron-phonon NQS helpers.

This module implements the Holstein-style electron-phonon model used by the
variational encoder workflow instead of the legacy molecular ELPH helper when
the two conventions differ.  The implementation targets small reference systems,
MKCT artifact export, and exact-``phi`` variational basis-state encoder
macroiterations.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
import math
import os
import pickle
import time
import warnings

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import torch
import torch.nn.functional as F

from aurora_mkct.filenames import elph_nqs_artifact_name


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


def lift_electronic_state_to_elph(electronic_state, basis):
    """Lift ``psi_e(x)`` to ``psi_ep(x,m)`` with phonons in the vacuum."""
    if not isinstance(basis, ProductElectronPhononBasis):
        raise TypeError("basis must be a ProductElectronPhononBasis.")
    electronic_state = np.asarray(electronic_state, dtype=np.complex128).reshape(-1)
    if electronic_state.size != basis.n_electron_states:
        raise ValueError("electronic_state dimension does not match the basis.")
    norm = np.linalg.norm(electronic_state)
    if norm == 0:
        raise ValueError("electronic_state must not be zero.")
    electronic_state = electronic_state / norm
    vacuum_matches = np.flatnonzero(np.all(basis.phonon_states == 0, axis=1))
    if vacuum_matches.size != 1:
        raise ValueError("phonon basis must contain exactly one vacuum state.")
    lifted = np.zeros(basis.size, dtype=np.complex128)
    vacuum_index = int(vacuum_matches[0])
    for electron_index, amplitude in enumerate(electronic_state):
        lifted[basis.flat_index(electron_index, vacuum_index)] = amplitude
    return lifted


@dataclass(frozen=True)
class MixedRadixVariable:
    """One categorical variable in a combined electron-phonon sequence."""

    kind: str
    radix: int
    name: str = ""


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
    """Return the variational encoder's ``C[m,n] = delta[m,n]`` initialization."""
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


def build_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    phonon_cutoffs,
):
    """Build ``H_el + Σω b†b + Σ gω n(b†+b)`` in the product basis.

    ``couplings`` are dimensionless Holstein ``g`` values.  The displacement
    coupling coefficient is therefore ``g * omega``.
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
    """Build a spinless Holstein model in an explicit Fock basis."""
    electronic, electron_states = build_spinless_holstein_electronic_hamiltonian(
        n_sites,
        n_electrons=n_electrons,
        hopping=hopping,
        periodic=periodic,
    )
    phonon_cutoffs = [int(phonon_cutoff)] * int(n_sites)
    couplings = np.eye(int(n_sites)) * float(coupling)
    frequencies = np.full(int(n_sites), float(omega))
    hamiltonian = build_elph_hamiltonian(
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


def build_encoded_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    encoders,
):
    """Build the Hamiltonian in the variationally encoded phonon basis."""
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


def build_half_encoded_elph_hamiltonian(
    electronic_hamiltonian,
    electron_states,
    couplings,
    phonon_frequencies,
    encoders,
    target_mode,
):
    """Build ``H_tilde[l]`` with only ``target_mode`` left unencoded."""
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
    """Lift one encoded phonon mode into the half-encoded basis."""
    encoded_state = np.asarray(encoded_state, dtype=np.complex128)
    encoded_dimensions = tuple(np.asarray(encoder).shape[1] for encoder in encoders)
    tensor = encoded_state.reshape((int(n_electron_states), *encoded_dimensions))
    axis = 1 + int(mode_index)
    tensor = np.tensordot(
        np.asarray(encoders[mode_index], dtype=float), tensor, axes=(1, axis)
    )
    tensor = np.moveaxis(tensor, 0, axis)
    return tensor


def _encoder_stationarity_residual_matrix(
    encoded_state,
    n_electron_states,
    encoders,
    mode_index,
    half_encoded_hamiltonian,
):
    """Return the real stationarity residual matrix for one encoder."""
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
    # Project the half-encoded response with (I - P[l]); QR later restores the
    # encoder orthonormality constraint after finite-precision root finding.
    residual = gradient - projector @ gradient
    max_imaginary = np.max(np.abs(residual.imag), initial=0.0)
    residual_scale = max(float(np.max(np.abs(residual.real), initial=0.0)), 1.0)
    if max_imaginary > max(1e-4, 1e-4 * residual_scale):
        raise ValueError(
            "real variational encoder residual received non-negligible "
            f"imaginary components ({max_imaginary:.3e})."
        )
    if max_imaginary > 1e-9:
        warnings.warn(
            "Discarding small imaginary numerical noise in real variational "
            f"encoder residual ({max_imaginary:.3e}).",
            RuntimeWarning,
            stacklevel=2,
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
    """Solve the variational encoder stationarity condition with DF-SANE."""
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
        return _encoder_stationarity_residual_matrix(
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
        "encoder_residual_before": start_residual,
        "encoder_residual_after": best_residual,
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
    full_hamiltonian = build_elph_hamiltonian(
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
        encoded_hamiltonian, encoded_basis = build_encoded_elph_hamiltonian(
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
            half_encoded_hamiltonian, _ = build_half_encoded_elph_hamiltonian(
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
                trial_hamiltonian, _ = build_encoded_elph_hamiltonian(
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
                residual_before, float(update_info["encoder_residual_before"])
            )
            residual_after = max(
                residual_after, float(update_info["encoder_residual_after"])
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
            "encoder_residual_before": float(residual_before),
            "encoder_residual_after": float(residual_after),
        })
        encoders = new_encoders
        if previous_energy is not None and energy_change < energy_tol and c_change < c_tol:
            converged = True
            break
        previous_energy = energy

    encoded_hamiltonian, encoded_basis = build_encoded_elph_hamiltonian(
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


def mixed_radix_specs_for_basis(basis):
    """Return mixed-radix variable specs for a product electron-phonon basis."""
    if not isinstance(basis, ProductElectronPhononBasis):
        raise TypeError("basis must be a ProductElectronPhononBasis.")
    specs = [
        MixedRadixVariable("electron_site", 2, f"e{site}")
        for site in range(basis.electron_states.shape[1])
    ]
    for mode in range(basis.phonon_states.shape[1]):
        radix = int(basis.phonon_states[:, mode].max()) + 1
        specs.append(MixedRadixVariable("phonon", radix, f"ph{mode}"))
    return specs


def mixed_radix_state_table(basis):
    """Return product-basis states as mixed-radix integer labels."""
    if not isinstance(basis, ProductElectronPhononBasis):
        raise TypeError("basis must be a ProductElectronPhononBasis.")
    return basis.product_states().astype(np.int64, copy=False)


def _qubit_width_for_levels(n_levels):
    """Return binary bits needed to represent retained phonon levels."""
    n_levels = int(n_levels)
    if n_levels < 1:
        raise ValueError("phonon levels must be positive.")
    return 0 if n_levels == 1 else int(math.ceil(math.log2(n_levels)))


def qubit_phonon_specs_for_basis(basis):
    """Return binary variable specs with phonon levels encoded as qubits."""
    if not isinstance(basis, ProductElectronPhononBasis):
        raise TypeError("basis must be a ProductElectronPhononBasis.")
    phonon_states = np.asarray(basis.phonon_states, dtype=np.int64)
    if np.any(phonon_states < 0):
        raise ValueError("phonon states must be non-negative.")
    specs = [
        MixedRadixVariable("electron_site", 2, f"e{site}")
        for site in range(basis.electron_states.shape[1])
    ]
    for mode in range(phonon_states.shape[1]):
        n_levels = int(np.max(phonon_states[:, mode], initial=0)) + 1
        width = _qubit_width_for_levels(n_levels)
        if width and 2 ** width != n_levels:
            warnings.warn(
                "Qubit phonon encoding has unused bitstrings for "
                f"mode {mode}: {n_levels} levels use {width} qubits.",
                UserWarning,
                stacklevel=2,
            )
        specs.extend(
            MixedRadixVariable("phonon_qubit", 2, f"ph{mode}_q{bit}")
            for bit in range(width)
        )
    return specs


def qubit_phonon_state_table(basis):
    """Return product-basis labels with each phonon level expanded to bits."""
    if not isinstance(basis, ProductElectronPhononBasis):
        raise TypeError("basis must be a ProductElectronPhononBasis.")
    electron = np.repeat(
        np.asarray(basis.electron_states, dtype=np.int64),
        basis.n_phonon_states,
        axis=0,
    )
    phonon_states = np.tile(
        np.asarray(basis.phonon_states, dtype=np.int64),
        (basis.n_electron_states, 1),
    )
    if np.any(phonon_states < 0):
        raise ValueError("phonon states must be non-negative.")
    bit_columns = []
    for mode in range(phonon_states.shape[1]):
        values = phonon_states[:, mode]
        n_levels = int(np.max(np.asarray(basis.phonon_states)[:, mode], initial=0)) + 1
        width = _qubit_width_for_levels(n_levels)
        if width == 0:
            continue
        shifts = np.arange(width - 1, -1, -1, dtype=np.int64)
        bit_columns.append(((values[:, None] >> shifts) & 1).astype(np.int64))
    if bit_columns:
        return np.concatenate([electron, *bit_columns], axis=1)
    return electron


def electron_count_mask(labels, n_electron_variables, n_electrons):
    """Return labels satisfying a fixed spinless-electron count."""
    labels = np.asarray(labels, dtype=np.int64)
    n_electron_variables = int(n_electron_variables)
    n_electrons = int(n_electrons)
    return labels[:, :n_electron_variables].sum(axis=1) == n_electrons


class MixedRadixAutoregressiveNQS(torch.nn.Module):
    """Complex autoregressive NQS over heterogeneous categorical variables."""

    def __init__(self, variables, hidden_size=(16,), seed=0):
        super().__init__()
        self.variables = tuple(variables)
        if not self.variables:
            raise ValueError("at least one mixed-radix variable is required.")
        self.radices = tuple(int(variable.radix) for variable in self.variables)
        if any(radix < 1 for radix in self.radices):
            raise ValueError("all mixed-radix variables must have radix >= 1.")
        hidden_size = tuple(int(width) for width in np.atleast_1d(hidden_size))
        generator = torch.Generator().manual_seed(int(seed))
        self.amp_blocks = torch.nn.ModuleList()
        self.phase_blocks = torch.nn.ModuleList()
        prefix_size = 0
        for radix in self.radices:
            input_size = max(1, prefix_size)
            self.amp_blocks.append(
                self._make_block(input_size, hidden_size, radix, generator)
            )
            self.phase_blocks.append(
                self._make_block(input_size, hidden_size, radix, generator)
            )
            prefix_size += radix

    @staticmethod
    def _make_block(input_size, hidden_size, output_size, generator):
        layers = []
        previous = int(input_size)
        for width in hidden_size:
            layer = torch.nn.Linear(previous, int(width))
            torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
            torch.nn.init.zeros_(layer.bias)
            layers.extend([layer, torch.nn.ReLU()])
            previous = int(width)
        layer = torch.nn.Linear(previous, int(output_size))
        torch.nn.init.xavier_uniform_(layer.weight, generator=generator)
        torch.nn.init.zeros_(layer.bias)
        layers.append(layer)
        return torch.nn.Sequential(*layers)

    def clear_cache(self):
        """Compatibility hook for the legacy VMC optimizer interface."""
        return None

    def _prefix_features(self, labels, index):
        if index == 0:
            return torch.zeros(
                (labels.shape[0], 1), dtype=torch.float64, device=labels.device
            )
        one_hot = [
            F.one_hot(labels[:, column], num_classes=self.radices[column]).to(
                torch.float64
            )
            for column in range(index)
        ]
        return torch.cat(one_hot, dim=1)

    def log_psi(self, labels):
        labels = torch.as_tensor(
            labels, dtype=torch.long, device=next(self.parameters()).device
        )
        if labels.ndim != 2 or labels.shape[1] != len(self.radices):
            raise ValueError("labels must have shape (batch, n_variables).")
        log_amplitude = torch.zeros(
            labels.shape[0], dtype=torch.float64, device=labels.device
        )
        phase = torch.zeros(labels.shape[0], dtype=torch.float64, device=labels.device)
        for index, radix in enumerate(self.radices):
            values = labels[:, index]
            if torch.any((values < 0) | (values >= radix)):
                raise ValueError("label value is outside its variable radix.")
            prefix = self._prefix_features(labels, index)
            logits = self.amp_blocks[index](prefix)
            phase_values = self.phase_blocks[index](prefix)
            log_probs = torch.log_softmax(logits, dim=1)
            log_amplitude = log_amplitude + 0.5 * log_probs.gather(
                1, values[:, None]
            ).squeeze(1)
            phase = phase + phase_values.gather(1, values[:, None]).squeeze(1)
        return log_amplitude, phase

    def psi(self, labels, normalize=False):
        log_amplitude, phase = self.log_psi(labels)
        amplitudes = torch.exp(log_amplitude)
        values = torch.complex(
            amplitudes * torch.cos(phase), amplitudes * torch.sin(phase)
        )
        if normalize:
            norm = torch.linalg.vector_norm(values)
            if float(norm.detach().cpu()) == 0.0:
                raise ValueError("mixed-radix NQS produced a zero vector.")
            values = values / norm
        return values


def _train_autoregressive_elph_nqs(
    hamiltonian,
    labels,
    variables,
    n_epochs=500,
    lr=0.03,
    hidden_size=(16,),
    seed=0,
    max_dense_dimension=200000,
    initial_state=None,
    init_epochs=0,
    backend_name="autoregressive ELPH NQS",
):
    """Train an autoregressive NQS by exact sparse expectation on labels."""
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    _check_enumerated_training_dimension(
        hamiltonian.shape[0], max_dense_dimension, backend_name
    )
    labels = np.asarray(labels, dtype=np.int64)
    if labels.shape[0] != hamiltonian.shape[0]:
        raise ValueError("label count does not match Hamiltonian dimension.")
    model = MixedRadixAutoregressiveNQS(
        variables,
        hidden_size=hidden_size,
        seed=seed,
    ).double()
    sparse_h = _torch_sparse_from_scipy(hamiltonian)
    label_tensor = torch.as_tensor(labels, dtype=torch.long)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    if initial_state is not None and int(init_epochs) > 0:
        target = np.asarray(initial_state, dtype=np.complex128).reshape(-1)
        if target.size != hamiltonian.shape[0]:
            raise ValueError("initial_state dimension does not match Hamiltonian.")
        target_norm = np.linalg.norm(target)
        if target_norm == 0:
            raise ValueError("initial_state must not be zero.")
        target = torch.as_tensor(target / target_norm, dtype=torch.complex128)
        for _ in range(int(init_epochs)):
            optimizer.zero_grad()
            psi = model.psi(label_tensor, normalize=True)
            loss = torch.mean(torch.abs(psi - target) ** 2)
            loss.backward()
            optimizer.step()
    history = []
    for _ in range(int(n_epochs)):
        optimizer.zero_grad()
        psi = model.psi(label_tensor, normalize=True)
        h_psi = torch.sparse.mm(sparse_h, psi[:, None]).squeeze(1)
        energy = torch.real(torch.vdot(psi, h_psi))
        energy.backward()
        optimizer.step()
        history.append(float(energy.detach().cpu()))
    psi = model.psi(label_tensor, normalize=True).detach().cpu().numpy()
    energy = float(np.real(np.vdot(psi, hamiltonian @ psi)))
    return model, psi.astype(np.complex128), energy, history


def train_mixed_radix_elph_nqs(
    hamiltonian,
    basis,
    n_epochs=500,
    lr=0.03,
    hidden_size=(16,),
    seed=0,
    max_dense_dimension=200000,
    initial_state=None,
    init_epochs=0,
):
    """Train the mixed-radix NQS by exact sparse expectation on an enumerated basis."""
    return _train_autoregressive_elph_nqs(
        hamiltonian,
        mixed_radix_state_table(basis),
        mixed_radix_specs_for_basis(basis),
        n_epochs=n_epochs,
        lr=lr,
        hidden_size=hidden_size,
        seed=seed,
        max_dense_dimension=max_dense_dimension,
        initial_state=initial_state,
        init_epochs=init_epochs,
        backend_name="mixed-radix ELPH NQS",
    )


def train_qubit_phonon_elph_nqs(
    hamiltonian,
    basis,
    n_epochs=500,
    lr=0.03,
    hidden_size=(16,),
    seed=0,
    max_dense_dimension=200000,
    initial_state=None,
    init_epochs=0,
):
    """Train an ELPH NQS with phonon levels encoded into binary variables."""
    return _train_autoregressive_elph_nqs(
        hamiltonian,
        qubit_phonon_state_table(basis),
        qubit_phonon_specs_for_basis(basis),
        n_epochs=n_epochs,
        lr=lr,
        hidden_size=hidden_size,
        seed=seed,
        max_dense_dimension=max_dense_dimension,
        initial_state=initial_state,
        init_epochs=init_epochs,
        backend_name="qubit-phonon ELPH NQS",
    )


class FullProductNQS(torch.nn.Module):
    """A compact reference NQS over the full product basis.

    This is intentionally simple: it provides a trainable complex amplitude for
    every product-basis state, making it suitable for small correctness tests and
    artifact export before the autoregressive mixed-radix model is introduced.
    """

    def __init__(self, dimension, seed=0, initial_state=None):
        super().__init__()
        generator = torch.Generator().manual_seed(int(seed))
        self.logits = torch.nn.Parameter(1e-3 * torch.randn(int(dimension), generator=generator))
        self.phases = torch.nn.Parameter(1e-3 * torch.randn(int(dimension), generator=generator))
        if initial_state is not None:
            state = np.asarray(initial_state, dtype=np.complex128).reshape(-1)
            if state.size != int(dimension):
                raise ValueError("initial_state dimension does not match model.")
            norm = np.linalg.norm(state)
            if norm == 0:
                raise ValueError("initial_state must not be zero.")
            state = state / norm
            probabilities = np.maximum(np.abs(state) ** 2, 1e-12)
            probabilities = probabilities / np.sum(probabilities)
            with torch.no_grad():
                self.logits.copy_(
                    torch.as_tensor(np.log(probabilities), dtype=torch.float64)
                )
                self.phases.copy_(
                    torch.as_tensor(np.angle(state), dtype=torch.float64)
                )

    def psi(self):
        probabilities = torch.softmax(self.logits, dim=0)
        amplitudes = torch.sqrt(probabilities)
        return torch.complex(amplitudes * torch.cos(self.phases), amplitudes * torch.sin(self.phases))


def train_full_product_nqs(
    hamiltonian,
    n_epochs=500,
    lr=0.05,
    seed=0,
    max_dense_dimension=200000,
    initial_state=None,
):
    """Train the reference full-product NQS by exact sparse expectation."""
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    _check_enumerated_training_dimension(
        hamiltonian.shape[0], max_dense_dimension, "full-product ELPH NQS"
    )
    sparse_h = _torch_sparse_from_scipy(hamiltonian)
    model = FullProductNQS(
        hamiltonian.shape[0], seed=seed, initial_state=initial_state
    ).double()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(lr))
    history = []
    for _ in range(int(n_epochs)):
        optimizer.zero_grad()
        psi = model.psi()
        h_psi = torch.sparse.mm(sparse_h, psi[:, None]).squeeze(1)
        energy = torch.real(torch.vdot(psi, h_psi))
        energy.backward()
        optimizer.step()
        history.append(float(energy.detach().cpu()))
    psi = model.psi().detach().cpu().numpy().astype(np.complex128)
    energy = float(np.real(np.vdot(psi, hamiltonian @ psi)))
    return model, psi, energy, history


def _cupy_modules():
    """Import CuPy modules only when a CUDA encoder solve is requested."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cupyx_sp
        import cupyx.scipy.sparse.linalg as cupyx_spla
    except ImportError as exc:
        raise RuntimeError(
            "CuPy encoder backend requested, but cupy/cupyx is not installed."
        ) from exc
    return cp, cupyx_sp, cupyx_spla


def _cupy_ground_state(hamiltonian, initial_state=None):
    """Return the lowest eigenpair using CuPy/CuPyX sparse or dense solvers."""
    cp, cupyx_sp, cupyx_spla = _cupy_modules()
    v0 = None
    if initial_state is not None:
        v0 = cp.asarray(np.asarray(initial_state, dtype=np.complex128).reshape(-1))
        if v0.size != hamiltonian.shape[0]:
            raise ValueError("initial_state dimension does not match Hamiltonian.")
        norm = cp.linalg.norm(v0)
        if float(cp.asnumpy(norm)) == 0:
            raise ValueError("initial_state must not be zero.")
        v0 = v0 / norm
    if hamiltonian.shape[0] <= 64:
        dense = cp.asarray(hamiltonian.toarray())
        values, vectors = cp.linalg.eigh(dense)
        return (
            float(cp.asnumpy(values[0])),
            cp.asnumpy(vectors[:, 0]).astype(np.complex128),
        )
    gpu_hamiltonian = cupyx_sp.csr_matrix(hamiltonian)
    values, vectors = cupyx_spla.eigsh(gpu_hamiltonian, k=1, which="SA", v0=v0)
    return (
        float(cp.asnumpy(values[0])),
        cp.asnumpy(vectors[:, 0]).astype(np.complex128),
    )


def exact_ground_state(hamiltonian, initial_state=None, backend="scipy"):
    """Return the lowest eigenpair for a small or sparse Hamiltonian."""
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    backend = str(backend).lower()
    if backend not in {"scipy", "cupy", "auto"}:
        raise ValueError("ground-state backend must be 'scipy', 'cupy', or 'auto'.")
    if backend in {"cupy", "auto"}:
        try:
            return _cupy_ground_state(hamiltonian, initial_state=initial_state)
        except Exception as exc:
            if backend == "cupy":
                raise
            warnings.warn(
                "CuPy encoder backend unavailable or failed "
                f"({type(exc).__name__}: {exc}); falling back to SciPy.",
                RuntimeWarning,
                stacklevel=2,
            )
    v0 = None
    if initial_state is not None:
        v0 = np.asarray(initial_state, dtype=np.complex128).reshape(-1)
        if v0.size != hamiltonian.shape[0]:
            raise ValueError("initial_state dimension does not match Hamiltonian.")
        norm = np.linalg.norm(v0)
        if norm == 0:
            raise ValueError("initial_state must not be zero.")
        v0 = v0 / norm
    if hamiltonian.shape[0] <= 64:
        values, vectors = np.linalg.eigh(hamiltonian.toarray())
        return float(values[0]), vectors[:, 0].astype(np.complex128)
    values, vectors = spla.eigsh(hamiltonian, k=1, which="SA", v0=v0)
    return float(values[0]), vectors[:, 0].astype(np.complex128)


def _torch_sparse_from_scipy(matrix):
    """Return a Torch sparse COO tensor preserving complex matrix values."""
    coo = sp.coo_matrix(matrix, dtype=np.complex128)
    indices = np.vstack((coo.row, coo.col))
    torch_indices = torch.as_tensor(indices, dtype=torch.long)
    torch_values = torch.as_tensor(coo.data, dtype=torch.complex128)
    with torch.sparse.check_sparse_tensor_invariants(False):
        return torch.sparse_coo_tensor(
            torch_indices,
            torch_values,
            size=coo.shape,
            dtype=torch.complex128,
        ).coalesce()


def _check_enumerated_training_dimension(dimension, max_dense_dimension, backend):
    """Guard exact-enumerated NQS training from accidental huge basis sweeps."""
    if max_dense_dimension is None:
        return
    dimension = int(dimension)
    max_dense_dimension = int(max_dense_dimension)
    if dimension <= max_dense_dimension:
        return
    raise ValueError(
        f"{backend} training currently enumerates every coupled basis state. "
        f"The requested dimension is {dimension}, above the configured limit "
        f"of {max_dense_dimension}. Use train_epochs=0 to export the sparse "
        "exact coupled ground state for MKCT-NQS-ELPH, reduce phonon_cutoffs/"
        "modes, or increase max_dense_dimension for an intentional full-basis "
        "training run."
    )


def _save_elph_nqs_training_curve(
    dataset_dir, data_name, history, artifact_variant=None
):
    """Save ELPH-NQS variational energy history as CSV and plot files."""
    history = [float(value) for value in history]
    if not history:
        return {}

    csv_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_history.csv", variant=artifact_variant
        ),
    )
    with open(csv_path, "w") as handle:
        handle.write("epoch,energy\n")
        for epoch, energy in enumerate(history):
            handle.write(f"{epoch},{energy:.16e}\n")

    import matplotlib.pyplot as plt

    png_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_curve.png", variant=artifact_variant
        ),
    )
    pdf_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "training_curve.pdf", variant=artifact_variant
        ),
    )
    fig, axis = plt.subplots()
    axis.plot(np.arange(len(history)), history)
    axis.set_xlabel("Epoch")
    axis.set_ylabel("Energy (Hartree)")
    axis.set_title(f"{data_name} ELPH-NQS training")
    fig.tight_layout()
    fig.savefig(png_path, dpi=200)
    fig.savefig(pdf_path)
    plt.close(fig)
    return {
        "training_history": csv_path,
        "training_curve_png": png_path,
        "training_curve_pdf": pdf_path,
    }


def export_elph_nqs_artifacts(
    data_name,
    hamiltonian,
    dipoles,
    path_root="./molecules",
    psi0=None,
    energy=None,
    basis=None,
    use_mixed_nqs=False,
    nqs_hidden_size=(16,),
    # Default ELPH-NQS exports train before writing MKCT-compatible caches.
    train_epochs=3000,
    lr=0.05,
    seed=0,
    max_dense_dimension=200000,
    initial_state=None,
    init_epochs=0,
    use_qubit_phonon_nqs=False,
    artifact_variant=None,
):
    """Export MKCT-compatible NQS artifacts for an ELPH Hamiltonian."""
    if artifact_variant is None and use_qubit_phonon_nqs:
        artifact_variant = "qphonon"
    dataset_dir = os.path.join(path_root, str(data_name))
    if not os.path.isdir(dataset_dir):
        os.makedirs(dataset_dir)
    hamiltonian = sp.csr_matrix(hamiltonian, dtype=np.complex128)
    dipoles = [sp.csr_matrix(dipole, dtype=np.complex128) for dipole in dipoles]
    training_history = []
    training_elapsed_s = 0.0
    if psi0 is None:
        if bool(use_mixed_nqs) and bool(use_qubit_phonon_nqs) and int(train_epochs) > 0:
            raise ValueError("choose either mixed-radix or qubit-phonon ELPH NQS.")
        if bool(use_qubit_phonon_nqs) and int(train_epochs) > 0:
            if basis is None:
                raise ValueError("basis is required when use_qubit_phonon_nqs=True.")
            print(
                "ELPH-NQS training started: qubit-phonon labels, "
                f"epochs={int(train_epochs)}, H dimension={hamiltonian.shape[0]}.",
                flush=True,
            )
            started = time.perf_counter()
            _, psi0, energy, training_history = train_qubit_phonon_elph_nqs(
                hamiltonian,
                basis,
                n_epochs=train_epochs,
                lr=lr,
                hidden_size=nqs_hidden_size,
                seed=seed,
                max_dense_dimension=max_dense_dimension,
                initial_state=initial_state,
                init_epochs=init_epochs,
            )
            training_elapsed_s = time.perf_counter() - started
            print(
                "ELPH-NQS training finished: qubit-phonon labels "
                f"in {training_elapsed_s:.3f} s; E0={float(np.real(energy)):.12f}.",
                flush=True,
            )
        elif bool(use_mixed_nqs):
            if basis is None:
                raise ValueError("basis is required when use_mixed_nqs=True.")
            if int(train_epochs) <= 0:
                raise ValueError("train_epochs must be positive for mixed NQS export.")
            print(
                "ELPH-NQS training started: mixed-radix labels, "
                f"epochs={int(train_epochs)}, H dimension={hamiltonian.shape[0]}.",
                flush=True,
            )
            started = time.perf_counter()
            _, psi0, energy, training_history = train_mixed_radix_elph_nqs(
                hamiltonian,
                basis,
                n_epochs=train_epochs,
                lr=lr,
                hidden_size=nqs_hidden_size,
                seed=seed,
                max_dense_dimension=max_dense_dimension,
                initial_state=initial_state,
                init_epochs=init_epochs,
            )
            training_elapsed_s = time.perf_counter() - started
            print(
                "ELPH-NQS training finished: mixed-radix labels "
                f"in {training_elapsed_s:.3f} s; E0={float(np.real(energy)):.12f}.",
                flush=True,
            )
        elif int(train_epochs) > 0:
            print(
                "ELPH-NQS training started: full-product labels, "
                f"epochs={int(train_epochs)}, H dimension={hamiltonian.shape[0]}.",
                flush=True,
            )
            started = time.perf_counter()
            _, psi0, energy, training_history = train_full_product_nqs(
                hamiltonian,
                n_epochs=train_epochs,
                lr=lr,
                seed=seed,
                max_dense_dimension=max_dense_dimension,
                initial_state=initial_state,
            )
            training_elapsed_s = time.perf_counter() - started
            print(
                "ELPH-NQS training finished: full-product labels "
                f"in {training_elapsed_s:.3f} s; E0={float(np.real(energy)):.12f}.",
                flush=True,
            )
        else:
            print(
                "ELPH-NQS training skipped: exporting exact coupled ground state "
                f"(H dimension={hamiltonian.shape[0]}).",
                flush=True,
            )
            energy, psi0 = exact_ground_state(hamiltonian, initial_state=initial_state)
            print(
                "Exact coupled ground state export prepared; "
                f"E0={float(np.real(energy)):.12f}.",
                flush=True,
            )
    else:
        print(
            "ELPH-NQS training skipped: exporting provided psi0.",
            flush=True,
        )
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

    hamiltonian_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(data_name, "ham_sp.pkl", variant=artifact_variant),
    )
    dipoles_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "dip_sp_XYZ.pkl", variant=artifact_variant
        ),
    )
    state_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(data_name, "psi0.npy", variant=artifact_variant),
    )
    energy_path = os.path.join(
        dataset_dir,
        elph_nqs_artifact_name(
            data_name, "e_gs_HSC_NOM.npy", variant=artifact_variant
        ),
    )

    with open(hamiltonian_path, "wb") as handle:
        pickle.dump(hamiltonian, handle)
    with open(dipoles_path, "wb") as handle:
        pickle.dump(dipoles, handle)
    np.save(state_path, psi0)
    np.save(energy_path, np.asarray([energy, np.nan, 0], dtype=np.complex128))
    training_paths = _save_elph_nqs_training_curve(
        dataset_dir, data_name, training_history, artifact_variant=artifact_variant
    )
    summary = {
        "data_name": str(data_name),
        "energy": float(np.real(energy)),
        "dimension": int(hamiltonian.shape[0]),
        "artifact_variant": artifact_variant,
        "train_epochs": int(train_epochs),
        "training_elapsed_s": float(training_elapsed_s),
    }
    summary.update(training_paths)
    return summary
