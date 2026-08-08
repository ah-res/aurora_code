"""Regression checks for encoded ELPH VMC phonon-vacuum warm starts."""

from __future__ import annotations

import os
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _random_unitary(size, seed):
    rng = np.random.default_rng(seed)
    matrix = rng.normal(size=(size, size)) + 1j * rng.normal(size=(size, size))
    q, r = np.linalg.qr(matrix)
    diagonal = np.diag(r)
    phases = np.ones_like(diagonal)
    nonzero = np.abs(diagonal) > 0
    phases[nonzero] = diagonal[nonzero] / np.abs(diagonal[nonzero])
    return q * np.conj(phases)


def main():
    from aurora_mkct.elph.elph_vmc import (
        ElphModewisePhononWavefunction,
        ElphQubitHilbert,
        _encoded_phonon_vacuum_amplitudes,
        _lift_electronic_state_to_qubit_hilbert,
        _phonon_vacuum_amplitudes_by_strategy,
    )
    from aurora_mkct.elph.elph_nqs import ProductElectronPhononBasis, phonon_basis
    from aurora_mkct.mkct.utils_mkct import _lift_electronic_state_to_encoded_elph

    electronic_states = np.asarray([[1, 0], [0, 1]], dtype=np.int8)
    electronic_state = np.asarray([0.6 + 0.2j, -0.3 + 0.7j], dtype=np.complex128)
    electronic_state /= np.linalg.norm(electronic_state)

    identity = np.eye(4, dtype=np.complex128)
    hilbert_identity = ElphQubitHilbert(electronic_states, n_phonon_qubits=2)
    identity_vacuum = _encoded_phonon_vacuum_amplitudes(
        hilbert_identity.phonon_indices, (2,), (identity,)
    )
    expected_identity = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    np.testing.assert_allclose(identity_vacuum, expected_identity, atol=1e-14)
    lifted_identity = _lift_electronic_state_to_qubit_hilbert(
        electronic_state,
        hilbert_identity.electronic_indices,
        hilbert_identity.phonon_indices,
        phonon_vacuum_amplitudes=identity_vacuum,
    )
    np.testing.assert_allclose(
        lifted_identity[hilbert_identity.phonon_indices == 0],
        electronic_state[hilbert_identity.electronic_indices[
            hilbert_identity.phonon_indices == 0
        ]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        lifted_identity[hilbert_identity.phonon_indices != 0],
        0.0,
        atol=1e-14,
    )

    encoder = _random_unitary(4, seed=17)
    nontrivial_vacuum = _encoded_phonon_vacuum_amplitudes(
        hilbert_identity.phonon_indices, (2,), (encoder,)
    )
    strategy_physical = _phonon_vacuum_amplitudes_by_strategy(
        hilbert_identity.phonon_indices, (2,), (encoder,), strategy="physical"
    )
    strategy_zero = _phonon_vacuum_amplitudes_by_strategy(
        hilbert_identity.phonon_indices, (2,), (encoder,), strategy="zero_label"
    )
    np.testing.assert_allclose(nontrivial_vacuum, np.conjugate(encoder[0]), atol=1e-14)
    np.testing.assert_allclose(strategy_physical, nontrivial_vacuum, atol=1e-14)
    np.testing.assert_allclose(strategy_zero, expected_identity, atol=1e-14)
    if np.allclose(strategy_physical, strategy_zero):
        raise AssertionError("nontrivial encoder made physical and zero-label vacua equal.")
    if np.count_nonzero(np.abs(nontrivial_vacuum) > 1e-10) <= 1:
        raise AssertionError("nontrivial encoder did not distribute vacuum amplitude.")
    reconstructed = encoder @ nontrivial_vacuum
    physical_vacuum = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    np.testing.assert_allclose(reconstructed, physical_vacuum, atol=1e-14)

    second_encoder = _random_unitary(2, seed=23)
    hilbert_two_mode = ElphQubitHilbert(electronic_states, n_phonon_qubits=3)
    product_vacuum = _encoded_phonon_vacuum_amplitudes(
        hilbert_two_mode.phonon_indices, (2, 1), (encoder, second_encoder)
    )
    expected = np.kron(np.conjugate(encoder[0]), np.conjugate(second_encoder[0]))
    np.testing.assert_allclose(product_vacuum, expected, atol=1e-14)
    modewise = ElphModewisePhononWavefunction(
        hilbert_two_mode,
        phonon_widths=(2, 1),
        hidden_size=(4,),
        seed=5,
    )
    modewise_labels = modewise._labels(hilbert_two_mode.basis_states).numpy()
    expected_labels = np.column_stack(
        [
            (hilbert_two_mode.basis_binary[:, :2] > 0).astype(np.int64),
            hilbert_two_mode.phonon_indices // 2,
            hilbert_two_mode.phonon_indices % 2,
        ]
    )
    np.testing.assert_array_equal(modewise_labels, expected_labels)
    lifted = _lift_electronic_state_to_qubit_hilbert(
        electronic_state,
        hilbert_two_mode.electronic_indices,
        hilbert_two_mode.phonon_indices,
        phonon_vacuum_amplitudes=product_vacuum,
    )
    expected_lifted = (
        electronic_state[hilbert_two_mode.electronic_indices]
        * product_vacuum[hilbert_two_mode.phonon_indices]
    )
    expected_lifted /= np.linalg.norm(expected_lifted)
    np.testing.assert_allclose(lifted, expected_lifted, atol=1e-14)

    product_basis = ProductElectronPhononBasis(
        electronic_states,
        phonon_basis((3, 1)),
    )
    lifted_product = _lift_electronic_state_to_encoded_elph(
        electronic_state,
        product_basis,
        (encoder, second_encoder),
    )
    expected_product = np.kron(electronic_state, expected)
    expected_product /= np.linalg.norm(expected_product)
    np.testing.assert_allclose(lifted_product, expected_product, atol=1e-14)
    print("Encoded phonon-vacuum warm-start checks passed.")


if __name__ == "__main__":
    main()
