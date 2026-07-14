import numpy as np
import scipy.sparse as sp

from snqs_kpm.mkct.electron_phonon import (
    extend_sparse_operators_with_electron_phonon,
    occupation_matrix,
    parse_phonon_cutoffs,
    phonon_displacement,
)


def test_phonon_displacement_is_hermitian_with_expected_entries():
    displacement = phonon_displacement(3).toarray()

    expected = np.array(
        [
            [0.0, 1.0, 0.0, 0.0],
            [1.0, 0.0, np.sqrt(2.0), 0.0],
            [0.0, np.sqrt(2.0), 0.0, np.sqrt(3.0)],
            [0.0, 0.0, np.sqrt(3.0), 0.0],
        ]
    )
    np.testing.assert_allclose(displacement, expected)
    np.testing.assert_allclose(displacement, displacement.conj().T)


def test_occupation_matrix_accepts_signed_restricted_states():
    states = np.array(
        [
            [1, -1, -1],
            [-1, 1, -1],
            [1, 1, -1],
        ]
    )

    np.testing.assert_allclose(
        occupation_matrix(states, 0).diagonal(),
        np.array([1.0, 0.0, 1.0]),
    )
    np.testing.assert_allclose(
        occupation_matrix(states, 1).diagonal(),
        np.array([0.0, 1.0, 1.0]),
    )


def test_sparse_electron_phonon_builder_matches_dense_state_diagonal_reference():
    electron_energies = np.array([0.0, 5.0])
    couplings = np.array([[0.3], [1.2]])
    cutoff = 2
    hamiltonian = sp.diags(electron_energies, format="csr")
    dipoles = [sp.csr_matrix([[0.0, 1.0], [1.0, 0.0]])]
    psi = np.array([1.0, 0.0])
    # SIGNED encoding: first state occupies spin-orbital 0, second occupies 1.
    states = np.array([[1, -1], [-1, 1]])

    ham_ep, dipoles_ep, psi_ep = extend_sparse_operators_with_electron_phonon(
        hamiltonian,
        dipoles,
        psi,
        states,
        couplings,
        [cutoff],
    )

    displacement = phonon_displacement(cutoff).toarray()
    expected = sp.block_diag(
        [
            sp.csr_matrix(
                electron_energies[0] * np.eye(cutoff + 1)
                + couplings[0, 0] * displacement
            ),
            sp.csr_matrix(
                electron_energies[1] * np.eye(cutoff + 1)
                + couplings[1, 0] * displacement
            ),
        ],
        format="csr",
    ).toarray()

    np.testing.assert_allclose(ham_ep.toarray(), expected)
    assert dipoles_ep[0].shape == ham_ep.shape
    np.testing.assert_allclose(np.linalg.norm(psi_ep), 1.0)
    np.testing.assert_allclose(psi_ep, np.array([1.0, 0.0, 0.0, 0.0, 0.0, 0.0]))


def test_multimode_product_space_dimensions():
    hamiltonian = sp.identity(2, format="csr")
    dipoles = [sp.identity(2, format="csr")]
    psi = np.array([1.0, 0.0])
    states = np.array([[1, -1], [-1, 1]])
    couplings = np.array([[0.1, 0.2], [0.3, 0.4]])

    ham_ep, dipoles_ep, psi_ep = extend_sparse_operators_with_electron_phonon(
        hamiltonian,
        dipoles,
        psi,
        states,
        couplings,
        parse_phonon_cutoffs("1,2", n_modes=2),
    )

    assert ham_ep.shape == (12, 12)
    assert dipoles_ep[0].shape == (12, 12)
    assert psi_ep.shape == (12,)
