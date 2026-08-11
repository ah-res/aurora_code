from collections import deque

import numpy as np
import pytest
import scipy.sparse as sp
import torch

from aurora_mkct.kpm.kpmpy import correlation_moments


def _reference_moments(hamiltonian, dipoles, state, n_moments,
                       center_dipoles):
    """Evaluate the original NumPy recurrence independently for comparison."""
    state = np.asarray(state).reshape(-1)
    state = state / np.linalg.norm(state)
    a0 = np.column_stack([dipole @ state for dipole in dipoles])
    if center_dipoles:
        expectations = np.conjugate(state) @ a0
        a0 = a0 - state[:, None] * expectations[None, :]

    a1 = hamiltonian @ a0
    vectors = deque([a0, a1])
    moments = np.empty(
        (len(dipoles), n_moments),
        dtype=np.result_type(hamiltonian.dtype, a0.dtype),
    )
    moments[:, 0] = np.sum(np.conjugate(a0) * a0, axis=0)
    moments[:, 1] = np.sum(np.conjugate(a0) * a1, axis=0)
    for index in range(1, n_moments // 2):
        vectors.append(2. * (hamiltonian @ vectors[1]) - vectors[0])
        vectors.popleft()
        moments[:, 2*index] = (
            2. * np.sum(np.conjugate(vectors[0]) * vectors[0], axis=0)
            - moments[:, 0]
        )
        moments[:, 2*index+1] = (
            2. * np.sum(
                np.conjugate(vectors[1]) * vectors[0], axis=0
            )
            - moments[:, 1]
        )
    return moments


def _problem(complex_values):
    rng = np.random.default_rng(20260702)
    dense_hamiltonian = rng.normal(size=(7, 7))
    if complex_values:
        dense_hamiltonian = (
            dense_hamiltonian + 1j * rng.normal(size=(7, 7))
        )
    dense_hamiltonian = (
        dense_hamiltonian + dense_hamiltonian.conj().T
    ) / 2
    dense_hamiltonian /= 1.2 * np.max(
        np.abs(np.linalg.eigvalsh(dense_hamiltonian))
    )

    dipoles = []
    for _ in range(3):
        dipole = rng.normal(size=(7, 7))
        if complex_values:
            dipole = dipole + 1j * rng.normal(size=(7, 7))
        dipole = (dipole + dipole.conj().T) / 2
        dipoles.append(sp.csr_matrix(dipole))

    state = rng.normal(size=7)
    if complex_values:
        state = state + 1j * rng.normal(size=7)
    return sp.csr_matrix(dense_hamiltonian), dipoles, state


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("center_dipoles", [False, True])
def test_cpu_correlation_moments_matches_reference(
        complex_values, center_dipoles):
    hamiltonian, dipoles, state = _problem(complex_values)
    expected = _reference_moments(
        hamiltonian, dipoles, state, 20, center_dipoles
    )
    actual = correlation_moments(
        hamiltonian,
        dipoles,
        state,
        20,
        center_dipoles=center_dipoles,
        device="cpu",
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("center_dipoles", [False, True])
def test_torch_cpu_correlation_moments_matches_reference(
        complex_values, center_dipoles):
    hamiltonian, dipoles, state = _problem(complex_values)
    expected = _reference_moments(
        hamiltonian, dipoles, state, 20, center_dipoles
    )
    actual = correlation_moments(
        hamiltonian,
        dipoles,
        state,
        20,
        center_dipoles=center_dipoles,
        device="torch_cpu",
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("center_dipoles", [False, True])
def test_cupy_request_correlation_moments_matches_reference_or_falls_back(
        complex_values, center_dipoles, capsys):
    hamiltonian, dipoles, state = _problem(complex_values)
    expected = _reference_moments(
        hamiltonian, dipoles, state, 20, center_dipoles
    )
    actual = correlation_moments(
        hamiltonian,
        dipoles,
        state,
        20,
        center_dipoles=center_dipoles,
        device="cupy",
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)
    output = capsys.readouterr().out
    assert (
        "KPM correlation moments backend: CuPy CUDA device" in output
        or "CuPy requested for KPM correlation moments but unavailable" in output
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("complex_values", [False, True])
@pytest.mark.parametrize("center_dipoles", [False, True])
def test_gpu_correlation_moments_matches_reference(
        complex_values, center_dipoles):
    hamiltonian, dipoles, state = _problem(complex_values)
    expected = _reference_moments(
        hamiltonian, dipoles, state, 20, center_dipoles
    )
    actual = correlation_moments(
        hamiltonian,
        dipoles,
        state,
        20,
        center_dipoles=center_dipoles,
        device="cuda",
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-10, atol=1e-10)


@pytest.mark.skipif(torch.cuda.is_available(), reason="CUDA is available")
def test_cuda_request_falls_back_to_cpu(capsys):
    hamiltonian, dipoles, state = _problem(complex_values=True)
    expected = _reference_moments(hamiltonian, dipoles, state, 20, True)
    actual = correlation_moments(
        hamiltonian, dipoles, state, 20, center_dipoles=True, device="cuda"
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    assert "fallback to CPU" in capsys.readouterr().out
