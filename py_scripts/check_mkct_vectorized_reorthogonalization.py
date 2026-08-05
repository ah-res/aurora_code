"""Check vectorized MKCT reorthogonalization against an explicit loop."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import numpy as np
import scipy.sparse as sp

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.mkct.mkctpy import CFMKCT


def explicit_lanczos(model: CFMKCT):
    """Reference implementation using the original Python projection loop."""
    model.build_phi()
    moments_all = []
    betas_all = []
    for phi, weight in zip(model.phis, model.C0s):
        q = phi / np.sqrt(weight)
        q_previous = np.zeros_like(q)
        beta_previous = 0.0
        basis = []
        moments = []
        betas = []
        for _ in range(model.N_cutoff):
            basis.append(q.copy())
            residual = model.H @ q - model.E0 * q - beta_previous * q_previous
            moment = float(np.real(np.vdot(q, residual)))
            residual -= moment * q
            if model.reorthogonalize:
                for vector in basis:
                    residual -= np.vdot(vector, residual) * vector
            beta = float(np.linalg.norm(residual))
            moments.append(moment)
            if beta <= model.norm_tol or len(moments) == model.N_cutoff:
                break
            betas.append(beta)
            q_previous, q = q, residual / beta
            beta_previous = beta
        moments_all.append(np.asarray(moments))
        betas_all.append(np.asarray(betas))
    return moments_all, betas_all


def main() -> None:
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
    hamiltonian = (raw + raw.conj().T) / 2.0
    hamiltonian += 3.0 * np.eye(10)

    ground_state = rng.normal(size=10) + 1j * rng.normal(size=10)
    ground_state /= np.linalg.norm(ground_state)
    ground_energy = float(np.real(np.vdot(ground_state, hamiltonian @ ground_state)))

    dipoles = []
    for _ in range(3):
        raw_dipole = rng.normal(size=(10, 10)) + 1j * rng.normal(size=(10, 10))
        dipoles.append(sp.csr_matrix((raw_dipole + raw_dipole.conj().T) / 2.0))

    kwargs = dict(
        H=sp.csr_matrix(hamiltonian),
        dip_sp_XYZ=dipoles,
        N_cutoff=8,
        psi0=ground_state,
        E0=ground_energy,
        reorthogonalize=True,
    )
    reference = CFMKCT(**kwargs)
    expected_moments, expected_betas = explicit_lanczos(reference)

    vectorized = CFMKCT(**kwargs)
    actual_moments, actual_betas = vectorized.build_jacobi()

    for index, (expected, actual) in enumerate(zip(expected_moments, actual_moments)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        print(f"direction {index} moments max abs diff:",
              np.max(np.abs(actual - expected)))
    for index, (expected, actual) in enumerate(zip(expected_betas, actual_betas)):
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        print(f"direction {index} betas max abs diff:",
              np.max(np.abs(actual - expected)) if actual.size else 0.0)


if __name__ == "__main__":
    main()
