"""Continued-fraction memory-kernel theory for absorption spectra."""

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp


@dataclass
class CFMKCT:
    """Zero-temperature CF-MKCT using a Hermitian Jacobi recurrence.

    The Lanczos/Jacobi coefficients are the numerically conditioned form of
    the moment continued fraction in Eqs. (21)--(23) of MKCT.pdf.  Constructing
    them without explicit power moments avoids the cancellation in Eq. (18).
    """

    H: sp.csr_matrix
    dip_sp_XYZ: list
    N_cutoff: int
    psi0: np.ndarray
    E0: float
    reorthogonalize: bool = True

    phis: list[np.ndarray] = field(init=False, default_factory=list)
    C0s: np.ndarray = field(init=False, default_factory=lambda: np.empty(0))
    moments_list: list[np.ndarray] = field(init=False, default_factory=list)
    betas: list[np.ndarray] = field(init=False, default_factory=list)
    norm_tol: float = field(init=False, default=1e-12)

    def __post_init__(self) -> None:
        self.H = sp.csr_matrix(self.H, dtype=np.complex128)
        if self.H.shape[0] != self.H.shape[1]:
            raise ValueError("H must be a square matrix.")
        if not 1 <= self.N_cutoff <= self.H.shape[0]:
            raise ValueError("N_cutoff must be between 1 and the Hilbert dimension.")
        self.psi0 = np.asarray(self.psi0, dtype=np.complex128).reshape(-1)
        if self.psi0.size != self.H.shape[0]:
            raise ValueError("psi0 dimension must match H.")
        norm = np.linalg.norm(self.psi0)
        if norm <= self.norm_tol:
            raise ValueError("psi0 has zero or near-zero norm.")
        self.psi0 /= norm
        self.dip_sp_XYZ = [sp.csr_matrix(mu, dtype=np.complex128)
                           for mu in self.dip_sp_XYZ]
        if not self.dip_sp_XYZ or any(mu.shape != self.H.shape
                                     for mu in self.dip_sp_XYZ):
            raise ValueError("Dipoles must be nonempty and match H.")

    def build_phi(self) -> list[np.ndarray]:
        """Build centered dipole-excited states, excluding the elastic line."""
        self.phis = []
        weights = []
        for index, dipole in enumerate(self.dip_sp_XYZ):
            mu_psi = dipole @ self.psi0
            phi = np.asarray(
                mu_psi - np.vdot(self.psi0, mu_psi) * self.psi0,
                dtype=np.complex128,
            )
            weight = float(np.real(np.vdot(phi, phi)))
            if weight <= self.norm_tol:
                raise ValueError(f"Centered dipole state {index} has near-zero norm.")
            self.phis.append(phi)
            weights.append(weight)
        self.C0s = np.asarray(weights)
        self.moments_list = []
        self.betas = []
        return self.phis

    def build_jacobi(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Return Lanczos moments for each direction and their beta couplings."""
        if not self.phis:
            self.build_phi()
        self.moments_list = []
        self.betas = []
        for phi, weight in zip(self.phis, self.C0s):
            q = phi / np.sqrt(weight)
            q_previous = np.zeros_like(q)
            beta_previous = 0.0
            basis = []
            moments = []
            beta_values = []
            for _ in range(self.N_cutoff):
                basis.append(q.copy())
                residual = self.H @ q - self.E0 * q - beta_previous * q_previous
                moment = float(np.real(np.vdot(q, residual)))  # n-th energy moment Ω_n = <q_n|H|q_n>
                residual -= moment * q
                # Full reorthogonalization prevents ghost transitions at the
                # high Krylov orders needed for a molecular reference spectrum.
                if self.reorthogonalize:
                    for vector in basis:
                        residual -= np.vdot(vector, residual) * vector
                beta = float(np.linalg.norm(residual))  # coupling strength β_n = ||r_n||
                moments.append(moment)
                if beta <= self.norm_tol or len(moments) == self.N_cutoff:
                    break
                beta_values.append(beta)
                q_previous, q = q, residual / beta
                beta_previous = beta
            self.moments_list.append(np.asarray(moments))
            self.betas.append(np.asarray(beta_values))
        return self.moments_list, self.betas

    def c_laplace(self, s, direction_index: int):
        """Evaluate the Jacobi continued fraction for the correlation."""
        if not self.moments_list:
            self.build_jacobi()
        moments = self.moments_list[direction_index]
        beta = self.betas[direction_index]
        s_array = np.asarray(s, dtype=np.complex128)
        value = s_array + 1j * moments[-1]
        for index in range(moments.size - 2, -1, -1):
            value = s_array + 1j * moments[index] + beta[index] ** 2 / value
        result = 1.0 / value
        return result[()] if result.ndim == 0 else result

    def poles_and_weights(self, direction_index: int) -> tuple[np.ndarray, np.ndarray]:
        """Return excitation poles and oscillator weights of the CF convergent."""
        if not self.moments_list:
            self.build_jacobi()
        moments = self.moments_list[direction_index]
        beta = self.betas[direction_index]
        jacobi = np.diag(moments)
        if beta.size:
            jacobi += np.diag(beta, 1) + np.diag(beta, -1)
        poles, vectors = np.linalg.eigh(jacobi)
        weights = self.C0s[direction_index] * np.abs(vectors[0]) ** 2
        return poles, weights

    def spectrum(self, omega_grid: np.ndarray, broadening: float,
                 profile: str = "gaussian") -> dict[str, np.ndarray]:
        """Evaluate directional and summed spectra from the CF convergent."""
        omega_grid = np.asarray(omega_grid, dtype=float)
        if omega_grid.ndim != 1 or broadening <= 0:
            raise ValueError("omega_grid must be 1-D and broadening must be positive.")
        directional = []
        for index in range(len(self.dip_sp_XYZ)):
            if profile == "lorentzian":
                values = np.real(self.C0s[index] * self.c_laplace(
                    broadening - 1j * omega_grid, index))
            elif profile == "gaussian":
                poles, weights = self.poles_and_weights(index)
                delta = poles[:, None] - omega_grid[None, :]
                kernel = np.exp(-0.5 * (delta / broadening) ** 2)
                kernel /= np.sqrt(2.0 * np.pi) * broadening
                values = 2.0 * np.pi * weights @ kernel
            else:
                raise ValueError("profile must be 'gaussian' or 'lorentzian'.")
            directional.append(np.asarray(values, dtype=float))
        directional = np.asarray(directional)
        return {"omega": omega_grid, "directional": directional,
                "isotropic": np.sum(np.maximum(directional, 0.0), axis=0),
                "C0s": self.C0s}


# Preserve the initial public name while making the selected method explicit.
MKCT = CFMKCT
