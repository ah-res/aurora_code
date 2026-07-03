"""Frequency-domain memory-kernel theory for linear absorption spectra."""

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass
class MKCT:
    """Zero-temperature frequency-domain MKCT absorption calculation."""

    H: sp.csr_matrix
    dip_sp_XYZ: list
    N_cutoff: int
    psi0: np.ndarray
    E0: float
    use_scaling: bool = True
    scale_a: Optional[float] = None
    scale_c: Optional[float] = None
    spectral_padding: float = 0.01
    Lambda: float = 400.0

    phis: list[np.ndarray] = field(init=False, default_factory=list)
    C0s: np.ndarray = field(init=False, default_factory=lambda: np.empty(0))
    Omegas: np.ndarray = field(init=False, default_factory=lambda: np.empty((0, 0)))
    cf_coeffs: list = field(init=False, default_factory=list)
    E0_scaled: float = field(init=False)
    generator_scale: float = field(init=False)
    E_min: Optional[float] = field(init=False, default=None)
    E_max: Optional[float] = field(init=False, default=None)
    norm_tol: float = field(init=False, default=1e-12)
    poly_tol: float = field(init=False, default=1e-12)

    def __post_init__(self) -> None:
        """Validate inputs and convert operators and the state to complex form."""
        self.H = sp.csr_matrix(self.H, dtype=np.complex128)
        if self.H.ndim != 2 or self.H.shape[0] != self.H.shape[1]:
            raise ValueError("H must be a square matrix.")
        if self.N_cutoff < 1:
            raise ValueError("N_cutoff must be at least 1.")

        self.psi0 = np.asarray(self.psi0, dtype=np.complex128).reshape(-1)
        if self.psi0.size != self.H.shape[0]:
            raise ValueError("psi0 dimension must match H.")
        psi_norm = np.linalg.norm(self.psi0)
        if psi_norm <= self.norm_tol:
            raise ValueError("psi0 has zero or near-zero norm.")
        self.psi0 = self.psi0 / psi_norm

        if self.spectral_padding < 0:
            raise ValueError("spectral_padding must be nonnegative.")
        if not np.isfinite(self.Lambda) or self.Lambda <= 0:
            raise ValueError("Lambda must be finite and positive.")
        self.Lambda = float(self.Lambda)

        if not self.dip_sp_XYZ:
            raise ValueError("At least one dipole matrix is required.")
        dipoles = []
        for index, dipole in enumerate(self.dip_sp_XYZ):
            dipole = sp.csr_matrix(dipole, dtype=np.complex128)
            if dipole.shape != self.H.shape:
                raise ValueError(
                    f"Dipole matrix {index} has shape {dipole.shape}; "
                    f"expected {self.H.shape}."
                )
            dipoles.append(dipole)
        self.dip_sp_XYZ = dipoles
        self.cf_coeffs = [None] * len(self.dip_sp_XYZ)
        self.setup_scaling()

    def setup_scaling(self) -> None:
        """Determine the affine Hamiltonian scale and scaled ground energy."""
        if not self.use_scaling:
            self.scale_a = 1.0
            self.scale_c = 0.0
            self.E0_scaled = float(self.E0)
            self.generator_scale = 1.0
            return

        supplied_a = self.scale_a is not None
        supplied_c = self.scale_c is not None
        if supplied_a != supplied_c:
            raise ValueError("scale_a and scale_c must be provided together.")

        if self.H.shape[0] <= 2:
            eigenvalues = np.linalg.eigvalsh(self.H.toarray())
            E_min = float(np.real(eigenvalues[0]))
            E_max = float(np.real(eigenvalues[-1]))
        else:
            E_min = float(np.real(spla.eigsh(
                self.H, k=1, which="SA", return_eigenvectors=False
            )[0]))
            E_max = float(np.real(spla.eigsh(
                self.H, k=1, which="LA", return_eigenvectors=False
            )[0]))
        self.E_min = E_min
        self.E_max = E_max

        if supplied_a:
            scale_a = float(self.scale_a)
            scale_c = float(self.scale_c)
        else:
            width = E_max - E_min
            if width <= self.norm_tol:
                raise ValueError("Hamiltonian spectral width is zero or near zero.")
            # Pad the half-width so the estimated scaled spectrum lies inside
            # [-1, 1], following the standard affine Chebyshev/KPM scaling.
            scale_a = 0.5 * width * (1.0 + self.spectral_padding)
            scale_c = 0.5 * (E_max + E_min)

        if not np.isfinite(scale_a) or scale_a <= self.norm_tol:
            raise ValueError("scale_a must be finite and positive.")
        if not np.isfinite(scale_c):
            raise ValueError("scale_c must be finite.")
        self.scale_a = scale_a
        self.scale_c = scale_c
        self.E0_scaled = (self.E0 - self.scale_c) / self.scale_a
        # Raw power moments depend on H-E0, whose width is approximately twice
        # the affine half-width.  Scale that shifted generator independently so
        # its estimated spectral radius stays below one at high hierarchy order.
        generator_scale = (E_max - self.E0) * (1.0 + self.spectral_padding)
        if not np.isfinite(generator_scale) or generator_scale <= self.norm_tol:
            raise ValueError(
                "The padded excitation bandwidth must be finite and positive."
            )
        self.generator_scale = float(generator_scale)

    def apply_shifted_H(self, v: np.ndarray) -> np.ndarray:
        """Apply the shifted generator, optionally in excitation-bandwidth units."""
        shifted = self.H @ v - self.E0 * v
        return shifted / self.generator_scale if self.use_scaling else shifted

    def build_phi(self) -> list[np.ndarray]:
        """Build centered dipole-excited states and their initial weights."""
        self.phis = []
        C0s = []
        for index, dipole in enumerate(self.dip_sp_XYZ):
            mu_psi = dipole @ self.psi0
            mu_exp = np.vdot(self.psi0, mu_psi)
            phi = np.asarray(mu_psi - mu_exp * self.psi0, dtype=np.complex128)
            C0 = np.vdot(phi, phi)
            if abs(C0) <= self.norm_tol:
                raise ValueError(
                    f"Centered dipole-excited state {index} has near-zero norm."
                )
            self.phis.append(phi)
            C0s.append(C0)

        self.C0s = np.asarray(C0s, dtype=np.complex128)
        # Rebuilding the starting states invalidates all dependent cached data.
        self.Omegas = np.empty((0, 0), dtype=np.complex128)
        self.cf_coeffs = [None] * len(self.dip_sp_XYZ)
        return self.phis

    def compute_moments(self) -> np.ndarray:
        """Compute normalized moments Omega_0 through Omega_(N+1)."""
        if not self.phis:
            self.build_phi()

        self.Omegas = np.empty(
            (len(self.phis), self.N_cutoff + 2), dtype=np.complex128
        )
        for direction_index, (phi, C0) in enumerate(zip(self.phis, self.C0s)):
            omega = self.Omegas[direction_index]
            omega[0] = 1.0 + 0.0j
            v = phi.copy()
            for n in range(1, self.N_cutoff + 2):
                v = -1j * self.apply_shifted_H(v)
                omega[n] = np.vdot(phi, v) / C0

        self.cf_coeffs = [None] * len(self.dip_sp_XYZ)
        return self.Omegas

    def _validate_direction(self, direction_index: int) -> None:
        if not 0 <= direction_index < len(self.dip_sp_XYZ):
            raise IndexError(
                f"direction_index must be between 0 and "
                f"{len(self.dip_sp_XYZ) - 1}."
            )

    def build_factorial_scaled_P_Q(
        self, direction_index: int
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build P/Q by imposing a zero next-level kernel at the cutoff."""
        self._validate_direction(direction_index)
        if self.Omegas.shape != (
            len(self.dip_sp_XYZ), self.N_cutoff + 2
        ):
            self.compute_moments()

        omega = self.Omegas[direction_index]
        indices = np.arange(1, self.N_cutoff + 1)
        K_aux_initial = omega[indices + 1] - omega[indices] * omega[1]

        # Repeatedly applying
        #   K_(n+1) = s K_n + Omega_n K_1 - K_n(0)
        # through level N and imposing a zero next-level kernel gives
        #   Q_N(s) K_1(s) - P_(N-1)(s) = 0.
        # Factorial hierarchy factors n! Lambda**(n-1) cancel from this
        # physical ratio when the cutoff equation is transformed consistently.
        # Consequently Lambda conditions the auxiliary representation but must
        # not alter the poles of the physical Laplace-domain memory kernel.
        P = K_aux_initial
        Q = np.concatenate(([1.0 + 0.0j], omega[1:self.N_cutoff + 1]))
        return np.asarray(P, dtype=np.complex128), np.asarray(Q, dtype=np.complex128)

    def _trim_polynomial(self, coefficients: np.ndarray) -> np.ndarray:
        """Remove leading coefficients that are zero within poly_tol."""
        coefficients = np.asarray(coefficients, dtype=np.complex128).reshape(-1)
        nonzero = np.flatnonzero(np.abs(coefficients) > self.poly_tol)
        if nonzero.size == 0:
            return np.array([0.0 + 0.0j])
        return coefficients[nonzero[0]:]

    def _is_zero_polynomial(self, coefficients: np.ndarray) -> bool:
        return bool(np.all(np.abs(coefficients) <= self.poly_tol))

    def continued_fraction_coeffs(
        self, direction_index: int
    ) -> list[np.ndarray]:
        """Convert the rational memory kernel to a Euclidean continued fraction."""
        self._validate_direction(direction_index)
        cached = self.cf_coeffs[direction_index]
        if cached is not None:
            return cached

        P, Q = self.build_factorial_scaled_P_Q(direction_index)
        F0 = self._trim_polynomial(Q)
        F1 = self._trim_polynomial(P)
        if self._is_zero_polynomial(F1):
            # A zero numerator is a valid closed hierarchy with no memory
            # contribution, as occurs for a single dipole-accessible transition.
            self.cf_coeffs[direction_index] = []
            return self.cf_coeffs[direction_index]

        A_list = []
        while True:
            if self._is_zero_polynomial(F1):
                raise ValueError(
                    "Euclidean continued-fraction divisor became numerically zero."
                )
            quotient, remainder = np.polydiv(F0, F1)
            A_list.append(self._trim_polynomial(quotient))
            remainder = self._trim_polynomial(remainder)
            if self._is_zero_polynomial(remainder):
                break
            F0, F1 = F1, remainder

        self.cf_coeffs[direction_index] = A_list
        return A_list

    def K_laplace(
        self, s: complex | np.ndarray, direction_index: int
    ) -> complex | np.ndarray:
        """Evaluate the Laplace-domain physical memory kernel."""
        A_list = self.continued_fraction_coeffs(direction_index)
        s_array = np.asarray(s, dtype=np.complex128)
        if not A_list:
            result = np.zeros_like(s_array, dtype=np.complex128)
            return result[()] if result.ndim == 0 else result
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            value = np.polyval(A_list[-1], s_array)
            for coefficients in reversed(A_list[:-1]):
                value = np.polyval(coefficients, s_array) + 1.0 / value
            result = 1.0 / value
        return result[()] if result.ndim == 0 else result

    def c_laplace(
        self, s: complex | np.ndarray, direction_index: int
    ) -> complex | np.ndarray:
        """Evaluate the Laplace-domain normalized autocorrelation."""
        self._validate_direction(direction_index)
        if self.Omegas.shape != (
            len(self.dip_sp_XYZ), self.N_cutoff + 2
        ):
            self.compute_moments()
        s_array = np.asarray(s, dtype=np.complex128)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            result = 1.0 / (
                s_array - self.Omegas[direction_index, 1]
                - self.K_laplace(s_array, direction_index)
            )
        return result[()] if result.ndim == 0 else result

    def spectrum(self, omega_grid: np.ndarray, eta: float) -> dict[str, np.ndarray]:
        """Return directional spectra and an isotropic combination.

        Three directions are averaged for an isotropic spectrum. Any other
        number of supplied directions is summed.
        """
        omega_grid = np.asarray(omega_grid, dtype=float)
        if omega_grid.ndim != 1:
            raise ValueError("omega_grid must be one-dimensional.")
        if not np.isscalar(eta) or eta < 0:
            raise ValueError("eta must be a nonnegative scalar.")
        if self.Omegas.shape != (
            len(self.dip_sp_XYZ), self.N_cutoff + 2
        ):
            self.compute_moments()

        s = float(eta) - 1j * omega_grid
        if self.use_scaling:
            z = s / self.generator_scale
            directional = np.asarray([
                np.real(
                    (C0 / self.generator_scale) * self.c_laplace(z, index)
                )
                for index, C0 in enumerate(self.C0s)
            ])
        else:
            directional = np.asarray([
                np.real(C0 * self.c_laplace(s, index))
                for index, C0 in enumerate(self.C0s)
            ])
        if len(self.dip_sp_XYZ) == 3:
            isotropic = np.mean(directional, axis=0)
        else:
            isotropic = np.sum(directional, axis=0)
        return {
            "omega": omega_grid,
            "directional": directional,
            "isotropic": isotropic,
            "C0s": self.C0s,
            "Omegas": self.Omegas,
        }


if __name__ == "__main__":
    # A diagonal toy model keeps the supplied ground state explicit; no exact
    # diagonalization or reference-spectrum calculation is performed here.
    H_demo = sp.diags([0.0, 1.0, 1.7], format="csr")
    mu_demo = sp.csr_matrix(
        [[0.1, 1.0, 0.5], [1.0, -0.1, 0.0], [0.5, 0.0, 0.2]]
    )
    psi_demo = np.array([1.0, 0.0, 0.0], dtype=np.complex128)
    mkct = MKCT(H_demo, [mu_demo], N_cutoff=2, psi0=psi_demo, E0=0.0)
    result = mkct.spectrum(np.linspace(0.0, 2.0, 101), eta=0.05)
    assert result["isotropic"].shape == result["omega"].shape
