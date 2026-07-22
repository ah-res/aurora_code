"""Continued-fraction memory-kernel theory for absorption spectra."""

from dataclasses import dataclass, field
from math import comb

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp

EV_TO_HARTREE = 1.0 / 27.211386245988
CHEBYSHEV_CENTER_EV = 25.0
CHEBYSHEV_SCALE_EV = 25.0


@dataclass
class CFMKCT:
    """Zero-temperature CF-MKCT using a Hermitian Jacobi recurrence.

    The Lanczos/Jacobi coefficients are the numerically conditioned form of
    the moment continued fraction in Eqs. (21)--(23) of MKCT.pdf.  Constructing
    them without explicit power moments avoids the cancellation in Eq. (18).

    Args:
        H: Sparse electronic Hamiltonian in Hartree units.
        dip_sp_XYZ: Directional dipole operators with the same shape as ``H``.
        N_cutoff: Number of Lanczos/Jacobi levels to retain.
        psi0: Ground-state wavefunction used to initialize dipole-excited states.
        E0: Ground-state energy in Hartree.
        reorthogonalize: Lanczos steps per full reorthogonalization.  Use ``3``
            as the recommended speed/accuracy setting, ``1`` for a strict
            full-reorthogonalization reference, and ``0`` to disable it.
        UCMC_low_cutoff: Number of direct low-order moments for the UCMC closure.
        UCMC: Use the UCMC tail closure instead of direct Lanczos propagation.
    """

    H: sp.csr_matrix
    dip_sp_XYZ: list
    N_cutoff: int
    psi0: np.ndarray
    E0: float
    # Recommended interval from fixed-cutoff benchmarks; 1 remains the full reference.
    reorthogonalize: int = 1

    phis: list[np.ndarray] = field(init=False, default_factory=list)
    C0s: np.ndarray = field(init=False, default_factory=lambda: np.empty(0))
    moments_list: list[np.ndarray] = field(init=False, default_factory=list)
    betas: list[np.ndarray] = field(init=False, default_factory=list)
    norm_tol: float = field(init=False, default=1e-12)
    # UCMC keeps the first levels from Lanczos and closes the tail analytically.
    UCMC_low_cutoff: int = None
    UCMC: bool = False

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
        if self.UCMC and self.UCMC_low_cutoff is not None:
            if self.UCMC_low_cutoff < 1:
                raise ValueError("UCMC_low_cutoff must be positive.")
        self.reorthogonalize = int(self.reorthogonalize)
        if self.reorthogonalize < 0:
            raise ValueError("reorthogonalize must be a nonnegative integer interval.")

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

    def _chebyshev_moments(self, krylov_state, count, E_c, L):
        """Calculate known moments q_n=<T_n((H-E0-E_c)/L)>."""
        moments = np.empty(count, dtype=np.complex128)
        moments[0] = 1.0
        if count == 1:
            return moments

        # Calculate first Chebyshev state and associated moment
        q1_state = (
            self.H @ krylov_state - (self.E0 + E_c) * krylov_state
        ) / L
        moments[1] = np.vdot(krylov_state, q1_state)

        # Chebyshev Reccurance
        previous, current = krylov_state, q1_state
        for index in range(2, count):
            following = 2.0 * (self.H @ current - (self.E0 + E_c) * current) / L
            following -= previous
            moments[index] = np.vdot(krylov_state, following)
            previous, current = current, following
        return np.real_if_close(moments, tol=1000)

    def _monomial_moments(self, krylov_state, count):
        """Calculate raw moments m_n=<q|(H-E0)^n|q>."""
        moments = np.empty(count, dtype=np.complex128)
        current = krylov_state.copy()
        for index in range(count):
            moments[index] = np.vdot(krylov_state, current)
            if index != count - 1:
                current = self.H @ current - self.E0 * current
        return np.real_if_close(moments, tol=1000)

    def _scaled_power_moments(self, raw_moments, E_c, L, safety=2.0):
        """Convert raw moments of E into moments of y=(E-E_c)/L."""
        raw_moments = np.asarray(raw_moments, dtype=float).reshape(-1)
        if L <= 0:
            raise ValueError("The energy scale L must be positive.")
        scaled = np.empty_like(raw_moments)
        for order in range(raw_moments.size):
            value = 0.0
            for power in range(order + 1):
                value += (
                    comb(order, power)
                    * ((-E_c) ** (order - power))
                    * raw_moments[power]
                )
            scaled[order] = value / ((safety * L) ** order)
        return scaled

    def _power_to_chebyshev_moments(self, power_moments):
        """Convert low-order scaled power moments <y^n> to <T_n(y)>."""
        power_moments = np.asarray(power_moments, dtype=float).reshape(-1)
        coefficients = self._chebyshev_coefficients(power_moments.size)
        chebyshev = np.empty_like(power_moments)
        for order, coeff in enumerate(coefficients):
            chebyshev[order] = np.dot(coeff, power_moments[:coeff.size])
        return chebyshev

    def _scaling_from_monomial_moments(self, raw_moments):
        """Set UCMC center and scale from m0, m1, and m2."""
        raw_moments = np.asarray(raw_moments, dtype=float).reshape(-1)
        if raw_moments.size < 3:
            raise ValueError("At least three monomial moments are required.")
        if raw_moments[0] <= self.norm_tol:
            raise ValueError("UCMC scaling received a near-zero starting state.")
        E_c = raw_moments[1] / raw_moments[0]
        variance = raw_moments[2] / raw_moments[0] - E_c ** 2
        if variance <= self.norm_tol:
            raise ValueError("UCMC scaling variance is zero or negative.")
        return E_c, 10.0 * np.sqrt(variance)

    def _continue_unit_circle_moments(self, known, total_count, L):
        """Extend bounded Chebyshev moments using the UCMC Prony step."""
        known = np.asarray(known, dtype=np.complex128).reshape(-1)
        if L <= 0:
            raise ValueError("The energy scale L must be positive.")
        if known.size < 4:
            raise ValueError("UCMC needs at least four known unit-circle moments.")

        highest = known.size - 1
        order = max(1, min(8, highest // 3))

        # Use tail part as low order pole are heavily affected by the reguarlised function
        start = highest - 2 * order
        tail = known[start:highest + 1]

        # Construct hankle matrix
        hankel = np.empty((order + 1, order + 1), dtype=np.complex128)
        for row in range(order + 1):
            hankel[row] = tail[row:row + order + 1]

        _, _, vh = np.linalg.svd(hankel)
        coefficients = vh[-1] # coefficent of annihilating polynomial approximated by the singular vector corresponding to the least singular-value
        
        # Solve the annihilating polynomial to locate the poles within unit circle
        roots = np.roots(coefficients[::-1])
        roots = roots[np.abs(roots) < 1.0 + 1e-10]
        if roots.size == 0:
            raise ValueError("UCMC Prony continuation found no stable unit-circle roots.")
        roots = roots[np.abs(roots) < 1.0]
        if roots.size == 0:
            roots = np.asarray([0.0], dtype=np.complex128)

        # Construct Vandermonde matrix to solve for the amplitudes A of the tail series h_j = \sigma_1^M A_\alpha z_\alpha^j
        fit_indices = np.arange(start, highest + 1)
        vandermonde = roots[None, :] ** (fit_indices[:, None] - start)
        amplitudes, *_ = np.linalg.lstsq(vandermonde, known[start:], rcond=None)

        continued = np.empty(total_count, dtype=np.complex128)
        continued[:known.size] = known
        for index in range(known.size, total_count):
            powers = roots ** (index - start)
            continued[index] = np.dot(amplitudes, powers)
        return np.real_if_close(continued, tol=1000).real

    @staticmethod
    def _chebyshev_coefficients(count):
        """Return power-basis coefficients of T_0 through T_{count-1}."""
        coefficients = [np.array([1.0])]
        if count == 1:
            return coefficients
        coefficients.append(np.array([0.0, 1.0]))
        for _ in range(2, count):
            shifted = np.pad(2.0 * coefficients[-1], (1, 0))
            previous = np.pad(
                coefficients[-2],
                (0, shifted.size - coefficients[-2].size),
            )
            coefficients.append(shifted - previous)
        return coefficients

    def _unit_circle_to_power_moments(self, circular_moments):
        """Invert q_n=<T_n(y)> to scaled power moments <y^n>."""
        circular_moments = np.asarray(circular_moments, dtype=float).reshape(-1)
        coefficients = self._chebyshev_coefficients(circular_moments.size)
        power_moments = np.empty_like(circular_moments)
        for order, coeff in enumerate(coefficients):
            known = np.dot(coeff[:order], power_moments[:order])
            power_moments[order] = (
                circular_moments[order] - known
            ) / coeff[order]
        return power_moments

    def _positive_power_moments_from_circular(self, circular_moments):
        """Project continued Chebyshev moments onto a positive grid measure."""
        circular_moments = np.asarray(circular_moments, dtype=float).reshape(-1)
        grid_count = max(256, 4 * circular_moments.size)
        angles = np.pi * (np.arange(grid_count) + 0.5) / grid_count
        nodes = np.cos(angles)
        chebyshev = np.empty((circular_moments.size, grid_count), dtype=float)
        chebyshev[0] = 1.0
        if circular_moments.size > 1:
            chebyshev[1] = nodes
        for order in range(2, circular_moments.size):
            chebyshev[order] = 2.0 * nodes * chebyshev[order - 1]
            chebyshev[order] -= chebyshev[order - 2]

        weights, _ = opt.nnls(chebyshev, circular_moments)
        total = np.sum(weights)
        if total <= self.norm_tol:
            raise ValueError("UCMC positive projection produced zero weight.")
        weights /= total
        powers = np.empty_like(circular_moments)
        powers[0] = 1.0
        for order in range(1, circular_moments.size):
            powers[order] = np.dot(weights, nodes ** order)
        return powers

    @staticmethod
    def _poly_inner(poly_a, poly_b, moments):
        value = 0.0
        for i, coeff_a in enumerate(poly_a):
            for j, coeff_b in enumerate(poly_b):
                value += coeff_a * coeff_b * moments[i + j]
        return float(np.real(value))

    def _jacobi_from_power_moments(
        self, power_moments, count, allow_early_stop=False
    ):
        """Build scaled Jacobi coefficients from scaled power moments."""
        polynomials = [np.array([1.0])]
        norms = [self._poly_inner(polynomials[0], polynomials[0], power_moments)]
        if norms[0] <= self.norm_tol:
            raise ValueError("UCMC moment sequence has nonpositive zeroth norm.")

        # Stieltjes algorithm, Favard Theorem p_{n+1}(x) = (x - \alpha_n) \, p_n(x) - \beta_{n-1}^2 \, p_{n-1}(x)
        moments = []
        betas = []
        previous = np.array([0.0])
        for index in range(count):
            current = polynomials[-1]
            x_current = np.pad(current, (1, 0))
            alpha = self._poly_inner(x_current, current, power_moments) / norms[-1]
            moments.append(alpha)
            if index == count - 1:
                break
            beta_sq = norms[-1] / norms[-2] if index > 0 else 0.0
            previous_padded = np.pad(
                previous,
                (0, x_current.size - previous.size),
            )
            current_padded = np.pad(
                current,
                (0, x_current.size - current.size),
            )
            next_poly = x_current - alpha * current_padded - beta_sq * previous_padded
            next_norm = self._poly_inner(next_poly, next_poly, power_moments)
            if next_norm <= self.norm_tol:
                if allow_early_stop and abs(next_norm) <= self.norm_tol:
                    break
                raise ValueError("UCMC moment sequence produced a nonpositive norm in Stieltjes propagation.")
            betas.append(np.sqrt(next_norm / norms[-1]))
            previous = current
            polynomials.append(next_poly)
            norms.append(next_norm)
        return np.asarray(moments), np.asarray(betas)

    def build_jacobi(self) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Lanczos"""
        if self.UCMC and self.UCMC_low_cutoff is None:
            self.UCMC = False

        if not self.phis:
            self.build_phi()

        self.moments_list = []
        self.betas = []

        if not self.UCMC:
            for phi, weight in zip(self.phis, self.C0s):
                q = phi / np.sqrt(weight)
                q_previous = np.zeros_like(q)
                beta_previous = 0.0
                basis = np.empty((self.N_cutoff, q.size), dtype=np.complex128)
                moments = []
                beta_values = []
                for index in range(self.N_cutoff):
                    basis[index] = q
                    residual = self.H @ q - self.E0 * q - beta_previous * q_previous
                    moment = float(np.real(np.vdot(q, residual)))  # n-th energy moment Ω_n = <q_n|H|q_n>
                    residual -= moment * q
                    if (
                        self.reorthogonalize
                        and (index + 1) % self.reorthogonalize == 0
                    ):
                        # Project against all generated Krylov vectors in one
                        # BLAS-backed operation at the requested step interval.
                        active_basis = basis[:index + 1]
                        residual -= (
                            active_basis.conj() @ residual
                        ) @ active_basis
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

        for phi, weight in zip(self.phis, self.C0s):
            krylov_state = phi / np.sqrt(weight)
            raw_moments = self._monomial_moments(
                krylov_state, self.UCMC_low_cutoff
            )
            E_c, L = self._scaling_from_monomial_moments(raw_moments)
            safety_set = 1.0
            for _ in range(1000):
                scaled_moments = self._scaled_power_moments(
                    raw_moments, E_c, L, safety=safety_set
                )
                known = self._power_to_chebyshev_moments(scaled_moments)
                if np.max(np.abs(known)) >= 1.0 + 1e-8:
                    safety_set *= 1.1
                    continue
                try:
                    circular = self._continue_unit_circle_moments(
                        known, 2 * self.N_cutoff, safety_set * L
                    )
                    scaled_power = self._unit_circle_to_power_moments(circular)
                    try:
                        moments_scaled, betas_scaled = self._jacobi_from_power_moments(
                            scaled_power, self.N_cutoff
                        )
                    except ValueError:
                        scaled_power = self._positive_power_moments_from_circular(
                            circular
                        )
                        moments_scaled, betas_scaled = self._jacobi_from_power_moments(
                            scaled_power, self.N_cutoff, allow_early_stop=True
                        )
                    break
                except ValueError:
                    safety_set *= 1.1
            else:
                raise ValueError("UCMC scaling retry limit exceeded.")

            # Safety scaling widens the bounded support used by the UCMC tail.
            scale = safety_set * L
            self.moments_list.append(E_c + scale * moments_scaled)
            self.betas.append(scale * betas_scaled)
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
