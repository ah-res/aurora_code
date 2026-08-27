"""Continued-fraction memory-kernel theory for absorption spectra."""

from dataclasses import dataclass, field
from math import comb

import numpy as np
import scipy.optimize as opt
import scipy.sparse as sp
import scipy.sparse.linalg as spla

EV_TO_HARTREE = 1.0 / 27.211386245988
CHEBYSHEV_CENTER_EV = 25.0
CHEBYSHEV_SCALE_EV = 25.0


def _cupy_sparse_modules():
    """Import CuPy sparse support only when the MKCT CuPy backend is requested."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cupyx_sp
        import cupyx.scipy.sparse.linalg as cupyx_spla
    except ImportError as error:
        raise RuntimeError(
            "CuPy MKCT backend requested, but cupy/cupyx is not installed."
        ) from error
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except Exception as error:
        raise RuntimeError(
            "CuPy is installed but CUDA runtime initialization failed."
        ) from error
    if device_count <= 0:
        raise RuntimeError("CuPy is installed but no CUDA device is visible.")
    return cp, cupyx_sp, cupyx_spla


@dataclass
class CFMKCT:
    """Zero-temperature CF-MKCT using a Hermitian Jacobi recurrence.

    The Lanczos/Jacobi coefficients are the numerically conditioned form of
    the moment continued fraction.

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
        moment_alpha: Generate Lanczos diagonal coefficients from monomial
            moments using moment-alpha formula of MKCT_spaces.pdf.
        moment_alpha_basis: Moment basis used when ``moment_alpha`` is true.
            ``"raw"`` preserves the historical unscaled moment-alpha formula path,
            ``"scaled_power"`` applies moment-alpha formula to scaled power moments, and
            ``"chebyshev"`` contracts bounded Chebyshev moments directly.
        lanczos_scaling: Run the direct Lanczos recurrence on a scaled shifted
            Hamiltonian and map the coefficients back to Hartree units.
        clear_gpu_cache_interval: CuPy Lanczos-step interval for releasing
            unused memory-pool blocks. ``0`` disables explicit cache cleanup.
        reorthogonalization_chunk_size: Maximum number of Krylov vectors to
            project at once during reorthogonalization. Use ``0`` to disable
            chunking and project against the full current Krylov basis.
            CuPy may reduce positive values further based on currently
            available device memory.
        reorthogonalization_memory_fraction: Fraction of currently free GPU
            memory available to one reorthogonalization projection chunk.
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
    moment_alpha: bool = False
    moment_alpha_basis: str = "raw"
    lanczos_scaling: bool = False
    scaling_safety: float = 1e-8
    backend: str = "cupy"
    clear_gpu_cache_interval: int = 0
    reorthogonalization_chunk_size: int = 64
    reorthogonalization_memory_fraction: float = 0.20
    lanczos_center: float = field(init=False, default=0.0)
    lanczos_scale: float = field(init=False, default=1.0)
    _incremental_jacobi_states: list[dict] = field(init=False, default_factory=list)
    _reported_reorthogonalization_chunking: bool = field(init=False, default=False)

    def __post_init__(self) -> None:
        matrix_free = not sp.issparse(self.H)
        if matrix_free:
            if not hasattr(self.H, "shape") or not hasattr(self.H, "__matmul__"):
                raise TypeError("H must be a sparse matrix or matrix-like operator.")
        else:
            self.H = sp.csr_matrix(self.H, dtype=np.complex128)
        if self.H.shape[0] != self.H.shape[1]:
            raise ValueError("H must be a square matrix.")
        if not 1 <= self.N_cutoff <= self.H.shape[0]:
            raise ValueError("N_cutoff must be between 1 and the Hilbert dimension.")
        self.psi0 = self._as_numpy_array(
            self.psi0, dtype=np.complex128
        ).reshape(-1)
        if self.psi0.size != self.H.shape[0]:
            raise ValueError("psi0 dimension must match H.")
        norm = np.linalg.norm(self.psi0)
        if norm <= self.norm_tol:
            raise ValueError("psi0 has zero or near-zero norm.")
        self.psi0 /= norm
        if matrix_free:
            self.dip_sp_XYZ = list(self.dip_sp_XYZ)
        else:
            self.dip_sp_XYZ = [sp.csr_matrix(mu, dtype=np.complex128)
                               for mu in self.dip_sp_XYZ]
        if not self.dip_sp_XYZ or any(mu.shape != self.H.shape
                                     for mu in self.dip_sp_XYZ):
            raise ValueError("Dipoles must be nonempty and match H.")
        self.backend = str(self.backend).lower()
        if self.backend not in {"scipy", "cupy", "auto"}:
            raise ValueError("MKCT backend must be 'scipy', 'cupy', or 'auto'.")
        self.actual_backend = "scipy"
        self._cp = None
        self._cupyx_spla = None
        self._backend_h = self.H
        self._backend_dipoles = self.dip_sp_XYZ
        self._backend_psi0 = self.psi0
        if matrix_free and self.backend in {"cupy", "auto"}:
            try:
                cp, _, _ = _cupy_sparse_modules()
                self._cp = cp
                self._backend_psi0 = cp.asarray(self.psi0)
                self.actual_backend = "cupy"
                print("CF-MKCT matrix-free backend: CuPy.")
            except RuntimeError as error:
                if self.backend == "cupy":
                    raise
                print(
                    "CuPy requested for matrix-free CF-MKCT but unavailable; "
                    f"fallback to SciPy/NumPy: {error}"
                )
        if (not matrix_free) and self.backend in {"cupy", "auto"}:
            try:
                cp, cupyx_sp, cupyx_spla = _cupy_sparse_modules()
                device_index = cp.cuda.runtime.getDevice()
                props = cp.cuda.runtime.getDeviceProperties(device_index)
                raw_name = props.get("name", "unknown") if hasattr(props, "get") else "unknown"
                device_name = raw_name.decode() if isinstance(raw_name, bytes) else raw_name
                self._cp = cp
                self._cupyx_spla = cupyx_spla
                self._backend_h = cupyx_sp.csr_matrix(self.H)
                self._backend_dipoles = [
                    cupyx_sp.csr_matrix(mu) for mu in self.dip_sp_XYZ
                ]
                self._backend_psi0 = cp.asarray(self.psi0)
                self.actual_backend = "cupy"
                print(
                    "CF-MKCT backend: "
                    f"CuPy CUDA device cuda:{device_index} ({device_name})."
                )
            except RuntimeError as error:
                print(
                    "CuPy requested for CF-MKCT but unavailable; "
                    f"fallback to SciPy/NumPy: {error}"
                )
        if self.UCMC and self.UCMC_low_cutoff is not None:
            if self.UCMC_low_cutoff < 1:
                raise ValueError("UCMC_low_cutoff must be positive.")
        self.reorthogonalize = int(self.reorthogonalize)
        if self.reorthogonalize < 0:
            raise ValueError("reorthogonalize must be a nonnegative integer interval.")
        choices = {"raw", "scaled_power", "chebyshev"}
        if self.moment_alpha_basis not in choices:
            raise ValueError(
                "moment_alpha_basis must be 'raw', 'scaled_power', or 'chebyshev'."
            )
        if self.moment_alpha and self.lanczos_scaling and self.moment_alpha_basis == "raw":
            raise ValueError(
                "Use moment_alpha_basis='scaled_power' or 'chebyshev' with "
                "lanczos_scaling=True."
            )
        if self.scaling_safety < 0:
            raise ValueError("scaling_safety must be nonnegative.")
        self.clear_gpu_cache_interval = int(self.clear_gpu_cache_interval)
        if self.clear_gpu_cache_interval < 0:
            raise ValueError("clear_gpu_cache_interval must be nonnegative.")
        self.reorthogonalization_chunk_size = int(self.reorthogonalization_chunk_size)
        if self.reorthogonalization_chunk_size < 0:
            raise ValueError("reorthogonalization_chunk_size must be nonnegative.")
        self.reorthogonalization_memory_fraction = float(
            self.reorthogonalization_memory_fraction
        )
        if not 0.0 < self.reorthogonalization_memory_fraction <= 1.0:
            raise ValueError(
                "reorthogonalization_memory_fraction must be in the interval (0, 1]."
            )

    def _array_module(self, array):
        if type(array).__module__.startswith("cupy."):
            return self._cp
        return np

    def _to_numpy(self, array):
        if type(array).__module__.startswith("cupy."):
            return array.get()
        if isinstance(array, (list, tuple)):
            return [self._to_numpy(item) for item in array]
        return array

    def _as_numpy_array(self, array, dtype=None):
        # CuPy disallows implicit host conversion; make every transfer explicit.
        return np.asarray(self._to_numpy(array), dtype=dtype)

    def _to_float(self, value):
        if type(value).__module__.startswith("cupy."):
            value = value.get()
        return float(np.real(value))

    def _matvec(self, vector):
        return self._backend_h @ vector

    def _maybe_clear_gpu_cache(self, step_index):
        if (
            self.actual_backend != "cupy"
            or self.clear_gpu_cache_interval <= 0
            or (step_index + 1) % self.clear_gpu_cache_interval != 0
        ):
            return
        self._cp.get_default_memory_pool().free_all_blocks()
        self._cp.get_default_pinned_memory_pool().free_all_blocks()

    def _clear_gpu_reorthogonalization_temporaries(self):
        if self.actual_backend != "cupy":
            return
        self._cp.cuda.Stream.null.synchronize()
        self._cp.get_default_memory_pool().free_all_blocks()
        self._cp.get_default_pinned_memory_pool().free_all_blocks()

    def _reorthogonalization_chunk_length(self, n_basis, vector):
        if self.actual_backend != "cupy" or self.reorthogonalization_chunk_size == 0:
            return int(n_basis)
        bytes_per_vector = int(vector.size) * int(vector.dtype.itemsize)
        try:
            free_bytes, _ = self._cp.cuda.runtime.memGetInfo()
            budget = int(float(free_bytes) * self.reorthogonalization_memory_fraction)
            # Account for the stacked block and BLAS work buffers conservatively.
            memory_limited = max(1, budget // max(1, 4 * bytes_per_vector))
        except Exception:
            memory_limited = self.reorthogonalization_chunk_size
        return int(
            max(
                1,
                min(
                    int(n_basis),
                    self.reorthogonalization_chunk_size,
                    memory_limited,
                ),
            )
        )

    def _project_out_basis(self, residual, basis, xp, step_index):
        n_basis = len(basis)
        if n_basis == 0:
            return residual
        chunk_size = self._reorthogonalization_chunk_length(n_basis, residual)
        for start in range(0, n_basis, chunk_size):
            stop = min(start + chunk_size, n_basis)
            if isinstance(basis, list):
                active_basis = xp.stack(basis[start:stop], axis=0)
            else:
                active_basis = basis[start:stop]
            projection = active_basis.conj() @ residual
            residual -= projection @ active_basis
            del projection
            del active_basis
        if self.actual_backend == "cupy" and chunk_size < n_basis and (
            not self._reported_reorthogonalization_chunking
        ):
            print(
                "CF-MKCT reorthogonalization: using chunked full projection "
                f"(chunk_size={chunk_size}, n_basis={n_basis}).",
                flush=True,
            )
            self._reported_reorthogonalization_chunking = True
        self._clear_gpu_reorthogonalization_temporaries()
        self._maybe_clear_gpu_cache(step_index)
        return residual

    def build_phi(self) -> list[np.ndarray]:
        """Build centered dipole-excited states, excluding the elastic line."""
        self.phis = []
        weights = []
        psi0 = self._backend_psi0
        xp = self._cp if self.actual_backend == "cupy" else np
        psi0 = xp.asarray(psi0, dtype=xp.complex128)
        for index, dipole in enumerate(self._backend_dipoles):
            mu_psi = xp.asarray(dipole @ psi0, dtype=xp.complex128)
            phi = xp.asarray(
                mu_psi - xp.vdot(psi0, mu_psi) * psi0,
                dtype=xp.complex128,
            )
            weight = self._to_float(xp.vdot(phi, phi))
            if weight <= self.norm_tol:
                raise ValueError(f"Centered dipole state {index} has near-zero norm.")
            self.phis.append(phi)
            weights.append(weight)
        self.C0s = self._as_numpy_array(weights)
        self.moments_list = []
        self.betas = []
        self._incremental_jacobi_states = []
        return self.phis

    def _supports_incremental_jacobi(self) -> bool:
        return not self.UCMC and not self.moment_alpha

    def reset_incremental_jacobi(self) -> None:
        """Clear cached Lanczos state used by incremental cutoff scans."""
        self.moments_list = []
        self.betas = []
        self._incremental_jacobi_states = []

    def _initial_incremental_jacobi_state(self, phi, weight):
        xp = self._array_module(phi)
        # Keep normalization on the active backend; CuPy forbids implicit
        # conversion through NumPy ufuncs on recent versions.
        q = phi / xp.sqrt(weight)
        return {
            "q": q,
            "q_previous": xp.zeros_like(q),
            "beta_previous": 0.0,
            "basis": [],
            "moments": [],
            "betas": [],
            "complete": False,
        }

    def ensure_jacobi_cutoff(self, target_cutoff: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        """Extend Jacobi coefficients to ``target_cutoff`` without restarting."""
        target_cutoff = int(target_cutoff)
        if not 1 <= target_cutoff <= self.H.shape[0]:
            raise ValueError("target_cutoff must be between 1 and the Hilbert dimension.")
        self.N_cutoff = target_cutoff
        if not self._supports_incremental_jacobi():
            self.build_jacobi()
            return self.moments_list, self.betas
        if not self.phis:
            self.build_phi()
        if not self._incremental_jacobi_states:
            if self.lanczos_scaling:
                self.lanczos_center, self.lanczos_scale = self._resolve_lanczos_scaling()
            else:
                self.lanczos_center, self.lanczos_scale = 0.0, 1.0
            self._incremental_jacobi_states = [
                self._initial_incremental_jacobi_state(phi, weight)
                for phi, weight in zip(self.phis, self.C0s)
            ]

        use_scaled_recurrence = self.lanczos_scaling
        for state in self._incremental_jacobi_states:
            while len(state["moments"]) < target_cutoff and not state["complete"]:
                index = len(state["moments"])
                q = state["q"]
                q_previous = state["q_previous"]
                beta_previous = state["beta_previous"]
                xp = self._array_module(q)
                state["basis"].append(q.copy())
                if use_scaled_recurrence:
                    residual = self._scaled_operator(
                        q, self.lanczos_center, self.lanczos_scale
                    )
                    residual -= beta_previous * q_previous
                else:
                    residual = self._matvec(q) - self.E0 * q - beta_previous * q_previous
                moment = self._to_float(xp.vdot(q, residual))
                residual -= moment * q
                if (
                    self.reorthogonalize
                    and (index + 1) % self.reorthogonalize == 0
                ):
                    residual = self._project_out_basis(
                        residual, state["basis"], xp, index
                    )
                beta = self._to_float(xp.linalg.norm(residual))
                state["moments"].append(self.lanczos_center + self.lanczos_scale * moment)
                self._maybe_clear_gpu_cache(index)
                if beta <= self.norm_tol:
                    state["complete"] = True
                    break
                state["betas"].append(self.lanczos_scale * beta)
                state["q_previous"] = q
                state["q"] = residual / beta
                state["beta_previous"] = beta
                if len(state["moments"]) == target_cutoff:
                    break

        self.moments_list = [
            self._as_numpy_array(state["moments"])
            for state in self._incremental_jacobi_states
        ]
        self.betas = [
            self._as_numpy_array(
                state["betas"][: max(0, len(state["moments"]) - 1)]
            )
            for state in self._incremental_jacobi_states
        ]
        return self.moments_list, self.betas

    def _chebyshev_moments(self, krylov_state, count, E_c, L):
        """Calculate known moments q_n=<T_n((H-E0-E_c)/L)>."""
        xp = self._array_module(krylov_state)
        moments = xp.empty(count, dtype=xp.complex128)
        moments[0] = 1.0
        if count == 1:
            return np.real_if_close(self._to_numpy(moments), tol=1000)

        # Calculate first Chebyshev state and associated moment
        q1_state = (
            self._matvec(krylov_state) - (self.E0 + E_c) * krylov_state
        ) / L
        moments[1] = xp.vdot(krylov_state, q1_state)

        # Chebyshev Reccurance
        previous, current = krylov_state, q1_state
        for index in range(2, count):
            following = 2.0 * (
                self._matvec(current) - (self.E0 + E_c) * current
            ) / L
            following -= previous
            moments[index] = xp.vdot(krylov_state, following)
            previous, current = current, following
        return np.real_if_close(self._to_numpy(moments), tol=1000)

    def _monomial_moments(self, krylov_state, count):
        """Calculate raw moments m_n=<q|(H-E0)^n|q>."""
        xp = self._array_module(krylov_state)
        moments = xp.empty(count, dtype=xp.complex128)
        current = krylov_state.copy()
        for index in range(count):
            moments[index] = xp.vdot(krylov_state, current)
            if index != count - 1:
                current = self._matvec(current) - self.E0 * current
        return np.real_if_close(self._to_numpy(moments), tol=1000)

    def _scaled_monomial_moments(self, krylov_state, count, center, scale):
        """Calculate moments of x=(H-E0-center)/scale."""
        xp = self._array_module(krylov_state)
        moments = xp.empty(count, dtype=xp.complex128)
        current = krylov_state.copy()
        for index in range(count):
            moments[index] = xp.vdot(krylov_state, current)
            if index != count - 1:
                current = self._scaled_operator(current, center, scale)
        return np.real_if_close(self._to_numpy(moments), tol=1000)

    def _scaled_operator(self, vector, center, scale):
        return (self._matvec(vector) - (self.E0 + center) * vector) / scale

    def _resolve_lanczos_scaling(self):
        """Choose an affine scaling for G=H-E0 from sparse spectral bounds."""
        if self.H.shape[0] <= 2:
            eigenvalues = np.linalg.eigvalsh(self.H.toarray())
            low = float(eigenvalues[0] - self.E0)
            high = float(eigenvalues[-1] - self.E0)
        elif self.actual_backend == "cupy":
            low = float(self._cp.asnumpy(self._cupyx_spla.eigsh(
                self._backend_h, k=1, which="SA", return_eigenvectors=False
            ))[0] - self.E0)
            high = float(self._cp.asnumpy(self._cupyx_spla.eigsh(
                self._backend_h, k=1, which="LA", return_eigenvectors=False
            ))[0] - self.E0)
        elif not sp.issparse(self.H):
            linear_operator = spla.aslinearoperator(self.H)
            low = float(spla.eigsh(
                linear_operator, k=1, which="SA", return_eigenvectors=False
            )[0] - self.E0)
            high = float(spla.eigsh(
                linear_operator, k=1, which="LA", return_eigenvectors=False
            )[0] - self.E0)
        else:
            low = float(spla.eigsh(
                self.H, k=1, which="SA", return_eigenvectors=False
            )[0] - self.E0)
            high = float(spla.eigsh(
                self.H, k=1, which="LA", return_eigenvectors=False
            )[0] - self.E0)
        center = 0.5 * (low + high)
        radius = max(abs(low - center), abs(high - center))
        if radius <= self.norm_tol:
            return 0.0, 1.0
        return center, radius * (1.0 + self.scaling_safety)

    @staticmethod
    def _alpha_from_moments(polynomial, raw_moments):
        """Evaluate alpha_n from moment-alpha formula using q_n polynomial coefficients."""
        polynomial = np.asarray(polynomial, dtype=np.complex128).reshape(-1)
        raw_moments = np.asarray(raw_moments, dtype=np.complex128).reshape(-1)
        required = 2 * polynomial.size
        if raw_moments.size < required:
            raise ValueError("moment-alpha generation needs more monomial moments.")
        value = 0.0j
        for j, coeff_j in enumerate(polynomial):
            for k, coeff_k in enumerate(polynomial):
                value += np.conjugate(coeff_j) * coeff_k * raw_moments[j + k + 1]
        if abs(value.imag) > 1e-10 * max(1.0, abs(value.real)):
            raise ValueError("moment-alpha has a significant imaginary component.")
        return float(value.real)

    @staticmethod
    def _pad_to(polynomial, size):
        return np.pad(polynomial, (0, size - polynomial.size))

    @staticmethod
    def _chebyshev_multiply_x(polynomial):
        """Return Chebyshev coefficients of x*p(x)."""
        polynomial = np.asarray(polynomial, dtype=np.complex128).reshape(-1)
        product = np.zeros(polynomial.size + 1, dtype=np.complex128)
        for degree, coeff in enumerate(polynomial):
            if degree == 0:
                product[1] += coeff
            else:
                product[degree - 1] += 0.5 * coeff
                product[degree + 1] += 0.5 * coeff
        return product

    @staticmethod
    def _chebyshev_inner(poly_a, poly_b, chebyshev_moments):
        """Evaluate <poly_a(x)|poly_b(x)> from moments <T_n(x)>."""
        poly_a = np.asarray(poly_a, dtype=np.complex128).reshape(-1)
        poly_b = np.asarray(poly_b, dtype=np.complex128).reshape(-1)
        moments = np.asarray(chebyshev_moments, dtype=np.complex128).reshape(-1)
        value = 0.0j
        for i, coeff_a in enumerate(poly_a):
            for j, coeff_b in enumerate(poly_b):
                value += 0.5 * np.conjugate(coeff_a) * coeff_b * (
                    moments[i + j] + moments[abs(i - j)]
                )
        return value

    @classmethod
    def _alpha_from_chebyshev_moments(cls, polynomial, chebyshev_moments):
        """Evaluate alpha=<p|x|p> without returning to raw power moments."""
        x_polynomial = cls._chebyshev_multiply_x(polynomial)
        value = cls._chebyshev_inner(polynomial, x_polynomial, chebyshev_moments)
        if abs(value.imag) > 1e-10 * max(1.0, abs(value.real)):
            raise ValueError("Chebyshev alpha has a significant imaginary component.")
        return float(value.real)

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
            use_scaled_recurrence = (
                self.lanczos_scaling
                or (self.moment_alpha and self.moment_alpha_basis != "raw")
            )
            if use_scaled_recurrence:
                self.lanczos_center, self.lanczos_scale = self._resolve_lanczos_scaling()
            else:
                self.lanczos_center, self.lanczos_scale = 0.0, 1.0

            for phi, weight in zip(self.phis, self.C0s):
                xp = self._array_module(phi)
                # Match the backend of ``phi`` to avoid implicit CuPy->NumPy conversion.
                q = phi / xp.sqrt(weight)
                q_previous = xp.zeros_like(q)
                beta_previous = 0.0
                basis = xp.empty((self.N_cutoff, q.size), dtype=xp.complex128)
                moments = []
                beta_values = []
                raw_moments = None
                chebyshev_moments = None
                current_poly = np.array([1.0], dtype=np.complex128)
                previous_poly = np.array([0.0], dtype=np.complex128)
                if self.moment_alpha:
                    if self.moment_alpha_basis == "raw":
                        raw_moments = self._monomial_moments(q, 2 * self.N_cutoff)
                    elif self.moment_alpha_basis == "scaled_power":
                        raw_moments = self._scaled_monomial_moments(
                            q, 2 * self.N_cutoff,
                            self.lanczos_center, self.lanczos_scale
                        )
                    else:
                        chebyshev_moments = self._chebyshev_moments(
                            q, 2 * self.N_cutoff,
                            self.lanczos_center, self.lanczos_scale
                        )
                for index in range(self.N_cutoff):
                    basis[index] = q
                    if use_scaled_recurrence:
                        residual = self._scaled_operator(
                            q, self.lanczos_center, self.lanczos_scale
                        )
                        residual -= beta_previous * q_previous
                    else:
                        residual = self._matvec(q) - self.E0 * q - beta_previous * q_previous
                    if self.moment_alpha:
                        if self.moment_alpha_basis == "chebyshev":
                            # Chebyshev moments stay bounded for the scaled
                            # operator, avoiding the raw-power cancellation.
                            moment = self._alpha_from_chebyshev_moments(
                                current_poly, chebyshev_moments
                            )
                        else:
                            # moment-alpha formula contracts moments with the current
                            # normalized Krylov polynomial q_n=sum_j c_j G^j q_0.
                            moment = self._alpha_from_moments(current_poly, raw_moments)
                    else:
                        moment = self._to_float(xp.vdot(q, residual))  # n-th energy moment Ω_n = <q_n|H|q_n>
                    residual -= moment * q
                    if (
                        self.reorthogonalize
                        and (index + 1) % self.reorthogonalize == 0
                    ):
                        residual = self._project_out_basis(
                            residual, basis[:index + 1], xp, index
                        )
                    beta = self._to_float(xp.linalg.norm(residual))  # coupling strength β_n = ||r_n||
                    moments.append(self.lanczos_center + self.lanczos_scale * moment)
                    self._maybe_clear_gpu_cache(index)
                    if beta <= self.norm_tol or len(moments) == self.N_cutoff:
                        break
                    beta_values.append(self.lanczos_scale * beta)
                    if self.moment_alpha:
                        if self.moment_alpha_basis == "chebyshev":
                            current_shifted = self._chebyshev_multiply_x(current_poly)
                        else:
                            current_shifted = np.pad(current_poly, (1, 0))
                        size = current_shifted.size
                        current_padded = self._pad_to(current_poly, size)
                        previous_padded = self._pad_to(previous_poly, size)
                        next_poly = (
                            current_shifted
                            - moment * current_padded
                            - beta_previous * previous_padded
                        ) / beta
                        previous_poly, current_poly = current_poly, next_poly
                    q_previous, q = q, residual / beta
                    beta_previous = beta
                self.moments_list.append(self._as_numpy_array(moments))
                self.betas.append(self._as_numpy_array(beta_values))
            return self.moments_list, self.betas

        for phi, weight in zip(self.phis, self.C0s):
            xp = self._array_module(phi)
            # UCMC uses the same backend-local normalized Krylov seed.
            krylov_state = phi / xp.sqrt(weight)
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
        s_array = self._as_numpy_array(s, dtype=np.complex128)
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
            directional.append(self._as_numpy_array(values, dtype=float))
        directional = self._as_numpy_array(directional)
        return {"omega": omega_grid, "directional": directional,
                "isotropic": np.sum(np.maximum(directional, 0.0), axis=0),
                "C0s": self.C0s}


# Preserve the initial public name while making the selected method explicit.
MKCT = CFMKCT
