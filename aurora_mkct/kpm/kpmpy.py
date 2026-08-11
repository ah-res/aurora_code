import numpy as np
import numpy.linalg as la
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from collections import deque
from multiprocessing import Pool, Process

import sys
import time
from typing import Union, Optional, Callable
from dataclasses import dataclass
import torch


def _correlation_moments_cpu(H_tilde, dips, psi0, n_moments,
                             center_dipoles=True):
    """Compute correlation moments with the original NumPy recurrence."""
    psi0 = np.asarray(psi0).reshape(-1)
    psi0 = psi0 / la.norm(psi0)
    a0 = np.column_stack([dip @ psi0 for dip in dips])
    if center_dipoles:
        expectations = np.conjugate(psi0) @ a0
        a0 = a0 - psi0[:, None] * expectations[None, :]

    a1 = H_tilde @ a0
    a = deque([a0, a1])
    dtype = np.result_type(H_tilde.dtype, a0.dtype)
    moments = np.empty((len(dips), n_moments), dtype=dtype)
    moments[:, 0] = np.sum(np.conjugate(a0) * a0, axis=0)
    moments[:, 1] = np.sum(np.conjugate(a0) * a1, axis=0)

    for i in range(1, n_moments // 2):
        a.append(2. * (H_tilde @ a[1]) - a[0])
        a.popleft()
        moments[:, 2*i] = (
            2. * np.sum(np.conjugate(a[0]) * a[0], axis=0)
            - moments[:, 0]
        )
        moments[:, 2*i+1] = (
            2. * np.sum(np.conjugate(a[1]) * a[0], axis=0)
            - moments[:, 1]
        )
    return moments


def _cupy_modules():
    """Import CuPy sparse modules only when the CuPy backend is requested."""
    try:
        import cupy as cp
        import cupyx.scipy.sparse as cupyx_sp
    except ImportError as error:
        raise RuntimeError(
            "CuPy correlation-moment backend requested, but cupy/cupyx is not "
            "installed."
        ) from error
    try:
        device_count = cp.cuda.runtime.getDeviceCount()
    except Exception as error:
        raise RuntimeError(
            "CuPy is installed but CUDA runtime initialization failed."
        ) from error
    if device_count <= 0:
        raise RuntimeError("CuPy is installed but no CUDA device is visible.")
    return cp, cupyx_sp


def _correlation_moments_cupy(H_tilde, dips, psi0, n_moments,
                              center_dipoles=True):
    """Compute correlation moments with CuPy sparse matvecs on CUDA."""
    cp, cupyx_sp = _cupy_modules()
    device_index = cp.cuda.runtime.getDevice()
    props = cp.cuda.runtime.getDeviceProperties(device_index)
    raw_name = props.get("name", "unknown") if hasattr(props, "get") else "unknown"
    device_name = raw_name.decode() if isinstance(raw_name, bytes) else raw_name
    print(
        "KPM correlation moments backend: "
        f"CuPy CUDA device cuda:{device_index} ({device_name})."
    )

    psi0 = np.asarray(psi0).reshape(-1)
    dtype = np.result_type(
        H_tilde.dtype,
        psi0.dtype,
        *(dip.dtype for dip in dips),
    )
    hamiltonian = cupyx_sp.csr_matrix(sp.csr_matrix(H_tilde, dtype=dtype))
    psi = cp.asarray(psi0, dtype=dtype)
    psi = psi / cp.linalg.norm(psi)

    dipole_states = []
    for dip in dips:
        dipole = cupyx_sp.csr_matrix(sp.csr_matrix(dip, dtype=dtype))
        dipole_states.append(dipole @ psi)
        del dipole
    a0 = cp.stack(dipole_states, axis=1)

    if center_dipoles:
        expectations = cp.conjugate(psi) @ a0
        a0 = a0 - psi[:, None] * expectations[None, :]

    a1 = hamiltonian @ a0
    moments = cp.empty((len(dips), n_moments), dtype=dtype)
    moments[:, 0] = cp.sum(cp.conjugate(a0) * a0, axis=0)
    moments[:, 1] = cp.sum(cp.conjugate(a0) * a1, axis=0)

    previous, current = a0, a1
    for i in range(1, n_moments // 2):
        following = 2. * (hamiltonian @ current) - previous
        previous, current = current, following
        moments[:, 2*i] = (
            2. * cp.sum(cp.conjugate(previous) * previous, axis=0)
            - moments[:, 0]
        )
        moments[:, 2*i+1] = (
            2. * cp.sum(cp.conjugate(current) * previous, axis=0)
            - moments[:, 1]
        )
    result = cp.asnumpy(moments)
    cp.cuda.Stream.null.synchronize()
    cp.get_default_memory_pool().free_all_blocks()
    cp.get_default_pinned_memory_pool().free_all_blocks()
    return result


def _to_torch_csr(matrix, dtype, device):
    """Transfer a SciPy sparse matrix to a Torch CSR tensor."""
    matrix = sp.csr_matrix(matrix)
    crow_indices = torch.as_tensor(
        np.asarray(matrix.indptr, dtype=np.int64), device=device
    )
    column_indices = torch.as_tensor(
        np.asarray(matrix.indices, dtype=np.int64), device=device
    )
    values = torch.as_tensor(
        np.asarray(matrix.data, dtype=dtype), device=device
    )
    return torch.sparse_csr_tensor(
        crow_indices,
        column_indices,
        values,
        size=matrix.shape,
        device=device,
    )


def _torch_device_label(device):
    """Return a publication log label for the actual Torch execution device."""
    if device.type != "cuda":
        return "Torch CPU" if device.type == "cpu" else str(device)
    index = torch.cuda.current_device() if device.index is None else device.index
    name = torch.cuda.get_device_name(index)
    capability = torch.cuda.get_device_capability(index)
    return (
        f"Torch CUDA device cuda:{index} ({name}, "
        f"compute capability {capability[0]}.{capability[1]})"
    )


def correlation_moments(H_tilde, dips, psi0, n_moments,
                        center_dipoles=True, device="cupy"):
    """Compute moments with NumPy, CuPy, Torch CPU, or Torch CUDA operations."""
    requested_device = device
    if isinstance(device, str) and device.lower() == "cupy":
        try:
            return _correlation_moments_cupy(
                H_tilde, dips, psi0, n_moments, center_dipoles
            )
        except RuntimeError as error:
            print(
                "CuPy requested for KPM correlation moments but unavailable; "
                f"fallback to Torch CUDA/CPU path: {error}"
            )
            device = "cuda"
    use_torch_cpu = isinstance(device, str) and device.lower() == "torch_cpu"
    device = torch.device("cpu" if use_torch_cpu else device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA requested for KPM correlation moments but unavailable; fallback to CPU.")
        device = torch.device("cpu")
    if device.type == "cpu" and not use_torch_cpu:
        print(
            "KPM correlation moments backend: NumPy/SciPy CPU "
            f"(requested device={requested_device})."
        )
        return _correlation_moments_cpu(
            H_tilde, dips, psi0, n_moments, center_dipoles
        )
    if device.type != "cuda" and not use_torch_cpu:
        raise ValueError(
            f"Unsupported correlation-moment device {device}; use 'cpu', "
            "'cupy', 'torch_cpu', or 'cuda'."
        )
    print(
        "KPM correlation moments backend: "
        f"{_torch_device_label(device)} (requested device={requested_device})."
    )

    psi0 = np.asarray(psi0).reshape(-1)
    dtype = np.result_type(
        H_tilde.dtype,
        psi0.dtype,
        *(dip.dtype for dip in dips),
    )
    torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype

    # Torch sparse matrix multiplication requires matching sparse and dense
    # dtypes, so all operators and states use the NumPy recurrence's result type.
    with torch.inference_mode():
        hamiltonian = _to_torch_csr(H_tilde, dtype, device)
        psi = torch.as_tensor(psi0, dtype=torch_dtype, device=device)
        psi = psi / torch.linalg.vector_norm(psi)

        dipole_states = []
        for dip in dips:
            dipole = _to_torch_csr(dip, dtype, device)
            dipole_states.append(
                torch.sparse.mm(dipole, psi[:, None]).squeeze(1)
            )
            del dipole
        a0 = torch.stack(dipole_states, dim=1)

        if center_dipoles:
            expectations = torch.conj(psi) @ a0
            a0 = a0 - psi[:, None] * expectations[None, :]

        a1 = torch.sparse.mm(hamiltonian, a0)
        moments = torch.empty(
            (len(dips), n_moments), dtype=torch_dtype, device=device
        )
        moments[:, 0] = torch.sum(torch.conj(a0) * a0, dim=0)
        moments[:, 1] = torch.sum(torch.conj(a0) * a1, dim=0)

        previous, current = a0, a1
        for i in range(1, n_moments // 2):
            following = 2. * torch.sparse.mm(hamiltonian, current) - previous
            previous, current = current, following
            moments[:, 2*i] = (
                2. * torch.sum(torch.conj(previous) * previous, dim=0)
                - moments[:, 0]
            )
            moments[:, 2*i+1] = (
                2. * torch.sum(torch.conj(current) * previous, dim=0)
                - moments[:, 1]
            )

        return moments.cpu().numpy()


@dataclass
class KPM:
    H: sp.csr_matrix
    kernel: str='Jackson'
    N_random: int=20
    N_moments: int=100
    N_division: int=1000
    H_scale: Optional[float]=None
    H_center: Optional[float]=None
    alpha: float=0.4
    info: bool=True
    seed: int=42
    lorentz_lambda: float=3. 
    device: str='cupy'

    def __post_init__(self):
        assert self.N_moments%2 == 0, 'Error: N_moments must be even.'
        assert self.N_moments > 3, 'Error: N_moments must be grater than 3.'
        assert self.alpha > 0., 'Error: alpha must be positive.'

        self.shape = self.H.shape
        self.N_site = self.shape[0]
        self.dtype = self.H.dtype

        self.H_tilde = self._prep_Hamiltonian()

        if self.kernel == 'Jackson':
            self.kernel = self._Jackson()
        elif self.kernel == 'Dirichlet':
            self.kernel = self._Dirichlet()
        elif self.kernel == 'Lorentz':
            self.kernel = self._Lorentz()
        else:
            print("Error: kernel must be 'Jackson', 'Lorentz' or 'Dirichlet'.")
            sys.exit()


    # =======================================================================================================
    def _prep_Hamiltonian(self):
        if self.H_center is not None:
            H_tilde = self.H - sp.diags([self.H_center], shape=self.shape)
        else:
            H_tilde = self.H.copy()
            self.H_center = 0.

        if self.H_scale is None:
            s = time.time()
            Emax, _ = spla.eigsh(H_tilde, k=1)
            self.H_scale = np.abs(Emax[0])
            # if self.info:
                # print('maximum eigenvalue = {:.4g}, computation time = {:.4g} [s]'.format(self.H_scale, time.time()-s))
        self.H_scale *= 1. + self.alpha

        return H_tilde /self.H_scale


    def _Jackson(self):
        N = self.N_moments
        phase = np.pi /(N+1)
        g = [
            1/(N+1) *( (N-n+1)*np.cos(n*phase) + np.sin(n*phase) /np.tan(phase) ) for n in range(N)
        ]
        return np.array(g, dtype=self.dtype)

    def _Dirichlet(self):
        return np.ones(self.N_moments, dtype=self.dtype)

    def _Lorentz(self):
        N = self.N_moments
        lamb = self.lorentz_lambda
        g = [
            np.sinh(lamb *(1 - n/N)) /np.sinh(lamb) for n in range(N)
        ]
        return np.array(g, dtype=self.dtype)


    # =======================================================================================================
    def _get_moments(self, local=False, site=0):
        if local:
            a0 = np.zeros(self.N_site, dtype=self.dtype)
            a0[site] = 1.
        else:
            a0 = self.rng.normal(size=self.N_site)
            a0 /= la.norm(a0)
        a1 = self.H_tilde @a0
        a = deque([a0,a1])
        mu_list = np.empty(self.N_moments, dtype=self.dtype)
        mu_list[0] = 1.
        mu_list[1] = np.conjugate(a0) @a1
        for i in range(1, self.N_moments//2):
            # a: [a_n-1, a_n] -> [a_n-1, a_n, a_n+1] -> [a_n, a_n+1]
            a.append( 2.*(self.H_tilde @a[1]) - a[0] )
            a.popleft()
            mu_list[2*i] = 2.*(np.conjugate(a[0]) @a[0]) - mu_list[0]
            mu_list[2*i+1] = 2.*(np.conjugate(a[1]) @a[0]) - mu_list[1]
        return mu_list

    def _get_moments_w_operator(self, A, local=False, site=0):
        if local:
            a0 = np.zeros(self.N_site, dtype=self.dtype)
            a0[site] = 1.
        else:
            a0 = self.rng.normal(size=self.N_site)
            a0 /= la.norm(a0)
        a1 = self.H_tilde @a0
        a = deque([a0,a1])
        a0_bra = np.conjugate(a0).T
        mu_list = np.empty(self.N_moments, dtype=self.dtype)
        mu_list[0] = a0_bra @A @a0
        mu_list[1] = a0_bra @A @a1
        for i in range(2, self.N_moments):
            # a: [a_n-1, a_n] -> [a_n-1, a_n, a_n+1] -> [a_n, a_n+1]
            a.append( 2.*(self.H_tilde @a[1]) - a[0] )
            a.popleft()
            mu_list[i] = a0_bra @A @a[1] 
        return mu_list

    def _get_moments_ij(self, i, j):
        a0 = np.zeros(self.N_site, dtype=self.dtype)
        a0[i] = 1.
        b = np.zeros(self.N_site, dtype=self.dtype)
        b[j] = 1.
        a1 = self.H_tilde @a0
        a = deque([a0,a1])
        b_bra = np.conjugate(b).T
        mu_list = np.empty(self.N_moments, dtype=self.dtype)
        mu_list[0] = b_bra @a0
        mu_list[1] = b_bra @a1
        for i in range(1, self.N_moments//2):
            # a: [a_n-1, a_n] -> [a_n-1, a_n, a_n+1] -> [a_n, a_n+1]
            a.append( 2.*(self.H_tilde @a[1]) - a[0] )
            a.popleft()
            mu_list[i] = b_bra @a[1] 
        return mu_list
    
    def _get_moments_dynamical_correlation_at_zero_temperature_A_B(self, dip, psi0, local=False, site=0):
        return correlation_moments(
            self.H_tilde, [dip], psi0, self.N_moments,
            center_dipoles=True, device=self.device
        )[0]

    def _get_moments_dynamical_correlation_many(self, dips, psi0):
        """Compute correlation moments for several operators in one recurrence."""
        return correlation_moments(
            self.H_tilde, dips, psi0, self.N_moments,
            center_dipoles=True, device=self.device
        )


    def _get_spectrum(self, x):
        if x is None:
            x = np.linspace(-0.99, 0.99, self.N_division)
        else:
            assert len(x) == self.N_division, 'Error: length of x must be {}'.format(self.N_division)
            x = (x - self.H_center) /self.H_scale
            assert np.max(np.abs(x)) < 0.995, 'Error: The range of x is not appropriate.'
        
        T = deque([
            np.ones(self.N_division, dtype=self.dtype), 
            x.copy()
        ])
        spec = self.moments[0] *self.kernel[0] *T[0] \
            + 2 *self.moments[1] *self.kernel[1] *T[1]
        for mu, g in zip(self.moments[2:], self.kernel[2:]):
            T.append( 2 *x *T[1] - T[0] )
            T.popleft()
            spec += 2 *mu *g *T[1]
        spec /= np.pi *np.sqrt(1 - x*x)
        return spec
        

    # =======================================================================================================
    def get_DOS(self, x=None):
        self.rng = np.random.default_rng(self.seed)
        self.moments = np.zeros(self.N_moments, dtype=self.dtype)
        for _ in range(self.N_random):
            self.moments += self._get_moments()
        self.moments /= self.N_random
        DOS = self._get_spectrum(x)
        if self.dtype == np.complex128:
            print('maximum of imaginaly part of DOS = {:.3g}'.format(np.max(np.imag(DOS))))
            DOS = np.real(DOS)
        return DOS

    def get_LDOS(self, x=None, site=0):
        self.moments = self._get_moments(local=True, site=site)
        LDOS = self._get_spectrum(x)
        if self.dtype == np.complex128:
            if np.max(np.imag(LDOS)) > 1e-8:
                print('maximum of imaginaly part of LDOS = {:.3g}'.format(np.max(np.imag(LDOS))))
            LDOS = np.real(LDOS)
        return LDOS
    
    def get_corr_DOS(self, dip, psi0, x=None):
        self.moments = self._get_moments_dynamical_correlation_at_zero_temperature_A_B(dip,psi0)
        DOS = self._get_spectrum(x)
        if self.dtype == np.complex128:
            # print('maximum of imaginaly part of DOS = {:.3g}'.format(np.max(np.imag(DOS))))
            DOS = np.real(DOS)
        return DOS

    def get_corr_DOS_many(self, dips, psi0, x=None):
        """Return spectra for several operators propagated as one dense block."""
        moments = self._get_moments_dynamical_correlation_many(dips, psi0)
        spectra = []
        for operator_moments in moments:
            self.moments = operator_moments
            spectra.append(self._get_spectrum(x))
        spectra = np.asarray(spectra)
        if self.dtype == np.complex128:
            spectra = np.real(spectra)
        self.moments = moments
        return spectra
    
    def get_corr_DOS_input_moments(self, moments, x=None):
        self.moments = moments
        DOS = self._get_spectrum(x)
        if self.dtype == np.complex128:
            # print('maximum of imaginaly part of DOS = {:.3g}'.format(np.max(np.imag(DOS))))
            DOS = np.real(DOS)
        return DOS

    def get_spectrum_w_operator(self, A, x=None, local=False, site=0):
        assert A.shape == self.shape, 'Shape of A doesn\'t match. A.shape must be {}'.format(self.shape) 
        
        if local:
            self.moments = self._get_moments_w_operator(A, local=True, site=site)
        else:
            self.rng = np.random.default_rng(self.seed)
            self.moments = np.zeros(self.N_moments, dtype=self.dtype)
            for _ in range(self.N_random):
                self.moments += self._get_moments_w_operator(A)
            self.moments /= self.N_random

        spec = self._get_spectrum(x)
        return spec
