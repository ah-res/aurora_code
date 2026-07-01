import numpy as np
from snqs_kpm.kpm import KPM
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
import matplotlib.pyplot as plt
import h5py
import pickle
import netket as nk
from snqs_kpm.chem import get_n_qubits_k_terms
import scipy.sparse.linalg as spla
import time
import math
import os
import json
import warnings
from snqs_kpm.ops import PauliStrings
# parameters = {
#     'figure.figsize': (7,5),
#     'font.family': 'Times New Roman',
#     'mathtext.fontset': 'stix',
#     'mathtext.default': 'it',
#     'axes.labelsize': 24,
#     'axes.titlesize': 26,
#     'xtick.labelsize': 20,
#     'ytick.labelsize': 20
# }
# plt.rcParams.update(parameters)

tps = ["vmc_energy","ccsd_energy", "fci_energy"]
hartree_to_eV = 27.211386245988


def _nonnegative_spectra(spectra, tolerance=1e-6):
    """Drop numerical negative ringing without reflecting it above zero."""
    spectra = np.real_if_close(np.asarray(spectra), tol=1000).real
    scale = np.max(np.abs(spectra), axis=-1, keepdims=True)
    scale = np.where(scale > 0, scale, 1.0)
    if np.any(spectra < -tolerance * scale):
        warnings.warn(
            "Spectrum contains negative weight above numerical tolerance; "
            "clipping it instead of converting it with abs()."
        )
    return np.clip(spectra, 0.0, None)


def postprocess_spectrum(energy_eV, directional_spectra, xlim=50,
                         n_points=1000, broadening_eV=0.136):
    """Combine directions, interpolate, broaden, and peak-normalize a spectrum."""
    energy_eV = np.asarray(energy_eV).reshape(-1)
    spectra = _nonnegative_spectra(directional_spectra)
    total = np.sum(spectra, axis=0)
    order = np.argsort(energy_eV)
    x_energy = np.linspace(0.0, xlim, n_points)
    raw = np.interp(x_energy, energy_eV[order], total[order], left=0.0, right=0.0)
    if broadening_eV and broadening_eV > 0:
        spacing = x_energy[1] - x_energy[0]
        intensity = gaussian_filter1d(
            raw, broadening_eV / spacing, mode="constant", cval=0.0
        )
    else:
        intensity = raw.copy()
    maximum = np.max(intensity)
    if maximum <= 0:
        raise ValueError("The processed spectrum has no positive intensity.")
    return x_energy, intensity / maximum, raw

def get_from_file(property_name,path):
    """Helper routine to re-open HDF5 file and pull out single property

    Args:
        property_name: Property name to load from self.filename

    Returns:
        The data located at file[property_name] for the HDF5 file at
            self.filename. Returns None if the key is not found in the
            file.
    """
    try:
        with h5py.File(path+".hdf5", "r") as f:
            data = f[property_name][...]
    except KeyError:
        data = None
    except IOError:
        data = None
    return data

def get_absorption_spectrum(ham,dip,psi0,N_random=20,H_scale=None, N_moments=4000, N_division=8000):
    kpm = KPM(ham, N_random=N_random, N_moments=N_moments, N_division=N_division, kernel='Jackson',H_scale=H_scale)
    energy = np.linspace(-kpm.H_scale*0.95,kpm.H_scale*0.95,kpm.N_division)
    dE = energy[1] - energy[0]
    dos = kpm.get_corr_DOS(dip, psi0.ravel(), energy)
    dos /= np.sum(dos*dE)
    return energy, dos


def _physical_sector_indices(hi, n_alpha, n_beta):
    """Return full-Fock indices in a fixed alpha/beta electron sector."""
    states = np.asarray(hi.all_states())
    sector_mask = (
        (np.sum(states[:, 0::2], axis=1) == n_alpha)
        & (np.sum(states[:, 1::2], axis=1) == n_beta)
    )
    sector_states = states[sector_mask]
    if sector_states.shape[0] == 0:
        raise ValueError(
            f"The requested electron sector ({n_alpha} alpha, {n_beta} beta) "
            "contains no basis states."
        )
    return np.asarray(hi.states_to_numbers(sector_states), dtype=np.intp)


def _active_electron_sector(main_path, n_qubits, n_electrons=None,
                            n_alpha=None, n_beta=None):
    """Resolve the physical electron sector from arguments or saved metadata."""
    metadata_path = main_path + "_active_space.json"
    if os.path.exists(metadata_path):
        with open(metadata_path) as metadata_file:
            metadata = json.load(metadata_file)
        if n_electrons is None:
            n_electrons = int(metadata["active_electrons"])
        if n_alpha is None and n_beta is None:
            n_alpha = int(metadata["n_alpha"])
            n_beta = int(metadata["n_beta"])

    metadata_path = main_path + "_active_electrons.npy"
    if n_electrons is None and os.path.exists(metadata_path):
        n_electrons = int(np.load(metadata_path).item())

    if n_electrons is None:
        n_electrons = int(np.asarray(
            get_from_file("n_electrons", main_path)
        ).item())
        n_orbitals = int(np.asarray(
            get_from_file("n_orbitals", main_path)
        ).item())
        if n_qubits != 2 * n_orbitals:
            raise ValueError(
                "Active-electron metadata is missing for a reduced orbital "
                "space. Regenerate the molecular data or pass n_electrons."
            )

    if n_alpha is None and n_beta is None:
        if n_electrons % 2:
            raise ValueError(
                "Odd-electron systems require explicit n_alpha and n_beta."
            )
        n_alpha = n_beta = n_electrons // 2
    elif n_alpha is None or n_beta is None:
        raise ValueError("Specify both n_alpha and n_beta, or neither.")

    if n_alpha + n_beta != n_electrons:
        raise ValueError(
            "n_alpha + n_beta must equal the active electron count."
        )
    return int(n_alpha), int(n_beta)


def load_data(mol_name, use_ham_sp=None, lanczos=True, n_electrons=None,
              n_alpha=None, n_beta=None, path_root="./molecules"):
    main_path = os.path.join(path_root, mol_name, mol_name)
    
    # # e_gs = get_from_file(tps[2], main_path)
    # HSC = np.load(main_path+"_HSC.npy")

    with open(main_path+"_qubit_hamiltonian.pkl",'rb') as f:
        qubit_ham = pickle.load(f)
    with open(main_path+"_qubit_dipole_series.pkl",'rb') as f:
        qubit_dip = pickle.load(f)


    n_qubits, _ = get_n_qubits_k_terms(qubit_ham)
    hi = nk.hilbert.Fock(n_max=1, N=n_qubits)

    if use_ham_sp is None:
        use_ham_sp = (
            os.path.exists(main_path + "_ham_sp.pkl")
            and os.path.exists(main_path + "_dip_sp_XYZ.pkl")
        )

    if use_ham_sp:
        with open(main_path+"_ham_sp.pkl",'rb') as f:
            ham_sp = pickle.load(f)

        with open(main_path+"_dip_sp_XYZ.pkl",'rb') as f:
            dip_sp_XYZ = pickle.load(f)
    else:
        ham = PauliStrings.from_snqs_kpm(hi,qubit_ham)

        ham_sp = ham.to_sparse()

        dip_sp_XYZ =[]
        for i in range(len(qubit_dip)):
            dip_sp_XYZ.append(PauliStrings.from_snqs_kpm(hi,qubit_dip[i]).to_sparse())

    n_alpha, n_beta = _active_electron_sector(
        main_path,
        n_qubits,
        n_electrons=n_electrons,
        n_alpha=n_alpha,
        n_beta=n_beta,
    )
    sector_indices = _physical_sector_indices(hi, n_alpha, n_beta)
    full_dimension = 2 ** n_qubits
    if ham_sp.shape[0] == full_dimension:
        ham_sp = ham_sp[sector_indices][:, sector_indices]
        dip_sp_XYZ = [
            dip[sector_indices][:, sector_indices]
            for dip in dip_sp_XYZ
        ]
    elif ham_sp.shape[0] != sector_indices.size:
        raise ValueError(
            f"Sparse matrix dimension {ham_sp.shape[0]} is incompatible with "
            f"the full ({full_dimension}) and selected "
            f"({sector_indices.size}) Hilbert spaces."
        )

    if lanczos:
        eigenvalues, psi0 = spla.eigsh(ham_sp, k=1, which="SA")
        # ``eigsh`` always returns its eigenvalues as an array, including when
        # only one eigenpair is requested.  Expose the ground-state energy as
        # a scalar: callers use it for scalar sizing calculations and subtract
        # it from one-dimensional energy grids.
        e_gs = eigenvalues[0].item()
        return ham_sp, dip_sp_XYZ, psi0, e_gs
    else:
        return ham_sp, dip_sp_XYZ
    
    # with open(main_path+f"_moments_XYZ.pkl", 'rb') as f:
    #     moments_XYZ = pickle.load(f)

def KPM_AS(mol_name, XLIM=50, PLOT=False, SAVE=True, n_electrons=None,
           n_alpha=None, n_beta=None, path_root="./molecules",
           broadening_eV=0.136):
    ham_sp, dip_sp_XYZ, psi0, e_gs = load_data(
        mol_name,
        n_electrons=n_electrons,
        n_alpha=n_alpha,
        n_beta=n_beta,
        path_root=path_root,
    )
    N_moments = 400*math.ceil(np.abs(e_gs))
    print(N_moments)
    N_division = 2*N_moments

    kpm = KPM(
        ham_sp,
        N_random=1,
        N_moments=N_moments,
        N_division=N_division,
        kernel='Jackson',
        H_scale=None,
    )
    energy = np.linspace(
        -kpm.H_scale*0.95, kpm.H_scale*0.95, kpm.N_division
    )
    spectra = kpm.get_corr_DOS_many(dip_sp_XYZ, psi0.ravel(), energy)
    x_energy, y_intensity, raw_intensity = postprocess_spectrum(
        (energy-e_gs)*hartree_to_eV,
        spectra,
        xlim=XLIM,
        broadening_eV=broadening_eV,
    )

    if SAVE:
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_energy.npy"), x_energy)
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_intensity.npy"), y_intensity)
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_intensity_raw.npy"), raw_intensity)

    return x_energy, y_intensity


    



# def get_spe_exact(mol_name,ham_sp,dip_sp,psi0,e_gs,qubit_dip, XLIM = 3*hartree_to_eV, PLOT=False, SAVE=True):
#     epsilon = []
#     intensity = []
#     for i in range(len(qubit_dip)):
#         e, i = get_absorption_spectrum(ham_sp,dip_sp,psi0)
#         epsilon.append(e)
#         intensity.append(i)
    
#     x_energy = (epsilon[0]-e_gs)*hartree_to_eV
#     dum = 0
#     for i in range(len(intensity)):
#         dum+=np.abs(intensity[i])
#     y_intensity = dum/np.max(dum)

#     if PLOT:
#         plt.figure(dpi=350)
#         plt.plot(x_energy, y_intensity,'-',c='k',lw=2)
#         plt.xlim(0,XLIM)
#         plt.tick_params(axis='both', which='both', direction='in', top=True, right=True, length=10, width=1, labelsize=20)
#         plt.xlabel(r"Energy[eV]")
#         plt.ylabel(r"Intensity")
#         plt.title(f"{mol_name}")
    
#     if SAVE:
#         np.save(f"../molecules/{mol_name}/{mol_name}_energy_exact.npy", x_energy)
#         np.save(f"../molecules/{mol_name}/{mol_name}_instity_exact.npy", y_intensity)

#     return x_energy, y_intensity


def get_e_dos_input_moments(ham,moments,HSC_value,N_moments=2000,
                            N_division=8000, normalize=False):

    kpm = KPM(ham, N_random=20, N_moments=N_moments, N_division=N_division, kernel='Jackson', H_scale=HSC_value)
    energy = np.linspace(-kpm.H_scale*0.95,kpm.H_scale*0.95,kpm.N_division)
    dE = energy[1] - energy[0]
    dos = kpm.get_corr_DOS_input_moments(moments, energy)
    if normalize:
        dos /= np.sum(dos*dE)
    return energy, dos


def gaussian(x, A, mu, sigma):
    return A * np.exp(-(x - mu)**2 / (2 * sigma**2))

def multi_gaussian(x, peaks, sigma):
    return sum(gaussian(x, A, mu, sigma) for mu, A in peaks)

def gaussian_delta(x, sigma):
    return (1 / (sigma * np.sqrt(2 * np.pi))) * np.exp(-0.5 * (x / sigma) ** 2)

# 定义主函数

def spectral_density(e_input, e_gs, psi_gs, dip_X, sigma):
    """
    计算光谱密度函数 2π ∑_n ⟨n | μ_x | o⟩^2 δ(ω_n - ω_o)
    
    参数:
    omega_o (float): 基态频率

    matrix_elements (list of float): 矩阵元 ⟨n | μ_x | o⟩

    omega_ns (list of float): 激发态频率

    sigma (float): 高斯函数的标准差，用于近似δ函数

    返回:
    float: 光谱密度

    """
    return spectral_density_many(
        e_input, e_gs, psi_gs, [dip_X], sigma
    )[0]


def spectral_density_many(e_input, eigenvalues, eigenvectors, dipoles, sigma):
    """Evaluate spectral densities for multiple dipoles in one matrix operation."""
    input_is_scalar = np.ndim(e_input) == 0
    e_input = np.atleast_1d(e_input)
    ground_index = np.argmin(eigenvalues)
    ground_state = eigenvectors[:, ground_index]
    dipole_states = np.column_stack([
        dipole @ ground_state for dipole in dipoles
    ])
    transition_weights = np.abs(eigenvectors.conj().T @ dipole_states) ** 2
    transition_weights[ground_index, :] = 0.0
    broadened = gaussian_delta(
        eigenvalues[:, None] - eigenvalues[ground_index]
        - e_input[None, :],
        sigma,
    )
    densities = 2 * np.pi * transition_weights.T @ broadened
    if input_is_scalar:
        return densities[:, 0]
    return densities

def FCI_AS(mol_name, k=1001, XLIM=50, PLOT=False, SAVE=True,
           n_electrons=None, n_alpha=None, n_beta=None,
           path_root="./molecules", broadening_eV=0.136):
    ham_sp, dip_sp_XYZ = load_data(
        mol_name,
        lanczos=False,
        n_electrons=n_electrons,
        n_alpha=n_alpha,
        n_beta=n_beta,
        path_root=path_root,
    )
    if k >= ham_sp.shape[0]:
        e_gs_s, psi_gs_s = np.linalg.eigh(ham_sp.toarray())
    else:
        e_gs_s, psi_gs_s = spla.eigsh(ham_sp, k=k, which="SA")
    omega = np.linspace(0, XLIM, 1000)/hartree_to_eV
    x_energy = omega*hartree_to_eV
    directional_intensity = spectral_density_many(
        omega, e_gs_s, psi_gs_s, dip_sp_XYZ,
        sigma=broadening_eV / hartree_to_eV,
    )
    intensity = np.sum(_nonnegative_spectra(directional_intensity), axis=0)
    if PLOT:
        for label, component in zip("XYZ", directional_intensity):
            plt.plot(x_energy, component.reshape(-1), label=label)
        plt.plot(x_energy,intensity.reshape(-1),label="tot.")
        plt.xlim(0,XLIM)
    intensity = intensity/np.max(intensity)
    if SAVE:
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_e_g_excited.npy"), e_gs_s)
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_energy_fci.npy"), x_energy)
        np.save(os.path.join(path_root, mol_name, f"{mol_name}_intensity_fci.npy"), intensity)
    return x_energy, intensity

def load_data_traditional(mol_name, N_moments=2000, N_division=8000,use_ham_sp=True):
    main_path = f"./molecules/{mol_name}/{mol_name}"
    e_gs = get_from_file(tps[2], main_path)
    HSC = np.load(main_path+"_HSC.npy")

    with open(main_path+"_qubit_hamiltonian.pkl",'rb') as f:
        qubit_ham = pickle.load(f)
    with open(main_path+"_qubit_dipole_series.pkl",'rb') as f:
        qubit_dip = pickle.load(f)

    if use_ham_sp:
        with open(main_path+"_ham_sp.pkl",'rb') as f:
            ham_sp = pickle.load(f)

        with open(main_path+"_dip_sp_XYZ.pkl",'rb') as f:
            dip_sp_XYZ = pickle.load(f)
    else:
        n_qubits, n_terms = get_n_qubits_k_terms(qubit_ham)
        hi = nk.hilbert.Fock(n_max=1, N=n_qubits)
        ham = PauliStrings.from_snqs_kpm(hi,qubit_ham)

        ham_sp = ham.to_sparse()

        dip_sp_XYZ =[]
        for i in range(len(qubit_dip)):
            dip_sp_XYZ.append(PauliStrings.from_snqs_kpm(hi,qubit_dip[i]))
    
    with open(main_path+f"_moments_XYZ.pkl", 'rb') as f:
        moments_XYZ = pickle.load(f)

    return ham_sp, dip_sp_XYZ, moments_XYZ, e_gs, HSC



    

def get_spe_exact(mol_name,e_gs,energy,dos,XLIM=50,sigma_initial=0.1,height=0.001,distance=5,PLOT_exact=False,PLOT_kpm=False,SAVE_exact=True,SAVE_kpm=True):
    epsilon = []
    intensity = []
    for i in range(len(energy)):
        epsilon.append(energy[i])
        intensity.append(dos[i])

    hartree_to_eV = 27.211386245988

    x_energy = (epsilon[0]-e_gs)*hartree_to_eV
    dum = 0
    for i in range(len(intensity)):
        dum+=np.abs(intensity[i])
    y_intensity = dum/np.max(dum)

    if PLOT_exact:
        plt.figure(dpi=350)
        plt.plot(x_energy, y_intensity,'-',c='k',lw=2)
        plt.xlim(0,XLIM)
        # plt.xlim(0,10)
        plt.tick_params(axis='both', which='both', direction='in', top=True, right=True, length=10, width=1, labelsize=20)
        plt.xlabel(r"Energy[eV]")
        plt.ylabel(r"Intensity")
        plt.title(f"{mol_name}")
        plt.tight_layout()
        plt.savefig(f"./molecules/{mol_name}/{mol_name}_absorption_spectrum_exact.pdf", format='pdf')
        plt.savefig(f"../molecules/{mol_name}/{mol_name}_absorption_spectrum_exact.png", format='png')

    if SAVE_exact:
        np.save(f"./molecules/{mol_name}/{mol_name}_energy_exact.npy", x_energy)
        np.save(f"./molecules/{mol_name}/{mol_name}_intensity_exact.npy", y_intensity)


    peaks, _ = find_peaks(y_intensity, height=height, distance=distance)

    peak_x_dum = x_energy[peaks]
    peak_y_dum = y_intensity[peaks]
    indices = np.where(peak_x_dum > 0.5)
    peak_x = peak_x_dum[indices]
    peak_y = peak_y_dum[indices]

    peaks = np.array([peak_x,peak_y]).T
    x_range = np.linspace(0, XLIM, 1000)
    y_smoothed = multi_gaussian(x_range, peaks, sigma_initial)

    if PLOT_kpm:
        plt.figure(dpi=350)
        plt.plot(x_range, y_smoothed/np.max(y_smoothed),'-',c='k',lw=2)
        plt.xlim(0,XLIM)
        plt.tick_params(axis='both', which='both', direction='in', top=True, right=True, length=10, width=1, labelsize=20)
        plt.xlabel(r"Energy[eV]")
        plt.ylabel(r"Intensity")
        plt.title(f"{mol_name}")
        plt.tight_layout()
        plt.savefig(f"./molecules/{mol_name}/{mol_name}_absorption_spectrum_kpm.pdf", format='pdf')
        plt.savefig(f"./molecules/{mol_name}/{mol_name}_absorption_spectrum_kpm.png", format='png')


    if SAVE_kpm:
        np.save(f"./molecules/{mol_name}/{mol_name}_energy_kpm.npy", x_range)
        np.save(f"./molecules/{mol_name}/{mol_name}_intensity_kpm.npy", y_smoothed/np.max(y_smoothed))


def get_spe(mol_name, ham_sp, moments_XYZ, e_gs, HSC, N_moments,
            N_division=8000, XLIM=50, height=0.001, PLOT=False,
            SAVE=False, broadening_eV=0.136):
    N_division = 2*N_moments
    epsilon = []
    intensity = []
    for component_moments in moments_XYZ:
        component_energy, component_intensity = get_e_dos_input_moments(
            ham_sp, component_moments, HSC, N_moments, N_division
        )
        epsilon.append(component_energy)
        intensity.append(component_intensity)

    x_range, y_smoothed, raw_intensity = postprocess_spectrum(
        (epsilon[0]-e_gs)*hartree_to_eV,
        intensity,
        xlim=XLIM,
        broadening_eV=broadening_eV,
    )

    if PLOT:
        plt.figure(dpi=350)
        plt.plot(x_range, y_smoothed,'-',c='k',lw=2)
        plt.xlim(0,XLIM)
        plt.tick_params(axis='both', which='both', direction='in', top=True, right=True, length=10, width=1, labelsize=20)
        plt.xlabel(r"Energy[eV]")
        plt.ylabel(r"Intensity")
        plt.title(f"{mol_name}")
        plt.tight_layout()
        plt.savefig(f"./molecules/{mol_name}/{mol_name}_spe.pdf", format='pdf')
        plt.savefig(f"./molecules/{mol_name}/{mol_name}_spe.png", format='png')
    
    if SAVE:
        np.save(f"./molecules/{mol_name}/{mol_name}_eps_nqs.npy", x_range)
        np.save(f"./molecules/{mol_name}/{mol_name}_inst_nqs.npy", y_smoothed)
        np.save(f"./molecules/{mol_name}/{mol_name}_inst_nqs_raw.npy", raw_intensity)

    return x_range, y_smoothed
