"""Dataset-level helpers for frequency-domain MKCT spectra."""

import os

import numpy as np

from snqs_kpm.kpm.utils_kpm import hartree_to_eV, load_data
from snqs_kpm.mkct.mkctpy import CFMKCT


def MKCT_AS(
    data_name: str,
    N_cutoff=None,
    XLIM: float = 50,
    PLOT: bool = False,
    SAVE: bool = True,
    path_root: str = "./molecules",
    broadening_eV: float = 0.136,
    n_points: int = 1000,
    profile: str = "gaussian",
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a normalized frequency-domain MKCT absorption spectrum.

    Args:
        data_name: Qualified dataset name returned by ``generate_mol_data``.
        N_cutoff: Cutoff order of the MKCT moment hierarchy.
        XLIM: Maximum excitation energy in eV.
        PLOT: Plot the directional and isotropic spectra when true.
        SAVE: Save the energy and normalized isotropic spectrum when true.
        path_root: Root directory containing the molecular dataset.
        broadening_eV: Positive frequency-domain broadening ``eta`` in eV.
        n_points: Number of points in the uniform output grid.
        profile: ``gaussian`` matches FCI_AS; ``lorentzian`` evaluates the
            frequency-domain continued fraction directly.

    Returns:
        The excitation-energy grid in eV and peak-normalized isotropic spectrum.
    """
    if XLIM <= 0:
        raise ValueError("XLIM must be positive.")
    if broadening_eV <= 0:
        raise ValueError("broadening_eV must be positive.")
    if n_points < 2:
        raise ValueError("n_points must be at least 2.")

    ham_sp, dip_sp_XYZ, psi0, e_gs = load_data(
        data_name, path_root=path_root
    )
    # Use at most the FCI reference Krylov dimension by default.  Lower values
    # expose the systematic CF-MKCT truncation requested in the paper.
    N_cutoff = min(256, ham_sp.shape[0]) if N_cutoff is None else N_cutoff
    mkct = CFMKCT(
        H=ham_sp,
        dip_sp_XYZ=dip_sp_XYZ,
        N_cutoff=N_cutoff,
        psi0=psi0.ravel(),
        E0=e_gs,
    )

    # MKCT operates in the Hamiltonian's Hartree units; only the public grid and
    # broadening are specified in eV to match the other spectroscopy helpers.
    x_energy = np.linspace(0.0, float(XLIM), int(n_points))
    result = mkct.spectrum(
        x_energy / hartree_to_eV,
        broadening=broadening_eV / hartree_to_eV,
        profile=profile,
    )
    directional = np.asarray(result["directional"], dtype=float)
    intensity = np.asarray(result["isotropic"], dtype=float)
    maximum = np.max(intensity)
    if not np.isfinite(maximum) or maximum <= mkct.norm_tol:
        raise ValueError("The MKCT spectrum has no finite positive intensity.")
    intensity = intensity / maximum

    if PLOT:
        import matplotlib.pyplot as plt

        labels = "XYZ" if directional.shape[0] == 3 else None
        for index, component in enumerate(directional):
            label = labels[index] if labels is not None else f"direction {index}"
            plt.plot(x_energy, component / maximum, label=label)
        plt.plot(x_energy, intensity, label="isotropic")
        plt.xlim(0.0, XLIM)
        plt.legend()

    if SAVE:
        output_dir = os.path.join(path_root, data_name)
        if not os.path.isdir(output_dir):
            raise FileNotFoundError(f"Dataset directory does not exist: {output_dir}")
        np.save(
            os.path.join(output_dir, f"{data_name}_energy_mkct.npy"),
            x_energy,
        )
        np.save(
            os.path.join(output_dir, f"{data_name}_intensity_mkct.npy"),
            intensity,
        )

    return x_energy, intensity
