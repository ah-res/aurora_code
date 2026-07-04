"""Focused NH3 CF-MKCT comparison against the saved PySCF/FCI reference."""

from pathlib import Path

import numpy as np

from snqs_kpm.mkct import MKCT_AS


DATA_NAME = "NH3_sto3g_8_7"
DATA_DIR = Path("molecules") / DATA_NAME


def main() -> None:
    reference_energy = np.load(DATA_DIR / f"{DATA_NAME}_energy_fci.npy")
    reference_intensity = np.load(DATA_DIR / f"{DATA_NAME}_intensity_fci.npy")
    energy, intensity = MKCT_AS(DATA_NAME, N_cutoff=256, SAVE=False)
    reference = np.interp(energy, reference_energy, reference_intensity)
    maximum_error = float(np.max(np.abs(intensity - reference)))
    mean_error = float(np.mean(np.abs(intensity - reference)))
    np.testing.assert_allclose(intensity, reference, atol=1e-8, rtol=1e-8)
    print(f"maximum absolute error: {maximum_error:.6e}")
    print(f"mean absolute error: {mean_error:.6e}")
    print(f"CF-MKCT peak: {energy[np.argmax(intensity)]:.7f} eV")
    print(f"PySCF/FCI peak: {energy[np.argmax(reference)]:.7f} eV")


if __name__ == "__main__":
    main()
