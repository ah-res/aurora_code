"""Focused NH3 CF-MKCT comparison against a fresh PySCF/FCI reference."""

import numpy as np

from snqs_kpm import FCI_AS
from snqs_kpm.mkct import MKCT_AS


DATA_NAME = "NH3_sto3g_8_7"


def main() -> None:
    # Recompute rather than loading saved arrays so this check detects stale
    # reference artifacts and exercises the PySCF-operator FCI path directly.
    reference_energy, reference_intensity = FCI_AS(DATA_NAME, SAVE=False)
    energy, intensity = MKCT_AS(DATA_NAME, N_cutoff=256, SAVE=False)
    np.testing.assert_allclose(energy, reference_energy, atol=1e-12, rtol=1e-14)
    maximum_error = float(np.max(np.abs(intensity - reference_intensity)))
    mean_error = float(np.mean(np.abs(intensity - reference_intensity)))
    np.testing.assert_allclose(
        intensity, reference_intensity, atol=1e-8, rtol=1e-8
    )
    print(f"maximum absolute error: {maximum_error:.6e}")
    print(f"mean absolute error: {mean_error:.6e}")
    print(f"CF-MKCT peak: {energy[np.argmax(intensity)]:.7f} eV")
    print(f"PySCF/FCI peak: {reference_energy[np.argmax(reference_intensity)]:.7f} eV")


if __name__ == "__main__":
    main()
