"""Focused NH3 CF-MKCT comparison against a fresh PySCF/FCI reference."""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from aurora_mkct import FCI_AS
from aurora_mkct.mkct import MKCT_AS


DATA_NAME = "NH3_sto3g_8_7"
OUTPUT_FILE = "NH3_sto3g_8_7_CFMKCT_PySCF_FCI_comparison.png"
DATA_DIR = Path("molecules") / DATA_NAME


def main() -> None:
    # Recompute rather than loading saved arrays so this check detects stale
    # reference artifacts and exercises the PySCF-operator FCI path directly.
    reference_energy, reference_intensity = FCI_AS(DATA_NAME, SAVE=False)
    energy, intensity = MKCT_AS(DATA_NAME, N_cutoff=256, SAVE=False)
    # KPM_AS fixes a very large hierarchy internally; reuse its persisted output
    # so plotting does not repeat that unchanged, expensive production workflow.
    kpm_energy = np.load(DATA_DIR / f"{DATA_NAME}_energy.npy")
    kpm_intensity = np.load(DATA_DIR / f"{DATA_NAME}_intensity.npy")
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

    # Plot identical grids and broadening so visible differences represent only
    # the finite CF-MKCT hierarchy approximation.
    fig, axis = plt.subplots(figsize=(9, 5.5), dpi=200)
    axis.plot(reference_energy, reference_intensity, "--", color="black",
              linewidth=2.0, label="PySCF/FCI")
    axis.plot(energy, intensity, color="tab:red", linewidth=1.5,
              label="CF-MKCT (N=256)")
    axis.plot(kpm_energy, kpm_intensity, color="tab:blue", linewidth=1.2,
              alpha=0.85, label="KPM")
    axis.set_xlim(0.0, 50.0)
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Excitation energy (eV)")
    axis.set_ylabel("Normalized intensity (a.u.)")
    axis.set_title("NH3/STO-3G (8e, 7o) absorption spectrum")
    axis.grid(alpha=0.2)
    axis.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"comparison plot: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
