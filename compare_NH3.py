"""Plot NH3 spectra produced by example.py and the PySCF TDDFT runs."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
EXAMPLE_RESULTS = ROOT / "result" / "NH3_sto-3g_8_7"
PYSCF_RESULTS = ROOT / "pyscf_standard" / "results"
OUTPUT_FILE = ROOT / "compare_NH3.png"


def load_example_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the headerless energy/intensity CSV written by example.py."""
    data = np.loadtxt(path, delimiter=",")
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"Expected two columns in {path}, found shape {data.shape}")
    return data[:, 0], data[:, 1]


def load_pyscf_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load energy and normalized intensity from a PySCF spectrum CSV."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    required_columns = {"energy_eV", "intensity_normalized"}
    if data.dtype.names is None or not required_columns.issubset(data.dtype.names):
        raise ValueError(f"Missing required columns {sorted(required_columns)} in {path}")
    return data["energy_eV"], data["intensity_normalized"]


def main() -> None:
    example_spectra = {
        "KPNQS (KPM)": EXAMPLE_RESULTS / "NH3_sto-3g_8_7_spectral_KPM.csv",
        "FCI": EXAMPLE_RESULTS / "NH3_sto-3g_8_7_spectral_FCI.csv",
    }
    pyscf_spectra = {
        "PySCF FCI (8e, 7o)": PYSCF_RESULTS
        / "NH3_sto3g_fci_8_7"
        / "spectrum.csv",
        "PySCF B3LYP": PYSCF_RESULTS / "NH3_sto3g_b3lyp" / "spectrum.csv",
        "PySCF CAM-B3LYP": PYSCF_RESULTS / "NH3_sto3g_camb3lyp" / "spectrum.csv",
        "PySCF PBE0": PYSCF_RESULTS / "NH3_sto3g_pbe0" / "spectrum.csv",
    }

    # Fail before plotting so a missing calculation is reported with its exact path.
    missing = [path for path in (*example_spectra.values(), *pyscf_spectra.values()) if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing spectrum CSV(s):\n" + "\n".join(map(str, missing)))

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=180)
    for label, path in example_spectra.items():
        energy, intensity = load_example_spectrum(path)
        linestyle = "-" if label == "KPNQS (KPM)" else "--"
        ax.plot(energy, intensity, linestyle=linestyle, linewidth=1.8, label=label)

    for label, path in pyscf_spectra.items():
        energy, intensity = load_pyscf_spectrum(path)
        ax.plot(energy, intensity, linewidth=1.3, alpha=0.85, label=label)

    ax.set_xlim(0, 50)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity (a.u.)")
    ax.set_title("NH3 absorption spectra: KPNQS/FCI vs PySCF benchmarks")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
