"""Compare NH3 spectra produced entirely through the KPNQS workflow."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "result" / "NH3_sto-3g_8_7"
OUTPUT_FILE = ROOT / "compare_NH3.png"


def load_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load a headerless energy/intensity CSV written by the KPNQS workflow."""
    data = np.loadtxt(path, delimiter=",")
    if data.ndim != 2 or data.shape[1] != 2:
        raise ValueError(f"Expected two columns in {path}, found shape {data.shape}")
    if not np.all(np.isfinite(data)):
        raise ValueError(f"Spectrum contains non-finite values: {path}")
    return data[:, 0], data[:, 1]


def main() -> None:
    # These are direct KPNQS outputs. No pyscf_standard reference data is used.
    spectra = {
        "FCI": (
            RESULTS / "NH3_sto-3g_8_7_spectral_FCI.csv",
            {"color": "black", "linestyle": "--", "linewidth": 2.0},
        ),
        "KPNQS — Psi4 operators": (
            RESULTS / "NH3_sto-3g_8_7_spectral_KPM.csv",
            {"color": "tab:blue", "linestyle": "-", "linewidth": 1.8},
        ),
        "KPNQS — PySCF operators": (
            RESULTS / "NH3_sto-3g_8_7_spectral_KPM_PySCF.csv",
            {"color": "tab:orange", "linestyle": "-.", "linewidth": 1.6},
        ),
    }

    missing = [path for path, _ in spectra.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing KPNQS spectrum CSV(s):\n" + "\n".join(map(str, missing))
        )

    fig, ax = plt.subplots(figsize=(9, 5.5), dpi=180)
    for label, (path, style) in spectra.items():
        energy, intensity = load_spectrum(path)
        ax.plot(energy, intensity, label=label, **style)

    ax.set_xlim(0, 50)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity (a.u.)")
    ax.set_title("NH3 absorption spectra from the KPNQS workflow")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUTPUT_FILE, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved comparison plot to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
