"""Plot the supplied ORCA transition-dipole absorption spectrum."""

import matplotlib.pyplot as plt
import numpy as np


ENERGY_EV = np.array([
    12.911012,
    14.904747,
    14.908232,
    20.434887,
    20.436205,
    21.257031,
    23.645689,
    23.646687,
    26.947511,
    33.759793,
    33.760938,
    36.432700,
])

OSCILLATOR_STRENGTH = np.array([
    0.000355519,
    0.063048972,
    0.062972323,
    0.146106691,
    0.146489287,
    0.000000421,
    1.138904456,
    1.139027730,
    0.336682661,
    0.045872110,
    0.045939652,
    0.287195264,
])


def main() -> None:
    fig, axis = plt.subplots(figsize=(9, 5.5), dpi=200)
    # A stick plot preserves the discrete ORCA transitions without introducing
    # an arbitrary broadening convention.
    axis.vlines(
        ENERGY_EV,
        0.0,
        OSCILLATOR_STRENGTH,
        color="tab:purple",
        linewidth=1.8,
    )
    axis.scatter(
        ENERGY_EV,
        OSCILLATOR_STRENGTH,
        color="tab:purple",
        s=18,
        zorder=3,
    )
    axis.set_xlim(0.0, 50.0)
    axis.set_ylim(bottom=0.0)
    axis.set_xlabel("Excitation energy (eV)")
    axis.set_ylabel("Oscillator strength")
    axis.set_title("ORCA reference absorption spectrum")
    axis.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig("orca_ref.png", bbox_inches="tight")
    plt.close(fig)
    print("Saved ORCA reference spectrum to orca_ref.png")


if __name__ == "__main__":
    main()
