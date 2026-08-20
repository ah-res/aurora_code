import pandas as pd
import matplotlib.pyplot as plt
import scienceplots
import numpy as np
import os

# ============================================
# SCIENCEPLOTS STYLE
# ============================================

plt.style.use(["nature", "no-latex"])


# ============================================
# SETTINGS
# ============================================

csv_file = "result/vmc_mkct_nqs_elph_spectra_3000/NH3_sto3g_8_7_pyscf/encoders/NH3_sto3g_8_7_pyscf_svd_encoders_f8_r4_m10_hrrel0p01_m2_3_5.csv"

output_dir = "./plots/"
os.makedirs(output_dir, exist_ok=True)

output_file = os.path.join(
    output_dir,
    "svd_macroiteration_convergence.png"
)


# ============================================
# ONLY PLOT THESE COLUMNS
# ============================================

columns_to_plot = {
    "energy_change": "energy change",
    "projector_change": "projector change",
    "dC_aligned": "aligned encoder change",
    "raw_c_change": "raw encoder change",
    "svd_discarded_weight_max": "SVD discarded weight",
}


# ============================================
# READ CSV
# ============================================

df = pd.read_csv(csv_file)

x = pd.to_numeric(
    df["macroiteration"],
    errors="coerce"
).to_numpy(dtype=float)


# ============================================
# CREATE FIGURE
# ============================================

fig, ax = plt.subplots(figsize=(8, 5))


# ============================================
# PLOT
# ============================================

for column, label in columns_to_plot.items():

    if column not in df.columns:
        print(f"Warning: column '{column}' not found.")
        continue

    # Convert to numeric
    y = pd.to_numeric(
        df[column],
        errors="coerce"
    ).to_numpy(dtype=float)

    # Replace inf / -inf with NaN
    # np.where creates a new writable array
    y = np.where(
        np.isfinite(y),
        y,
        np.nan
    )

    ax.plot(
        x,
        y,
        marker="o",
        linestyle="-",
        linewidth=1.8,
        markersize=5,
        label=label
    )


# ============================================
# AXIS SETTINGS
# ============================================

ax.set_xlabel("Macroiteration", fontsize=12)
ax.set_ylabel("Change", fontsize=12)

# Log scale is necessary because these
# quantities span many orders of magnitude
ax.set_yscale("log")

# Integer macroiteration ticks
finite_x = x[np.isfinite(x)]

if len(finite_x) > 0:
    ax.set_xticks(
        np.arange(
            int(np.nanmin(finite_x)),
            int(np.nanmax(finite_x)) + 1
        )
    )

ax.legend(
    fontsize=12,
    frameon=True
)

ax.grid(
    True,
    which="both",
    alpha=0.25
)


# ============================================
# LAYOUT
# ============================================
ax.set_title(
    "SVD Macroiteration Convergence",
    fontsize=15,
    fontweight="bold"
)

plt.tight_layout()


# ============================================
# SAVE
# ============================================

plt.savefig(
    output_file,
    dpi=300,
    bbox_inches="tight"
)

print(f"Plot saved to: {output_file}")


# ============================================
# SHOW
# ============================================

plt.show()