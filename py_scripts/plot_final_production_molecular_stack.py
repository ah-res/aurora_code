#!/usr/bin/env python3
"""Stack final-production FCI, MKCT, and MKCT-NQS spectra by molecule."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


METHODS = (
    ("FCI", "FCI", "FCI"),
    ("MKCT", "MKCT", "MKCT"),
    ("MKCT-NQS", "MKCT_NQS", "MKCT-NQS"),
)

PREFERRED_ORDER = (
    "H2O",
    "NH3",
    "C2",
    "N2",
    "O2",
    "H2S",
    "C6H6",
    "H2_3",
    "H2_2",
    "H2_1",
)


@dataclass(frozen=True)
class SpectrumSet:
    data_name: str
    run_dir: Path
    label: str
    active_electrons: int | None
    ground_energy: float | None
    spectra: dict[str, Path]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a stacked molecular plot from final-production FCI, MKCT, "
            "and MKCT-NQS electronic spectra."
        )
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path("result_smallsystem/final_production_suite"),
        help="Root containing per-dataset final_prod_* result folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result_smallsystem/final_production_suite/molecular_stack"),
        help="Directory for figure exports and audit CSV.",
    )
    parser.add_argument("--prefix", default="final_production_molecular_stack")
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument(
        "--exclude-h2-chain",
        action="store_true",
        help="Exclude H2_1, H2_2, ... chain datasets from the stack.",
    )
    parser.add_argument(
        "--prefer-profile",
        choices=("old", "adaptive"),
        default="old",
        help=(
            "Preferred final_prod profile when --allow-profile-fallback is used. "
            "By default, non-H2 molecules are restricted to old and H2_n to adaptive."
        ),
    )
    parser.add_argument(
        "--allow-profile-fallback",
        action="store_true",
        help="Allow non-H2 molecules to fall back to the non-preferred profile.",
    )
    parser.add_argument(
        "--width-cm",
        type=float,
        default=17.8,
        help="Figure width in centimeters. Default is a two-column manuscript figure.",
    )
    parser.add_argument("--dpi", type=int, default=600)
    return parser.parse_args()


def base_molecule(data_name: str) -> str:
    return data_name.split("_sto3g_", 1)[0]


def formula_label(name: str) -> str:
    """Format simple chemical formulas while leaving active-space text out."""
    if name.startswith("H2_"):
        return rf"H$_2$-{name.split('_', 1)[1]}"

    def repl(match: re.Match[str]) -> str:
        element = match.group(1)
        number = match.group(2)
        return rf"{element}$_{number}$" if number else element

    return re.sub(r"([A-Z][a-z]?)(\d*)", repl, name)


def order_key(item: SpectrumSet) -> tuple[int, str]:
    molecule = base_molecule(item.data_name)
    try:
        rank = PREFERRED_ORDER.index(molecule)
    except ValueError:
        rank = len(PREFERRED_ORDER)
    return rank, item.data_name


def run_profile(run_dir: Path) -> str:
    name = run_dir.name
    if name.endswith("_old"):
        return "old"
    if name.endswith("_adaptive"):
        return "adaptive"
    return "unknown"


def load_metadata(data_name: str, run_dir: Path) -> tuple[int | None, float | None]:
    info_path = run_dir / f"{data_name}_main_total_info.json"
    active_electrons = None
    ground_energy = None
    if info_path.exists():
        with info_path.open() as handle:
            info = json.load(handle)
        active_electrons = info.get("active_electrons")

    active_path = Path("molecules") / data_name / f"{data_name}_active_space.json"
    if active_path.exists():
        with active_path.open() as handle:
            active = json.load(handle)
        active_electrons = active.get("active_electrons", active_electrons)
        # Use the same FCI active-space ground energy for all method overlays.
        ground_energy = active.get("active_fci_energy")
    return active_electrons, ground_energy


def collect_sets(
    suite_root: Path,
    prefer_profile: str,
    exclude_h2_chain: bool,
    allow_profile_fallback: bool,
) -> list[SpectrumSet]:
    sets: list[SpectrumSet] = []
    for dataset_dir in sorted(suite_root.glob("*_pyscf")):
        if not dataset_dir.is_dir():
            continue
        data_name = dataset_dir.name
        molecule = base_molecule(data_name)
        is_h2_chain = re.fullmatch(r"H2_\d+", molecule) is not None
        if exclude_h2_chain and is_h2_chain:
            continue

        candidates = []
        for run_dir in sorted(dataset_dir.glob("final_prod_*")):
            spectra = {}
            for method, token, _label in METHODS:
                # Match the electronic spectra exactly; do not pick ELPH variants.
                matches = sorted(run_dir.glob(f"{data_name}_spectral_{token}_[0-9]*.csv"))
                if matches:
                    spectra[method] = matches[-1]
            if spectra:
                candidates.append((run_profile(run_dir), run_dir, spectra))
        if not candidates:
            continue

        required_profile = "adaptive" if is_h2_chain else "old"
        restricted = [item for item in candidates if item[0] == required_profile]
        if restricted:
            candidates = restricted
        elif not allow_profile_fallback:
            continue

        candidates.sort(key=lambda item: (item[0] != prefer_profile, item[0], item[1].name))
        _profile, run_dir, spectra = candidates[0]
        active_electrons, ground_energy = load_metadata(data_name, run_dir)
        sets.append(
            SpectrumSet(
                data_name=data_name,
                run_dir=run_dir,
                label=formula_label(molecule),
                active_electrons=active_electrons,
                ground_energy=ground_energy,
                spectra=spectra,
            )
        )
    return sorted(sets, key=order_key)


def read_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    energy = []
    intensity = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            energy.append(float(row["energy_eV"]))
            intensity.append(float(row["intensity"]))
    return np.asarray(energy, dtype=float), np.asarray(intensity, dtype=float)


def normalized_curves(item: SpectrumSet, xlim: float) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    raw = {}
    max_intensity = 0.0
    for method, path in item.spectra.items():
        energy, intensity = read_spectrum(path)
        mask = (energy >= 0.0) & (energy <= xlim)
        energy = energy[mask]
        intensity = np.clip(intensity[mask], 0.0, None)
        raw[method] = (energy, intensity)
        if intensity.size:
            max_intensity = max(max_intensity, float(np.nanmax(intensity)))
    if max_intensity <= 0.0:
        max_intensity = 1.0
    return {method: (energy, intensity / max_intensity) for method, (energy, intensity) in raw.items()}


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "axes.labelsize": 10,
            "xtick.labelsize": 8,
            "ytick.labelsize": 9,
            "legend.fontsize": 8,
            "axes.linewidth": 0.65,
            "xtick.major.width": 0.65,
            "ytick.major.width": 0.65,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.top": True,
            "ytick.right": False,
            "axes.spines.right": True,
            "axes.spines.top": True,
        }
    )


def make_plot(items: list[SpectrumSet], output_dir: Path, prefix: str, xlim: float, width_cm: float, dpi: int) -> list[dict[str, str]]:
    if not items:
        raise RuntimeError("No final-production spectra were found.")

    configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)

    row_gap = 1.06
    amplitude = 0.94
    height_cm = max(10.0, 1.25 * len(items) + 2.2)
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54))

    styles = {
        "FCI": {"color": "black", "lw": 0.90, "ls": "--", "zorder": 4},
        "MKCT": {"color": "#0072B2", "lw": 1.10, "ls": (0, (1.2, 1.1)), "zorder": 7},
        "MKCT-NQS": {"color": "#D55E00", "lw": 0.82, "ls": "-", "zorder": 5},
    }
    audit_rows = []
    yticks = []
    ylabels = []

    for row_index, item in enumerate(items):
        y0 = (len(items) - 1 - row_index) * row_gap
        yticks.append(y0)
        ylabels.append(item.label)
        curves = normalized_curves(item, xlim)
        for method, _token, _display in METHODS:
            if method not in curves:
                continue
            energy, intensity = curves[method]
            ax.plot(energy, y0 + amplitude * intensity, label=method, **styles[method])

        annotation = []
        if item.active_electrons is not None:
            annotation.append(rf"$N_e={item.active_electrons}$")
        if item.ground_energy is not None:
            annotation.append(rf"$e_g={item.ground_energy:.4f}$")
        if annotation:
            ax.text(
                xlim * 0.70,
                y0 + amplitude * 0.70,
                ", ".join(annotation),
                color="#8B008B",
                fontsize=8,
                va="center",
            )

        for method, _token, _display in METHODS:
            audit_rows.append(
                {
                    "data_name": item.data_name,
                    "run_dir": str(item.run_dir),
                    "method": method,
                    "csv": str(item.spectra.get(method, "")),
                    "available": str(method in item.spectra),
                }
            )

    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    ax.legend(
        [unique[label] for label in ("MKCT-NQS", "MKCT", "FCI") if label in unique],
        [label for label in ("MKCT-NQS", "MKCT", "FCI") if label in unique],
        loc="upper left",
        bbox_to_anchor=(0.01, 0.995),
        borderaxespad=0.0,
        handlelength=2.6,
        frameon=False,
    )

    ax.set_xlim(0.0, xlim)
    ax.set_ylim(-0.08, (len(items) - 1) * row_gap + amplitude + 0.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylabel("")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3.5)
    ax.grid(False)

    fig.tight_layout(pad=0.25)
    base = output_dir / prefix
    raster_dpi = dpi
    fig.savefig(f"{base}.png", dpi=600 if raster_dpi == 600 else raster_dpi)
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.svg")
    fig.savefig(f"{base}.tiff", dpi=600 if raster_dpi == 600 else raster_dpi)
    plt.close(fig)

    audit_path = output_dir / f"{prefix}_source_audit.csv"
    with audit_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["data_name", "run_dir", "method", "csv", "available"])
        writer.writeheader()
        writer.writerows(audit_rows)

    caption = (
        "Figure 1 | Final-production molecular spectra stacked by dataset. "
        "Peak-normalized absorption spectra are shown for each final-production "
        "active-space dataset, offset vertically by molecule. Orange solid curves "
        "denote MKCT-NQS, blue solid curves denote MKCT, and black dashed curves "
        "denote FCI where an FCI spectral CSV was available. Intensities were "
        "normalized by the maximum available method intensity within each row; "
        "no image adjustments were applied."
    )
    (output_dir / f"{prefix}_caption.txt").write_text(caption + "\n")
    return audit_rows


def main() -> None:
    args = parse_args()
    items = collect_sets(
        args.suite_root,
        args.prefer_profile,
        args.exclude_h2_chain,
        args.allow_profile_fallback,
    )
    audit_rows = make_plot(items, args.output_dir, args.prefix, args.xlim, args.width_cm, args.dpi)
    missing_fci = sorted({row["data_name"] for row in audit_rows if row["method"] == "FCI" and row["available"] == "False"})
    print(f"Plotted {len(items)} stacked datasets.")
    if missing_fci:
        print("Missing FCI CSV:", ", ".join(missing_fci))
    print(f"Figure prefix: {args.output_dir / args.prefix}")


if __name__ == "__main__":
    main()
