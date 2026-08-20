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
PLOT_METHOD_ORDER = ("MKCT-NQS-IRL", "MKCT-NQS", "FCI")
DRAW_METHOD_ORDER = ("FCI", "MKCT-NQS", "MKCT-NQS-IRL")

@dataclass(frozen=True)
class SpectrumSet:
    data_name: str
    run_dir: Path
    label: str
    total_electrons: int | None
    active_electrons: int | None
    n_recursions: int | None
    n_recursion_source: str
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
        "--exclude-molecules",
        nargs="*",
        default=(),
        help=(
            "Base molecule names to exclude, for example C2 O2. Names are "
            "matched before the _sto3g_ active-space suffix."
        ),
    )
    parser.add_argument(
        "--append-irl-root",
        type=Path,
        default=None,
        help=(
            "Optional root containing electronic IRL MKCT-NQS spectra to append "
            "as additional stacked rows."
        ),
    )
    parser.add_argument(
        "--prefer-profile",
        choices=("old", "adaptive"),
        default="old",
        help=(
            "Preferred final_prod profile when --allow-profile-fallback is used. "
            "Default is old."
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
        return rf"(H$_2$)$_{name.split('_', 1)[1]}$"

    def repl(match: re.Match[str]) -> str:
        element = match.group(1)
        number = match.group(2)
        return rf"{element}$_{number}$" if number else element

    return re.sub(r"([A-Z][a-z]?)(\d*)", repl, name)


def order_key(item: SpectrumSet) -> tuple[int, str]:
    # Sort by total electron count so smaller systems are plotted at the top.
    # Fall back to the active-space dataset name for stable ordering when a
    # total electron count is unavailable from metadata.
    electron_rank = item.total_electrons if item.total_electrons is not None else 10**9
    return electron_rank, item.data_name


def run_profile(run_dir: Path) -> str:
    name = run_dir.name
    if name.endswith("_old"):
        return "old"
    if name.endswith("_adaptive"):
        return "adaptive"
    return "unknown"


def select_run_dir(candidates: list[tuple[str, Path, dict[str, Path]]], preferred: str) -> tuple[str, Path, dict[str, Path]]:
    """Choose a run directory, preferring the requested profile."""
    preferred_matches = [item for item in candidates if item[0] == preferred]
    if preferred_matches:
        candidates = preferred_matches
    candidates.sort(key=lambda item: (item[0] != preferred, item[0], item[1].name))
    return candidates[0]


def read_recursion_count(payload: object) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("N_cutoff", "n_recursions", "N_rec", "n_rec"):
        value = payload.get(key)
        if value is not None:
            return int(value)
    return None


def load_electronic_recursion_count(data_name: str, run_dir: Path) -> tuple[int | None, str]:
    """Load electronic MKCT-NQS recursion metadata when an explicit sidecar exists."""
    patterns = (
        f"{data_name}*MKCT_NQS*info*.json",
        f"{data_name}*mkct*nqs*info*.json",
        f"{data_name}*recursion*.json",
    )
    for pattern in patterns:
        for path in sorted(run_dir.glob(pattern)):
            if "elph" in path.name.lower():
                continue
            with path.open() as handle:
                payload = json.load(handle)
            n_recursions = read_recursion_count(payload)
            if n_recursions is not None:
                return n_recursions, str(path)
    return None, "not saved for electronic MKCT-NQS"


def load_metadata(data_name: str, run_dir: Path) -> tuple[int | None, int | None, int | None, str]:
    info_path = run_dir / f"{data_name}_main_total_info.json"
    total_electrons = None
    active_electrons = None
    if info_path.exists():
        with info_path.open() as handle:
            info = json.load(handle)
        active_electrons = info.get("active_electrons")
        total_electrons = info.get("total_electrons")

    active_path = Path("molecules") / data_name / f"{data_name}_active_space.json"
    if active_path.exists():
        with active_path.open() as handle:
            active = json.load(handle)
        active_electrons = active.get("active_electrons", active_electrons)
        total_electrons = active.get("total_electrons", total_electrons)

    # Do not read N_cutoff from main_total_info["elph_info"] here; those values
    # describe ELPH workflows and are not the electronic MKCT-NQS spectra plotted.
    n_recursions, n_recursion_source = load_electronic_recursion_count(data_name, run_dir)
    return total_electrons, active_electrons, n_recursions, n_recursion_source


def collect_sets(
    suite_root: Path,
    prefer_profile: str,
    exclude_h2_chain: bool,
    exclude_molecules: tuple[str, ...],
    allow_profile_fallback: bool,
    append_irl_root: Path | None,
) -> list[SpectrumSet]:
    sets: list[SpectrumSet] = []
    excluded = {str(name).strip() for name in exclude_molecules if str(name).strip()}
    for dataset_dir in sorted(suite_root.glob("*_pyscf")):
        if not dataset_dir.is_dir():
            continue
        data_name = dataset_dir.name
        molecule = base_molecule(data_name)
        if molecule in excluded:
            continue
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

        # Use the historical old spectra for molecule-wise comparison. H2_n
        # chains only exist in the adaptive suite, so keep those adaptive.
        molecule_preference = "adaptive" if is_h2_chain else "old"
        preferred_candidates = [item for item in candidates if item[0] == molecule_preference]
        if preferred_candidates:
            spectra_profile, run_dir, spectra = select_run_dir(preferred_candidates, molecule_preference)
        elif allow_profile_fallback:
            spectra_profile, run_dir, spectra = select_run_dir(candidates, molecule_preference)
        else:
            continue

        total_electrons, active_electrons, n_recursions, n_recursion_source = load_metadata(data_name, run_dir)
        sets.append(
            SpectrumSet(
                data_name=data_name,
                run_dir=run_dir,
                label=formula_label(molecule),
                total_electrons=total_electrons,
                active_electrons=active_electrons,
                n_recursions=n_recursions,
                n_recursion_source=n_recursion_source,
                spectra=spectra,
            )
        )

    if append_irl_root is not None:
        for dataset_dir in sorted(append_irl_root.glob("*_pyscf")):
            if not dataset_dir.is_dir():
                continue
            data_name = dataset_dir.name
            molecule = base_molecule(data_name)
            if molecule in excluded:
                continue
            is_h2_chain = re.fullmatch(r"H2_\d+", molecule) is not None
            if exclude_h2_chain and is_h2_chain:
                continue
            irl_dir = dataset_dir / "electronic_irl"
            irl_csv = irl_dir / f"{data_name}_MKCT_NQS_IRL_spectrum.csv"
            if not irl_csv.is_file():
                continue
            spectra = {"MKCT-NQS-IRL": irl_csv}
            # Reuse the final-production FCI if present for the same molecule.
            fci_source = None
            prod_dir = suite_root / data_name
            if prod_dir.is_dir():
                old_runs = [p for p in sorted(prod_dir.glob("final_prod_*")) if run_profile(p) == "old"]
                if old_runs:
                    for candidate in old_runs:
                        matches = sorted(candidate.glob(f"{data_name}_spectral_FCI_[0-9]*.csv"))
                        if matches:
                            fci_source = matches[-1]
                            break
            if fci_source is not None:
                spectra["FCI"] = fci_source
            total_electrons, active_electrons, n_recursions, n_recursion_source = load_metadata(data_name, irl_dir)
            sets.append(
                SpectrumSet(
                    data_name=f"{data_name}_IRL",
                    run_dir=irl_dir,
                    label=formula_label(molecule),
                    total_electrons=total_electrons,
                    active_electrons=active_electrons,
                    n_recursions=n_recursions,
                    n_recursion_source=n_recursion_source,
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
            "font.size": 7.2,
            "axes.labelsize": 8.8,
            "xtick.labelsize": 7.4,
            "ytick.labelsize": 8.1,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.55,
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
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

    row_gap = 0.94
    amplitude = 0.78
    height_cm = max(10.8, 0.92 * len(items) + 2.4)
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54))

    styles = {
        "FCI": {"color": "#333333", "lw": 0.68, "ls": "--", "alpha": 0.92, "zorder": 3},
        "FCI-over-IRL": {"color": "#222222", "lw": 0.72, "ls": "--", "alpha": 0.95, "zorder": 8},
        "MKCT-NQS": {"color": "#D55E00", "lw": 0.82, "ls": "-", "zorder": 5},
        "MKCT-NQS-IRL": {"color": "#009E73", "lw": 1.02, "ls": "-", "alpha": 0.88, "zorder": 6},
    }
    audit_rows = []
    yticks = []
    ylabels = []

    for row_index, item in enumerate(items):
        y0 = (len(items) - 1 - row_index) * row_gap
        yticks.append(y0)
        ylabels.append(item.label)
        ax.axhline(y0, color="#e6e6e6", lw=0.35, zorder=0)
        curves = normalized_curves(item, xlim)
        for method in DRAW_METHOD_ORDER:
            if method not in curves:
                continue
            if method == "FCI" and "MKCT-NQS-IRL" in curves:
                continue
            energy, intensity = curves[method]
            if method not in styles:
                continue
            ax.plot(energy, y0 + amplitude * intensity, label=method, **styles[method])
        if "MKCT-NQS-IRL" in curves and "FCI" in curves:
            energy, intensity = curves["FCI"]
            ax.plot(energy, y0 + amplitude * intensity, label="FCI", **styles["FCI-over-IRL"])

        annotation = []
        if item.total_electrons is not None:
            annotation.append(rf"$N_e={item.total_electrons}$")
        if annotation:
            ax.text(
                xlim * 0.70,
                y0 + amplitude * 0.74,
                ", ".join(annotation),
                color="#5a5a5a",
                fontsize=7.4,
                va="center",
            )

        for method in PLOT_METHOD_ORDER:
            audit_rows.append(
                {
                    "data_name": item.data_name,
                    "run_dir": str(item.run_dir),
                    "method": method,
                    "csv": str(item.spectra.get(method, "")),
                    "available": str(method in item.spectra),
                    "total_electrons": "" if item.total_electrons is None else str(item.total_electrons),
                    "active_electrons": "" if item.active_electrons is None else str(item.active_electrons),
                    "n_recursions": "" if item.n_recursions is None else str(item.n_recursions),
                    "n_recursion_source": item.n_recursion_source,
                }
            )

    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    ax.legend(
        [unique[label] for label in PLOT_METHOD_ORDER if label in unique],
        [label for label in PLOT_METHOD_ORDER if label in unique],
        loc="upper left",
        bbox_to_anchor=(0.00, 1.105),
        borderaxespad=0.0,
        handlelength=1.7,
        columnspacing=0.85,
        labelspacing=0.25,
        ncol=2,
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

    fig.tight_layout(pad=0.18, rect=(0.0, 0.0, 1.0, 0.955))
    base = output_dir / prefix
    raster_dpi = dpi
    fig.savefig(f"{base}.png", dpi=600 if raster_dpi == 600 else raster_dpi, bbox_inches="tight")
    fig.savefig(f"{base}.pdf", bbox_inches="tight")
    fig.savefig(f"{base}.svg", bbox_inches="tight")
    fig.savefig(f"{base}.tiff", dpi=600 if raster_dpi == 600 else raster_dpi, bbox_inches="tight")
    plt.close(fig)

    audit_path = output_dir / f"{prefix}_source_audit.csv"
    with audit_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "data_name",
                "run_dir",
                "method",
                "csv",
                "available",
                "total_electrons",
                "active_electrons",
                "n_recursions",
                "n_recursion_source",
            ],
        )
        writer.writeheader()
        writer.writerows(audit_rows)

    caption = (
        "Figure 1 | Final-production molecular spectra stacked by dataset. "
        "Peak-normalized absorption spectra are shown for each final-production "
        "active-space dataset, offset vertically by molecule. Orange solid curves "
        "denote MKCT-NQS, green solid curves denote electronic IRL MKCT-NQS, "
        "and black dashed curves denote FCI where an FCI spectral CSV was "
        "available. The annotation N_e reports "
        "the total electron count. "
        "Intensities were "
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
        tuple(args.exclude_molecules),
        args.allow_profile_fallback,
        args.append_irl_root,
    )
    audit_rows = make_plot(items, args.output_dir, args.prefix, args.xlim, args.width_cm, args.dpi)
    missing_fci = sorted({row["data_name"] for row in audit_rows if row["method"] == "FCI" and row["available"] == "False"})
    print(f"Plotted {len(items)} stacked datasets.")
    if missing_fci:
        print("Missing FCI CSV:", ", ".join(missing_fci))
    print(f"Figure prefix: {args.output_dir / args.prefix}")


if __name__ == "__main__":
    main()
