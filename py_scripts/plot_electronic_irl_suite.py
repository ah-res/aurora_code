#!/usr/bin/env python3
"""Stack electronic IRL spectra and overlay FCI reference curves."""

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


DEFAULT_STACK_WIDTH_CM = 8.89
ANNOTATION_FONT_SIZE = 6.4
ANNOTATION_LINE_SPACING = 1.22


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
        description="Create a stacked plot from the electronic IRL suite against FCI."
    )
    parser.add_argument(
        "--suite-root",
        type=Path,
        default=Path("result/electronic_irl_mkct_nqs_suite"),
        help="Root containing per-dataset electronic_irl folders.",
    )
    parser.add_argument(
        "--fci-root",
        type=Path,
        default=Path("result/final_production_suite_tight_electroniconly"),
        help="Root containing old final-production FCI spectra.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("result/electronic_irl_mkct_nqs_suite/molecular_stack"),
        help="Directory for figure exports and audit CSV.",
    )
    parser.add_argument("--prefix", default="electronic_irl_suite_against_fci")
    parser.add_argument(
        "--run-label",
        default="electronic_irl",
        help="Per-dataset run directory containing the IRL spectrum CSV.",
    )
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
        "--include-molecules",
        nargs="*",
        default=(),
        help=(
            "Optional base molecule names to include, for example N2 H2O. "
            "When set, all other molecules are skipped before exclusions."
        ),
    )
    parser.add_argument(
        "--width-cm",
        type=float,
        default=DEFAULT_STACK_WIDTH_CM,
        help=(
            "Figure width in centimeters. Default matches the previous "
            "PRX-serif molecular-stack spectrum width."
        ),
    )
    parser.add_argument("--dpi", type=int, default=600)
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate figure files without rewriting caption or source-audit CSV.",
    )
    return parser.parse_args()


def base_molecule(data_name: str) -> str:
    return data_name.split("_sto3g_", 1)[0]


def formula_label(name: str) -> str:
    if name.startswith("H2_"):
        return rf"(H$_{{2}}$)$_{{{name.split('_', 1)[1]}}}$"

    def repl(match: re.Match[str]) -> str:
        element = match.group(1)
        number = match.group(2)
        return rf"{element}$_{{{number}}}$" if number else element

    return re.sub(r"([A-Z][a-z]?)(\d*)", repl, name)


def order_key(item: SpectrumSet) -> tuple[int, str]:
    electron_rank = item.total_electrons if item.total_electrons is not None else 10**9
    return electron_rank, item.data_name


def should_exclude(data_name: str, *, exclude_h2_chain: bool, exclude_molecules: set[str]) -> bool:
    molecule = base_molecule(data_name)
    if exclude_h2_chain and molecule.startswith("H2_"):
        return True
    return molecule in exclude_molecules


def run_profile(run_dir: Path) -> str:
    return run_dir.name.split("_")[-1]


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
    return total_electrons, active_electrons, None, "metadata"


def read_recursion_count(payload: object) -> int | None:
    if not isinstance(payload, dict):
        return None
    for key in ("n_recursions", "N_cutoff", "N_rec", "n_rec"):
        if key in payload and payload[key] is not None:
            return int(payload[key])
    return None


def load_electronic_recursion_count(data_name: str, run_dir: Path) -> tuple[int | None, str]:
    for pattern in (
        f"{data_name}*MKCT_NQS_IRL*info*.json",
        f"{data_name}*MKCT_NQS*info*.json",
        f"{data_name}*recursion*.json",
    ):
        for path in sorted(run_dir.glob(pattern)):
            if "elph" in path.name.lower():
                continue
            with path.open() as handle:
                payload = json.load(handle)
            count = read_recursion_count(payload)
            if count is not None:
                return count, str(path)
    return None, "not saved"


def read_spectrum(path: Path) -> tuple[np.ndarray, np.ndarray]:
    energy = []
    intensity = []
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            energy.append(float(row["energy_eV"]))
            intensity.append(float(row["intensity"]))
    return np.asarray(energy), np.asarray(intensity)


def find_fci_csv(fci_root: Path, data_name: str) -> Path | None:
    molecule = base_molecule(data_name)
    matches = sorted(fci_root.glob(f"{molecule}_sto3g_*_pyscf/**/{data_name}_spectral_FCI_*.csv"))
    if matches:
        return matches[-1]
    matches = sorted(fci_root.glob(f"**/{data_name}_spectral_FCI_*.csv"))
    return matches[-1] if matches else None


def collect_sets(
    suite_root: Path,
    fci_root: Path,
    *,
    run_label: str = "electronic_irl",
    exclude_h2_chain: bool = False,
    exclude_molecules: set[str] | None = None,
    include_molecules: set[str] | None = None,
) -> list[SpectrumSet]:
    exclude_molecules = set(exclude_molecules or ())
    include_molecules = set(include_molecules or ())
    sets: list[SpectrumSet] = []
    for dataset_dir in sorted(suite_root.glob("*_pyscf")):
        if not dataset_dir.is_dir():
            continue
        data_name = dataset_dir.name
        molecule = base_molecule(data_name)
        if include_molecules and molecule not in include_molecules:
            continue
        if should_exclude(data_name, exclude_h2_chain=exclude_h2_chain, exclude_molecules=exclude_molecules):
            continue
        run_dirs = [p for p in sorted(dataset_dir.glob(run_label)) if p.is_dir()]
        if not run_dirs:
            continue
        run_dir = run_dirs[0]
        spectra = {}
        irl_csv = run_dir / f"{data_name}_MKCT_NQS_IRL_spectrum.csv"
        if irl_csv.is_file():
            spectra["MKCT-NQS-IRL"] = irl_csv
        else:
            # A run directory can exist before the spectrum is generated; do not
            # create an empty row when plotting completed IRL spectra.
            continue
        fci_csv = find_fci_csv(fci_root, data_name)
        if fci_csv is not None:
            spectra["FCI"] = fci_csv
        total_electrons, active_electrons, n_recursions, n_recursion_source = load_metadata(data_name, run_dir)
        if n_recursions is None:
            n_recursions, n_recursion_source = load_electronic_recursion_count(data_name, run_dir)
        sets.append(
            SpectrumSet(
                data_name=data_name,
                run_dir=run_dir,
                label=formula_label(base_molecule(data_name)),
                total_electrons=total_electrons,
                active_electrons=active_electrons,
                n_recursions=n_recursions,
                n_recursion_source=n_recursion_source,
                spectra=spectra,
            )
        )
    return sorted(sets, key=order_key)


def normalize_curve(energy: np.ndarray, intensity: np.ndarray, xlim: float) -> tuple[np.ndarray, np.ndarray]:
    mask = (energy >= 0.0) & (energy <= xlim)
    energy = energy[mask]
    intensity = np.clip(intensity[mask], 0.0, None)
    if intensity.size == 0 or float(np.nanmax(intensity)) <= 0.0:
        return energy, intensity
    return energy, intensity / float(np.nanmax(intensity))


def curve_mae(
    reference: tuple[np.ndarray, np.ndarray],
    target: tuple[np.ndarray, np.ndarray],
) -> float | None:
    """Mean absolute deviation of plotted spectra after grid alignment."""
    ref_energy, ref_intensity = reference
    target_energy, target_intensity = target
    if ref_energy.size == 0 or target_energy.size == 0:
        return None
    lo = max(float(np.nanmin(ref_energy)), float(np.nanmin(target_energy)))
    hi = min(float(np.nanmax(ref_energy)), float(np.nanmax(target_energy)))
    mask = (ref_energy >= lo) & (ref_energy <= hi)
    if np.count_nonzero(mask) < 2:
        return None
    aligned_target = np.interp(ref_energy[mask], target_energy, target_intensity)
    return float(np.mean(np.abs(aligned_target - ref_intensity[mask])))


def peak_energy(curve: tuple[np.ndarray, np.ndarray]) -> float | None:
    energy, intensity = curve
    if energy.size == 0 or intensity.size == 0:
        return None
    finite = np.isfinite(energy) & np.isfinite(intensity)
    if not np.any(finite):
        return None
    energy = energy[finite]
    intensity = intensity[finite]
    return float(energy[int(np.nanargmax(intensity))])


def peak_delta_ev(
    reference: tuple[np.ndarray, np.ndarray],
    target: tuple[np.ndarray, np.ndarray],
) -> float | None:
    reference_peak = peak_energy(reference)
    target_peak = peak_energy(target)
    if reference_peak is None or target_peak is None:
        return None
    return float(target_peak - reference_peak)


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.5,
            "axes.labelsize": 8.5,
            "xtick.labelsize": 7.5,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.0,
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


def make_plot(
    items: list[SpectrumSet],
    output_dir: Path,
    prefix: str,
    xlim: float,
    width_cm: float,
    dpi: int,
    include_molecules: tuple[str, ...],
    exclude_molecules: tuple[str, ...],
    plot_only: bool = False,
) -> None:
    if not items:
        raise RuntimeError("No electronic IRL spectra were found.")
    configure_matplotlib()
    output_dir.mkdir(parents=True, exist_ok=True)
    row_gap = 1.20
    amplitude = 0.70
    height_cm = max(5.3, 1.28 * len(items) + 2.7)
    fig, ax = plt.subplots(figsize=(width_cm / 2.54, height_cm / 2.54))

    styles = {
        "FCI": {"color": "#222222", "lw": 0.72, "ls": "--", "alpha": 0.95, "zorder": 7},
        "MKCT-NQS-IRL": {"color": "#009E73", "lw": 1.02, "ls": "-", "alpha": 0.88, "zorder": 6},
    }
    audit_rows = []
    yticks = []
    ylabels = []

    for row_index, item in enumerate(items):
        y0 = (len(items) - 1 - row_index) * row_gap
        yticks.append(y0)
        ylabels.append(item.label)
        curves = {}
        for method in ("MKCT-NQS-IRL", "FCI"):
            path = item.spectra.get(method)
            if path is None:
                continue
            energy, intensity = read_spectrum(path)
            energy, intensity = normalize_curve(energy, intensity, xlim)
            curves[method] = (energy, intensity)
            ax.plot(energy, y0 + amplitude * intensity, label=method, **styles[method])
        annotation = []
        if item.total_electrons is not None:
            annotation.append(rf"$N_e={item.total_electrons}$")
        if "FCI" in curves and "MKCT-NQS-IRL" in curves:
            mae = curve_mae(curves["FCI"], curves["MKCT-NQS-IRL"])
            peak_delta = peak_delta_ev(curves["FCI"], curves["MKCT-NQS-IRL"])
            if (
                mae is not None
                and np.isfinite(mae)
                and peak_delta is not None
                and np.isfinite(peak_delta)
            ):
                annotation.append(rf"$\mathrm{{MAE}}={mae:.3f}$")
                annotation.append(rf"pk $\Delta$ E={peak_delta:+.2f} eV")
        if annotation:
            ax.text(
                xlim * 0.73,
                y0 + amplitude * 1.00,
                "\n".join(annotation),
                color="#5a5a5a",
                fontsize=ANNOTATION_FONT_SIZE,
                va="top",
                linespacing=ANNOTATION_LINE_SPACING,
            )
        audit_rows.append(
            {
                "data_name": item.data_name,
                "run_dir": str(item.run_dir),
                "total_electrons": "" if item.total_electrons is None else str(item.total_electrons),
                "active_electrons": "" if item.active_electrons is None else str(item.active_electrons),
                "n_recursions": "" if item.n_recursions is None else str(item.n_recursions),
                "n_recursion_source": item.n_recursion_source,
                "mkct_nqs_irl_csv": str(item.spectra.get("MKCT-NQS-IRL", "")),
                "fci_csv": str(item.spectra.get("FCI", "")),
                "fci_available": str("FCI" in item.spectra),
            }
        )

    handles, labels = ax.get_legend_handles_labels()
    unique = {}
    for handle, label in zip(handles, labels):
        unique.setdefault(label, handle)
    fig.legend(
        [unique[label] for label in ("MKCT-NQS-IRL", "FCI") if label in unique],
        [label for label in ("MKCT-NQS-IRL", "FCI") if label in unique],
        loc="upper center",
        bbox_to_anchor=(0.5, 0.985),
        borderaxespad=0.0,
        handlelength=2.0,
        columnspacing=1.0,
        ncol=2,
        frameon=False,
    )

    ax.set_xlim(0.0, xlim)
    ax.set_ylim(-0.02, (len(items) - 1) * row_gap + amplitude + 0.08)
    ax.set_xlabel("Energy (eV)")
    ax.set_yticks(yticks)
    ax.set_yticklabels(ylabels)
    ax.set_ylabel("")
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", length=3.5)
    ax.grid(False)
    fig.tight_layout(pad=0.25, rect=(0.0, 0.0, 1.0, 0.88))

    base = output_dir / prefix
    fig.savefig(f"{base}.png", dpi=dpi)
    fig.savefig(f"{base}.pdf")
    fig.savefig(f"{base}.svg")
    fig.savefig(f"{base}.tiff", dpi=dpi)
    plt.close(fig)

    if plot_only:
        return

    with (output_dir / f"{prefix}_source_audit.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "data_name",
                "run_dir",
                "total_electrons",
                "active_electrons",
                "n_recursions",
                "n_recursion_source",
                "mkct_nqs_irl_csv",
                "fci_csv",
                "fci_available",
            ],
        )
        writer.writeheader()
        writer.writerows(audit_rows)

    if include_molecules:
        subset_text = "Only " + " and ".join(include_molecules) + " are shown. "
    elif exclude_molecules:
        subset_text = "Excluding " + " and ".join(exclude_molecules) + ". "
    else:
        subset_text = ""

    caption = (
        "Figure 1 | Electronic IRL MKCT-NQS spectra against FCI. "
        "Peak-normalized absorption spectra from completed non-ELPH electronic "
        "IRL MKCT-NQS runs are stacked by molecule. "
        f"{subset_text}"
        "Green solid curves denote IRL MKCT-NQS, and black dashed curves "
        "denote FCI references from the final-production suite where available. "
        "Smaller electron counts are plotted toward the top. No image "
        "adjustments were applied."
    )
    (output_dir / f"{prefix}_caption.txt").write_text(caption + "\n")


def main() -> None:
    args = parse_args()
    items = collect_sets(
        args.suite_root,
        args.fci_root,
        run_label=args.run_label,
        exclude_h2_chain=args.exclude_h2_chain,
        exclude_molecules=set(args.exclude_molecules),
        include_molecules=set(args.include_molecules),
    )
    make_plot(
        items,
        args.output_dir,
        args.prefix,
        args.xlim,
        args.width_cm,
        args.dpi,
        tuple(args.include_molecules),
        tuple(args.exclude_molecules),
        plot_only=args.plot_only,
    )
    print(f"Plotted {len(items)} electronic IRL datasets.")
    print(f"Figure prefix: {args.output_dir / args.prefix}")


if __name__ == "__main__":
    main()
