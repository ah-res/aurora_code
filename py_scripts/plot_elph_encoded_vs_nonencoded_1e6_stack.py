#!/usr/bin/env python3
"""Plot encoded and non-encoded ELPH IRL spectra for the paired 1e-6 datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
import re

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
ENCODED_SUMMARY = ROOT / "result/molaware_irl_mkct_nqs_elph_suite/hr_0p01/irl_mkct_nqs_elph_spectra_summary.json"
NONENCODED_ROOT = ROOT / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent"
OUT_DIR = ROOT / "result/elph_encoded_vs_nonencoded_1e6_stack_hr0p01"
OUT_STEM = OUT_DIR / "elph_encoded_vs_nonencoded_1e6_stack_hr0p01"
XMAX_EV = 50.0
ORDER = (
    "N2_sto3g_10_8_pyscf",
    "H2O_sto3g_8_6_pyscf",
    "H2S_sto3g_8_6_pyscf",
    "NH3_sto3g_8_7_pyscf",
)
EXCLUDED = {"H2_1_sto3g_2_2_pyscf", "H2_2_sto3g_4_4_pyscf"}


@dataclass(frozen=True)
class SpectrumPair:
    data_name: str
    label: str
    encoded_csv: Path
    nonencoded_csv: Path
    nonencoded_log_path: Path
    encoded_row: dict[str, object]
    nonencoded_log: dict[str, object]


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "DejaVu Serif", "serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "mathtext.fontset": "dejavuserif",
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.8,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.72,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.dpi": 600,
        }
    )


def formula_label(data_name: str) -> str:
    molecule = data_name.split("_sto3g_", 1)[0]
    if molecule.startswith("H2_"):
        return rf"(H$_{{2}}$)$_{{{molecule.split('_', 1)[1]}}}$"

    def repl(match: re.Match[str]) -> str:
        element = match.group(1)
        number = match.group(2)
        return rf"{element}$_{{{number}}}$" if number else element

    return re.sub(r"([A-Z][a-z]?)(\d*)", repl, molecule)


def read_csv_columns(path: Path) -> dict[str, np.ndarray]:
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=float)
    if data.dtype.names is None:
        raise ValueError(f"CSV has no header: {path}")
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def resolve_repo_path(path_text: str) -> Path:
    path = Path(path_text)
    if path.is_absolute():
        parts = path.parts
        if "result" in parts:
            return ROOT / Path(*parts[parts.index("result"):])
        if "molecules" in parts:
            return ROOT / Path(*parts[parts.index("molecules"):])
    return ROOT / path


def assert_strictly_increasing(name: str, energy: np.ndarray) -> None:
    if np.any(np.diff(energy) <= 0.0):
        raise ValueError(f"{name} energy grid must be strictly increasing.")


def clip_curve(energy: np.ndarray, intensity: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mask = (energy >= 0.0) & (energy <= XMAX_EV)
    return np.asarray(energy[mask], dtype=float), np.clip(np.asarray(intensity[mask], dtype=float), 0.0, None)


def peak_energy(energy: np.ndarray, intensity: np.ndarray) -> float:
    return float(energy[int(np.nanargmax(intensity))])


def curve_mae(
    reference: tuple[np.ndarray, np.ndarray],
    target: tuple[np.ndarray, np.ndarray],
) -> float | None:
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


def load_pairs() -> list[SpectrumPair]:
    encoded_payload = json.loads(ENCODED_SUMMARY.read_text())
    encoded_rows = {
        row["data_name"]: row
        for row in encoded_payload["rows"]
        if row.get("status") == "ok" and row["data_name"] not in EXCLUDED
    }
    pairs: list[SpectrumPair] = []
    for data_name in ORDER:
        encoded_row = encoded_rows.get(data_name)
        if encoded_row is None:
            continue
        log_candidates = sorted(
            (NONENCODED_ROOT / data_name / data_name).glob("*tol_1e_6*_molecular_log.json")
        )
        if not log_candidates:
            continue
        nonencoded_log_path = log_candidates[-1]
        nonencoded_log = json.loads(nonencoded_log_path.read_text())
        nonencoded_csv = resolve_repo_path(nonencoded_log["paths"]["spectrum_csv"])
        encoded_csv = resolve_repo_path(str(encoded_row["spectrum_csv"]))
        if not encoded_csv.exists() or not nonencoded_csv.exists():
            continue
        pairs.append(
            SpectrumPair(
                data_name=data_name,
                label=formula_label(data_name),
                encoded_csv=encoded_csv,
                nonencoded_csv=nonencoded_csv,
                nonencoded_log_path=nonencoded_log_path,
                encoded_row=encoded_row,
                nonencoded_log=nonencoded_log,
            )
        )
    if not pairs:
        raise RuntimeError("No paired encoded/non-encoded 1e-6 ELPH spectra were found.")
    return pairs


def draw_panel(
    ax: plt.Axes,
    letter: str,
    pair: SpectrumPair,
    encoded_curve: tuple[np.ndarray, np.ndarray],
    nonencoded_curve: tuple[np.ndarray, np.ndarray],
) -> dict[str, float | int | str | bool | None]:
    encoded_energy, encoded_intensity = encoded_curve
    nonencoded_energy, nonencoded_intensity = nonencoded_curve
    ax.plot(
        encoded_energy,
        encoded_intensity,
        color="#2A8C5D",
        lw=1.02,
        alpha=0.90,
        label="Encoded MKCT-NQS-IRL",
    )
    ax.plot(
        nonencoded_energy,
        nonencoded_intensity,
        color="#7B5EA7",
        lw=0.98,
        alpha=0.88,
        label="Non-encoded MKCT-NQS-IRL",
    )
    ax.text(
        0.02,
        0.88,
        letter,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
    )
    ax.text(
        0.08,
        0.88,
        pair.label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=6.4,
    )
    ax.set_xlim(0.0, XMAX_EV)
    ax.set_ylim(-0.03, 1.08)
    ax.set_yticks([0.0, 0.5, 1.0])
    ax.tick_params(direction="out", length=2.4, width=0.62, pad=2)
    encoded_peak = peak_energy(encoded_energy, encoded_intensity)
    nonencoded_peak = peak_energy(nonencoded_energy, nonencoded_intensity)
    mae = curve_mae((nonencoded_energy, nonencoded_intensity), (encoded_energy, encoded_intensity))
    return {
        "data_name": pair.data_name,
        "label": pair.label,
        "encoded_peak_ev": encoded_peak,
        "nonencoded_peak_ev": nonencoded_peak,
        "encoded_minus_nonencoded_peak_ev": float(encoded_peak - nonencoded_peak),
        "mae_encoded_vs_nonencoded": mae,
        "encoded_encoder_converged": bool(pair.encoded_row.get("encoder_converged")),
        "encoded_encoder_macroiterations": int(pair.encoded_row.get("encoder_macroiterations", 0) or 0),
        "encoded_selected_modes": str(pair.encoded_row.get("hr_selected_modes", "")),
        "encoded_n_selected_phonon_modes": int(pair.encoded_row.get("n_selected_phonon_modes", 0) or 0),
        "encoded_n_cutoff": int(pair.encoded_row.get("N_cutoff", 0) or 0),
        "nonencoded_n_cutoff": int(pair.nonencoded_log["row"].get("N_cutoff", 0) or 0),
    }


def main() -> None:
    configure_matplotlib()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pairs = load_pairs()

    fig, axes = plt.subplots(
        len(pairs),
        1,
        figsize=(8.89 / 2.54, max(4.8, 1.18 * len(pairs) + 0.7)),
        sharex=True,
        gridspec_kw={"hspace": 0.12},
    )
    if len(pairs) == 1:
        axes = [axes]

    summary_rows = []
    for index, (ax, pair) in enumerate(zip(axes, pairs, strict=True)):
        encoded = read_csv_columns(pair.encoded_csv)
        nonencoded = read_csv_columns(pair.nonencoded_csv)
        encoded_curve = clip_curve(np.asarray(encoded["energy_eV"]), np.asarray(encoded["intensity"]))
        nonencoded_curve = clip_curve(np.asarray(nonencoded["energy_eV"]), np.asarray(nonencoded["intensity"]))
        assert_strictly_increasing(f"{pair.data_name} encoded", encoded_curve[0])
        assert_strictly_increasing(f"{pair.data_name} nonencoded", nonencoded_curve[0])
        summary_rows.append(
            draw_panel(
                ax,
                chr(ord("a") + index),
                pair,
                encoded_curve,
                nonencoded_curve,
            )
        )

    axes[0].legend(loc="upper right", bbox_to_anchor=(0.985, 0.98), frameon=False, fontsize=5.5)
    fig.suptitle("ELPH IRL spectra: encoded vs non-encoded, $\\varepsilon=10^{-6}$", fontsize=8.0, y=0.992)
    fig.supxlabel("Energy (eV)", fontsize=7, y=0.022)
    fig.supylabel("Normalized intensity", fontsize=7, x=0.03)
    fig.subplots_adjust(left=0.17, right=0.985, top=0.93, bottom=0.11)

    for suffix in (".pdf", ".svg", ".png", ".tiff"):
        kwargs = {"bbox_inches": "tight"}
        if suffix in {".png", ".tiff"}:
            kwargs["dpi"] = 600
        fig.savefig(OUT_STEM.with_suffix(suffix), **kwargs)
    plt.close(fig)

    summary = {
        "title": "Encoded vs non-encoded ELPH IRL spectra at 1e-6 convergence where both datasets are available",
        "excluded_data_names": sorted(EXCLUDED),
        "ordered_candidates": list(ORDER),
        "included_rows": summary_rows,
        "inputs": [
            {
                "data_name": pair.data_name,
                "encoded_csv": str(pair.encoded_csv.relative_to(ROOT)),
                "nonencoded_csv": str(pair.nonencoded_csv.relative_to(ROOT)),
                "encoded_summary": str(ENCODED_SUMMARY.relative_to(ROOT)),
                "nonencoded_log": str(pair.nonencoded_log_path.relative_to(ROOT)),
            }
            for pair in pairs
        ],
        "output_stem": str(OUT_STEM.relative_to(ROOT)),
    }
    OUT_STEM.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
