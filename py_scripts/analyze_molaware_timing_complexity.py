#!/usr/bin/env python3
"""Analyze molecule-aware MKCT-NQS-IRL timing complexity from saved JSON files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np


DEFAULT_SUITE_DIR = Path("result/electronic_irl_mkct_nqs_molaware_suite")
DEFAULT_OUTPUT_DIR = DEFAULT_SUITE_DIR / "timing_complexity"
DATA_NAME_RE = re.compile(r"^(?P<molecule>.+)_sto3g_(?P<electrons>\d+)_(?P<orbitals>\d+)_pyscf$")
DEFAULT_EXCLUDED_MOLECULES = frozenset({"H2_1", "H2_2", "H2_3", "C2", "O2"})
EXCLUSION_REASONS = {
    "H2_1": "Excluded from the fixed-70 active-space scaling because it has no N_cutoff=70 candidate.",
    "H2_2": "Excluded because the current singlet-state definitions are poorly defined.",
    "H2_3": "Excluded because the current singlet-state definitions are poorly defined.",
    "C2": "Excluded because the current singlet-state definitions are poorly defined.",
    "O2": "Excluded because the current singlet-state definitions are poorly defined.",
}
DEFAULT_FIXED_CUTOFF = 70


@dataclass
class TimingRecord:
    molecule: str
    data_name: str
    active_electrons: int | None
    active_orbitals: int | None
    sector_dimension: int | None
    n_samps: int | None
    n_samps_max: int | None
    n_unq_samps_max: int | None
    selected_n_cutoff: int | None
    candidate_count: int
    selected_elapsed_s: float | None
    sum_history_elapsed_s: float | None
    mkct_elapsed_s: float | None
    overhead_ratio: float | None
    cutoff_exponent: float | None
    cutoff_prefactor_s: float | None
    fit_min_cutoff_used: int | None
    fit_point_count: int
    backend: str | None
    status: str
    note: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build suite-level timing-complexity tables and plots from existing "
            "molecule-aware MKCT-NQS-IRL JSON files."
        )
    )
    parser.add_argument(
        "--suite-dir",
        type=Path,
        default=DEFAULT_SUITE_DIR,
        help="Directory containing molecule/electronic_irl_molaware result folders.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for derived CSV, JSON, Markdown, and figure outputs.",
    )
    parser.add_argument(
        "--fit-min-cutoff",
        type=int,
        default=70,
        help="Preferred lower cutoff for per-molecule log-log timing fits.",
    )
    parser.add_argument(
        "--include-poorly-defined-singlets",
        action="store_true",
        help="Include H2_2, H2_3, C2, and O2 instead of omitting them from outputs.",
    )
    parser.add_argument(
        "--include-h2-1",
        action="store_true",
        help="Include H2_1 in the selected-cutoff outputs. It remains absent from N=70 fits.",
    )
    parser.add_argument(
        "--fixed-cutoff",
        type=int,
        default=DEFAULT_FIXED_CUTOFF,
        help="Candidate cutoff used for the active-space scaling analysis.",
    )
    return parser.parse_args()


def configure_matplotlib() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7,
            "axes.labelsize": 7,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 5.5,
            "axes.linewidth": 0.8,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "lines.linewidth": 1.0,
            "xtick.major.width": 0.75,
            "ytick.major.width": 0.75,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "legend.frameon": False,
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    with path.open() as handle:
        return json.load(handle)


def parse_data_name(data_name: str) -> tuple[str, int | None, int | None]:
    match = DATA_NAME_RE.match(data_name)
    if not match:
        return data_name, None, None
    return (
        match.group("molecule"),
        int(match.group("electrons")),
        int(match.group("orbitals")),
    )


def load_manifest(suite_dir: Path) -> dict[str, dict[str, str]]:
    manifest = suite_dir / "electronic_irl_molaware_manifest.csv"
    if not manifest.exists():
        return {}
    with manifest.open(newline="") as handle:
        return {row["data_name"]: row for row in csv.DictReader(handle) if row.get("data_name")}


def int_or_none(value: Any) -> int | None:
    if value in (None, ""):
        return None
    return int(value)


def float_or_none(value: Any) -> float | None:
    if value in (None, ""):
        return None
    number = float(value)
    if not math.isfinite(number):
        return None
    return number


def fit_cutoff_power_law(
    n_cutoff: np.ndarray, elapsed_s: np.ndarray, preferred_min_cutoff: int
) -> tuple[float | None, float | None, int | None, int]:
    valid = np.isfinite(n_cutoff) & np.isfinite(elapsed_s) & (n_cutoff > 0.0) & (elapsed_s > 0.0)
    preferred = valid & (n_cutoff >= preferred_min_cutoff)
    fit_mask = preferred if np.count_nonzero(preferred) >= 3 else valid
    point_count = int(np.count_nonzero(fit_mask))
    if point_count < 3:
        return None, None, None, point_count

    # The slope is the empirical candidate-time exponent in t = c * N_cutoff**slope.
    slope, intercept = np.polyfit(np.log(n_cutoff[fit_mask]), np.log(elapsed_s[fit_mask]), 1)
    return float(slope), float(np.exp(intercept)), int(np.min(n_cutoff[fit_mask])), point_count


def collect_records(suite_dir: Path, fit_min_cutoff: int) -> list[TimingRecord]:
    manifest_rows = load_manifest(suite_dir)
    records: list[TimingRecord] = []

    for sampling_json in sorted(suite_dir.glob("*/electronic_irl_molaware/*_molecule_aware_sampling.json")):
        run_dir = sampling_json.parent
        data_name = sampling_json.name[: -len("_molecule_aware_sampling.json")]
        molecule, parsed_electrons, parsed_orbitals = parse_data_name(data_name)
        manifest_row = manifest_rows.get(data_name, {})
        sampling = load_json(sampling_json)

        active_electrons = int_or_none(manifest_row.get("active_electrons")) or parsed_electrons
        active_orbitals = int_or_none(manifest_row.get("active_orbitals")) or parsed_orbitals
        sector_dimension = int_or_none(sampling.get("sector_dimension"))
        n_samps = int_or_none(sampling.get("n_samps"))
        n_samps_max = int_or_none(sampling.get("n_samps_max"))
        n_unq_samps_max = int_or_none(sampling.get("n_unq_samps_max"))

        info_json = run_dir / f"{data_name}_MKCT_NQS_IRL_info.json"
        if not info_json.exists():
            records.append(
                TimingRecord(
                    molecule=molecule,
                    data_name=data_name,
                    active_electrons=active_electrons,
                    active_orbitals=active_orbitals,
                    sector_dimension=sector_dimension,
                    n_samps=n_samps,
                    n_samps_max=n_samps_max,
                    n_unq_samps_max=n_unq_samps_max,
                    selected_n_cutoff=None,
                    candidate_count=0,
                    selected_elapsed_s=None,
                    sum_history_elapsed_s=None,
                    mkct_elapsed_s=None,
                    overhead_ratio=None,
                    cutoff_exponent=None,
                    cutoff_prefactor_s=None,
                    fit_min_cutoff_used=None,
                    fit_point_count=0,
                    backend=None,
                    status="sampling_metadata_only",
                    note="No MKCT_NQS_IRL_info.json timing file found.",
                )
            )
            continue

        info = load_json(info_json)
        history = info.get("history") or []
        n_cutoff = np.asarray([row.get("N_cutoff", np.nan) for row in history], dtype=float)
        elapsed_s = np.asarray([row.get("elapsed_s", np.nan) for row in history], dtype=float)
        exponent, prefactor, fit_min_used, fit_point_count = fit_cutoff_power_law(
            n_cutoff, elapsed_s, fit_min_cutoff
        )
        sum_history_elapsed_s = float(np.nansum(elapsed_s)) if elapsed_s.size else None
        selected_elapsed_s = float_or_none(info.get("mkct_selected_elapsed_s"))
        if selected_elapsed_s is None and elapsed_s.size:
            selected_elapsed_s = float(elapsed_s[-1])
        mkct_elapsed_s = float_or_none(info.get("mkct_elapsed_s"))
        overhead_ratio = (
            mkct_elapsed_s / selected_elapsed_s
            if mkct_elapsed_s is not None and selected_elapsed_s not in (None, 0.0)
            else None
        )

        note = ""
        if fit_min_used is not None and fit_min_used < fit_min_cutoff:
            note = f"Fit used all positive timings because fewer than 3 points had N_cutoff >= {fit_min_cutoff}."
        elif exponent is None:
            note = "Too few positive timing points for a cutoff-scaling fit."

        records.append(
            TimingRecord(
                molecule=molecule,
                data_name=data_name,
                active_electrons=active_electrons,
                active_orbitals=active_orbitals,
                sector_dimension=sector_dimension,
                n_samps=n_samps,
                n_samps_max=n_samps_max,
                n_unq_samps_max=n_unq_samps_max,
                selected_n_cutoff=int_or_none(info.get("N_cutoff")),
                candidate_count=len(history),
                selected_elapsed_s=selected_elapsed_s,
                sum_history_elapsed_s=sum_history_elapsed_s,
                mkct_elapsed_s=mkct_elapsed_s,
                overhead_ratio=overhead_ratio,
                cutoff_exponent=exponent,
                cutoff_prefactor_s=prefactor,
                fit_min_cutoff_used=fit_min_used,
                fit_point_count=fit_point_count,
                backend=info.get("mkct_actual_backend") or info.get("mkct_backend"),
                status="timed",
                note=note,
            )
        )

    return sorted(records, key=record_sort_key)


def record_sort_key(record: TimingRecord) -> tuple[int, str]:
    preferred_order = {
        "H2_1": 0,
        "H2_2": 1,
        "H2_3": 2,
        "N2": 3,
        "H2O": 4,
        "H2S": 5,
        "NH3": 6,
        "C6H6": 7,
        "C10H8": 8,
        "C14H10": 9,
        "C2": 10,
        "O2": 11,
    }
    return preferred_order.get(record.molecule, 100), record.molecule


def record_to_row(record: TimingRecord) -> dict[str, Any]:
    return {
        "molecule": record.molecule,
        "data_name": record.data_name,
        "active_electrons": record.active_electrons,
        "active_orbitals": record.active_orbitals,
        "sector_dimension": record.sector_dimension,
        "n_samps": record.n_samps,
        "n_samps_max": record.n_samps_max,
        "n_unq_samps_max": record.n_unq_samps_max,
        "selected_N_cutoff": record.selected_n_cutoff,
        "candidate_count": record.candidate_count,
        "selected_elapsed_s": record.selected_elapsed_s,
        "sum_history_elapsed_s": record.sum_history_elapsed_s,
        "mkct_elapsed_s": record.mkct_elapsed_s,
        "overhead_ratio": record.overhead_ratio,
        "cutoff_exponent": record.cutoff_exponent,
        "cutoff_prefactor_s": record.cutoff_prefactor_s,
        "fit_min_cutoff_used": record.fit_min_cutoff_used,
        "fit_point_count": record.fit_point_count,
        "backend": record.backend,
        "status": record.status,
        "note": record.note,
    }


def write_csv(records: list[TimingRecord], output_csv: Path) -> None:
    rows = [record_to_row(record) for record in records]
    fieldnames = list(rows[0]) if rows else []
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_cutoff_history(record: TimingRecord, suite_dir: Path) -> list[dict[str, Any]]:
    info_json = (
        suite_dir
        / record.data_name
        / "electronic_irl_molaware"
        / f"{record.data_name}_MKCT_NQS_IRL_info.json"
    )
    if not info_json.exists():
        return []
    return list(load_json(info_json).get("history") or [])


def fixed_cutoff_rows(
    records: list[TimingRecord], suite_dir: Path, fixed_cutoff: int
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for record in records:
        if record.status != "timed":
            continue
        candidate = next(
            (
                row
                for row in load_cutoff_history(record, suite_dir)
                if int(row.get("N_cutoff", -1)) == int(fixed_cutoff)
            ),
            None,
        )
        if candidate is None:
            continue
        rows.append(
            {
                "molecule": record.molecule,
                "data_name": record.data_name,
                "active_electrons": record.active_electrons,
                "active_orbitals": record.active_orbitals,
                "sector_dimension": record.sector_dimension,
                "n_samps_max": record.n_samps_max,
                "n_unq_samps_max": record.n_unq_samps_max,
                "N_cutoff": int(fixed_cutoff),
                "elapsed_s": float(candidate["elapsed_s"]),
                "candidate_error": float(candidate.get("error", np.nan)),
            }
        )
    return rows


def write_dict_csv(rows: list[dict[str, Any]], output_csv: Path) -> None:
    if not rows:
        return
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit_fixed_cutoff_scaling(rows: list[dict[str, Any]]) -> dict[str, float | int] | None:
    dimension = np.asarray([row["sector_dimension"] for row in rows], dtype=float)
    elapsed_s = np.asarray([row["elapsed_s"] for row in rows], dtype=float)
    valid = np.isfinite(dimension) & np.isfinite(elapsed_s) & (dimension > 0.0) & (elapsed_s > 0.0)
    if np.count_nonzero(valid) < 3:
        return None
    slope, intercept = np.polyfit(np.log(dimension[valid]), np.log(elapsed_s[valid]), 1)
    return {
        "fit_point_count": int(np.count_nonzero(valid)),
        "active_space_dimension_exponent": float(slope),
        "active_space_dimension_prefactor_s": float(np.exp(intercept)),
    }


def filter_records(
    records: list[TimingRecord],
    include_poorly_defined_singlets: bool,
    include_h2_1: bool,
) -> tuple[list[TimingRecord], list[TimingRecord]]:
    excluded = set(DEFAULT_EXCLUDED_MOLECULES)
    if include_poorly_defined_singlets:
        excluded.difference_update({"H2_2", "H2_3", "C2", "O2"})
    if include_h2_1:
        excluded.discard("H2_1")
    included = [record for record in records if record.molecule not in excluded]
    omitted = [record for record in records if record.molecule in excluded]
    return included, omitted


def omission_note(record: TimingRecord) -> str:
    return EXCLUSION_REASONS.get(record.molecule, "Excluded from this analysis.")


def format_float(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "NA"
    return f"{value:.{digits}g}"


def write_markdown(
    records: list[TimingRecord],
    omitted_records: list[TimingRecord],
    fixed_cutoff_rows_data: list[dict[str, Any]],
    fixed_cutoff_scaling: dict[str, float | int] | None,
    suite_dir: Path,
    output_md: Path,
    fit_min_cutoff: int,
    fixed_cutoff: int,
) -> None:
    timed = [record for record in records if record.status == "timed"]
    metadata_only = [record for record in records if record.status != "timed"]
    rows = [
        "| Molecule | e/o | D | n_samps_max | unique cap | N | candidates | selected s | scan s | overhead | cutoff exponent |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for record in records:
        eo = (
            f"{record.active_electrons}/{record.active_orbitals}"
            if record.active_electrons is not None and record.active_orbitals is not None
            else "NA"
        )
        rows.append(
            "| "
            + " | ".join(
                [
                    record.molecule,
                    eo,
                    str(record.sector_dimension or "NA"),
                    str(record.n_samps_max or "NA"),
                    str(record.n_unq_samps_max or "NA"),
                    str(record.selected_n_cutoff or "NA"),
                    str(record.candidate_count or "NA"),
                    format_float(record.selected_elapsed_s),
                    format_float(record.mkct_elapsed_s),
                    format_float(record.overhead_ratio),
                    format_float(record.cutoff_exponent, 2),
                ]
            )
            + " |"
        )

    with output_md.open("w") as handle:
        handle.write("# Molecule-Aware MKCT-NQS-IRL Timing Complexity\n\n")
        handle.write(
            "This report is derived only from saved JSON files under "
            f"`{suite_dir}`. It does not rerun molecular generation, NQS "
            "training, KPM, or IRL workflows.\n\n"
        )
        handle.write("## Complexity Model\n\n")
        handle.write(
            "- Effective state dimension is the sampled-sector `sector_dimension` (`D`).\n"
            "- Selected cutoff `N_cutoff` is treated as the moment/Krylov depth (`N`).\n"
            "- A fixed-cutoff spectrum is approximately `O(n_dir * N * matvec(D))`; "
            "for these sampled-sector runs the observed candidate timings are close "
            "to `O(ND)` except for the largest C10H8 case.\n"
            "- The adaptive scan evaluates cutoffs `10, 30, 50, ... N`, so its "
            "expected scan work is `O(D * sum_i N_i) ~= O(D * N^2 / step)`.\n\n"
        )
        handle.write("## Timing Table\n\n")
        handle.write("\n".join(rows))
        handle.write("\n\n")
        if omitted_records:
            handle.write("Omitted from this analysis:\n\n")
            for record in omitted_records:
                handle.write(f"- `{record.molecule}`: {omission_note(record)}\n")
            handle.write("\n")
        if metadata_only:
            names = ", ".join(record.molecule for record in metadata_only)
            handle.write(f"`{names}` has sampling metadata but no timing info JSON.\n\n")
        if fixed_cutoff_rows_data:
            handle.write(f"## Fixed N={fixed_cutoff} Active-Space Scaling\n\n")
            handle.write(
                "This table compares the recorded candidate time at the same cutoff "
                f"`N_cutoff={fixed_cutoff}` against the sampled active-space sector "
                "dimension `D`.\n\n"
            )
            handle.write(
                "| Molecule | e/o | D | N_cutoff | candidate time s | candidate error |\n"
            )
            handle.write("|---|---:|---:|---:|---:|---:|\n")
            for row in fixed_cutoff_rows_data:
                eo = f"{row['active_electrons']}/{row['active_orbitals']}"
                handle.write(
                    "| "
                    + " | ".join(
                        [
                            str(row["molecule"]),
                            eo,
                            str(row["sector_dimension"]),
                            str(row["N_cutoff"]),
                            format_float(float(row["elapsed_s"])),
                            format_float(float(row["candidate_error"])),
                        ]
                    )
                    + " |\n"
                )
            if fixed_cutoff_scaling is not None:
                handle.write(
                    "\nFixed-cutoff fit: candidate time scales as "
                    f"`D^{fixed_cutoff_scaling['active_space_dimension_exponent']:.2f}` "
                    f"over {fixed_cutoff_scaling['fit_point_count']} retained points.\n\n"
                )
            else:
                handle.write("\nToo few fixed-cutoff points for an active-space fit.\n\n")
        handle.write("## Readout\n\n")
        if timed:
            overhead = [record for record in timed if record.overhead_ratio is not None]
            worst = max(overhead, key=lambda record: record.overhead_ratio or -1.0)
            slowest = max(timed, key=lambda record: record.mkct_elapsed_s or -1.0)
            handle.write(
                f"- The largest adaptive overhead is {worst.molecule}: "
                f"{format_float(worst.mkct_elapsed_s)} s scan / "
                f"{format_float(worst.selected_elapsed_s)} s selected = "
                f"{format_float(worst.overhead_ratio)}x.\n"
            )
            handle.write(
                f"- The slowest timed scan is {slowest.molecule} at "
                f"{format_float(slowest.mkct_elapsed_s)} s over "
                f"{slowest.candidate_count} candidates.\n"
            )
            handle.write(
                f"- Per-molecule cutoff exponents use N_cutoff >= {fit_min_cutoff} "
                "when at least three points are available; otherwise all positive "
                "candidate timings are used and noted in the CSV.\n\n"
            )
        handle.write("## Optimization Suggestions\n\n")
        handle.write(
            "- Reduce adaptive scan overhead with coarse-to-fine cutoff selection or "
            "early stopping after repeated small spectral changes.\n"
            "- Cache or bypass expensive per-candidate spectrum reconstruction when a "
            "cheaper convergence proxy is sufficient.\n"
            "- Add future phase timers for loading, recurrence/Jacobi work, spectrum "
            "reconstruction, normalization, GPU transfer/cache clearing, and saving.\n"
            "- Predict initial cutoff by molecule family or `D`; the retained small and "
            "medium systems converge by 70-210 moments, while C10H8 requires a much "
            "higher cutoff.\n"
            "- Investigate C10H8 specifically because its fixed selected run is much "
            "shorter than its full adaptive scan and its candidate scaling is superlinear.\n"
        )


def finite_records(records: list[TimingRecord]) -> list[TimingRecord]:
    return [
        record
        for record in records
        if record.status == "timed"
        and record.sector_dimension is not None
        and record.sector_dimension > 0
        and record.selected_elapsed_s is not None
        and record.selected_elapsed_s > 0.0
        and record.mkct_elapsed_s is not None
        and record.mkct_elapsed_s > 0.0
    ]


def plain_log_formatter(value: float, _position: int) -> str:
    if value <= 0.0:
        return ""
    if 1.0e-2 <= value < 1.0e5:
        return f"{value:g}"
    return f"{value:.0e}"


def annotate_point(
    ax: plt.Axes,
    x_value: float,
    y_value: float,
    label: str,
    offset: tuple[float, float] = (3.0, 0.0),
) -> None:
    ax.annotate(
        label,
        xy=(x_value, y_value),
        xytext=offset,
        textcoords="offset points",
        fontsize=5.3,
        va="center",
    )


def plot_summary(records: list[TimingRecord], suite_dir: Path, output_prefix: Path) -> None:
    timed = finite_records(records)
    if not timed:
        return

    configure_matplotlib()
    fig, axes = plt.subplots(
        2,
        2,
        figsize=(7.0, 5.1),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.15, 1.0]},
    )
    ax_scan, ax_dim, ax_overhead, ax_ratio = axes.ravel()

    colors = [
        "#0072B2",
        "#D55E00",
        "#009E73",
        "#CC79A7",
        "#E69F00",
        "#56B4E9",
        "#4D4D4D",
        "#8A5A44",
        "#7F3C8D",
        "#11A579",
        "#3969AC",
    ]
    color_by_name = {record.molecule: colors[i % len(colors)] for i, record in enumerate(timed)}

    for record in timed:
        info_json = (
            suite_dir
            / record.data_name
            / "electronic_irl_molaware"
            / f"{record.data_name}_MKCT_NQS_IRL_info.json"
        )
        info = load_json(info_json)
        history = info.get("history") or []
        n_cutoff = np.asarray([row.get("N_cutoff", np.nan) for row in history], dtype=float)
        elapsed_s = np.asarray([row.get("elapsed_s", np.nan) for row in history], dtype=float)
        valid = np.isfinite(n_cutoff) & np.isfinite(elapsed_s) & (elapsed_s > 0.0)
        if np.count_nonzero(valid) == 0:
            continue
        ax_scan.loglog(
            n_cutoff[valid],
            elapsed_s[valid],
            marker="o",
            markersize=2.7,
            linewidth=0.9,
            color=color_by_name[record.molecule],
            label=record.molecule,
        )

    dim = np.asarray([record.sector_dimension for record in timed], dtype=float)
    selected = np.asarray([record.selected_elapsed_s for record in timed], dtype=float)
    scan = np.asarray([record.mkct_elapsed_s for record in timed], dtype=float)
    selected_n = np.asarray([record.selected_n_cutoff for record in timed], dtype=float)
    ratio = scan / selected
    dim_offsets = {
        "H2O": (3, -6),
        "H2S": (3, 6),
        "H2_3": (3, -6),
        "C6H6": (3, 6),
        "N2": (3, -7),
        "NH3": (3, 7),
    }
    overhead_offsets = {
        "H2O": (5, -14),
        "H2S": (8, 12),
        "N2": (10, -12),
        "NH3": (5, 14),
        "O2": (8, -1),
    }
    ratio_offsets = {
        "H2O": (3, -13),
        "H2S": (3, -6),
        "H2_3": (3, -1),
        "N2": (3, -11),
        "NH3": (3, 13),
        "O2": (3, 4),
    }

    for record, d_value, selected_value, scan_value, ratio_value, n_value in zip(
        timed, dim, selected, scan, ratio, selected_n, strict=True
    ):
        color = color_by_name[record.molecule]
        ax_dim.loglog(d_value, selected_value, "o", markersize=4.0, color=color)
        annotate_point(
            ax_dim,
            d_value,
            selected_value,
            record.molecule,
            dim_offsets.get(record.molecule, (3, 0)),
        )
        ax_overhead.loglog(selected_value, scan_value, "o", markersize=4.0, color=color)
        annotate_point(
            ax_overhead,
            selected_value,
            scan_value,
            record.molecule,
            overhead_offsets.get(record.molecule, (3, 0)),
        )
        ax_ratio.semilogx(n_value, ratio_value, "o", markersize=4.0, color=color)
        annotate_point(
            ax_ratio,
            n_value,
            ratio_value,
            record.molecule,
            ratio_offsets.get(record.molecule, (3, 0)),
        )

    fit_mask = np.isfinite(dim) & np.isfinite(selected) & (dim > 0.0) & (selected > 0.0)
    if np.count_nonzero(fit_mask) >= 3:
        slope, intercept = np.polyfit(np.log(dim[fit_mask]), np.log(selected[fit_mask]), 1)
        fit_d = np.geomspace(dim[fit_mask].min(), dim[fit_mask].max(), 200)
        ax_dim.loglog(
            fit_d,
            np.exp(intercept) * fit_d**slope,
            color="#4D4D4D",
            linestyle="--",
            linewidth=0.9,
            label=f"Fit: t ∝ D^{slope:.2f}",
        )
        ax_dim.legend(loc="lower right", handlelength=2.0)

    min_line = min(selected.min(), scan.min())
    max_line = max(selected.max(), scan.max())
    ax_overhead.loglog(
        [min_line, max_line],
        [min_line, max_line],
        color="#4D4D4D",
        linestyle="--",
        linewidth=0.8,
        label="1:1",
    )
    ax_overhead.legend(loc="upper left", handlelength=2.0)

    ax_scan.set_xlabel("N_cutoff")
    ax_scan.set_ylabel("Candidate time (s)")
    ax_scan.legend(ncol=3, loc="upper left", handlelength=1.6, columnspacing=0.8)
    ax_dim.set_xlabel("Sector dimension D")
    ax_dim.set_ylabel("Selected runtime (s)")
    ax_overhead.set_xlabel("Selected runtime (s)")
    ax_overhead.set_ylabel("Adaptive scan runtime (s)")
    ax_ratio.set_xlabel("Selected N_cutoff")
    ax_ratio.set_ylabel("Scan / selected runtime")

    for label, ax in zip(("a", "b", "c", "d"), (ax_scan, ax_dim, ax_overhead, ax_ratio), strict=True):
        ax.grid(True, color="#D0D0D0", linewidth=0.45, alpha=0.55)
        ax.tick_params(direction="out")
        ax.xaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
        ax.yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.text(
            -0.13,
            1.05,
            label,
            transform=ax.transAxes,
            fontweight="bold",
            fontsize=9,
            va="top",
            clip_on=False,
        )

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    plt.close(fig)


def plot_fixed_cutoff_active_space(
    rows: list[dict[str, Any]], output_prefix: Path, fixed_cutoff: int
) -> None:
    if len(rows) < 2:
        return

    configure_matplotlib()
    fig, ax = plt.subplots(figsize=(3.35, 2.65), constrained_layout=True)
    dimension = np.asarray([row["sector_dimension"] for row in rows], dtype=float)
    elapsed_s = np.asarray([row["elapsed_s"] for row in rows], dtype=float)
    colors = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#4D4D4D"]
    label_offsets = {
        "H2O": (3, -6),
        "H2S": (3, 6),
        "C6H6": (3, 3),
        "NH3": (3, -3),
    }

    for index, row in enumerate(rows):
        color = colors[index % len(colors)]
        ax.loglog(
            row["sector_dimension"],
            row["elapsed_s"],
            "o",
            markersize=4.0,
            color=color,
        )
        annotate_point(
            ax,
            float(row["sector_dimension"]),
            float(row["elapsed_s"]),
            str(row["molecule"]),
            label_offsets.get(str(row["molecule"]), (3, 0)),
        )

    valid = np.isfinite(dimension) & np.isfinite(elapsed_s) & (dimension > 0.0) & (elapsed_s > 0.0)
    if np.count_nonzero(valid) >= 3:
        slope, intercept = np.polyfit(np.log(dimension[valid]), np.log(elapsed_s[valid]), 1)
        fit_d = np.geomspace(dimension[valid].min(), dimension[valid].max(), 200)
        ax.loglog(
            fit_d,
            np.exp(intercept) * fit_d**slope,
            color="#4D4D4D",
            linestyle="--",
            linewidth=0.9,
            label=f"Fit: t ∝ D^{slope:.2f}",
        )
        ax.legend(loc="lower right", handlelength=2.0)

    ax.set_xlabel("Sampled active-space sector dimension D")
    ax.set_ylabel(f"Candidate time at N={fixed_cutoff} (s)")
    ax.grid(True, color="#D0D0D0", linewidth=0.45, alpha=0.55)
    ax.tick_params(direction="out")
    ax.xaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(plain_log_formatter))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.yaxis.set_minor_formatter(NullFormatter())

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{output_prefix}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{output_prefix}.pdf", bbox_inches="tight")
    fig.savefig(f"{output_prefix}.svg", bbox_inches="tight")
    plt.close(fig)


def write_summary_json(
    records: list[TimingRecord],
    omitted_records: list[TimingRecord],
    fixed_cutoff_rows_data: list[dict[str, Any]],
    fixed_cutoff_scaling: dict[str, float | int] | None,
    suite_dir: Path,
    output_json: Path,
    fit_min_cutoff: int,
    fixed_cutoff: int,
) -> None:
    timed = [record for record in records if record.status == "timed"]
    payload = {
        "source": str(suite_dir),
        "fit_min_cutoff": fit_min_cutoff,
        "complexity_model": {
            "effective_dimension": "sector_dimension",
            "selected_cost": "O(n_dir * N_cutoff * matvec(D)); empirically near O(ND)",
            "adaptive_scan_cost": "O(D * sum(candidate_N_cutoff)) ~= O(D * N^2 / step)",
        },
        "fixed_cutoff_active_space_scaling": {
            "N_cutoff": int(fixed_cutoff),
            "rows": fixed_cutoff_rows_data,
            "fit": fixed_cutoff_scaling,
        },
        "records": [record_to_row(record) for record in records],
    }
    if omitted_records:
        payload["omitted_records"] = [record_to_row(record) for record in omitted_records]
        payload["omission_reasons"] = {
            record.molecule: omission_note(record) for record in omitted_records
        }
    if timed:
        payload["timed_record_count"] = len(timed)
        payload["metadata_only"] = [record.data_name for record in records if record.status != "timed"]
    with output_json.open("w") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def main() -> None:
    args = parse_args()
    records = collect_records(args.suite_dir, args.fit_min_cutoff)
    if not records:
        raise SystemExit(f"No molecule-aware sampling JSON files found under {args.suite_dir}")
    output_records, omitted_records = filter_records(
        records, args.include_poorly_defined_singlets, args.include_h2_1
    )
    fixed_rows = fixed_cutoff_rows(output_records, args.suite_dir, args.fixed_cutoff)
    fixed_scaling = fit_fixed_cutoff_scaling(fixed_rows)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "molaware_timing_complexity_table.csv"
    fixed_csv_path = args.output_dir / f"molaware_N{args.fixed_cutoff}_active_space_complexity.csv"
    json_path = args.output_dir / "molaware_timing_complexity_summary.json"
    md_path = args.output_dir / "molaware_timing_complexity_report.md"
    figure_prefix = args.output_dir / "molaware_timing_complexity"
    fixed_figure_prefix = args.output_dir / f"molaware_N{args.fixed_cutoff}_active_space_complexity"

    write_csv(output_records, csv_path)
    write_dict_csv(fixed_rows, fixed_csv_path)
    write_summary_json(
        output_records,
        omitted_records,
        fixed_rows,
        fixed_scaling,
        args.suite_dir,
        json_path,
        args.fit_min_cutoff,
        args.fixed_cutoff,
    )
    write_markdown(
        output_records,
        omitted_records,
        fixed_rows,
        fixed_scaling,
        args.suite_dir,
        md_path,
        args.fit_min_cutoff,
        args.fixed_cutoff,
    )
    plot_summary(output_records, args.suite_dir, figure_prefix)
    plot_fixed_cutoff_active_space(fixed_rows, fixed_figure_prefix, args.fixed_cutoff)

    print(f"Saved {csv_path}")
    print(f"Saved {fixed_csv_path}")
    print(f"Saved {json_path}")
    print(f"Saved {md_path}")
    print(f"Saved {figure_prefix}.png")
    print(f"Saved {figure_prefix}.pdf")
    print(f"Saved {figure_prefix}.svg")
    print(f"Saved {fixed_figure_prefix}.png")
    print(f"Saved {fixed_figure_prefix}.pdf")
    print(f"Saved {fixed_figure_prefix}.svg")


if __name__ == "__main__":
    main()
