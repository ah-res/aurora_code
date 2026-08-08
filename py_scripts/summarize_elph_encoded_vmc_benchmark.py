"""Summarize encoded ELPH VMC/NQS benchmark CSV diagnostics."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import statistics


METRICS = (
    "delta_E",
    "variance",
    "fidelity",
    "response_state_error_max",
    "spectrum_L2_error",
    "spectrum_L1_error",
    "spectrum_M0_delta",
    "lowest_pole_energy_ev",
    "lowest_pole_weight_fraction",
    "sampling_probe_unique",
    "sampling_export_probe_unique",
)


def _as_float(row, key):
    value = row.get(key, "")
    if value in ("", None):
        return None
    try:
        return float(value)
    except ValueError:
        return None


def _format(value):
    if value is None:
        return ""
    return f"{value:.8e}"


def _has_metric(rows, metric):
    return any(metric in row for row in rows)


def _metric_or_default(row, metric, default, sign=1.0):
    value = row.get(metric)
    if value is None:
        return default
    return sign * value


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate encoded ELPH VMC/NQS benchmark diagnostics."
    )
    parser.add_argument("input_csv")
    parser.add_argument(
        "--output-csv",
        default=None,
        help="Defaults to <input stem>_summary.csv.",
    )
    parser.add_argument(
        "--output-md",
        default=None,
        help="Defaults to <input stem>_summary.md.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_csv = Path(args.input_csv)
    output_csv = (
        Path(args.output_csv)
        if args.output_csv is not None
        else input_csv.with_name(input_csv.stem + "_summary.csv")
    )
    output_md = (
        Path(args.output_md)
        if args.output_md is not None
        else input_csv.with_name(input_csv.stem + "_summary.md")
    )

    with input_csv.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"No rows found in {input_csv}.")

    groups = {}
    for row in rows:
        if row.get("export_skipped") == "True":
            continue
        key = (
            row.get("data_name", ""),
            row.get("parameterization", ""),
            row.get("warm_start", ""),
            row.get("sample_factor", ""),
            row.get("unique_factor", ""),
        )
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for key, group_rows in sorted(groups.items()):
        data_name, parameterization, warm_start, sample_factor, unique_factor = key
        summary = {
            "data_name": data_name,
            "parameterization": parameterization,
            "warm_start": warm_start,
            "sample_factor": sample_factor,
            "unique_factor": unique_factor,
            "n_runs": len(group_rows),
        }
        for metric in METRICS:
            values = [
                value
                for value in (_as_float(row, metric) for row in group_rows)
                if value is not None
            ]
            if not values:
                continue
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_min"] = min(values)
            summary[f"{metric}_max"] = max(values)
            summary[f"{metric}_std"] = (
                statistics.pstdev(values) if len(values) > 1 else 0.0
            )
        summary_rows.append(summary)

    fieldnames = sorted({key for row in summary_rows for key in row})
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    by_data = {}
    for row in summary_rows:
        by_data.setdefault(row["data_name"], []).append(row)

    lines = ["# Encoded ELPH VMC/NQS Benchmark Summary", ""]
    lines.append(f"Input: `{input_csv}`")
    lines.append("")
    for data_name, data_rows in sorted(by_data.items()):
        lines.append(f"## {data_name}")
        l2_ranked = sorted(
            data_rows,
            key=lambda row: (
                _metric_or_default(row, "spectrum_L2_error_mean", float("inf")),
                _metric_or_default(row, "response_state_error_max_mean", float("inf")),
                _metric_or_default(row, "fidelity_mean", float("inf"), sign=-1.0),
            ),
        )
        lines.append("")
        if _has_metric(data_rows, "spectrum_L2_error_mean"):
            best_l2 = l2_ranked[0]
            lines.append(
                "Lowest raw spectrum L2 row: "
                f"`{best_l2['parameterization']}` / `{best_l2['warm_start']}` "
                f"(sample_factor={best_l2['sample_factor']}, "
                f"unique_factor={best_l2['unique_factor']})."
            )
            lines.append(
                "Raw spectrum L2 is reported without peak normalization; interpret it "
                "together with fidelity, response-state error, M0 delta, and raw poles."
            )
        if _has_metric(data_rows, "fidelity_mean"):
            state_ranked = sorted(
                data_rows,
                key=lambda row: (
                    _metric_or_default(row, "response_state_error_max_mean", float("inf")),
                    _metric_or_default(row, "fidelity_mean", float("inf"), sign=-1.0),
                    _metric_or_default(row, "delta_E_mean", float("inf")),
                ),
            )
            best_state = state_ranked[0]
            lines.append(
                "Best state-quality row by response error then fidelity: "
                f"`{best_state['parameterization']}` / `{best_state['warm_start']}` "
                f"(sample_factor={best_state['sample_factor']}, "
                f"unique_factor={best_state['unique_factor']})."
            )
        lines.append("")
        lines.append(
            "| parameterization | warm_start | n | dE mean | variance mean | "
            "fidelity mean | response err mean | spectrum L2 mean | M0 delta mean |"
        )
        lines.append(
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        )
        for row in l2_ranked:
            lines.append(
                "| "
                f"{row['parameterization']} | {row['warm_start']} | "
                f"{row['n_runs']} | "
                f"{_format(row.get('delta_E_mean'))} | "
                f"{_format(row.get('variance_mean'))} | "
                f"{_format(row.get('fidelity_mean'))} | "
                f"{_format(row.get('response_state_error_max_mean'))} | "
                f"{_format(row.get('spectrum_L2_error_mean'))} | "
                f"{_format(row.get('spectrum_M0_delta_mean'))} |"
            )
        lines.append("")
    output_md.write_text("\n".join(lines) + "\n")
    print(f"Wrote summary CSV to {output_csv}")
    print(f"Wrote summary Markdown to {output_md}")


if __name__ == "__main__":
    main()
