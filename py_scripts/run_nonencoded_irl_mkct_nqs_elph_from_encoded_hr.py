#!/usr/bin/env python3
"""Launch missing non-encoded ELPH IRL spectra from a hard-coded molecule table."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PYTHON_BIN = ROOT / ".." / "miniforge3" / "envs" / "KPNQS" / "bin" / "python"
BENCHMARK_SCRIPT = ROOT / "py_scripts/benchmark_irl_mkct_nqs_elph_spectra.py"
DEFAULT_CUTOFF_TOLERANCE = 1e-6
MOLECULE_CONFIGS = {
    "H2_1_sto3g_2_2_pyscf": {
        "hr_relative_cutoff": 0.01,
        "cutoff_tolerance": 1e-6,
    },
    "N2_sto3g_10_8_pyscf": {
        "hr_relative_cutoff": 0.01,
        "cutoff_tolerance": 1e-6,
    },
    "H2O_sto3g_8_6_pyscf": {
        "hr_relative_cutoff": 0.01,
        "cutoff_tolerance": 1e-6,
    },
    "H2S_sto3g_8_6_pyscf": {
        "hr_relative_cutoff": 0.01,
        "cutoff_tolerance": 1e-6,
    },
    "NH3_sto3g_8_7_pyscf": {
        "hr_relative_cutoff": 0.01,
        "cutoff_tolerance": 1e-6,
    },
    "C6H6_sto3g_6_6_pyscf": {
        "hr_relative_cutoff": 0.1,
        "cutoff_tolerance": 1e-3,
    },
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run only the missing non-encoded IRL MKCT-NQS-ELPH spectra using the "
            "nonencoded_irl_mkct_nqs_elph_3000_fci_consistent setup with a hard-coded "
            "per-molecule configuration table, matrix-free CF-MKCT, and timing logs."
        )
    )
    parser.add_argument("--python-bin", default=str(DEFAULT_PYTHON_BIN.resolve()))
    parser.add_argument("--path-root", default=str(ROOT / "molecules"))
    parser.add_argument(
        "--result-root",
        type=Path,
        default=ROOT / "result/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent",
    )
    parser.add_argument(
        "--log-root",
        type=Path,
        default=ROOT / "result/logs/nonencoded_irl_mkct_nqs_elph_3000_fci_consistent_from_encoded_hr",
    )
    parser.add_argument(
        "--cutoff-tolerance",
        type=float,
        default=DEFAULT_CUTOFF_TOLERANCE,
        help=(
            "Explicit CF-MKCT cutoff tolerance. Default is hard-coded to the "
            "intended 1e-6 convergence target."
        ),
    )
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--training-device", choices=("auto", "cuda", "cpu", "torch_cpu"), default="cuda")
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-freq", type=int, default=100)
    parser.add_argument("--max-export-dim", type=int, default=1000000000)
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--irl-distill-grad-clip", type=float, default=10.0)
    parser.add_argument("--mkct-reorthogonalize", type=int, default=1)
    parser.add_argument("--mkct-reorthogonalization-chunk-size", type=int, default=64)
    parser.add_argument("--mkct-reorthogonalization-memory-fraction", type=float, default=0.20)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--sampling-profile", default="molecule-aware", choices=("molecule-aware", "old"))
    parser.add_argument("--elph-coupling-model", default="diagonal", choices=("diagonal", "full-one-body"))
    parser.add_argument(
        "--export-frame-policy",
        default="best_sampled_local_energy_last_1000",
        choices=("final", "best_sampled_local_energy_last_1000"),
    )
    parser.add_argument("--reuse-existing", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--no-overlay", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--data-names",
        nargs="+",
        default=None,
        help="Optional subset of dataset names. Default: all successful encoded-suite molecules.",
    )
    return parser.parse_args(argv)


def _safe_label(value: str) -> str:
    return str(value).replace("-", "_").replace(".", "p")


def _load_json(path: Path) -> dict[str, object]:
    with path.open() as handle:
        return json.load(handle)


def _candidate_data_names(requested: list[str] | None) -> list[str]:
    if requested:
        return [name for name in requested if name in MOLECULE_CONFIGS]
    return list(MOLECULE_CONFIGS)


def _dataset_cutoff_tolerance(data_name: str, fallback: float) -> float:
    return float(MOLECULE_CONFIGS.get(data_name, {}).get("cutoff_tolerance", fallback))


def _expected_spectrum_path(result_root: Path, data_name: str, tolerance: float) -> Path:
    tol_label = _safe_label(f"{tolerance:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
    artifact = (
        "qphonon_vmc_initloss_normalized_state_opt_hybrid-irl"
        "_kdim_6_kevery_10_deps_1e-07_dsteps_30_dlr_0.0005"
        f"_nonencoded_no_warmstart_phcut7_tol_{tol_label}"
        f"_irl_molecule-aware_qubit_{data_name}_spectrum.csv"
    )
    return result_root / data_name / artifact


def _has_completed_spectrum(result_root: Path, data_name: str, tolerance: float) -> bool:
    if _expected_spectrum_path(result_root, data_name, tolerance).is_file():
        return True
    tol_token = _safe_label(f"{tolerance:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
    matches = sorted(result_root.glob(f"{data_name}/*phcut7_tol_{tol_token}*_spectrum.csv"))
    return any(path.is_file() for path in matches)


def _find_molecular_log(result_root: Path, data_name: str, tolerance: float) -> Path | None:
    tol_token = _safe_label(f"{tolerance:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
    matches = sorted(
        (result_root / data_name / data_name).glob(f"*phcut7_tol_{tol_token}*_molecular_log.json")
    )
    return matches[-1] if matches else None


def _timing_fields_from_log(log_path: Path | None) -> dict[str, str]:
    if log_path is None or not log_path.is_file():
        return {
            "molecular_log_json": "",
            "cfmkct_history_csv": "",
            "timing_training_s": "",
            "timing_export_s": "",
            "timing_mkct_scan_s": "",
            "timing_spectrum_s": "",
            "timing_total_s": "",
        }
    payload = _load_json(log_path)
    timing = payload.get("timing", {})
    cfmkct = payload.get("cfmkct", {})
    paths = payload.get("paths", {})
    return {
        "molecular_log_json": str(paths.get("molecular_log_json", log_path)),
        "cfmkct_history_csv": str(cfmkct.get("history_csv", "")),
        "timing_training_s": str(timing.get("training_elapsed_s", "")),
        "timing_export_s": str(timing.get("export_elapsed_s", "")),
        "timing_mkct_scan_s": str(timing.get("mkct_elapsed_s", "")),
        "timing_spectrum_s": str(timing.get("spectrum_elapsed_s", "")),
        "timing_total_s": str(timing.get("total_elapsed_s", "")),
    }


def _command_for(data_name: str, args: argparse.Namespace, hr_relative_cutoff: float, cutoff_tolerance: float) -> list[str]:
    tol_label = _safe_label(f"{cutoff_tolerance:.0e}".replace("e-0", "e-").replace("e+0", "e+"))
    return [
        str(args.python_bin),
        "-u",
        str(BENCHMARK_SCRIPT),
        "--data-names",
        data_name,
        "--path-root",
        str(args.path_root),
        "--result-root",
        str(args.result_root),
        "--methods",
        "irl",
        "--sampling-profiles",
        args.sampling_profile,
        "--phonon-variants",
        "qubit",
        "--artifact-label",
        f"nonencoded_no_warmstart_phcut7_tol_{tol_label}",
        "--train-epochs",
        str(args.train_epochs),
        # Pass the actual tolerance explicitly; the older launcher only renamed the artifact.
        "--cutoff-tolerance",
        str(cutoff_tolerance),
        "--training-device",
        args.training_device,
        "--phonon-cutoffs",
        str(args.phonon_cutoffs),
        "--elph-coupling-model",
        args.elph_coupling_model,
        "--hr-relative-cutoff",
        str(hr_relative_cutoff),
        "--n-points",
        str(args.n_points),
        "--xlim",
        str(args.xlim),
        "--output-freq",
        str(args.output_freq),
        "--hidden-size",
        str(args.hidden_size),
        "--lr",
        str(args.lr),
        "--seed",
        str(args.seed),
        "--irl-krylov-dim",
        str(args.irl_krylov_dim),
        "--irl-krylov-every",
        str(args.irl_krylov_every),
        "--irl-overlap-eps",
        str(args.irl_overlap_eps),
        "--irl-distill-steps",
        str(args.irl_distill_steps),
        "--irl-distill-lr",
        str(args.irl_distill_lr),
        "--irl-distill-grad-clip",
        str(args.irl_distill_grad_clip),
        "--mkct-reorthogonalize",
        str(args.mkct_reorthogonalize),
        "--mkct-reorthogonalization-chunk-size",
        str(args.mkct_reorthogonalization_chunk_size),
        "--mkct-reorthogonalization-memory-fraction",
        str(args.mkct_reorthogonalization_memory_fraction),
        "--max-export-dim",
        str(args.max_export_dim),
        "--export-frame-policy",
        args.export_frame_policy,
        "--no-compute-exact-diagnostics",
        "--keep-going" if args.keep_going else "--no-keep-going",
    ] + (["--reuse-existing"] if args.reuse_existing else []) + (["--no-plot"] if args.no_plot else []) + (["--no-overlay"] if args.no_overlay else [])


def _tee_command(command: list[str], log_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        return int(process.wait())


def _write_manifest(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "dataset",
        "status",
        "cutoff_tolerance",
        "hr_relative_cutoff",
        "start_time",
        "end_time",
        "elapsed_s",
        "log_file",
        "result_root",
        "mkct_strategy",
        "timing_benchmark",
        "molecular_log_json",
        "cfmkct_history_csv",
        "timing_training_s",
        "timing_export_s",
        "timing_mkct_scan_s",
        "timing_spectrum_s",
        "timing_total_s",
        "reason",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    default_cutoff_tolerance = float(args.cutoff_tolerance)
    data_names = _candidate_data_names(args.data_names)

    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    env.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
    env.setdefault("TMPDIR", str(args.result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "TMPDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    args.result_root.mkdir(parents=True, exist_ok=True)
    args.log_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    manifest = args.log_root / "suite_status.csv"
    for data_name in data_names:
        config = MOLECULE_CONFIGS[data_name]
        hr_relative_cutoff = float(config["hr_relative_cutoff"])
        cutoff_tolerance = _dataset_cutoff_tolerance(data_name, default_cutoff_tolerance)
        log_path = args.log_root / f"{data_name}.log"
        if _has_completed_spectrum(args.result_root, data_name, cutoff_tolerance):
            molecular_log_json = _find_molecular_log(args.result_root, data_name, cutoff_tolerance)
            timing_fields = _timing_fields_from_log(molecular_log_json)
            timestamp = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            with log_path.open("a") as log:
                log.write(
                    f"[{timestamp}] SKIP {data_name}: existing non-encoded spectrum found "
                    f"for cutoff_tolerance={cutoff_tolerance:g} and HR cutoff={hr_relative_cutoff:g}.\n"
                )
                log.write("HR mode selection will be re-evaluated by the benchmark on each executed run.\n")
                log.write("MKCT strategy: matrix-free CF-MKCT autocutoff with timing benchmark outputs.\n")
            rows.append(
                {
                    "dataset": data_name,
                    "status": "skipped",
                    "cutoff_tolerance": f"{cutoff_tolerance:g}",
                    "hr_relative_cutoff": f"{hr_relative_cutoff:g}",
                    "start_time": timestamp,
                    "end_time": timestamp,
                    "elapsed_s": "0.000",
                    "log_file": str(log_path),
                    "result_root": str(args.result_root),
                    "mkct_strategy": "matrix-free",
                    "timing_benchmark": "existing spectrum already has molecular timing JSON/CF-MKCT history CSV",
                    **timing_fields,
                    "reason": "spectrum already exists",
                }
            )
            _write_manifest(manifest, rows)
            continue

        command = _command_for(data_name, args, hr_relative_cutoff, cutoff_tolerance)
        start_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        started = time.perf_counter()
        with log_path.open("a") as log:
            log.write(f"[{start_time}] START {data_name}\n")
            log.write("Command: " + " ".join(command) + "\n")
            log.write(
                f"Mode: non-encoded qubit phonons, no warm start, explicit cutoff_tolerance={cutoff_tolerance:g}, "
                f"HR cutoff hard-coded={hr_relative_cutoff:g}.\n"
            )
            log.write(f"Phonon cutoff: {args.phonon_cutoffs}\n")
            log.write("HR mode selection will be re-evaluated during this run.\n")
            log.write("MKCT strategy: matrix-free CF-MKCT autocutoff with timing benchmark outputs.\n")
        print(f"=== {data_name} cutoff_tolerance={cutoff_tolerance:g} hr_relative_cutoff={hr_relative_cutoff:g} ===")
        if args.dry_run:
            end_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            rows.append(
                {
                    "dataset": data_name,
                    "status": "dry-run",
                    "cutoff_tolerance": f"{cutoff_tolerance:g}",
                    "hr_relative_cutoff": f"{hr_relative_cutoff:g}",
                    "start_time": start_time,
                    "end_time": end_time,
                    "elapsed_s": "0.000",
                    "log_file": str(log_path),
                    "result_root": str(args.result_root),
                    "mkct_strategy": "matrix-free",
                    "timing_benchmark": "benchmark_irl_mkct_nqs_elph_spectra.py writes timing and CF-MKCT history on execution",
                    **_timing_fields_from_log(None),
                    "reason": "command not executed",
                }
            )
            _write_manifest(manifest, rows)
            continue

        exit_code = _tee_command(command, log_path, env)
        elapsed_s = time.perf_counter() - started
        end_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        status = "ok" if exit_code == 0 else "failed"
        molecular_log_json = _find_molecular_log(args.result_root, data_name, cutoff_tolerance)
        timing_fields = _timing_fields_from_log(molecular_log_json)
        with log_path.open("a") as log:
            log.write(
                f"[{end_time}] {status.upper()} {data_name}, exit_code={exit_code}, elapsed_s={elapsed_s:.3f}\n"
            )
        rows.append(
            {
                "dataset": data_name,
                "status": status,
                "cutoff_tolerance": f"{cutoff_tolerance:g}",
                "hr_relative_cutoff": f"{hr_relative_cutoff:g}",
                "start_time": start_time,
                "end_time": end_time,
                "elapsed_s": f"{elapsed_s:.3f}",
                "log_file": str(log_path),
                "result_root": str(args.result_root),
                "mkct_strategy": "matrix-free",
                "timing_benchmark": "see per-molecule molecular_log.json and cfmkct_history.csv",
                **timing_fields,
                "reason": "",
            }
        )
        _write_manifest(manifest, rows)
        if exit_code != 0 and not args.keep_going:
            return exit_code

    print(f"Results: {args.result_root}")
    print(f"Per-molecule logs: {args.log_root}")
    print(f"Suite manifest: {manifest}")
    return 1 if any(row["status"] == "failed" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
