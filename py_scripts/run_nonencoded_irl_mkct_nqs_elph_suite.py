from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]
PYTHON_BIN = Path("/home/ubuntu/miniconda3/envs/aurora/bin/python")
BENCHMARK_SCRIPT = ROOT / "py_scripts/benchmark_irl_mkct_nqs_elph_spectra.py"

DEFAULT_DATASETS = (
    "H2_1_sto3g_2_2_pyscf",
    "H2O_sto3g_8_6_pyscf",
    "NH3_sto3g_8_7_pyscf",
    "N2_sto3g_10_8_pyscf",
    "H2S_sto3g_8_6_pyscf",
)
DEFAULT_TOLERANCES = ("1e-6", "1e-3")


def _safe_label(value: str) -> str:
    return str(value).replace("-", "_").replace(".", "p")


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
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "dataset",
        "cutoff_tolerance",
        "status",
        "exit_code",
        "start_time",
        "end_time",
        "elapsed_s",
        "log_file",
        "result_root",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Run non-encoded IRL MKCT-NQS-ELPH spectra for H2O, NH3, N2, "
            "and H2S at 1e-6 and 1e-3 CF-MKCT convergence tolerances."
        )
    )
    parser.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", str(PYTHON_BIN)))
    parser.add_argument("--path-root", default=str(ROOT / "molecules"))
    parser.add_argument(
        "--result-root",
        default=str(ROOT / "result/nonencoded_irl_mkct_nqs_elph_3000"),
    )
    parser.add_argument(
        "--log-root",
        default=str(ROOT / "result/logs/nonencoded_irl_mkct_nqs_elph_3000"),
    )
    parser.add_argument("--datasets", nargs="+", default=list(DEFAULT_DATASETS))
    parser.add_argument("--cutoff-tolerances", nargs="+", default=list(DEFAULT_TOLERANCES))
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--training-device", default="cuda", choices=("auto", "cuda", "cpu", "torch_cpu"))
    parser.add_argument("--sampling-profile", default="molecule-aware", choices=("molecule-aware", "old"))
    parser.add_argument("--phonon-cutoffs", default="1")
    parser.add_argument("--hr-relative-cutoff", default="0.01")
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--output-freq", type=int, default=100)
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--lr", default="0.001")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", default="1e-7")
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", default="0.0005")
    parser.add_argument("--max-export-dim", default="1000000000")
    parser.add_argument("--keep-going", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--no-plot", action="store_true")
    args, passthrough = parser.parse_known_args(argv)

    result_root = Path(args.result_root)
    log_root = Path(args.log_root)
    env = os.environ.copy()
    env.setdefault("PYTHONPATH", str(ROOT))
    env.setdefault("MPLCONFIGDIR", str(ROOT / ".cache/matplotlib"))
    env.setdefault("XDG_CACHE_HOME", str(ROOT / ".cache"))
    env.setdefault("TORCH_HOME", str(ROOT / ".cache/torch"))
    env.setdefault("TMPDIR", str(result_root / ".tmp"))
    env.setdefault("TEMP", env["TMPDIR"])
    env.setdefault("TMP", env["TMPDIR"])
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.90")
    for key in ("MPLCONFIGDIR", "XDG_CACHE_HOME", "TORCH_HOME", "TMPDIR"):
        Path(env[key]).mkdir(parents=True, exist_ok=True)
    result_root.mkdir(parents=True, exist_ok=True)
    log_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    manifest = log_root / "suite_status.csv"
    for dataset in args.datasets:
        molecule_log = log_root / f"{dataset}.log"
        molecule_log.write_text("")
        for tolerance in args.cutoff_tolerances:
            tol_label = _safe_label(tolerance)
            start_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            started = time.perf_counter()
            # Keep this strictly non-encoded: do not pass any SVD encoder options.
            command = [
                str(args.python_bin),
                "-u",
                str(BENCHMARK_SCRIPT),
                "--data-names",
                dataset,
                "--path-root",
                str(args.path_root),
                "--result-root",
                str(result_root),
                "--methods",
                "irl",
                "--sampling-profiles",
                args.sampling_profile,
                "--phonon-variants",
                "qubit",
                "--artifact-label",
                f"nonencoded_no_warmstart_tol_{tol_label}",
                "--train-epochs",
                str(args.train_epochs),
                "--training-device",
                args.training_device,
                "--phonon-cutoffs",
                str(args.phonon_cutoffs),
                "--hr-relative-cutoff",
                str(args.hr_relative_cutoff),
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
                "--max-export-dim",
                str(args.max_export_dim),
            ]
            command.append("--keep-going" if args.keep_going else "--no-keep-going")
            if args.no_plot:
                command.append("--no-plot")
            command.extend(passthrough)

            with molecule_log.open("a") as log:
                log.write(f"[{start_time}] Starting {dataset}, cutoff_tolerance={tolerance}\n")
                log.write("Command: " + " ".join(command) + "\n")
                log.write(
                    "Mode: IRL MKCT-NQS-ELPH, non-encoded qubit phonons, no SVD encoding, "
                    "no exact/electronic warm-start, fresh export.\n"
                )

            print(f"=== {dataset} cutoff_tolerance={tolerance} ===", flush=True)
            exit_code = _tee_command(command, molecule_log, env)
            elapsed_s = time.perf_counter() - started
            end_time = time.strftime("%Y-%m-%dT%H:%M:%S%z")
            status = "ok" if exit_code == 0 else "failed"
            with molecule_log.open("a") as log:
                log.write(
                    f"[{end_time}] {status.upper()} {dataset}, "
                    f"cutoff_tolerance={tolerance}, exit_code={exit_code}, "
                    f"elapsed_s={elapsed_s:.3f}\n"
                )

            rows.append(
                {
                    "dataset": dataset,
                    "cutoff_tolerance": str(tolerance),
                    "status": status,
                    "exit_code": str(exit_code),
                    "start_time": start_time,
                    "end_time": end_time,
                    "elapsed_s": f"{elapsed_s:.3f}",
                    "log_file": str(molecule_log),
                    "result_root": str(result_root),
                }
            )
            _write_manifest(manifest, rows)
            if exit_code != 0 and not args.keep_going:
                return exit_code
    print(f"Results: {result_root}")
    print(f"Per-molecule logs: {log_root}")
    print(f"Suite manifest: {manifest}")
    return 1 if any(row["status"] != "ok" for row in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
