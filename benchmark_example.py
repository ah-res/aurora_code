"""Benchmark the major stages of the workflow demonstrated in ``example.py``."""

import json
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from aurora_mkct import (
    FCI_AS,
    KPM_AS,
    active_space_tag,
    basis_tag,
    generate_mol_data,
    molecule_basis_name,
)


# Benchmark configuration. Keep these values aligned with example.py when
# comparing its runtime, or edit them together for basis/active-space studies.
MOLECULE = "H2O"
BASIS = "sto-3g"
ACTIVE_ELECTRONS = 8
ACTIVE_ORBITALS = 6

N_LAYER = 1
N_HIDDEN = 64
N_LAYER_PHASE = 1
N_HIDDEN_PHASE = 128
N_TRAIN = 3000
SEED = 111

# Zero preserves run_moments' public behavior of selecting the moment count.
N_MOMENTS = 0
XLIM_EV = 50
FCI_K = 1001
SPECTRUM_REPEATS = 5


def _summary(samples):
    """Return JSON-serializable wall-time statistics in seconds."""
    values = [float(value) for value in samples]
    return {
        "samples_seconds": values,
        "mean_seconds": statistics.fmean(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "std_seconds": statistics.pstdev(values),
    }


def _time_call(label, function, *args, **kwargs):
    """Measure one complete call and report its wall time immediately."""
    started = time.perf_counter()
    result = function(*args, **kwargs)
    elapsed = time.perf_counter() - started
    print(f"[benchmark] {label}: {elapsed:.6f} s", flush=True)
    return result, elapsed


def _run_command(command):
    """Run a workflow subprocess while streaming its output to the terminal."""
    return subprocess.run(command, check=True)


def _git_revision():
    """Return the current revision when the benchmark is run in a Git checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_report(report, report_path):
    """Persist completed and partial results after every benchmark outcome."""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")


def _print_summary(stages):
    """Print the primary timing for each completed benchmark stage."""
    print("\nBenchmark summary (wall time)")
    print(
        f"{'Stage':<24} {'Runs':>6} {'Mean (s)':>14} "
        f"{'Min (s)':>14} {'Max (s)':>14} {'Std (s)':>14}"
    )
    print("-" * 91)
    for name, result in stages.items():
        samples = result["samples_seconds"]
        print(
            f"{name:<24} {len(samples):>6d} "
            f"{result['mean_seconds']:>14.6f} "
            f"{result['min_seconds']:>14.6f} "
            f"{result['max_seconds']:>14.6f} "
            f"{result['std_seconds']:>14.6f}"
        )


def main():
    """Run and record the configured end-to-end benchmark."""
    if SPECTRUM_REPEATS < 1:
        raise ValueError("SPECTRUM_REPEATS must be at least one.")

    started_at = datetime.now(timezone.utc)
    timestamp = started_at.strftime("%Y%m%dT%H%M%SZ")
    expected_data_name = molecule_basis_name(
        MOLECULE, BASIS, ACTIVE_ELECTRONS, ACTIVE_ORBITALS
    )
    molecule_dir = Path("molecules") / expected_data_name
    output_dir = Path("data") / expected_data_name
    report_path = Path("benchmarks") / f"{expected_data_name}_{timestamp}.json"

    parameters = {
        "molecule": MOLECULE,
        "basis": BASIS,
        "active_electrons": ACTIVE_ELECTRONS,
        "active_orbitals": ACTIVE_ORBITALS,
        "n_layer": N_LAYER,
        "n_hidden": N_HIDDEN,
        "n_layer_phase": N_LAYER_PHASE,
        "n_hidden_phase": N_HIDDEN_PHASE,
        "n_train": N_TRAIN,
        "seed": SEED,
        "n_moments": N_MOMENTS,
        "xlim_eV": XLIM_EV,
        "fci_k": FCI_K,
        "spectrum_repeats": SPECTRUM_REPEATS,
    }
    report = {
        "status": "running",
        "started_at_utc": started_at.isoformat(),
        "dataset_name": expected_data_name,
        "dataset_directory_preexisting": molecule_dir.is_dir(),
        "parameters": parameters,
        "environment": {
            "python": sys.version,
            "python_executable": sys.executable,
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "git_revision": _git_revision(),
            "thread_environment": {
                name: os.environ.get(name)
                for name in (
                    "OMP_NUM_THREADS",
                    "MKL_NUM_THREADS",
                    "OPENBLAS_NUM_THREADS",
                    "NUMEXPR_NUM_THREADS",
                )
            },
        },
        "commands": {},
        "stages": {},
    }

    try:
        data_name, setup_seconds = _time_call(
            "molecular_setup",
            generate_mol_data,
            MOLECULE,
            basis=BASIS,
            use_cache=True,
            active_electrons=ACTIVE_ELECTRONS,
            active_orbitals=ACTIVE_ORBITALS,
            run_ccsd=False,
            run_ccsd_t=True,
        )
        if data_name != expected_data_name:
            raise RuntimeError(
                f"Expected dataset {expected_data_name}, generated {data_name}."
            )
        report["stages"]["molecular_setup"] = _summary([setup_seconds])

        metadata_path = molecule_dir / f"{data_name}_active_space.json"
        if metadata_path.is_file():
            with metadata_path.open(encoding="utf-8") as stream:
                metadata = json.load(stream)
            report["sector_dimension"] = metadata.get("sector_dimension")

        run_tag = (
            f"{basis_tag(BASIS)}_"
            f"{active_space_tag(ACTIVE_ELECTRONS, ACTIVE_ORBITALS)}"
        )
        common_arguments = [
            "-o", str(output_dir),
            "-m", str(molecule_dir),
            "-single_phase",
            "-n", "1",
            "-output_freq", "25",
            "-save_freq", "-1",
            "-n_layer", str(N_LAYER),
            "-n_hid", str(N_HIDDEN),
            "-n_layer_phase", str(N_LAYER_PHASE),
            "-n_hid_phase", str(N_HIDDEN_PHASE),
            "-lr", "0.001",
            "-s", str(SEED),
            "-n_train", str(N_TRAIN),
        ]
        nqs_command = [
            sys.executable, "-u", "-m", "aurora_mkct.nqs.run", *common_arguments
        ]
        report["commands"]["nqs"] = nqs_command
        _, nqs_seconds = _time_call("nqs", _run_command, nqs_command)
        report["stages"]["nqs"] = _summary([nqs_seconds])

        checkpoint = output_dir / f"energy_optimizer_{run_tag}.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing {checkpoint} after successful NQS subprocess."
            )

        moments_command = [
            sys.executable,
            "-u",
            "-m",
            "aurora_mkct.nqs.run_moments",
            "-c",
            "-NOM",
            str(N_MOMENTS),
            *common_arguments,
        ]
        report["commands"]["kpm_moments"] = moments_command
        _, moments_seconds = _time_call(
            "kpm_moments", _run_command, moments_command
        )
        report["stages"]["kpm_moments"] = _summary([moments_seconds])

        kpm_as_samples = []
        for repetition in range(1, SPECTRUM_REPEATS + 1):
            _, elapsed = _time_call(
                f"kpm_as[{repetition}/{SPECTRUM_REPEATS}]",
                KPM_AS,
                data_name,
                XLIM=XLIM_EV,
                SAVE=False,
            )
            kpm_as_samples.append(elapsed)
            # Preserve completed repetitions if a later call is interrupted.
            report["stages"]["kpm_as"] = _summary(kpm_as_samples)

        fci_as_samples = []
        for repetition in range(1, SPECTRUM_REPEATS + 1):
            _, elapsed = _time_call(
                f"fci_as[{repetition}/{SPECTRUM_REPEATS}]",
                FCI_AS,
                data_name,
                k=FCI_K,
                XLIM=XLIM_EV,
                SAVE=False,
            )
            fci_as_samples.append(elapsed)
            # Preserve completed repetitions if a later call is interrupted.
            report["stages"]["fci_as"] = _summary(fci_as_samples)

        report["status"] = "completed"
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["total_wall_seconds"] = (
            datetime.now(timezone.utc) - started_at
        ).total_seconds()
        _print_summary(report["stages"])
    except BaseException as error:
        report["status"] = "failed"
        report["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        report["total_wall_seconds"] = (
            datetime.now(timezone.utc) - started_at
        ).total_seconds()
        report["failure"] = {
            "type": type(error).__name__,
            "message": str(error),
            "traceback": traceback.format_exc(),
        }
        raise
    finally:
        _write_report(report, report_path)
        print(f"[benchmark] report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
