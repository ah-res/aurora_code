"""Compare NumPy and Torch-CPU correlation-moment recurrence performance."""

import argparse
import json
import pickle
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from aurora_mkct.kpm.kpmpy import correlation_moments  # noqa: E402


def _summary(samples):
    return {
        "samples_seconds": samples,
        "mean_seconds": statistics.fmean(samples),
        "median_seconds": statistics.median(samples),
        "minimum_seconds": min(samples),
        "maximum_seconds": max(samples),
        "population_std_seconds": statistics.pstdev(samples),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="H2O_sto3g_8_6")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least one")

    molecule_root = REPOSITORY_ROOT / "molecules" / args.dataset
    with (molecule_root / f"{args.dataset}_NN_ham_sp.pkl").open("rb") as stream:
        hamiltonian = pickle.load(stream)
    with (molecule_root / f"{args.dataset}_NN_dip_sp_XYZ.pkl").open("rb") as stream:
        dipoles = pickle.load(stream)
    _, hamiltonian_scale, saved_moment_count = np.load(
        molecule_root / f"{args.dataset}_NN_e_gs_HSC_NOM.npy"
    )

    # Setup is deliberately outside the timed region: this benchmark isolates
    # backend conversion plus the correlation-moment recurrence.
    _, ground_state = spla.eigsh(hamiltonian, k=1, which="SA")
    hamiltonian_tilde = hamiltonian / (
        float(hamiltonian_scale.real) * 1.4
    )
    moment_count = int(saved_moment_count.real)

    for backend in ("cpu", "torch_cpu"):
        correlation_moments(
            hamiltonian_tilde, dipoles, ground_state[:, 0], 20,
            device=backend,
        )

    results = {}
    outputs = {}
    for backend in ("cpu", "torch_cpu"):
        samples = []
        for repetition in range(1, args.repeats + 1):
            started = time.perf_counter()
            outputs[backend] = correlation_moments(
                hamiltonian_tilde,
                dipoles,
                ground_state[:, 0],
                moment_count,
                device=backend,
            )
            elapsed = time.perf_counter() - started
            samples.append(elapsed)
            print(f"{backend} run {repetition}: {elapsed:.6f} s", flush=True)
        results[backend] = _summary(samples)

    np.testing.assert_allclose(
        outputs["torch_cpu"], outputs["cpu"], rtol=1e-10, atol=1e-10
    )
    results["dataset"] = args.dataset
    results["dimension"] = hamiltonian.shape[0]
    results["hamiltonian_nnz"] = hamiltonian.nnz
    results["moment_count"] = moment_count
    results["torch_threads"] = torch.get_num_threads()
    results["torch_cpu_over_numpy_ratio"] = (
        results["torch_cpu"]["mean_seconds"]
        / results["cpu"]["mean_seconds"]
    )
    results["outputs_agree"] = True

    print(json.dumps(results, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
