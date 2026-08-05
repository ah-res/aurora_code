"""Profile preparation and recurrence phases for both CPU backends."""

import argparse
import gc
import json
import pickle
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import scipy.sparse.linalg as spla
import torch


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from aurora_mkct.kpm.kpmpy import _to_torch_csr  # noqa: E402


def _numpy_profile(hamiltonian, dipoles, state, n_moments):
    timings = {}
    total_start = time.perf_counter()

    phase_start = time.perf_counter()
    state = np.asarray(state).reshape(-1)
    state = state / np.linalg.norm(state)
    timings["input_and_state"] = time.perf_counter() - phase_start

    # The NumPy backend receives an existing SciPy CSR Hamiltonian and does not
    # perform an additional operator conversion inside correlation_moments.
    timings["hamiltonian_setup"] = 0.0

    phase_start = time.perf_counter()
    a0 = np.column_stack([dipole @ state for dipole in dipoles])
    timings["dipole_setup_and_apply"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    expectations = np.conjugate(state) @ a0
    a0 = a0 - state[:, None] * expectations[None, :]
    timings["centering"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    a1 = hamiltonian @ a0
    timings["first_hamiltonian_apply"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    vectors = deque([a0, a1])
    moments = np.empty(
        (len(dipoles), n_moments),
        dtype=np.result_type(hamiltonian.dtype, a0.dtype),
    )
    moments[:, 0] = np.sum(np.conjugate(a0) * a0, axis=0)
    moments[:, 1] = np.sum(np.conjugate(a0) * a1, axis=0)
    timings["moments_allocation_and_init"] = time.perf_counter() - phase_start
    timings["precalculation_total"] = time.perf_counter() - total_start

    phase_start = time.perf_counter()
    for index in range(1, n_moments // 2):
        vectors.append(2. * (hamiltonian @ vectors[1]) - vectors[0])
        vectors.popleft()
        moments[:, 2*index] = (
            2. * np.sum(np.conjugate(vectors[0]) * vectors[0], axis=0)
            - moments[:, 0]
        )
        moments[:, 2*index+1] = (
            2. * np.sum(
                np.conjugate(vectors[1]) * vectors[0], axis=0
            )
            - moments[:, 1]
        )
    timings["recurrence"] = time.perf_counter() - phase_start
    timings["result_to_numpy"] = 0.0
    timings["total"] = time.perf_counter() - total_start
    return moments, timings


def _torch_cpu_profile(hamiltonian, dipoles, state, n_moments):
    timings = {}
    device = torch.device("cpu")
    total_start = time.perf_counter()

    phase_start = time.perf_counter()
    state = np.asarray(state).reshape(-1)
    dtype = np.result_type(
        hamiltonian.dtype, state.dtype, *(dipole.dtype for dipole in dipoles)
    )
    torch_dtype = torch.from_numpy(np.empty((), dtype=dtype)).dtype
    state_torch = torch.as_tensor(state, dtype=torch_dtype, device=device)
    state_torch = state_torch / torch.linalg.vector_norm(state_torch)
    timings["input_and_state"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    hamiltonian_torch = _to_torch_csr(hamiltonian, dtype, device)
    timings["hamiltonian_setup"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    dipole_states = []
    for dipole in dipoles:
        dipole_torch = _to_torch_csr(dipole, dtype, device)
        dipole_states.append(
            torch.sparse.mm(dipole_torch, state_torch[:, None]).squeeze(1)
        )
    a0 = torch.stack(dipole_states, dim=1)
    timings["dipole_setup_and_apply"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    expectations = torch.conj(state_torch) @ a0
    a0 = a0 - state_torch[:, None] * expectations[None, :]
    timings["centering"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    a1 = torch.sparse.mm(hamiltonian_torch, a0)
    timings["first_hamiltonian_apply"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    moments = torch.empty(
        (len(dipoles), n_moments), dtype=torch_dtype, device=device
    )
    moments[:, 0] = torch.sum(torch.conj(a0) * a0, dim=0)
    moments[:, 1] = torch.sum(torch.conj(a0) * a1, dim=0)
    timings["moments_allocation_and_init"] = time.perf_counter() - phase_start
    timings["precalculation_total"] = time.perf_counter() - total_start

    phase_start = time.perf_counter()
    previous, current = a0, a1
    for index in range(1, n_moments // 2):
        following = (
            2. * torch.sparse.mm(hamiltonian_torch, current) - previous
        )
        previous, current = current, following
        moments[:, 2*index] = (
            2. * torch.sum(torch.conj(previous) * previous, dim=0)
            - moments[:, 0]
        )
        moments[:, 2*index+1] = (
            2. * torch.sum(torch.conj(current) * previous, dim=0)
            - moments[:, 1]
        )
    timings["recurrence"] = time.perf_counter() - phase_start

    phase_start = time.perf_counter()
    result = moments.numpy()
    timings["result_to_numpy"] = time.perf_counter() - phase_start
    timings["total"] = time.perf_counter() - total_start
    return result, timings


def _aggregate(samples):
    phases = samples[0]
    return {
        phase: {
            "samples_seconds": [sample[phase] for sample in samples],
            "mean_seconds": statistics.fmean(
                sample[phase] for sample in samples
            ),
            "population_std_seconds": statistics.pstdev(
                sample[phase] for sample in samples
            ),
        }
        for phase in phases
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
    _, scale, saved_moments = np.load(
        molecule_root / f"{args.dataset}_NN_e_gs_HSC_NOM.npy"
    )
    _, ground_state = spla.eigsh(hamiltonian, k=1, which="SA")
    hamiltonian = hamiltonian / (float(scale.real) * 1.4)
    n_moments = int(saved_moments.real)

    profiles = {
        "cpu": _numpy_profile,
        "torch_cpu": _torch_cpu_profile,
    }
    timings = {backend: [] for backend in profiles}
    outputs = {}
    for backend, profile in profiles.items():
        profile(hamiltonian, dipoles, ground_state[:, 0], 20)
        for repetition in range(1, args.repeats + 1):
            gc.collect()
            with torch.inference_mode():
                outputs[backend], sample = profile(
                    hamiltonian, dipoles, ground_state[:, 0], n_moments
                )
            timings[backend].append(sample)
            print(
                f"{backend} run {repetition}: "
                f"pre={sample['precalculation_total']:.6f} s, "
                f"recurrence={sample['recurrence']:.6f} s, "
                f"total={sample['total']:.6f} s",
                flush=True,
            )

    np.testing.assert_allclose(
        outputs["torch_cpu"], outputs["cpu"], rtol=1e-10, atol=1e-10
    )
    result = {
        "dataset": args.dataset,
        "dimension": hamiltonian.shape[0],
        "hamiltonian_nnz": hamiltonian.nnz,
        "moment_count": n_moments,
        "torch_threads": torch.get_num_threads(),
        "outputs_agree": True,
        "backends": {
            backend: _aggregate(samples)
            for backend, samples in timings.items()
        },
    }

    phase_names = list(result["backends"]["cpu"])
    print(f"\n{'Phase':<31} {'NumPy mean (s)':>16} {'Torch mean (s)':>16} {'Ratio':>10}")
    print("-" * 78)
    for phase in phase_names:
        numpy_mean = result["backends"]["cpu"][phase]["mean_seconds"]
        torch_mean = result["backends"]["torch_cpu"][phase]["mean_seconds"]
        ratio = torch_mean / numpy_mean if numpy_mean else float("nan")
        print(f"{phase:<31} {numpy_mean:>16.6f} {torch_mean:>16.6f} {ratio:>10.2f}")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
