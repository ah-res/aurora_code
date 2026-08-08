"""Diagnose encoded ELPH VMC basin stability and coupling continuation.

This script keeps the validated molecular SVD encoder fixed.  It probes whether
ordinary VMC energy optimization preserves a high-fidelity supervised encoded
state, and whether coupling continuation reaches the same basin from the
production electronic-vacuum warm start.
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path
import sys
import time

import numpy as np
import scipy.sparse as sp
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def _parse_ints(text):
    return tuple(int(value) for value in str(text).split(",") if value.strip())


def _parse_hidden_size(text):
    values = _parse_ints(text)
    if not values:
        raise ValueError("--hidden-size must contain at least one positive integer.")
    return values


def _parse_schedule(text):
    values = tuple(float(value) for value in str(text).split(",") if value.strip())
    if not values:
        raise ValueError("empty continuation schedule")
    if abs(values[-1] - 1.0) > 1e-12:
        raise ValueError("continuation schedules must end at lambda=1.")
    if values[0] < -1e-12 or values[-1] > 1.0 + 1e-12:
        raise ValueError("lambda values must lie in [0, 1].")
    if any(values[index] > values[index + 1] + 1e-12 for index in range(len(values) - 1)):
        raise ValueError("lambda schedules must be nondecreasing.")
    return values


def _load_encoders(path):
    with np.load(path) as archive:
        if "encoders" in archive:
            data = np.asarray(archive["encoders"], dtype=np.complex128)
            return tuple(data[index] for index in range(data.shape[0]))
        keys = sorted(key for key in archive.files if key.startswith("encoder_"))
        if not keys:
            raise ValueError(f"No encoders found in {path}.")
        return tuple(np.asarray(archive[key], dtype=np.complex128) for key in keys)


def _encoder_path(args, data_name):
    if args.encoder_file is not None:
        return Path(args.encoder_file.format(data_name=data_name))
    return Path("result") / data_name / "elph_encoded_vmc_nqs_benchmark" / "svd_encoders.npz"


def _prepare_problem(args, data_name):
    from aurora_mkct.elph import (
        build_encoded_conventional_electron_phonon_hamiltonian,
        calculate_pyscf_eph_couplings_and_frequencies,
        load_active_space_states,
        parse_phonon_cutoffs,
        select_huang_rhys_modes_for_couplings,
    )
    from aurora_mkct.mkct.utils_mkct import (
        _load_mkct_operators,
        _load_qubit_operator_artifacts,
        load_mkct_data,
    )

    couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        data_name, path_root=args.path_root
    )
    cutoffs = parse_phonon_cutoffs(args.phonon_cutoffs, n_modes=couplings.shape[1])
    couplings, cutoffs, selected_modes, _, _ = select_huang_rhys_modes_for_couplings(
        couplings, frequencies, cutoffs, cutoff=args.huang_rhys_cutoff
    )
    frequencies = np.asarray(frequencies, dtype=float)[selected_modes]
    encoders = _load_encoders(_encoder_path(args, data_name))
    if len(encoders) != np.asarray(couplings).shape[1]:
        raise ValueError(
            f"{_encoder_path(args, data_name)} contains {len(encoders)} encoders, "
            f"but mode filtering selected {np.asarray(couplings).shape[1]} modes."
        )
    electronic_hamiltonian, electronic_dipoles = _load_mkct_operators(
        data_name, path_root=args.path_root, use_nqs=False
    )
    electronic_qubit_hamiltonian, electronic_qubit_dipoles = _load_qubit_operator_artifacts(
        data_name, path_root=args.path_root
    )
    _, _, electronic_state, _ = load_mkct_data(
        data_name, path_root=args.path_root, use_nqs=False
    )
    states = load_active_space_states(data_name, path_root=args.path_root)
    encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        np.asarray(couplings, dtype=float),
        np.asarray(frequencies, dtype=float),
        encoders,
    )
    return {
        "data_name": data_name,
        "couplings": np.asarray(couplings, dtype=float),
        "frequencies": np.asarray(frequencies, dtype=float),
        "cutoffs": tuple(int(value) for value in cutoffs),
        "selected_modes": tuple(int(value) for value in selected_modes),
        "encoders": encoders,
        "electronic_hamiltonian": electronic_hamiltonian,
        "electronic_dipoles": electronic_dipoles,
        "electronic_qubit_hamiltonian": electronic_qubit_hamiltonian,
        "electronic_qubit_dipoles": electronic_qubit_dipoles,
        "electronic_state": np.asarray(electronic_state, dtype=np.complex128),
        "electronic_states": states,
        "encoded_hamiltonian": encoded_hamiltonian,
    }


def _make_wavefunction(problem, hidden_size, parameterization, seed):
    from aurora_mkct.elph.elph_vmc import (
        ElphModewisePhononWavefunction,
        ElphQubitHilbert,
        ElphQubitWavefunction,
        build_elph_vmc_qubit_hamiltonian,
    )

    qubit_hamiltonian, phonon_widths = build_elph_vmc_qubit_hamiltonian(
        problem["electronic_qubit_hamiltonian"],
        problem["couplings"],
        problem["frequencies"],
        problem["cutoffs"],
        problem["electronic_states"].shape[1],
        phonon_encoders=problem["encoders"],
    )
    hilbert = ElphQubitHilbert(problem["electronic_states"], sum(phonon_widths))
    if parameterization == "qubit":
        wavefunction = ElphQubitWavefunction(hilbert, hidden_size=hidden_size, seed=seed)
    elif parameterization == "modewise":
        wavefunction = ElphModewisePhononWavefunction(
            hilbert, phonon_widths, hidden_size=hidden_size, seed=seed
        )
    else:
        raise ValueError("--parameterization must be qubit or modewise.")
    return wavefunction, phonon_widths, qubit_hamiltonian


def _make_optimizer(problem, wavefunction, phonon_widths, couplings, args, save_dir):
    from aurora_mkct.elph.elph_vmc import build_elph_vmc_qubit_hamiltonian
    from aurora_mkct.nqs.optimizer.energy import PartialSamplingOptimizer

    qubit_hamiltonian, check_widths = build_elph_vmc_qubit_hamiltonian(
        problem["electronic_qubit_hamiltonian"],
        couplings,
        problem["frequencies"],
        problem["cutoffs"],
        problem["electronic_states"].shape[1],
        phonon_encoders=problem["encoders"],
    )
    if tuple(check_widths) != tuple(phonon_widths):
        raise ValueError("phonon widths changed during continuation.")
    save_dir = Path(save_dir).resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    opt = PartialSamplingOptimizer(
        wavefunction=wavefunction,
        qubit_hamiltonian=qubit_hamiltonian,
        qubit_dipole_series=list(problem["electronic_qubit_dipoles"]),
        pre_compute_H=False,
        normalise_psi=True,
        optimizer=torch.optim.Adam,
        optimizer_args={"lr": float(args.lr)},
        save_loc=str(save_dir),
        n_samples=int(args.samples),
        n_samples_max=int(args.samples_max),
        n_unq_samples_min=int(args.unique_min),
        n_unq_samples_max=int(args.unique_max),
        log_exact_energy=False,
    )
    full_idxs = wavefunction.hilbert.restricted2full_basis_idxs
    opt.pauli_hamiltonian.update_H(full_idxs, check_unseen=True, assume_unique=True)
    opt.pauli_hamiltonian.freeze_H()
    return opt, opt.pauli_hamiltonian.get_restricted_H().tocsr()


def _parameter_list(wavefunction):
    return [param for param in wavefunction.parameters() if param.requires_grad]


def _flatten_grads(grads, params):
    pieces = []
    for grad, param in zip(grads, params):
        if grad is None:
            pieces.append(torch.zeros_like(param, dtype=torch.float64).reshape(-1))
        else:
            pieces.append(grad.detach().to(torch.float64).reshape(-1))
    return torch.cat(pieces).cpu().numpy()


def _apply_flat_update(params, update, lr):
    offset = 0
    with torch.no_grad():
        for param in params:
            size = param.numel()
            delta = torch.as_tensor(
                update[offset : offset + size].reshape(param.shape),
                dtype=param.dtype,
                device=param.device,
            )
            param.add_(-float(lr) * delta)
            offset += size


def _sampled_sr_step(opt, wavefunction, args):
    """One sampled stochastic-reconfiguration update for mixed-radix ELPH NQS."""
    params = _parameter_list(wavefunction)
    states, counts, probs, log_psi = wavefunction.sample(opt.n_samples)
    del probs
    weights = counts.detach().cpu().numpy().astype(float)
    weights = weights / np.sum(weights)
    state_indices = wavefunction.hilbert.state2idx(states, use_restricted_idxs=False)
    psi_torch = torch.exp(
        torch.complex(log_psi[:, 0], log_psi[:, 1])
    )
    psi = psi_torch.detach().cpu().numpy().astype(np.complex128)
    sampled_hamiltonian = opt.pauli_hamiltonian.get_H(state_indices)
    local_energy = np.asarray(sampled_hamiltonian @ psi, dtype=np.complex128) / psi
    energy = np.sum(weights * local_energy)
    centered_energy = local_energy - energy

    rows = []
    for state in states:
        wavefunction.model.zero_grad(set_to_none=True)
        log_values = wavefunction.log_psi(state.reshape(1, -1))
        amp_grads = torch.autograd.grad(
            log_values[0, 0],
            params,
            retain_graph=True,
            allow_unused=True,
        )
        phase_grads = torch.autograd.grad(
            log_values[0, 1],
            params,
            retain_graph=False,
            allow_unused=True,
        )
        rows.append(
            _flatten_grads(amp_grads, params)
            + 1j * _flatten_grads(phase_grads, params)
        )
    operators = np.asarray(rows, dtype=np.complex128)
    mean_operator = np.sum(weights[:, None] * operators, axis=0)
    centered = operators - mean_operator[None, :]

    weighted_centered = centered * weights[:, None]
    gram = weighted_centered @ centered.conj().T
    gram += float(args.sr_damping) * np.eye(gram.shape[0], dtype=np.complex128)
    try:
        alpha = np.linalg.solve(gram, centered_energy)
    except np.linalg.LinAlgError:
        alpha = np.linalg.lstsq(gram, centered_energy, rcond=None)[0]
    update = 2.0 * np.real(centered.conj().T @ (weights * alpha))
    norm = float(np.linalg.norm(update))
    if np.isfinite(norm) and norm > float(args.sr_max_update_norm):
        update *= float(args.sr_max_update_norm) / norm
    _apply_flat_update(params, update, args.lr)
    opt.n_steps += 1
    opt.n_epochs += 1
    opt.log[__import__("aurora_mkct.nqs.optimizer.utils", fromlist=["LogKey"]).LogKey.E_LOC].append(
        (opt.n_steps, float(np.real(energy)))
    )
    opt.log[__import__("aurora_mkct.nqs.optimizer.utils", fromlist=["LogKey"]).LogKey.E_LOC_VAR].append(
        (opt.n_steps, float(np.sum(weights * (np.real(local_energy) - np.real(energy)) ** 2)))
    )
    opt.log[__import__("aurora_mkct.nqs.optimizer.utils", fromlist=["LogKey"]).LogKey.N_UNIQUE_SAMP].append(
        (opt.n_steps, int(len(states)))
    )
    return float(np.real(energy)), int(len(states)), norm


def _run_training_chunk(opt, wavefunction, args, n_epochs):
    if args.optimizer == "adam":
        opt.run(
            int(n_epochs),
            save_freq=None,
            save_final=False,
            reset_log=False,
            reset_optimizer=False,
            output_freq=max(1, min(int(args.output_freq), int(n_epochs))),
        )
        return
    if args.optimizer != "sampled-sr":
        raise ValueError("--optimizer must be adam or sampled-sr.")
    started = time.perf_counter()
    last_energy = np.nan
    last_unique = 0
    last_norm = np.nan
    for epoch in range(1, int(n_epochs) + 1):
        last_energy, last_unique, last_norm = _sampled_sr_step(opt, wavefunction, args)
        if epoch == 1 or epoch % max(1, min(int(args.output_freq), int(n_epochs))) == 0:
            print(
                "Sampled-SR epoch "
                f"{opt.n_epochs}: E_loc={last_energy:.8f}, "
                f"unique={last_unique}, update_norm={last_norm:.3e}, "
                f"elapsed={time.perf_counter() - started:.3f} s",
                flush=True,
            )
            started = time.perf_counter()


def _dipoles_for_hilbert(problem, hilbert):
    from aurora_mkct.elph.elph_vmc import _lift_electronic_sparse_operator_to_hilbert

    return [
        _lift_electronic_sparse_operator_to_hilbert(dipole, hilbert)
        for dipole in problem["electronic_dipoles"]
    ]


def _state_energy(state, hamiltonian):
    return float(np.real(np.vdot(state, hamiltonian @ state)))


def _state_variance(state, hamiltonian):
    h_state = hamiltonian @ state
    energy = np.vdot(state, h_state)
    return float(max(0.0, np.real(np.vdot(h_state, h_state) - energy.conjugate() * energy)))


def _response_error(state, exact_state, dipoles):
    errors = []
    overlaps = []
    for dipole in dipoles:
        phi = dipole @ state
        phi_exact = dipole @ exact_state
        phi = phi - np.vdot(state, phi) * state
        phi_exact = phi_exact - np.vdot(exact_state, phi_exact) * exact_state
        norm = np.linalg.norm(phi)
        exact_norm = np.linalg.norm(phi_exact)
        if norm <= 0.0 or exact_norm <= 0.0:
            continue
        phi = phi / norm
        phi_exact = phi_exact / exact_norm
        overlap = np.vdot(phi_exact, phi)
        phase = overlap / abs(overlap) if abs(overlap) > 0 else 1.0
        errors.append(float(np.linalg.norm(phi / phase - phi_exact)))
        overlaps.append(float(abs(overlap) ** 2))
    if not errors:
        return np.nan, np.nan
    return float(max(errors)), float(min(overlaps))


def _support_counts(probabilities):
    probabilities = np.asarray(probabilities, dtype=float)
    total = float(np.sum(probabilities))
    if total <= 0.0:
        return {"entropy": np.nan, "n_eff": np.nan, "k90": 0, "k99": 0, "k999": 0}
    p = probabilities / total
    positive = p[p > 0.0]
    entropy = float(-np.sum(positive * np.log(positive)))
    n_eff = float(1.0 / np.sum(p * p))
    cumulative = np.cumsum(np.sort(p)[::-1])
    return {
        "entropy": entropy,
        "n_eff": n_eff,
        "k90": int(np.searchsorted(cumulative, 0.90, side="left") + 1),
        "k99": int(np.searchsorted(cumulative, 0.99, side="left") + 1),
        "k999": int(np.searchsorted(cumulative, 0.999, side="left") + 1),
    }


def _support_metrics(state, exact_state):
    p = np.abs(np.asarray(state, dtype=np.complex128)) ** 2
    p_exact = np.abs(np.asarray(exact_state, dtype=np.complex128)) ** 2
    metrics = {}
    for prefix, probabilities in (("nqs", p), ("exact", p_exact)):
        for key, value in _support_counts(probabilities).items():
            metrics[f"{prefix}_{key}"] = value
    metrics["prob_l1_error"] = float(np.sum(np.abs(p - p_exact)))
    metrics["prob_l2_error"] = float(np.sqrt(np.mean((p - p_exact) ** 2)))
    sorted_exact = np.argsort(p_exact)[::-1]
    for threshold in (90, 99, 999):
        key = f"exact_k{threshold if threshold != 999 else '999'}"
        k = int(metrics[key])
        top = sorted_exact[:k]
        metrics[f"nqs_weight_on_exact_top_{threshold}"] = float(np.sum(p[top]))
    return metrics


def _raw_spectrum(label, hamiltonian, dipoles, state, energy, args, output_dir):
    from py_scripts.benchmark_elph_encoded_vmc_nqs import _raw_mkct_spectrum

    return _raw_mkct_spectrum(
        label,
        hamiltonian,
        dipoles,
        state,
        energy,
        args.xlim,
        args.n_points,
        args.mkct_cutoff,
        args.broadening_ev,
        args.profile,
        args.moment_orders,
        args.n_poles,
        output_dir,
    )


def _spectrum_error(candidate, reference):
    from py_scripts.benchmark_elph_encoded_vmc_nqs import _spectrum_error

    return _spectrum_error(candidate, reference)


def _plot_overlay(path, spectra):
    from py_scripts.benchmark_elph_encoded_vmc_nqs import _plot_spectrum_overlay

    _plot_spectrum_overlay(path, spectra)


def _snapshot(
    label,
    phase,
    data_name,
    step,
    lambda_value,
    wavefunction,
    states,
    hamiltonian,
    exact_energy,
    exact_state,
    dipoles,
    reference_spectrum,
    args,
    output_dir,
):
    state = wavefunction.normalized_psi(states)
    overlap = np.vdot(exact_state, state)
    response_error, response_overlap = _response_error(state, exact_state, dipoles)
    row = {
        "data_name": data_name,
        "phase": phase,
        "label": label,
        "optimizer": args.optimizer,
        "step": int(step),
        "lambda": float(lambda_value),
        "exact_energy": float(exact_energy),
        "energy": _state_energy(state, hamiltonian),
        "delta_E": _state_energy(state, hamiltonian) - float(exact_energy),
        "variance": _state_variance(state, hamiltonian),
        "fidelity": float(abs(overlap) ** 2),
        "response_state_error_max": response_error,
        "response_state_overlap_min": response_overlap,
    }
    row.update(_support_metrics(state, exact_state))
    spectrum = _raw_spectrum(
        f"{data_name}_{label}_step{int(step)}_lam{float(lambda_value):.3f}".replace(".", "p"),
        hamiltonian,
        dipoles,
        state,
        row["energy"],
        args,
        output_dir,
    )
    row.update(_spectrum_error(spectrum, reference_spectrum))
    return row, spectrum


def _write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _plot_metrics(path, rows):
    import matplotlib.pyplot as plt

    if not rows:
        return
    steps = np.asarray([row["global_index"] for row in rows], dtype=float)
    fig, axes = plt.subplots(4, 1, figsize=(8.0, 9.0), sharex=True)
    axes[0].plot(steps, [row["delta_E"] for row in rows], marker="o")
    axes[0].set_ylabel("dE / Eh")
    axes[1].plot(steps, [row["fidelity"] for row in rows], marker="o")
    axes[1].set_ylabel("Fidelity")
    axes[2].plot(steps, [row["response_state_error_max"] for row in rows], marker="o")
    axes[2].set_ylabel("Response error")
    axes[3].plot(steps, [row["spectrum_L2_error"] for row in rows], marker="o")
    axes[3].set_ylabel("Spectrum L2")
    axes[3].set_xlabel("snapshot index")
    for axis in axes:
        axis.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def _pretrain_exact(wavefunction, states, exact_state, args):
    from aurora_mkct.elph.elph_vmc import _pretrain_vmc_to_state

    if int(args.exact_init_epochs) <= 0:
        return
    _pretrain_vmc_to_state(
        wavefunction,
        states,
        exact_state,
        int(args.exact_init_epochs),
        float(args.lr),
        int(args.output_freq),
        "the exact encoded electron-phonon ground state",
        loss_mode="normalized_state",
    )


def _pretrain_physical(problem, wavefunction, phonon_widths, args):
    from aurora_mkct.elph.elph_vmc import (
        _encoded_phonon_vacuum_amplitudes,
        _pretrain_vmc_from_electronic_state,
    )

    if int(args.init_epochs) <= 0:
        return
    hilbert = wavefunction.hilbert
    vacuum = _encoded_phonon_vacuum_amplitudes(
        hilbert.phonon_indices, phonon_widths, problem["encoders"]
    )
    states = hilbert.get_subspace(ret_states=True)
    _pretrain_vmc_from_electronic_state(
        wavefunction,
        states,
        hilbert.electronic_indices,
        hilbert.phonon_indices,
        problem["electronic_state"],
        vacuum,
        int(args.init_epochs),
        float(args.lr),
        int(args.output_freq),
        "the physical encoded phonon vacuum",
        loss_mode=args.init_loss_mode,
    )


def run_stability(args, problem, output_dir):
    from aurora_mkct.elph.elph_nqs import exact_ground_state

    rows = []
    overlays = []
    wavefunction, phonon_widths, _ = _make_wavefunction(
        problem, _parse_hidden_size(args.hidden_size), args.parameterization, args.seed
    )
    opt, hamiltonian = _make_optimizer(
        problem, wavefunction, phonon_widths, problem["couplings"], args, output_dir
    )
    states = wavefunction.hilbert.get_subspace(ret_states=True)
    dipoles = _dipoles_for_hilbert(problem, wavefunction.hilbert)
    exact_energy, exact_state = exact_ground_state(hamiltonian)
    reference = _raw_spectrum(
        f"{problem['data_name']}_stability_encoded_exact",
        hamiltonian,
        dipoles,
        exact_state,
        exact_energy,
        args,
        output_dir,
    )
    overlays.append(("encoded exact", reference))
    if args.initial_wavefunction_file:
        wavefunction.load(args.initial_wavefunction_file.format(data_name=problem["data_name"]))
    else:
        _pretrain_exact(wavefunction, states, exact_state, args)
    snapshot, spectrum = _snapshot(
        "exact_pretrained",
        "stability",
        problem["data_name"],
        0,
        1.0,
        wavefunction,
        states,
        hamiltonian,
        exact_energy,
        exact_state,
        dipoles,
        reference,
        args,
        output_dir,
    )
    snapshot["global_index"] = len(rows)
    rows.append(snapshot)
    overlays.append(("exact-pretrained step 0", spectrum))
    for chunk_start in range(0, int(args.train_epochs), int(args.chunk_epochs)):
        chunk = min(int(args.chunk_epochs), int(args.train_epochs) - chunk_start)
        _run_training_chunk(opt, wavefunction, args, chunk)
        snapshot, spectrum = _snapshot(
            "exact_pretrained_vmc",
            "stability",
            problem["data_name"],
            opt.n_steps,
            1.0,
            wavefunction,
            states,
            hamiltonian,
            exact_energy,
            exact_state,
            dipoles,
            reference,
            args,
            output_dir,
        )
        snapshot["global_index"] = len(rows)
        rows.append(snapshot)
        overlays.append((f"VMC step {opt.n_steps}", spectrum))
    _write_rows(output_dir / "stability_diagnostics.csv", rows)
    _plot_overlay(output_dir / "stability_spectrum_overlay.png", overlays)
    _plot_metrics(output_dir / "stability_metrics.png", rows)
    return rows


def run_continuation(args, problem, output_dir, schedule):
    from aurora_mkct.elph.elph_nqs import exact_ground_state

    rows = []
    overlays = []
    wavefunction, phonon_widths, _ = _make_wavefunction(
        problem, _parse_hidden_size(args.hidden_size), args.parameterization, args.seed
    )
    _pretrain_physical(problem, wavefunction, phonon_widths, args)
    final_reference = None
    final_hamiltonian = None
    final_dipoles = None
    final_exact_energy = None
    final_exact_state = None
    for lambda_value in schedule:
        lambda_dir = output_dir / f"lambda_{lambda_value:.3f}".replace(".", "p")
        opt, hamiltonian = _make_optimizer(
            problem,
            wavefunction,
            phonon_widths,
            lambda_value * problem["couplings"],
            args,
            lambda_dir,
        )
        states = wavefunction.hilbert.get_subspace(ret_states=True)
        dipoles = _dipoles_for_hilbert(problem, wavefunction.hilbert)
        exact_energy, exact_state = exact_ground_state(hamiltonian)
        reference = _raw_spectrum(
            f"{problem['data_name']}_continuation_exact_lam{lambda_value:.3f}".replace(".", "p"),
            hamiltonian,
            dipoles,
            exact_state,
            exact_energy,
            args,
            lambda_dir,
        )
        if abs(lambda_value - 1.0) <= 1e-12:
            final_reference = reference
            final_hamiltonian = hamiltonian
            final_dipoles = dipoles
            final_exact_energy = exact_energy
            final_exact_state = exact_state
            overlays.append(("encoded exact lambda=1", reference))
        snapshot, spectrum = _snapshot(
            "continuation_start",
            "continuation",
            problem["data_name"],
            0,
            lambda_value,
            wavefunction,
            states,
            hamiltonian,
            exact_energy,
            exact_state,
            dipoles,
            reference,
            args,
            lambda_dir,
        )
        snapshot["global_index"] = len(rows)
        rows.append(snapshot)
        for chunk_start in range(0, int(args.continuation_epochs), int(args.chunk_epochs)):
            chunk = min(int(args.chunk_epochs), int(args.continuation_epochs) - chunk_start)
            _run_training_chunk(opt, wavefunction, args, chunk)
            snapshot, spectrum = _snapshot(
                "continuation_vmc",
                "continuation",
                problem["data_name"],
                opt.n_steps,
                lambda_value,
                wavefunction,
                states,
                hamiltonian,
                exact_energy,
                exact_state,
                dipoles,
                reference,
                args,
                lambda_dir,
            )
            snapshot["global_index"] = len(rows)
            rows.append(snapshot)
        if abs(lambda_value - 1.0) <= 1e-12:
            final_state = wavefunction.normalized_psi(states)
            final_spectrum = _raw_spectrum(
                f"{problem['data_name']}_continuation_final_lam1",
                final_hamiltonian,
                final_dipoles,
                final_state,
                _state_energy(final_state, final_hamiltonian),
                args,
                output_dir,
            )
            final_error = _spectrum_error(final_spectrum, final_reference)
            rows[-1].update({f"final_lambda1_{key}": value for key, value in final_error.items()})
            overlays.append(("continuation lambda=1 final", final_spectrum))
            del final_exact_energy, final_exact_state
    _write_rows(output_dir / ("continuation_" + "_".join(f"{x:.3f}" for x in schedule).replace(".", "p") + ".csv"), rows)
    _plot_overlay(output_dir / "continuation_spectrum_overlay.png", overlays)
    _plot_metrics(output_dir / "continuation_metrics.png", rows)
    return rows


def parse_args():
    parser = argparse.ArgumentParser(
        description="Diagnose encoded ELPH-NQS basin stability and continuation."
    )
    parser.add_argument("data_names", nargs="+")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--encoder-file", default=None)
    parser.add_argument("--output-root", default="result/elph_vmc_basin_diagnostics")
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--huang-rhys-cutoff", type=float, default=0.01)
    parser.add_argument("--parameterization", choices=("qubit", "modewise"), default="modewise")
    parser.add_argument("--hidden-size", default="64")
    parser.add_argument("--seed", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument(
        "--optimizer",
        choices=("adam", "sampled-sr"),
        default="adam",
        help="VMC optimizer used after initialization.",
    )
    parser.add_argument("--sr-damping", type=float, default=1e-3)
    parser.add_argument("--sr-max-update-norm", type=float, default=10.0)
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--samples-max", type=int, default=2000)
    parser.add_argument("--unique-min", type=int, default=16)
    parser.add_argument("--unique-max", type=int, default=512)
    parser.add_argument("--init-epochs", type=int, default=100)
    parser.add_argument("--init-loss-mode", choices=("log_phase", "normalized_state"), default="normalized_state")
    parser.add_argument("--exact-init-epochs", type=int, default=1000)
    parser.add_argument(
        "--initial-wavefunction-file",
        default=None,
        help=(
            "Optional ELPH VMC wavefunction checkpoint to load before stability "
            "training; may include {data_name}."
        ),
    )
    parser.add_argument("--train-epochs", type=int, default=100)
    parser.add_argument("--continuation-epochs", type=int, default=100)
    parser.add_argument("--chunk-epochs", type=int, default=25)
    parser.add_argument("--output-freq", type=int, default=25)
    parser.add_argument("--run-stability", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--run-continuation", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument(
        "--continuation-schedules",
        default="0,0.5,1;0,0.25,0.5,0.75,1",
        help="Semicolon-separated lambda schedules, each comma-separated.",
    )
    parser.add_argument("--mkct-cutoff", type=int, default=50)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=800)
    parser.add_argument("--broadening-ev", type=float, default=0.15)
    parser.add_argument("--profile", choices=("gaussian", "lorentzian"), default="gaussian")
    parser.add_argument("--moment-orders", type=int, default=6)
    parser.add_argument("--n-poles", type=int, default=8)
    return parser.parse_args()


def main():
    args = parse_args()
    schedules = tuple(
        _parse_schedule(item)
        for item in str(args.continuation_schedules).split(";")
        if item.strip()
    )
    output_root = Path(args.output_root)
    all_rows = []
    started = time.perf_counter()
    for data_name in args.data_names:
        problem = _prepare_problem(args, data_name)
        data_dir = output_root / data_name
        data_dir.mkdir(parents=True, exist_ok=True)
        if args.run_stability:
            rows = run_stability(args, problem, data_dir / "stability")
            all_rows.extend(rows)
        if args.run_continuation:
            for schedule in schedules:
                schedule_name = "_".join(f"{value:.3f}" for value in schedule).replace(".", "p")
                rows = run_continuation(
                    args,
                    problem,
                    data_dir / f"continuation_{schedule_name}",
                    schedule,
                )
                all_rows.extend(rows)
    if all_rows:
        _write_rows(output_root / "all_diagnostics.csv", all_rows)
    print(
        f"Wrote basin diagnostics under {output_root} in "
        f"{time.perf_counter() - started:.3f} s."
    )


if __name__ == "__main__":
    main()
