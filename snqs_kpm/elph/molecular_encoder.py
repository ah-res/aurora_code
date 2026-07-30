"""Molecular phonon-basis encoder optimization."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from .elph_nqs import (
    _dfsane_update_encoder,
    _identity_encoder,
    _orthonormalize_columns,
    encoder_orthonormality_error,
    exact_ground_state,
)
from .hamiltonian import (
    build_encoded_conventional_electron_phonon_hamiltonian,
    build_half_encoded_conventional_electron_phonon_hamiltonian,
)


def _initial_encoders(n_modes, full_phonon_levels, encoded_phonon_levels, encoders):
    if encoders is None:
        return [
            _identity_encoder(full_phonon_levels, encoded_phonon_levels)
            for _ in range(n_modes)
        ]
    if len(encoders) != n_modes:
        raise ValueError("initial encoders must include one matrix per mode.")
    normalized = []
    for mode_index, encoder in enumerate(encoders):
        encoder = np.asarray(encoder, dtype=float)
        if encoder.shape != (full_phonon_levels, encoded_phonon_levels):
            raise ValueError(
                f"encoder {mode_index} has shape {encoder.shape}; expected "
                f"({full_phonon_levels}, {encoded_phonon_levels})."
            )
        normalized.append(_orthonormalize_columns(encoder))
    return normalized


def optimize_molecular_phonon_encoders(
    electronic_hamiltonian,
    states,
    couplings,
    phonon_frequencies,
    full_phonon_levels,
    encoded_phonon_levels,
    initial_encoders=None,
    macroiterations=3,
    energy_tol=1e-10,
    c_tol=1e-8,
    dfsane_maxfev=100,
    seed=0,
    verbose=True,
):
    """Optimize molecular local phonon encoders by exact encoded-state updates."""
    couplings = np.asarray(couplings, dtype=float)
    if couplings.ndim == 1:
        couplings = couplings[:, None]
    frequencies = np.asarray(phonon_frequencies, dtype=float).reshape(-1)
    if couplings.ndim != 2:
        raise ValueError("couplings must be a 2D matrix.")
    if couplings.shape[1] != frequencies.size:
        raise ValueError("couplings and phonon_frequencies must have same modes.")
    full_phonon_levels = int(full_phonon_levels)
    encoded_phonon_levels = int(encoded_phonon_levels)
    if encoded_phonon_levels > full_phonon_levels:
        raise ValueError("encoded_phonon_levels cannot exceed full_phonon_levels.")
    if full_phonon_levels < 1 or encoded_phonon_levels < 1:
        raise ValueError("phonon levels must be positive.")

    n_modes = int(couplings.shape[1])
    encoders = _initial_encoders(
        n_modes,
        full_phonon_levels,
        encoded_phonon_levels,
        initial_encoders,
    )
    history = []
    previous_energy = None
    converged = False

    for macro_index in range(int(macroiterations)):
        encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            couplings,
            frequencies,
            encoders,
        )
        energy, encoded_state = exact_ground_state(encoded_hamiltonian)
        new_encoders = []
        c_change = 0.0
        residual_before = 0.0
        residual_after = 0.0

        for mode_index in range(n_modes):
            half_encoded_hamiltonian = (
                build_half_encoded_conventional_electron_phonon_hamiltonian(
                    electronic_hamiltonian,
                    states,
                    couplings,
                    frequencies,
                    encoders,
                    mode_index,
                )
            )

            def energy_for_encoder(candidate, mode_index=mode_index):
                trial_encoders = list(encoders)
                trial_encoders[mode_index] = candidate
                trial_hamiltonian = (
                    build_encoded_conventional_electron_phonon_hamiltonian(
                        electronic_hamiltonian,
                        states,
                        couplings,
                        frequencies,
                        trial_encoders,
                    )
                )
                trial_energy, _ = exact_ground_state(trial_hamiltonian)
                return trial_energy

            updated, update_info = _dfsane_update_encoder(
                encoded_state,
                np.asarray(states).shape[0],
                encoders,
                mode_index,
                half_encoded_hamiltonian,
                energy_for_encoder,
                random_seed=int(seed) + 7919 * (macro_index + 1) + mode_index,
                maxfev=dfsane_maxfev,
            )
            c_change = max(c_change, float(np.linalg.norm(updated - encoders[mode_index])))
            residual_before = max(
                residual_before, float(update_info["encoder_residual_before"])
            )
            residual_after = max(
                residual_after, float(update_info["encoder_residual_after"])
            )
            new_encoders.append(updated)

        orthonormality_error = max(
            encoder_orthonormality_error(encoder) for encoder in new_encoders
        )
        energy_change = np.inf if previous_energy is None else abs(energy - previous_energy)
        record = {
            "macroiteration": int(macro_index),
            "energy": float(energy),
            "energy_change": float(energy_change),
            "c_change": float(c_change),
            "orthonormality_error": float(orthonormality_error),
            "encoder_residual_before": float(residual_before),
            "encoder_residual_after": float(residual_after),
        }
        history.append(record)
        if verbose:
            print(
                "Molecular ELPH encoder macroiteration "
                f"{macro_index}: E={energy:.12f}, dE={energy_change:.3e}, "
                f"dC={c_change:.3e}, residual={residual_after:.3e}"
            )
        encoders = new_encoders
        if previous_energy is not None and energy_change < energy_tol and c_change < c_tol:
            converged = True
            break
        previous_energy = energy

    final_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        encoders,
    )
    final_energy, final_state = exact_ground_state(final_hamiltonian)
    return {
        "encoders": tuple(encoders),
        "history": history,
        "energy": float(final_energy),
        "psi0": final_state,
        "hamiltonian": final_hamiltonian,
        "converged": bool(converged),
    }


def save_molecular_phonon_encoder_result(path, result):
    """Save optimized encoders and macroiteration history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoders = np.asarray(result["encoders"], dtype=float)
    np.savez(path, encoders=encoders)
    history_path = path.with_suffix(".csv")
    with history_path.open("w", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "macroiteration",
                "energy",
                "energy_change",
                "c_change",
                "orthonormality_error",
                "encoder_residual_before",
                "encoder_residual_after",
            ],
        )
        writer.writeheader()
        for record in result["history"]:
            writer.writerow(record)
    return path, history_path
