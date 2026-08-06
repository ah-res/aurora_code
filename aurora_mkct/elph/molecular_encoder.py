"""Molecular phonon-basis encoder optimization."""

from __future__ import annotations

import csv
import gc
from pathlib import Path
import warnings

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


def clear_encoder_cuda_cache(verbose=True, cupy_module=None, torch_module=None):
    """Release CUDA memory pools left by optional GPU encoder backends."""
    cleared = []
    gc.collect()

    if cupy_module is None:
        try:
            import cupy as cupy_module
        except ImportError:
            cupy_module = None
    if cupy_module is not None:
        try:
            cupy_module.cuda.Stream.null.synchronize()
            cupy_module.get_default_memory_pool().free_all_blocks()
            cupy_module.get_default_pinned_memory_pool().free_all_blocks()
            cupy_module.cuda.Stream.null.synchronize()
            cleared.append("CuPy")
        except Exception as exc:
            warnings.warn(
                "Unable to clear CuPy CUDA memory pools after encoder "
                f"optimization ({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )

    if torch_module is None:
        try:
            import torch as torch_module
        except ImportError:
            torch_module = None
    if torch_module is not None:
        try:
            if torch_module.cuda.is_available():
                torch_module.cuda.synchronize()
                torch_module.cuda.empty_cache()
                cleared.append("Torch")
        except Exception as exc:
            warnings.warn(
                "Unable to clear Torch CUDA cache after encoder optimization "
                f"({type(exc).__name__}: {exc}).",
                RuntimeWarning,
                stacklevel=2,
            )

    if verbose:
        if cleared:
            print(
                "Cleared CuPy/Torch CUDA memory pools after molecular ELPH "
                f"encoder optimization ({', '.join(cleared)})."
            )
        else:
            print(
                "CUDA memory-pool cleanup after molecular ELPH encoder "
                "optimization found no active CUDA backend."
            )
    return tuple(cleared)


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
    macroiterations=50,
    energy_tol=1e-10,
    c_tol=1e-8,
    dfsane_maxfev=100,
    seed=0,
    verbose=True,
    backend="scipy",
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
    backend = str(backend).lower()
    if backend not in {"scipy", "cupy", "auto"}:
        raise ValueError("encoder backend must be 'scipy', 'cupy', or 'auto'.")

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

    max_macroiterations = int(macroiterations)
    for macro_index in range(max_macroiterations):
        encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            couplings,
            frequencies,
            encoders,
        )
        energy, encoded_state = exact_ground_state(
            encoded_hamiltonian,
            backend=backend,
        )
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
                trial_energy, _ = exact_ground_state(
                    trial_hamiltonian,
                    backend=backend,
                )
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

    final_record = history[-1] if history else {}
    if not converged:
        warnings.warn(
            "Molecular ELPH encoder optimization reached the macroiteration "
            f"cap ({max_macroiterations}) without convergence: "
            f"dE={final_record.get('energy_change', np.nan):.3e}, "
            f"dC={final_record.get('c_change', np.nan):.3e}, "
            f"residual={final_record.get('encoder_residual_after', np.nan):.3e}.",
            RuntimeWarning,
            stacklevel=2,
        )

    final_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
        electronic_hamiltonian,
        states,
        couplings,
        frequencies,
        encoders,
    )
    final_energy, final_state = exact_ground_state(
        final_hamiltonian,
        backend=backend,
    )
    return {
        "encoders": tuple(encoders),
        "history": history,
        "energy": float(final_energy),
        "psi0": final_state,
        "hamiltonian": final_hamiltonian,
        "converged": bool(converged),
        "n_macroiterations": int(len(history)),
        "max_macroiterations": int(max_macroiterations),
        "final_energy_change": float(final_record.get("energy_change", np.nan)),
        "final_c_change": float(final_record.get("c_change", np.nan)),
        "final_residual": float(
            final_record.get("encoder_residual_after", np.nan)
        ),
        "backend": backend,
    }


def _save_encoder_history_plot(history_path, history):
    """Save a PNG convergence plot for molecular phonon encoder optimization."""
    plot_path = Path(history_path).with_suffix(".png")

    import matplotlib.pyplot as plt

    if not history:
        fig, axis = plt.subplots(1, 1, figsize=(7.0, 4.0))
        axis.set_xlabel("Macroiteration")
        axis.set_ylabel("Convergence diagnostics")
        axis.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(plot_path, dpi=200)
        plt.close(fig)
        return plot_path

    macroiterations = np.asarray(
        [record["macroiteration"] for record in history], dtype=int
    )
    energy = np.asarray([record["energy"] for record in history], dtype=float)
    energy_change = np.asarray(
        [record["energy_change"] for record in history], dtype=float
    )
    c_change = np.asarray([record["c_change"] for record in history], dtype=float)
    residual = np.asarray(
        [record["encoder_residual_after"] for record in history], dtype=float
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)
    axes[0].plot(macroiterations, energy, marker="o", linewidth=1.5)
    axes[0].set_ylabel("Encoded energy / Eh")
    axes[0].grid(True, alpha=0.3)

    diagnostics = [
        ("energy change", energy_change),
        ("encoder change", c_change),
        ("residual", residual),
    ]
    for label, values in diagnostics:
        finite = np.isfinite(values)
        if np.any(finite):
            safe_values = values.copy()
            safe_values[~finite] = np.nan
            positive = safe_values > 0
            if np.any(positive):
                floor = np.nanmin(safe_values[positive]) * 0.1
                safe_values[~positive] = floor
            axes[1].plot(
                macroiterations,
                safe_values,
                marker="o",
                linewidth=1.5,
                label=label,
            )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("Macroiteration")
    axes[1].set_ylabel("Convergence diagnostics")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=200)
    plt.close(fig)
    return plot_path


def save_molecular_phonon_encoder_result(path, result):
    """Save optimized encoders and macroiteration history."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    encoders = np.asarray(result["encoders"], dtype=float)
    np.savez(
        path,
        encoders=encoders,
        converged=np.asarray(bool(result.get("converged", False))),
        n_macroiterations=np.asarray(int(result.get("n_macroiterations", 0))),
        max_macroiterations=np.asarray(int(result.get("max_macroiterations", 0))),
        final_energy_change=np.asarray(
            float(result.get("final_energy_change", np.nan))
        ),
        final_c_change=np.asarray(float(result.get("final_c_change", np.nan))),
        final_residual=np.asarray(float(result.get("final_residual", np.nan))),
        backend=np.asarray(str(result.get("backend", "scipy"))),
    )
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
    plot_path = _save_encoder_history_plot(history_path, result["history"])
    return path, history_path, plot_path
