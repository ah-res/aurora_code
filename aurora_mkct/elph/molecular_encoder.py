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
        energy_change = (
            np.inf if previous_energy is None else abs(energy - previous_energy)
        )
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
        if (
            previous_energy is not None
            and energy_change < energy_tol
            and c_change < c_tol
        ):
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
        "encoder_strategy": "variational",
    }


def _svd_encoder_from_half_state(
    half_state,
    n_electron_states,
    mode_dimensions,
    target_mode,
    encoded_phonon_levels,
):
    """Return the leading local Schmidt vectors for one full phonon mode."""
    tensor = np.asarray(half_state, dtype=np.complex128).reshape(
        (int(n_electron_states),) + tuple(int(value) for value in mode_dimensions)
    )
    target_axis = int(target_mode) + 1
    amplitudes = np.moveaxis(tensor, target_axis, 0).reshape(
        int(mode_dimensions[target_mode]), -1
    )
    density = amplitudes @ amplitudes.conj().T
    density = 0.5 * (density + density.conj().T)
    max_imaginary = np.max(np.abs(density.imag), initial=0.0)
    if max_imaginary > 1e-8:
        raise ValueError(
            "real SVD phonon encoder density received non-negligible imaginary "
            f"components ({max_imaginary:.3e})."
        )
    values, vectors = np.linalg.eigh(density.real)
    order = np.argsort(values)[::-1]
    values = np.maximum(values[order], 0.0)
    vectors = vectors[:, order]
    encoder = _orthonormalize_columns(vectors[:, :encoded_phonon_levels])
    for column in range(encoder.shape[1]):
        pivot = int(np.argmax(np.abs(encoder[:, column])))
        if encoder[pivot, column] < 0:
            encoder[:, column] *= -1.0
    total_weight = float(np.sum(values))
    retained_weight = (
        1.0
        if total_weight <= 0.0
        else float(np.sum(values[:encoded_phonon_levels]) / total_weight)
    )
    return encoder, retained_weight, max(0.0, 1.0 - retained_weight)


def svd_molecular_phonon_encoders(
    electronic_hamiltonian,
    states,
    couplings,
    phonon_frequencies,
    full_phonon_levels,
    encoded_phonon_levels,
    initial_encoders=None,
    macroiterations=10,
    energy_tol=1e-8,
    c_tol=1e-8,
    projector_tol=1e-4,
    projector_stability_tol=0.25,
    discarded_weight_tol=1e-6,
    stability_window=3,
    check_energy_convergence=True,
    check_projector_convergence=True,
    check_discarded_weight_convergence=True,
    verbose=True,
    backend="scipy",
):
    """Build molecular local phonon encoders from half-encoded SVD sweeps."""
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
    if (
        energy_tol < 0
        or projector_tol < 0
        or projector_stability_tol < 0
        or discarded_weight_tol < 0
    ):
        raise ValueError("SVD convergence tolerances must be non-negative.")
    stability_window = int(stability_window)
    if stability_window < 1:
        raise ValueError("stability_window must be positive.")
    backend = str(backend).lower()
    if backend not in {"scipy", "cupy", "auto"}:
        raise ValueError("encoder backend must be 'scipy', 'cupy', or 'auto'.")

    n_modes = int(couplings.shape[1])
    n_electron_states = int(np.asarray(states).shape[0])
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

    def _finite_recent(key):
        values = [
            float(record.get(key, np.nan))
            for record in history
            if np.isfinite(record.get(key, np.nan))
        ]
        if not values:
            return np.asarray([], dtype=float)
        return np.asarray(values[-stability_window:], dtype=float)

    def _window_max(key):
        values = _finite_recent(key)
        if values.size == 0:
            return np.inf
        return float(np.max(values))

    def _projector_stabilized():
        values = _finite_recent("projector_change")
        if values.size == 0:
            return False, np.nan
        # The floor handles exact or nearly exact fixed points; otherwise require
        # the retained subspace-change metric itself to stabilize over a window.
        if values[-1] <= projector_tol:
            return True, 0.0
        if values.size < stability_window:
            return False, np.nan
        spread = float(np.max(values) - np.min(values))
        scale = max(float(np.mean(np.abs(values))), projector_tol)
        relative_spread = spread / scale
        return relative_spread <= projector_stability_tol, relative_spread

    for macro_index in range(max_macroiterations):
        new_encoders = []
        c_change = 0.0
        projector_change = 0.0
        retained_weights = []
        discarded_weights = []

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
            _, half_state = exact_ground_state(
                half_encoded_hamiltonian,
                backend=backend,
            )
            mode_dimensions = [
                full_phonon_levels if index == mode_index else encoded_phonon_levels
                for index in range(n_modes)
            ]
            updated, retained_weight, discarded_weight = _svd_encoder_from_half_state(
                half_state,
                n_electron_states,
                mode_dimensions,
                mode_index,
                encoded_phonon_levels,
            )
            c_change = max(
                c_change, float(np.linalg.norm(updated - encoders[mode_index]))
            )
            # Projector change is invariant to SVD sign/rotation choices inside the retained subspace.
            old_projector = encoders[mode_index] @ encoders[mode_index].conj().T
            new_projector = updated @ updated.conj().T
            projector_change = max(
                projector_change,
                float(np.linalg.norm(new_projector - old_projector)),
            )
            retained_weights.append(float(retained_weight))
            discarded_weights.append(float(discarded_weight))
            new_encoders.append(updated)

        encoders = new_encoders
        encoded_hamiltonian = build_encoded_conventional_electron_phonon_hamiltonian(
            electronic_hamiltonian,
            states,
            couplings,
            frequencies,
            encoders,
        )
        energy, _ = exact_ground_state(
            encoded_hamiltonian,
            backend=backend,
        )
        orthonormality_error = max(
            encoder_orthonormality_error(encoder) for encoder in encoders
        )
        energy_change = (
            np.inf if previous_energy is None else abs(energy - previous_energy)
        )
        record = {
            "macroiteration": int(macro_index),
            "energy": float(energy),
            "energy_change": float(energy_change),
            "c_change": float(c_change),
            "projector_change": float(projector_change),
            "orthonormality_error": float(orthonormality_error),
            "encoder_residual_before": np.nan,
            "encoder_residual_after": np.nan,
            "svd_retained_weight_min": float(np.min(retained_weights)),
            "svd_discarded_weight_max": float(np.max(discarded_weights)),
            "energy_window_max": np.nan,
            "projector_relative_spread": np.nan,
            "discarded_weight_window_max": np.nan,
            "encoder_strategy": "svd",
        }
        history.append(record)
        record["energy_window_max"] = _window_max("energy_change")
        record["discarded_weight_window_max"] = _window_max(
            "svd_discarded_weight_max"
        )
        projector_stable, projector_relative_spread = _projector_stabilized()
        record["projector_relative_spread"] = float(projector_relative_spread)
        if verbose:
            print(
                "Molecular ELPH SVD encoder macroiteration "
                f"{macro_index}: E={energy:.12f}, dE={energy_change:.3e}, "
                f"dP={projector_change:.3e}, dC={c_change:.3e}, "
                f"discarded_weight={record['svd_discarded_weight_max']:.3e}"
            )
        energy_converged = (
            (not check_energy_convergence)
            or (previous_energy is not None and record["energy_window_max"] < energy_tol)
        )
        projector_converged = (
            (not check_projector_convergence)
            or projector_stable
        )
        discarded_weight_converged = (
            (not check_discarded_weight_convergence)
            or record["discarded_weight_window_max"] < discarded_weight_tol
        )
        if energy_converged and projector_converged and discarded_weight_converged:
            converged = True
            break
        previous_energy = energy

    final_record = history[-1] if history else {}
    if not converged:
        warnings.warn(
            "Molecular ELPH SVD encoder construction reached the macroiteration "
            f"hard cutoff ({max_macroiterations}) without convergence; "
            "continuing with the final encoders so downstream spectra can be "
            "produced. "
            f"dE={final_record.get('energy_change', np.nan):.3e}, "
            f"dP={final_record.get('projector_change', np.nan):.3e}, "
            "projector_relative_spread="
            f"{final_record.get('projector_relative_spread', np.nan):.3e}, "
            f"dC={final_record.get('c_change', np.nan):.3e}, "
            "discarded_weight="
            f"{final_record.get('svd_discarded_weight_max', np.nan):.3e}.",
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
        "final_projector_change": float(final_record.get("projector_change", np.nan)),
        "final_projector_relative_spread": float(
            final_record.get("projector_relative_spread", np.nan)
        ),
        "final_c_change": float(final_record.get("c_change", np.nan)),
        "final_residual": np.nan,
        "final_svd_retained_weight_min": float(
            final_record.get("svd_retained_weight_min", np.nan)
        ),
        "final_svd_discarded_weight_max": float(
            final_record.get("svd_discarded_weight_max", np.nan)
        ),
        "backend": backend,
        "encoder_strategy": "svd",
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
        [record.get("energy_change", np.nan) for record in history], dtype=float
    )
    c_change = np.asarray(
        [record.get("c_change", np.nan) for record in history], dtype=float
    )
    projector_change = np.asarray(
        [record.get("projector_change", np.nan) for record in history], dtype=float
    )
    residual = np.asarray(
        [record.get("encoder_residual_after", np.nan) for record in history], dtype=float
    )
    svd_discarded_weight = np.asarray(
        [record.get("svd_discarded_weight_max", np.nan) for record in history],
        dtype=float,
    )

    fig, axes = plt.subplots(2, 1, figsize=(7.0, 6.0), sharex=True)
    axes[0].plot(macroiterations, energy, marker="o", linewidth=1.5)
    axes[0].set_ylabel("Encoded energy / Eh")
    axes[0].grid(True, alpha=0.3)

    diagnostics = [
        ("energy change", energy_change),
        ("projector change", projector_change),
        ("encoder change", c_change),
        ("residual", residual),
        ("SVD discarded weight", svd_discarded_weight),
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
        final_projector_change=np.asarray(
            float(result.get("final_projector_change", np.nan))
        ),
        final_projector_relative_spread=np.asarray(
            float(result.get("final_projector_relative_spread", np.nan))
        ),
        final_c_change=np.asarray(float(result.get("final_c_change", np.nan))),
        final_residual=np.asarray(float(result.get("final_residual", np.nan))),
        final_svd_retained_weight_min=np.asarray(
            float(result.get("final_svd_retained_weight_min", np.nan))
        ),
        final_svd_discarded_weight_max=np.asarray(
            float(result.get("final_svd_discarded_weight_max", np.nan))
        ),
        backend=np.asarray(str(result.get("backend", "scipy"))),
        encoder_strategy=np.asarray(str(result.get("encoder_strategy", "variational"))),
    )
    history_path = path.with_suffix(".csv")
    fieldnames = [
        "macroiteration",
        "energy",
        "energy_change",
        "projector_change",
        "projector_relative_spread",
        "energy_window_max",
        "discarded_weight_window_max",
        "c_change",
        "orthonormality_error",
        "encoder_residual_before",
        "encoder_residual_after",
        "svd_retained_weight_min",
        "svd_discarded_weight_max",
        "encoder_strategy",
    ]
    with history_path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for record in result["history"]:
            writer.writerow({field: record.get(field, "") for field in fieldnames})
    plot_path = _save_encoder_history_plot(history_path, result["history"])
    return path, history_path, plot_path
