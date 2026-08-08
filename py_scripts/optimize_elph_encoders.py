"""Optimize molecular ELPH phonon encoders in an isolated process."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Optimize molecular ELPH phonon encoders and save artifacts."
    )
    parser.add_argument("--data-name", required=True)
    parser.add_argument("--couplings-file", required=True)
    parser.add_argument("--frequencies-file", required=True)
    parser.add_argument("--full-levels", type=int, required=True)
    parser.add_argument("--encoded-levels", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial-encoder-file", default=None)
    parser.add_argument("--macroiterations", type=int, default=50)
    parser.add_argument("--energy-tol", type=float, default=1e-10)
    parser.add_argument("--c-tol", type=float, default=1e-8)
    parser.add_argument("--svd-energy-tol", type=float, default=1e-8)
    parser.add_argument("--svd-projector-tol", type=float, default=1e-4)
    parser.add_argument("--svd-projector-stability-tol", type=float, default=0.25)
    parser.add_argument("--svd-discarded-weight-tol", type=float, default=1e-6)
    parser.add_argument("--svd-cutoff-gap-tol", type=float, default=1e-10)
    parser.add_argument("--svd-stability-window", type=int, default=3)
    parser.add_argument(
        "--svd-check-energy",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--svd-check-projector",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--svd-check-discarded-weight",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--dfsane-maxfev", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--backend", choices=("scipy", "cupy", "auto"), default="scipy")
    parser.add_argument(
        "--strategy",
        choices=("variational", "svd"),
        default="variational",
        help="Encoder construction strategy.",
    )
    parser.add_argument("--molecule-root", default="molecules")
    return parser.parse_args()


def load_elph_phonon_encoders(path, n_modes):
    with np.load(path) as archive:
        if "encoders" in archive:
            encoders = np.asarray(archive["encoders"], dtype=np.complex128).copy()
            if encoders.ndim != 3 or encoders.shape[0] != n_modes:
                raise ValueError("'encoders' must have shape (n_modes, full, encoded).")
            return tuple(encoders[index] for index in range(n_modes))
        encoders = []
        for index in range(n_modes):
            key = f"encoder_{index}"
            if key not in archive:
                raise ValueError(
                    "Encoder file must contain 'encoders' or keys "
                    f"encoder_0 through encoder_{n_modes - 1}."
                )
            encoders.append(np.asarray(archive[key], dtype=np.complex128).copy())
    return tuple(encoders)


def electron_phonon_mode_count(couplings):
    couplings = np.asarray(couplings)
    if couplings.ndim == 1:
        return 1
    if couplings.ndim == 2:
        return couplings.shape[1]
    if couplings.ndim == 3:
        return couplings.shape[2]
    raise ValueError("electron-phonon couplings must be a 2D or 3D array.")


def main():
    args = parse_args()

    from aurora_mkct.elph import (
        load_active_space_states,
        load_electronic_hamiltonian,
        optimize_molecular_phonon_encoders,
        save_molecular_phonon_encoder_result,
        svd_molecular_phonon_encoders,
    )

    couplings = np.load(args.couplings_file)
    frequencies = np.load(args.frequencies_file)
    initial_encoders = None
    if args.initial_encoder_file is not None:
        initial_encoders = load_elph_phonon_encoders(
            args.initial_encoder_file,
            electron_phonon_mode_count(couplings),
        )
    electronic_hamiltonian = load_electronic_hamiltonian(
        args.data_name,
        path_root=args.molecule_root,
    )
    states = load_active_space_states(args.data_name, path_root=args.molecule_root)
    encoder_kwargs = dict(
        electronic_hamiltonian=electronic_hamiltonian,
        states=states,
        couplings=couplings,
        phonon_frequencies=frequencies,
        full_phonon_levels=args.full_levels,
        encoded_phonon_levels=args.encoded_levels,
        initial_encoders=initial_encoders,
        macroiterations=args.macroiterations,
        energy_tol=args.energy_tol,
        c_tol=args.c_tol,
        verbose=True,
        backend=args.backend,
    )
    if args.strategy == "svd":
        svd_kwargs = dict(
            encoder_kwargs,
            energy_tol=args.svd_energy_tol,
            projector_tol=args.svd_projector_tol,
            projector_stability_tol=args.svd_projector_stability_tol,
            discarded_weight_tol=args.svd_discarded_weight_tol,
            cutoff_gap_tol=args.svd_cutoff_gap_tol,
            stability_window=args.svd_stability_window,
            check_energy_convergence=args.svd_check_energy,
            check_projector_convergence=args.svd_check_projector,
            check_discarded_weight_convergence=args.svd_check_discarded_weight,
        )
        result = svd_molecular_phonon_encoders(**svd_kwargs)
    else:
        result = optimize_molecular_phonon_encoders(
            **encoder_kwargs,
            dfsane_maxfev=args.dfsane_maxfev,
            seed=args.seed,
        )
    if not result["converged"]:
        if result["encoder_strategy"] == "svd":
            print(
                "WARNING: molecular ELPH SVD encoder construction did not "
                f"converge within {result['max_macroiterations']} "
                f"macroiterations (dE={result['final_energy_change']:.3e}, "
                f"dP={result.get('final_projector_change', np.nan):.3e}, "
                "projector_relative_spread="
                f"{result.get('final_projector_relative_spread', np.nan):.3e}, "
                f"dC={result['final_c_change']:.3e}, discarded_weight="
                f"{result['final_svd_discarded_weight_max']:.3e})."
            )
        else:
            print(
                "WARNING: molecular ELPH encoder optimization did not converge "
                f"within {result['max_macroiterations']} macroiterations "
                f"(dE={result['final_energy_change']:.3e}, "
                f"dC={result['final_c_change']:.3e}, "
                f"residual={result['final_residual']:.3e})."
            )
    encoder_path, history_path, plot_path = save_molecular_phonon_encoder_result(
        args.output,
        result,
    )
    print(
        "Saved optimized molecular ELPH encoders: "
        f"{encoder_path}; history: {history_path}; plot: {plot_path}; "
        f"strategy={result['encoder_strategy']}; "
        f"backend={result['backend']}; "
        f"E_encoded={result['energy']:.12f}; "
        f"converged={result['converged']}; "
        f"macroiterations={result['n_macroiterations']}/"
        f"{result['max_macroiterations']}."
    )


if __name__ == "__main__":
    main()
