"""Run the experimental NAQS joint-correction ELPH VMC spectrum workflow."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from aurora_mkct.mkct.utils_mkct import (
    MKCT_AS,
    MKCT_NQS_ELPH_AS,
    export_mkct_elph_nqs_artifacts,
    load_mkct_elph_data,
)
from aurora_mkct.chem.utils_geometry import generate_mol_data
from aurora_mkct.elph import calculate_pyscf_eph_couplings_and_frequencies
from aurora_mkct.filenames import molecule_basis_name


def _parse_hidden_size(text):
    values = tuple(int(value) for value in str(text).split(",") if value.strip())
    if not values:
        raise ValueError("--hidden-size must contain at least one integer.")
    if any(value <= 0 for value in values):
        raise ValueError("--hidden-size values must be positive.")
    return values


def _parse_optional_int(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.lower() in {"", "none", "all"}:
        return None
    return int(text)


def _write_spectrum_csv(path, energy, intensity):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["energy_eV", "intensity"])
        writer.writerows(zip(energy, intensity))


def _plot_spectrum(path, energy, intensity, title):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(energy, intensity, lw=1.5)
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(title)
    ax.set_xlim(float(np.min(energy)), float(np.max(energy)))
    ax.set_ylim(bottom=0.0)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _plot_overlay(path, exact_energy, exact_intensity, nqs_energy, nqs_intensity, title):
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(exact_energy, exact_intensity, lw=1.6, label="exact ELPH")
    ax.plot(nqs_energy, nqs_intensity, lw=1.3, ls="--", label="NAQS joint VMC")
    ax.set_xlabel("Energy (eV)")
    ax.set_ylabel("Normalized intensity")
    ax.set_title(title)
    ax.set_xlim(
        min(float(np.min(exact_energy)), float(np.min(nqs_energy))),
        max(float(np.max(exact_energy)), float(np.max(nqs_energy))),
    )
    ax.set_ylim(bottom=0.0)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def _raw_spectral_moments(hamiltonian, dipoles, state, energy, count):
    """Return summed centered dipole moments <phi|(H-E0)^n|phi>."""
    hamiltonian = hamiltonian.tocsr()
    state = np.asarray(state, dtype=np.complex128).reshape(-1)
    state = state / np.linalg.norm(state)
    count = int(count)
    if count < 1:
        return np.empty(0, dtype=np.float64)
    moments = np.zeros(count, dtype=np.complex128)
    for dipole in dipoles:
        phi = dipole @ state
        phi = np.asarray(phi - np.vdot(state, phi) * state, dtype=np.complex128)
        current = phi.copy()
        for order in range(count):
            moments[order] += np.vdot(phi, current)
            if order != count - 1:
                current = hamiltonian @ current - energy * current
    return np.real_if_close(moments, tol=1000).astype(np.float64, copy=False)


def _print_moment_comparison(exact_moments, nqs_moments):
    print("Raw centered spectral moments, summed over dipole directions:")
    print("order, exact, naqs_joint, abs_delta, rel_delta")
    for order, (exact, nqs) in enumerate(zip(exact_moments, nqs_moments)):
        abs_delta = abs(float(nqs) - float(exact))
        rel_delta = abs_delta / max(abs(float(exact)), 1e-300)
        print(
            f"{order}, {float(exact):.12e}, {float(nqs):.12e}, "
            f"{abs_delta:.12e}, {rel_delta:.12e}"
        )


def _resolve_elph_couplings(data_name, path_root, coupling_model):
    couplings, frequencies = calculate_pyscf_eph_couplings_and_frequencies(
        data_name,
        path_root=path_root,
        coupling_model=coupling_model,
    )
    couplings = np.asarray(couplings)
    frequencies = np.asarray(frequencies, dtype=float).reshape(-1)
    mode_axis = 1 if couplings.ndim == 2 else 2
    if couplings.shape[mode_axis] != frequencies.size:
        raise ValueError(
            "Resolved electron-phonon couplings must include one entry per "
            "selected phonon mode."
        )
    print(
        "Resolved electron-phonon coupling model: "
        f"{coupling_model}; couplings_shape={couplings.shape}; "
        f"n_frequencies={frequencies.size}"
    )
    return couplings, frequencies


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Export and plot MKCT-NQS-ELPH spectra using the experimental "
            "NAQS joint-correction VMC frame."
        )
    )
    parser.add_argument(
        "data_name",
        nargs="?",
        default=None,
        help=(
            "Qualified dataset, e.g. H2_1_sto3g_2_2_pyscf. With "
            "--generate-mol-data, this may also be the molecule name."
        ),
    )
    parser.add_argument("--generate-mol-data", action="store_true")
    parser.add_argument("--mol-name", default=None)
    parser.add_argument("--basis", default="sto-3g")
    parser.add_argument("--active-electrons", default=None)
    parser.add_argument("--active-orbitals", default=None)
    parser.add_argument("--backend", default="pyscf")
    parser.add_argument("--regenerate-mol-data", action="store_true")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--result-root", default="./result/naqs_joint_elph_vmc")
    parser.add_argument("--artifact-label", default=None)
    parser.add_argument(
        "--elph-coupling-model",
        choices=("diagonal", "full-one-body"),
        default="diagonal",
    )
    parser.add_argument("--phonon-cutoffs", default="7")
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--exact-init-epochs", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", default="16")
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--samples-max", type=int, default=None)
    parser.add_argument("--unique-min", type=int, default=None)
    parser.add_argument("--unique-max", type=int, default=None)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=200000)
    parser.add_argument(
        "--training-device",
        choices=("auto", "cuda", "cpu", "torch_cpu"),
        default="auto",
        help="Torch device for ELPH VMC training; auto uses CUDA when available.",
    )
    parser.add_argument("--n-cutoff", type=int, default=4)
    parser.add_argument("--xlim", type=float, default=50.0)
    parser.add_argument("--n-points", type=int, default=1000)
    parser.add_argument("--moment-count", type=int, default=8)
    parser.add_argument("--skip-exact-reference", action="store_true")
    parser.add_argument("--no-export", action="store_true", help="Only load existing artifacts and plot spectrum.")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args(argv)

    active_electrons = _parse_optional_int(args.active_electrons)
    active_orbitals = _parse_optional_int(args.active_orbitals)
    if args.generate_mol_data:
        mol_name = args.mol_name or args.data_name
        if mol_name is None:
            raise ValueError("--generate-mol-data requires DATA_NAME or --mol-name.")
        args.data_name = generate_mol_data(
            mol_name,
            path_root=args.path_root,
            basis=args.basis,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            backend=args.backend,
            run_scf=True,
            run_fci=True,
            run_mp2=False,
            run_cisd=False,
            run_ccsd=False,
            run_ccsd_t=False,
            use_cache=not args.regenerate_mol_data,
        )
        print(f"Using generated dataset: {args.data_name}")
    elif args.data_name is None:
        if args.mol_name is None:
            raise ValueError("Provide DATA_NAME, --mol-name, or --generate-mol-data.")
        args.data_name = molecule_basis_name(
            args.mol_name,
            args.basis,
            active_electrons=active_electrons,
            active_orbitals=active_orbitals,
            backend=args.backend,
        )
        print(f"Using inferred dataset: {args.data_name}")

    hidden_size = _parse_hidden_size(args.hidden_size)
    artifact_label = args.artifact_label or (
        f"naqsjoint_vmc{int(args.train_epochs)}_seed{int(args.seed)}"
    )
    couplings, frequencies = _resolve_elph_couplings(
        args.data_name,
        args.path_root,
        args.elph_coupling_model,
    )

    if not args.no_export:
        summary = export_mkct_elph_nqs_artifacts(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            train_epochs=args.train_epochs,
            lr=args.lr,
            seed=args.seed,
            nqs_hidden_size=hidden_size,
            use_qubit_phonon_nqs=True,
            nqs_backend="vmc",
            vmc_n_samples=args.samples,
            vmc_n_samples_max=args.samples_max,
            vmc_n_unq_samples_min=args.unique_min,
            vmc_n_unq_samples_max=args.unique_max,
            vmc_output_freq=args.output_freq,
            vmc_max_export_dimension=args.max_export_dim,
            vmc_phonon_parameterization="naqs-joint-correction",
            vmc_exact_init_epochs=args.exact_init_epochs,
            vmc_artifact_label=artifact_label,
            vmc_training_device=args.training_device,
        )
        print(
            "Exported NAQS joint-correction ELPH VMC artifacts: "
            f"variant={summary['artifact_variant']}, "
            f"dimension={summary['dimension']}, "
            f"energy={summary['energy']:.12f}"
        )

    energy, intensity, info = MKCT_NQS_ELPH_AS(
        args.data_name,
        N_cutoff=args.n_cutoff,
        XLIM=args.xlim,
        SAVE=True,
        path_root=args.path_root,
        n_points=args.n_points,
        electron_phonon_couplings=couplings,
        electron_phonon_frequencies=frequencies,
        phonon_cutoffs=args.phonon_cutoffs,
        elph_nqs_backend="vmc",
        elph_nqs_qubit_phonons=True,
        elph_vmc_phonon_parameterization="naqs-joint-correction",
        elph_vmc_exact_init_epochs=args.exact_init_epochs,
        elph_vmc_artifact_label=artifact_label,
        elph_vmc_training_device=args.training_device,
        return_info=True,
    )
    result_dir = Path(args.result_root) / args.data_name
    result_tag = info["elph_nqs_artifact_variant"]
    csv_path = result_dir / f"{args.data_name}_{result_tag}_spectrum.csv"
    _write_spectrum_csv(csv_path, energy, intensity)
    print(f"Saved spectrum CSV: {csv_path}")

    exact_energy = None
    exact_intensity = None
    if not args.skip_exact_reference:
        exact_energy, exact_intensity, exact_info = MKCT_AS(
            args.data_name,
            N_cutoff=args.n_cutoff,
            XLIM=args.xlim,
            SAVE=True,
            path_root=args.path_root,
            n_points=args.n_points,
            electron_phonon_coupling=True,
            electron_phonon_couplings=couplings,
            electron_phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            return_info=True,
        )
        exact_csv_path = result_dir / f"{args.data_name}_exact_elph_spectrum.csv"
        _write_spectrum_csv(exact_csv_path, exact_energy, exact_intensity)
        print(f"Saved exact ELPH spectrum CSV: {exact_csv_path}")

        exact_h, exact_dipoles, exact_state, exact_e0 = load_mkct_elph_data(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
        )
        nqs_h, nqs_dipoles, nqs_state, nqs_e0 = load_mkct_elph_data(
            args.data_name,
            path_root=args.path_root,
            couplings=couplings,
            phonon_frequencies=frequencies,
            phonon_cutoffs=args.phonon_cutoffs,
            use_nqs=True,
            elph_nqs_artifact_variant=result_tag,
        )
        exact_moments = _raw_spectral_moments(
            exact_h, exact_dipoles, exact_state, exact_e0, args.moment_count
        )
        nqs_moments = _raw_spectral_moments(
            nqs_h, nqs_dipoles, nqs_state, nqs_e0, args.moment_count
        )
        _print_moment_comparison(exact_moments, nqs_moments)
        moments_csv_path = result_dir / f"{args.data_name}_{result_tag}_moments.csv"
        moments_csv_path.parent.mkdir(parents=True, exist_ok=True)
        with moments_csv_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["order", "exact", "naqs_joint", "abs_delta", "rel_delta"])
            for order, (exact, nqs) in enumerate(zip(exact_moments, nqs_moments)):
                abs_delta = abs(float(nqs) - float(exact))
                rel_delta = abs_delta / max(abs(float(exact)), 1e-300)
                writer.writerow([order, exact, nqs, abs_delta, rel_delta])
        print(f"Saved moment comparison CSV: {moments_csv_path}")
        print(f"Exact reference N_cutoff: {exact_info['N_cutoff']}")

    if not args.no_plot:
        png_path = result_dir / f"{args.data_name}_{result_tag}_spectrum.png"
        _plot_spectrum(
            png_path,
            energy,
            intensity,
            f"{args.data_name} NAQS joint-correction MKCT-NQS-ELPH",
        )
        print(f"Saved spectrum PNG: {png_path}")
        if exact_energy is not None:
            overlay_path = result_dir / f"{args.data_name}_{result_tag}_overlay.png"
            _plot_overlay(
                overlay_path,
                exact_energy,
                exact_intensity,
                energy,
                intensity,
                f"{args.data_name} exact ELPH vs NAQS joint VMC",
            )
            print(f"Saved overlay PNG: {overlay_path}")


if __name__ == "__main__":
    main()
