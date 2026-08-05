"""Run a spinless Holstein electron-phonon NQS export."""

from __future__ import annotations

import argparse
import os

import numpy as np
import scipy.sparse as sp

from aurora_mkct.elph import (
    build_spinless_holstein_hamiltonian,
    export_elph_nqs_artifacts,
    run_variational_encoder_macroiterations,
)


def _electron_position_dipole(basis):
    """Use site index as a simple electronic dipole for Holstein smoke runs."""
    positions = np.arange(basis.electron_states.shape[1], dtype=float)
    values = basis.electron_states @ positions
    electronic = sp.diags(values, dtype=np.complex128, format="csr")
    phonon_identity = sp.identity(
        basis.n_phonon_states, dtype=np.complex128, format="csr"
    )
    return sp.kron(electronic, phonon_identity, format="csr")


def get_parser():
    parser = argparse.ArgumentParser(
        description="Train/export a spinless Holstein ELPH NQS."
    )
    parser.add_argument("--data-name", default="holstein_elph")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--n-sites", type=int, default=2)
    parser.add_argument("--n-electrons", type=int, default=1)
    parser.add_argument("--phonon-cutoff", type=int, default=1)
    parser.add_argument("--hopping", type=float, default=1.0)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--coupling", type=float, default=1.0)
    parser.add_argument("--open-boundary", action="store_true")
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--mixed-nqs",
        action="store_true",
        help="Train the combined electron-phonon mixed-radix NQS before export.",
    )
    parser.add_argument(
        "--qubit-phonon-nqs",
        action="store_true",
        help="Train ELPH NQS with phonon levels expanded into binary variables.",
    )
    parser.add_argument(
        "--nqs-hidden-size",
        type=int,
        default=16,
        help="Hidden width for each autoregressive ELPH NQS conditional block.",
    )
    parser.add_argument(
        "--variational-encoder",
        action="store_true",
        help="Use the variational basis encoder macroiteration path.",
    )
    parser.add_argument(
        "--full-phonon-levels",
        type=int,
        default=None,
        help="Full Fock levels retained inside each C[l] encoder.",
    )
    parser.add_argument(
        "--encoded-phonon-levels",
        type=int,
        default=None,
        help="Encoded phonon levels represented after C[l] compression.",
    )
    parser.add_argument("--macroiterations", type=int, default=5)
    parser.add_argument("--macro-energy-tol", type=float, default=1e-10)
    parser.add_argument("--macro-c-tol", type=float, default=1e-8)
    return parser


def main(argv=None):
    args = get_parser().parse_args(argv)
    if args.mixed_nqs and args.qubit_phonon_nqs and args.train_epochs > 0:
        raise ValueError("Choose either --mixed-nqs or --qubit-phonon-nqs.")
    if args.variational_encoder:
        full_levels = (
            args.full_phonon_levels
            if args.full_phonon_levels is not None
            else args.phonon_cutoff + 1
        )
        encoded_levels = (
            args.encoded_phonon_levels
            if args.encoded_phonon_levels is not None
            else min(2, full_levels)
        )
        result = run_variational_encoder_macroiterations(
            n_sites=args.n_sites,
            full_phonon_levels=full_levels,
            encoded_phonon_levels=encoded_levels,
            n_electrons=args.n_electrons,
            hopping=args.hopping,
            omega=args.omega,
            coupling=args.coupling,
            periodic=not args.open_boundary,
            macroiterations=args.macroiterations,
            energy_tol=args.macro_energy_tol,
            c_tol=args.macro_c_tol,
        )
        hamiltonian = result["hamiltonian"]
        dipoles = result["dipoles"]
        basis = result["basis"]
        train_after_encoding = args.mixed_nqs or args.qubit_phonon_nqs
        psi0 = None if train_after_encoding else result["psi0"]
        energy = None if train_after_encoding else result["energy"]
        print("Variational encoder macroiterations:")
        for entry in result["history"]:
            print(
                "  {macroiteration}: E={energy:.12f}, "
                "dE={energy_change:.3e}, dC={c_change:.3e}, "
                "orth={orthonormality_error:.3e}, "
                "res={encoder_residual_after:.3e}".format(**entry)
            )
    else:
        hamiltonian, basis = build_spinless_holstein_hamiltonian(
            n_sites=args.n_sites,
            phonon_cutoff=args.phonon_cutoff,
            n_electrons=args.n_electrons,
            hopping=args.hopping,
            omega=args.omega,
            coupling=args.coupling,
            periodic=not args.open_boundary,
        )
        dipoles = [_electron_position_dipole(basis)]
        psi0 = None
        energy = None
    artifact_variant = "qphonon" if args.qubit_phonon_nqs else None
    if args.variational_encode:
        variant_parts = [f"enc_f{full_levels}_r{encoded_levels}"]
        if artifact_variant is not None:
            variant_parts.insert(0, artifact_variant)
        artifact_variant = "_".join(variant_parts)
    summary = export_elph_nqs_artifacts(
        args.data_name,
        hamiltonian,
        dipoles,
        path_root=args.path_root,
        psi0=psi0,
        energy=energy,
        basis=basis,
        use_mixed_nqs=args.mixed_nqs,
        use_qubit_phonon_nqs=args.qubit_phonon_nqs,
        nqs_hidden_size=(args.nqs_hidden_size,),
        train_epochs=args.train_epochs,
        lr=args.lr,
        seed=args.seed,
        artifact_variant=artifact_variant,
    )
    output_dir = os.path.join(args.path_root, args.data_name)
    print(
        "Exported ELPH NQS artifacts "
        f"to {output_dir}; dim={summary['dimension']}, "
        f"E0={summary['energy']:.12f}"
    )


if __name__ == "__main__":
    main()
