"""Command-line export for VMC-trained MKCT-NQS-ELPH artifacts."""

import argparse

from aurora_mkct.mkct.utils_mkct import export_mkct_elph_nqs_artifacts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Train VMC ELPH-NQS with phonon qubits and export MKCT caches."
    )
    parser.add_argument("data_name", help="Qualified molecular dataset name.")
    parser.add_argument("--path-root", default="./molecules")
    parser.add_argument("--phonon-cutoffs", default="1")
    parser.add_argument("--train-epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--hidden-size", type=int, default=16)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--samples-max", type=int, default=1000000)
    parser.add_argument("--unique-min", type=int, default=100)
    parser.add_argument("--unique-max", type=int, default=10000)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=200000)
    args = parser.parse_args(argv)

    summary = export_mkct_elph_nqs_artifacts(
        args.data_name,
        path_root=args.path_root,
        phonon_cutoffs=args.phonon_cutoffs,
        train_epochs=args.train_epochs,
        lr=args.lr,
        seed=args.seed,
        nqs_hidden_size=(args.hidden_size,),
        use_qubit_phonon_nqs=True,
        nqs_backend="vmc",
        vmc_n_samples=args.samples,
        vmc_n_samples_max=args.samples_max,
        vmc_n_unq_samples_min=args.unique_min,
        vmc_n_unq_samples_max=args.unique_max,
        vmc_output_freq=args.output_freq,
        vmc_max_export_dimension=args.max_export_dim,
    )
    print(
        "Exported VMC ELPH-NQS artifacts: "
        f"variant={summary['artifact_variant']}, "
        f"dimension={summary['dimension']}, "
        f"energy={summary['energy']:.12f}"
    )


if __name__ == "__main__":
    main()
