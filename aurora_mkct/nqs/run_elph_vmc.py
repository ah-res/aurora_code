"""Command-line export for VMC-trained MKCT-NQS-ELPH artifacts."""

import argparse

from aurora_mkct.mkct.utils_mkct import export_mkct_elph_nqs_artifacts


def _parse_hidden_sizes(text):
    values = tuple(int(value) for value in str(text).split(",") if value.strip())
    if not values:
        raise ValueError("--hidden-size must contain at least one positive integer.")
    if any(value <= 0 for value in values):
        raise ValueError("--hidden-size values must be positive.")
    return values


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
    parser.add_argument(
        "--hidden-size",
        default="16",
        help="Comma-separated hidden layer widths for the mixed-radix NQS.",
    )
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--samples-max", type=int, default=1000000)
    parser.add_argument("--unique-min", type=int, default=100)
    parser.add_argument("--unique-max", type=int, default=10000)
    parser.add_argument("--output-freq", type=int, default=50)
    parser.add_argument("--max-export-dim", type=int, default=1000000000)
    parser.add_argument(
        "--phonon-parameterization",
        choices=("qubit", "modewise", "naqs-joint-correction"),
        default="qubit",
        help=(
            "NQS phonon variable grouping; naqs-joint-correction is an "
            "experimental unencoded occupation-frame ansatz."
        ),
    )
    parser.add_argument(
        "--exact-init-epochs",
        type=int,
        default=0,
        help="Optional supervised pretraining epochs against exact encoded ground state.",
    )
    parser.add_argument(
        "--artifact-label",
        default=None,
        help="Optional suffix for keeping multiple VMC exports separate.",
    )
    parser.add_argument(
        "--phonon-vacuum-strategy",
        choices=("physical", "zero_label"),
        default="physical",
        help="Warm-start phonon vacuum; zero_label reproduces the legacy encoded-label-0 assumption.",
    )
    parser.add_argument(
        "--init-loss-mode",
        choices=("log_phase", "normalized_state"),
        default="normalized_state",
        help="Supervised loss used for electronic-state warm-start pretraining.",
    )
    parser.add_argument(
        "--optimizer",
        choices=("adam", "amsgrad", "sampled-sr", "hybrid-irl"),
        default="adam",
        help="VMC energy optimizer after optional supervised initialization.",
    )
    parser.add_argument("--sr-damping", type=float, default=1e-3)
    parser.add_argument("--sr-max-update-norm", type=float, default=10.0)
    parser.add_argument("--irl-krylov-dim", type=int, default=6)
    parser.add_argument("--irl-krylov-every", type=int, default=10)
    parser.add_argument("--irl-overlap-eps", type=float, default=1e-7)
    parser.add_argument("--irl-distill-steps", type=int, default=30)
    parser.add_argument("--irl-distill-lr", type=float, default=5e-4)
    parser.add_argument("--irl-distill-grad-clip", type=float, default=10.0)
    parser.add_argument(
        "--training-device",
        choices=("auto", "cuda", "cpu", "torch_cpu"),
        default="auto",
        help="Torch device for ELPH VMC training; auto uses CUDA when available.",
    )
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Compile the ELPH VMC Torch model with torch.compile.",
    )
    parser.add_argument("--torch-compile-mode", default="default")
    args = parser.parse_args(argv)

    summary = export_mkct_elph_nqs_artifacts(
        args.data_name,
        path_root=args.path_root,
        phonon_cutoffs=args.phonon_cutoffs,
        train_epochs=args.train_epochs,
        lr=args.lr,
        seed=args.seed,
        nqs_hidden_size=_parse_hidden_sizes(args.hidden_size),
        use_qubit_phonon_nqs=True,
        nqs_backend="vmc",
        vmc_n_samples=args.samples,
        vmc_n_samples_max=args.samples_max,
        vmc_n_unq_samples_min=args.unique_min,
        vmc_n_unq_samples_max=args.unique_max,
        vmc_output_freq=args.output_freq,
        vmc_max_export_dimension=args.max_export_dim,
        vmc_phonon_parameterization=args.phonon_parameterization,
        vmc_exact_init_epochs=args.exact_init_epochs,
        vmc_artifact_label=args.artifact_label,
        vmc_phonon_vacuum_strategy=args.phonon_vacuum_strategy,
        vmc_init_loss_mode=args.init_loss_mode,
        vmc_optimizer=args.optimizer,
        vmc_sr_damping=args.sr_damping,
        vmc_sr_max_update_norm=args.sr_max_update_norm,
        vmc_irl_krylov_dim=args.irl_krylov_dim,
        vmc_irl_krylov_every=args.irl_krylov_every,
        vmc_irl_overlap_eps=args.irl_overlap_eps,
        vmc_irl_distill_steps=args.irl_distill_steps,
        vmc_irl_distill_lr=args.irl_distill_lr,
        vmc_irl_distill_grad_clip=args.irl_distill_grad_clip,
        vmc_training_device=args.training_device,
        vmc_torch_compile=args.torch_compile,
        vmc_torch_compile_mode=args.torch_compile_mode,
    )
    print(
        "Exported VMC ELPH-NQS artifacts: "
        f"variant={summary['artifact_variant']}, "
        f"dimension={summary['dimension']}, "
        f"energy={summary['energy']:.12f}"
    )


if __name__ == "__main__":
    main()
