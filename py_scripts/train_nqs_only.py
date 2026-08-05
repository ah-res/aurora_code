import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


# Resolve imports and relative data paths against the repository root even when
# this script is launched from another working directory on an HPC node.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def parse_stage(stage):
    fields = stage.split(":")
    if len(fields) not in (2, 3):
        raise argparse.ArgumentTypeError(
            "training stages must be epochs:lr or epochs:lr:lr_lut"
        )
    try:
        epochs = int(fields[0])
        lr = float(fields[1])
        lr_lut = None if len(fields) == 2 else float(fields[2])
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            "training stage epochs must be an integer and learning rates floats"
        ) from exc
    if epochs <= 0:
        raise argparse.ArgumentTypeError("training stage epochs must be positive")
    if lr <= 0 or (lr_lut is not None and lr_lut <= 0):
        raise argparse.ArgumentTypeError("training stage learning rates must be positive")
    return stage


parser = argparse.ArgumentParser(
    description="Run NQS training only and save the training PDF/PNG."
)
parser.add_argument(
    "--mol-name",
    default="H2_2",
    help="Molecule name understood by generate_mol_data (default: NH3).",
)
parser.add_argument(
    "--basis",
    default="sto-3g",
    help="Electronic-structure basis set (default: sto-3g).",
)
parser.add_argument(
    "--active-electrons",
    type=int,
    default=4,
    help="Number of active electrons (default: 8).",
)
parser.add_argument(
    "--active-orbitals",
    type=int,
    default=4,
    help=(
        "STO-3G reference active spatial orbitals; converted automatically "
        "for larger target bases (default: 7)."
    ),
)
parser.add_argument(
    "--backend",
    choices=["pyscf", "psi4"],
    default="pyscf",
    help="Electronic-structure backend used for generation/cache lookup.",
)
parser.add_argument(
    "--out",
    default=None,
    help="Output folder for NQS training artifacts (default: ./data/<data_name>).",
)
parser.add_argument(
    "--train-stage",
    action="append",
    type=parse_stage,
    default=None,
    help=(
        "Training stage as epochs:lr or epochs:lr:lr_lut. Repeat for staged "
        "training, e.g. --train-stage 1000:0.01 --train-stage 100:0.001."
    ),
)
parser.add_argument(
    "--n-train",
    type=int,
    default=3000,
    help="Single-stage training epochs when --train-stage is omitted.",
)
parser.add_argument(
    "--lr",
    type=float,
    default=0.001,
    help="Single-stage learning rate when --train-stage is omitted.",
)
parser.add_argument(
    "--lr-lut",
    type=float,
    default=0.01,
    help="LUT learning rate, matching aurora_mkct.nqs.run default.",
)
parser.add_argument("--n-layer", type=int, default=1)
parser.add_argument("--n-hid", type=int, default=64)
parser.add_argument("--n-layer-phase", type=int, default=1)
parser.add_argument("--n-hid-phase", type=int, default=128)
parser.add_argument("--seed", type=int, default=111)
parser.add_argument("--output-freq", type=int, default=25)
parser.add_argument("--save-freq", type=int, default=-1)
parser.add_argument(
    "--single-phase",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Use the single-phase ansatz flag from py_scripts/main.py.",
)
parser.add_argument(
    "--post-training-summary",
    action=argparse.BooleanOptionalAction,
    default=False,
    help="Run the sampled-Hamiltonian post-training summary after saving plots.",
)
parser.add_argument(
    "--reset-optimizer-between-stages",
    "--reset_optimizer_between_stages",
    action="store_true",
    help="Reset Adam optimizer state before each staged training segment after the first.",
)
args = parser.parse_args()

from aurora_mkct import active_space_tag, basis_tag, generate_mol_data, nqs_tagged_stem


data_name = generate_mol_data(
    args.mol_name,
    basis=args.basis,
    use_cache=True,
    active_electrons=args.active_electrons,
    active_orbitals=args.active_orbitals,
    backend=args.backend,
    run_ccsd=False,
    run_ccsd_t=True,
)
active_space_metadata_path = (
    Path("molecules") / data_name / f"{data_name}_active_space.json"
)
with open(active_space_metadata_path) as metadata_file:
    active_space_metadata = json.load(metadata_file)
resolved_active_electrons = int(active_space_metadata["active_electrons"])
resolved_active_orbitals = len(active_space_metadata["active_orbitals"])
if (
    resolved_active_electrons != args.active_electrons
    or resolved_active_orbitals != args.active_orbitals
):
    print(
        "Resolved active space: "
        f"{args.active_electrons}e/{args.active_orbitals}o reference label -> "
        f"{resolved_active_electrons}e/{resolved_active_orbitals}o "
        f"for {args.basis}."
    )

out_dir = args.out or f"./data/{data_name}"
molecule_dir = f"./molecules/{data_name}"

run_tag = (
    f"{basis_tag(args.basis)}_"
    f"{active_space_tag(resolved_active_electrons, resolved_active_orbitals)}"
)
training_pdf = Path(out_dir) / f"{nqs_tagged_stem(f'training_{run_tag}')}.pdf"

command = [
    sys.executable,
    "-u",
    "-m",
    "aurora_mkct.nqs.run_training",
    "-o",
    out_dir,
    "-m",
    molecule_dir,
    "-n",
    "1",
    "-output_freq",
    str(args.output_freq),
    "-save_freq",
    str(args.save_freq),
    "-n_layer",
    str(args.n_layer),
    "-n_hid",
    str(args.n_hid),
    "-n_layer_phase",
    str(args.n_layer_phase),
    "-n_hid_phase",
    str(args.n_hid_phase),
    "-lr_lut",
    str(args.lr_lut),
    "-s",
    str(args.seed),
]
if args.single_phase:
    command.append("-single_phase")
if args.post_training_summary:
    command.append("--post_training_summary")
else:
    command.append("--no-post_training_summary")
if args.train_stage:
    if args.reset_optimizer_between_stages:
        command.append("--reset_optimizer_between_stages")
    for stage in args.train_stage:
        command.extend(["--train_stage", stage])
else:
    command.extend(["-lr", str(args.lr), "-n_train", str(args.n_train)])

print("Running NQS training only:")
print(" ".join(command))
subprocess.run(command, check=True)
print(f"Training PDF: {training_pdf}")
