import argparse
import json
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)


def infer_h2_active_space(mol_name):
    if not mol_name.startswith("H2_"):
        return None, None
    try:
        n_h2 = int(mol_name.split("_", 1)[1])
    except ValueError:
        return None, None
    return 2 * n_h2, 2 * n_h2


parser = argparse.ArgumentParser(
    description=(
        "Run direct non-Nevergrad Adam NQS training with molecule-aware "
        "sampling defaults for H2-chain comparisons."
    )
)
parser.add_argument("--mol-name", default="H2_2")
parser.add_argument("--basis", default="sto-3g")
parser.add_argument("--active-electrons", type=int, default=None)
parser.add_argument("--active-orbitals", type=int, default=None)
parser.add_argument("--out", default=None, help="Default: data/<dataset>_nonvg")
parser.add_argument("--use-cache", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--dry-run", action="store_true")
parser.add_argument("--n-train", type=int, default=3000)
parser.add_argument("--seed", type=int, default=111)
parser.add_argument("--lr", type=float, default=0.001)
parser.add_argument("--lr-lut", type=float, default=0.001)
parser.add_argument("--output-freq", type=int, default=1000)
parser.add_argument("--save-freq", type=int, default=-1)
parser.add_argument("--n-layer", type=int, default=1)
parser.add_argument("--n-hid", type=int, default=64)
parser.add_argument("--n-layer-phase", type=int, default=1)
parser.add_argument("--n-hid-phase", type=int, default=128)
parser.add_argument("--single-phase", action="store_true")
parser.add_argument("--post-training-summary", action=argparse.BooleanOptionalAction, default=True)
parser.add_argument("--n-samps", type=int, default=None)
parser.add_argument("--n-samps-max", type=int, default=None)
parser.add_argument("--n-unq-samps-min", type=int, default=None)
parser.add_argument("--n-unq-samps-max", type=int, default=None)
args = parser.parse_args()

from py_scripts.nevergrad_nqs_search import resolve_sampling_defaults
from aurora_mkct import generate_mol_data


inferred_electrons, inferred_orbitals = infer_h2_active_space(args.mol_name)
active_electrons = args.active_electrons
active_orbitals = args.active_orbitals
if active_electrons is None:
    active_electrons = inferred_electrons if inferred_electrons is not None else 8
if active_orbitals is None:
    active_orbitals = inferred_orbitals if inferred_orbitals is not None else 7

data_name = generate_mol_data(
    args.mol_name,
    basis=args.basis,
    use_cache=args.use_cache,
    active_electrons=active_electrons,
    active_orbitals=active_orbitals,
    backend="pyscf",
    run_ccsd=False,
    run_ccsd_t=True,
)
metadata_path = Path("molecules") / data_name / f"{data_name}_active_space.json"
with metadata_path.open() as metadata_file:
    metadata = json.load(metadata_file)
sector_dimension = int(metadata["sector_dimension"])
sampling = resolve_sampling_defaults(
    sector_dimension,
    n_samps=args.n_samps,
    n_samps_max=args.n_samps_max,
    n_unq_samps_min=args.n_unq_samps_min,
    n_unq_samps_max=args.n_unq_samps_max,
)

out_dir = Path(args.out) if args.out else Path("data") / f"{data_name}_nonvg"
out_dir.mkdir(parents=True, exist_ok=True)
mol_dir = Path("molecules") / data_name

command = [
    sys.executable,
    "-u",
    "-m",
    "aurora_mkct.nqs.run_training",
    "-o",
    str(out_dir),
    "-m",
    str(mol_dir),
    "-n",
    "1",
    "-output_freq",
    str(args.output_freq),
    "-save_freq",
    str(args.save_freq),
    "-n_samps",
    str(sampling["n_samps"]),
    "-n_samps_max",
    str(sampling["n_samps_max"]),
    "-n_unq_samps_min",
    str(sampling["n_unq_samps_min"]),
    "-n_unq_samps_max",
    str(sampling["n_unq_samps_max"]),
    "-n_layer",
    str(args.n_layer),
    "-n_hid",
    str(args.n_hid),
    "-n_layer_phase",
    str(args.n_layer_phase),
    "-n_hid_phase",
    str(args.n_hid_phase),
    "-lr",
    str(args.lr),
    "-lr_lut",
    str(args.lr_lut),
    "-s",
    str(args.seed),
    "-n_train",
    str(args.n_train),
]
if args.single_phase:
    command.append("-single_phase")
if args.post_training_summary:
    command.append("--post_training_summary")
else:
    command.append("--no-post_training_summary")

print("Running direct non-Nevergrad Adam NQS training.")
print(f"Dataset: {data_name}")
print(f"Output: {out_dir}")
print(f"Sector dimension: {sector_dimension}")
print(
    "Molecule-aware sampling: "
    f"n_samps={sampling['n_samps']}, "
    f"n_samps_max={sampling['n_samps_max']}, "
    f"n_unq_samps_min={sampling['n_unq_samps_min']}, "
    f"n_unq_samps_max={sampling['n_unq_samps_max']}"
)
print(f"Adam controls: lr={args.lr}, lr_lut={args.lr_lut}, seed={args.seed}")
print("Command:")
print(" ".join(command))

if not args.dry_run:
    subprocess.run(command, check=True)
