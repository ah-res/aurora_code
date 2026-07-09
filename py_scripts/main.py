import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path
import time


# Resolve imports and relative data paths against the repository root even when
# this script is launched from another working directory on an HPC node.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

parser = argparse.ArgumentParser(
    description="Run molecular-data generation, NQS/KPM, FCI, and CF-MKCT."
)
parser.add_argument(
    "--mol-name",
    default="NH3",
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
    default=8,
    help="Number of active electrons (default: 8).",
)
parser.add_argument(
    "--active-orbitals",
    type=int,
    default=7,
    help="Number of active spatial orbitals (default: 7).",
)
parser.add_argument(
    "--mkct-use-nqs",
    action="store_true",
    help="Use the trained neural quantum state for CF-MKCT.",
)
args = parser.parse_args()

import matplotlib.pyplot as plt
import numpy as np

from snqs_kpm import active_space_tag, basis_tag, generate_mol_data
from snqs_kpm import FCI_AS, KPM_AS, MKCT_AS


# Command-line defaults preserve the original NH3/STO-3G (8e, 7o) workflow.
mol_name = args.mol_name
basis = args.basis
active_electrons = args.active_electrons
active_orbitals = args.active_orbitals
# Select "pyscf" for a Psi4-independent generation path or "psi4" for the
# retained historical backend.
electronic_structure_backend = "pyscf"
# Select "cpu" for NumPy, "torch_cpu" for the testable Torch backend, or
# "cuda" for the Torch GPU correlation-moment recurrence.
device = "torch_cpu"
SAVE_SPECTRAL_DATA = True

data_name = generate_mol_data(
    mol_name,
    basis=basis,
    use_cache=True,
    active_electrons=active_electrons,
    active_orbitals=active_orbitals,
    backend=electronic_structure_backend,
    run_ccsd=False,
    run_ccsd_t=True,
)

n_layer = 1
n_hid = 64
n_layer_phase = 1
n_hid_phase = 128
n_train = 3000
s = 111

o = "./data/" + data_name
m = "./molecules/" + data_name

arc_command = [
    "-o", o,
    "-m", m,"-single_phase",
    "-n", "1",    
    "-output_freq", "25",
    "-save_freq", "-1",]

nn_command = [
    "-n_layer", f"{n_layer}",
    "-n_hid", f"{n_hid}",
    "-n_layer_phase", f"{n_layer_phase}",
    "-n_hid_phase", f"{n_hid_phase}",
    "-lr", "0.001",
    "-s", f"{s}",
    "-n_train", f"{n_train}"]

nqs_command = [
    sys.executable, "-u", "-m", "snqs_kpm.nqs.run",
    # "-c",
    ] + arc_command + nn_command

nqs = subprocess.run(nqs_command, check=True)

time.sleep(1)

run_tag = f"{basis_tag(basis)}_{active_space_tag(active_electrons, active_orbitals)}"
checkpoint = Path(o) / f"energy_optimizer_{run_tag}.pth"
if not checkpoint.is_file():
    raise FileNotFoundError(
        f"Missing {checkpoint}. Run the NQS training cell successfully before KPM."
    )

kpm_command = [
    sys.executable,
    "-u",
    "-m",
    "snqs_kpm.nqs.run_moments",
    "-c",
    "-NOM",
    "0",
    "-device",
    device,
] + arc_command + nn_command

kpm = subprocess.run(kpm_command, check=True)

e_gs_nqs, h_scale_nqs, n_moments_nqs = np.load(
    f'./molecules/{data_name}/{data_name}_NN_e_gs_HSC_NOM.npy'
)

spectral_timings = {}

# Measure only spectrum production; molecular generation and NQS training are
# separate workflow stages and are not included in these method benchmarks.
start = time.perf_counter()
e, i = KPM_AS(data_name, XLIM=50, SAVE=True, device=device)
spectral_timings["KPM"] = time.perf_counter() - start
print(f"KPM spectrum production time: {spectral_timings['KPM']:.3f} s")

start = time.perf_counter()
e_fci, i_fci = FCI_AS(data_name)
spectral_timings["FCI"] = time.perf_counter() - start
print(f"FCI spectrum production time: {spectral_timings['FCI']:.3f} s")

# CF-MKCT is an additional spectrum path; the existing KPM and FCI workflows
# above are intentionally unchanged.
start = time.perf_counter()
e_mkct, i_mkct = MKCT_AS(
    data_name,
    XLIM=50,
    SAVE=True,
    use_nqs=True #args.mkct_use_nqs,
)
spectral_timings["CF-MKCT"] = time.perf_counter() - start
print(
    "CF-MKCT spectrum production time: "
    f"{spectral_timings['CF-MKCT']:.3f} s"
)

print("Spectrum production benchmark:")
for method, elapsed in spectral_timings.items():
    print(f"  {method:8s}: {elapsed:.3f} s")
print(f"  {'Total':8s}: {sum(spectral_timings.values()):.3f} s")

if not os.path.isdir(f"result/{mol_name}_{basis}_{active_electrons}_{active_orbitals}"):
    os.mkdir(f"result/{mol_name}_{basis}_{active_electrons}_{active_orbitals}")

if SAVE_SPECTRAL_DATA:
    with open(f"result/{mol_name}_{basis}_{active_electrons}_{active_orbitals}/{mol_name}_{basis}_{active_electrons}_{active_orbitals}_spectral_KPM.csv", "w", newline="") as file:
        writer = csv.writer(file)
        for row in zip(e, i):
            writer.writerow(row)
    with open(f"result/{mol_name}_{basis}_{active_electrons}_{active_orbitals}/{mol_name}_{basis}_{active_electrons}_{active_orbitals}_spectral_FCI.csv", "w", newline="") as file:
        writer = csv.writer(file)
        for row in zip(e_fci, i_fci):
            writer.writerow(row)
    mkct_method = "CFMKCT_NQS" if args.mkct_use_nqs else "CFMKCT"
    with open(f"result/{mol_name}_{basis}_{active_electrons}_{active_orbitals}/{mol_name}_{basis}_{active_electrons}_{active_orbitals}_spectral_{mkct_method}.csv", "w", newline="") as file:
        writer = csv.writer(file)
        for row in zip(e_mkct, i_mkct):
            writer.writerow(row)

plt.figure(dpi=350)
plt.plot(e, i, label='KPM')
plt.plot(e_fci, i_fci, '--', label='FCI')
mkct_label = 'CF-MKCT (NQS)' if args.mkct_use_nqs else 'CF-MKCT'
plt.plot(e_mkct, i_mkct, ':', label=mkct_label)
plt.xlim(0,50)
plt.legend()
plt.title(f"Absorption Spectrum for {mol_name} @ {basis}")
plt.xlabel("Energy (eV)")
plt.ylabel("Intensity (a.u.)")
figure_name = f"{mol_name}_{run_tag}.png"
plt.savefig(figure_name)
print(f"FCI, CF-MKCT, and KPNQS spectra saved in {figure_name} - TERMINATED!")
