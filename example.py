from snqs_kpm import generate_mol_data, active_space_tag, basis_tag
from snqs_kpm import KPM_AS, FCI_AS
import numpy as np
import subprocess
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import time

mol_name = "H2O"
basis = "sto-3g"
active_electrons = 8
active_orbitals = 6
# Select "cpu" for NumPy, "torch_cpu" for the testable Torch backend, or
# "cuda" for the Torch GPU correlation-moment recurrence.
device = "torch_cpu"

data_name = generate_mol_data(
    mol_name,
    basis=basis,
    use_cache=True,
    active_electrons=active_electrons,
    active_orbitals=active_orbitals,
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
"""
# Select the desired final FWHM. 0.32 eV corresponds to sigma ~= 0.136 eV.
target_fwhm_eV = 0.32
fwhm_to_sigma = 2 * np.sqrt(2 * np.log(2))
fci_broadening_eV = target_fwhm_eV / fwhm_to_sigma

# KPM multiplies the saved scale by (1 + alpha) internally.
alpha = 0.4
hartree_to_eV = 27.211386245988
jackson_fwhm_eV = (
    np.pi * (1 + alpha) * float(np.real(h_scale_nqs))
    / int(np.real(n_moments_nqs)) * hartree_to_eV
)
jackson_sigma_eV = jackson_fwhm_eV / fwhm_to_sigma
kpm_broadening_eV = np.sqrt(max(
    fci_broadening_eV**2 - jackson_sigma_eV**2, 0.0
))

print(f'Target FWHM: {target_fwhm_eV:.3f} eV')
print(f'Estimated Jackson FWHM: {jackson_fwhm_eV:.3f} eV')
print(f'FCI Gaussian sigma: {fci_broadening_eV:.3f} eV')
print(f'Additional KPM Gaussian sigma: {kpm_broadening_eV:.3f} eV')
# This width estimate is diagnostic only. KPM_AS uses the original method
# without applying an additional Gaussian broadening argument.
"""
e, i = KPM_AS(data_name, XLIM=50, SAVE=True, device=device)
e_fci, i_fci = FCI_AS(data_name)

plt.figure(dpi=350)
plt.plot(e, i, label='KPM')
plt.plot(e_fci, i_fci, '--', label='FCI')
plt.xlim(0,50)
plt.legend()
plt.title(f"Absorption Spectrum for {mol_name} @ {basis}")
plt.xlabel("Energy (eV)")
plt.ylabel("Intensity (a.u.)")
figure_name = f"{mol_name}_{run_tag}.png"
plt.savefig(figure_name)
print(f"FCI and KPNQS spectra saved in {figure_name} - TERMINATED!")
