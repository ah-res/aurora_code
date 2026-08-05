# Standalone PySCF TDDFT absorption spectrum

This directory contains an independent H2O absorption-spectrum calculation.
It imports only NumPy, Matplotlib, and PySCF; it does not import or call
`aurora_mkct` code.

The workflow performs restricted Kohn-Sham DFT followed by full linear-response
TDDFT, obtains length-gauge oscillator strengths from PySCF, and broadens each
discrete line with a unit-area Gaussian. PBE0 is the default exchange-correlation
functional, and the default full width at half maximum is 0.32 eV.

Run from the repository root:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  pyscf_standard/tddft_absorption.py
```

Select a larger basis or more excited states with:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  pyscf_standard/tddft_absorption.py \
  --basis 6-31g --xc cam-b3lyp --nstates 30
```

Run the matched-geometry NH3 calculation with:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  pyscf_standard/tddft_absorption.py \
  --molecule NH3 --basis sto-3g --xc pbe0 --nstates 15
```

The `--xc` option accepts any functional expression supported by the installed
PySCF/libxc build. Useful starting points include `pbe0`, `b3lyp`, `pbe`, and
`cam-b3lyp`. Outputs are written below `pyscf_standard/results/` in a directory
qualified by both basis and functional:

- `metadata.json`: calculation settings and SCF result.
- `transitions.csv`: excitation energies, oscillator strengths, and transition
  dipole components.
- `spectrum.csv`: raw and peak-normalized broadened spectrum.
- `absorption_spectrum.png`: curve and discrete transition sticks.

The default geometry is independently hard-coded in the script using the exact
Angstrom coordinates of the `H2O_sto3g_8_6` calculation:

```text
O   0.0000   0.0000   0.0000
H   0.2774   0.8929   0.2544
H   0.6068  -0.2383  -0.7169
```

No KPNQS modules or molecular files are loaded by the standalone calculation.

The NH3 comparison across PBE0, B3LYP, and CAM-B3LYP is summarized in
`NH3_COMPARISON.md`.

Run the matched 8-electron/7-orbital PySCF CASCI/FCI benchmark with:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  pyscf_standard/fci_absorption.py
```

Its normalized spectrum and transition table are written to
`results/NH3_sto3g_fci_8_7/`. The default 0.32 eV FWHM corresponds to the
0.136 eV Gaussian sigma used by the local `FCI_AS` calculation.
