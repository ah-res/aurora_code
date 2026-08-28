# Repository guidance for coding agents

## Project overview

KPNQS is a research Python codebase for molecular electronic-structure calculations,
neural quantum states, and Kernel Polynomial Method (KPM) absorption spectra. The
main package is `aurora_mkct`; `tutorials.ipynb` demonstrates the end-to-end workflow.

## Repository layout

- `aurora_mkct/chem/`: molecule generation and electronic-structure utilities.
- `aurora_mkct/kpm/`: KPM implementations and absorption-spectrum helpers.
- `aurora_mkct/nqs/`: neural quantum-state training and moment-generation entry points.
- `aurora_mkct/ops/`, `aurora_mkct/transforms/`: operator representations and mappings.
- `aurora_mkct/src_cpp/`: Cython extensions used by NQS routines.
- `molecules/`: molecular inputs and generated Hamiltonian/dipole data.
- `data/`: training checkpoints, logs, and generated plots.
- `tutorials.ipynb`: primary executable tutorial.
- `mac_env.yml`: conda environment specification.

## Environment

Use the `KPNQS` conda environment. In this workspace its interpreter is:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python
```

Do not rely on the system `python`. If conda is on `PATH`, the equivalent setup is:

```bash
conda env create -f mac_env.yml
conda activate KPNQS
```

Build or rebuild the Cython extensions from the repository root with:

```bash
python aurora_mkct/src_cpp/setup.py build_ext --inplace --force
```

On Linux, the build expects a compiler with OpenMP support.

## Running workflows

The primary command-line entry points are:

```bash
python -u -m aurora_mkct.nqs.run
python -u -m aurora_mkct.nqs.run_moments
```

Consult `tutorials.ipynb` for the required molecule, output, architecture, and
training arguments. Run commands from the repository root because several modules
use paths relative to the current directory.

## Validation

There is currently no formal automated test suite. For Python changes, always run:

```bash
python -m compileall -q aurora_mkct
git diff --check
```

Add focused numerical checks for changed scientific routines. Compare optimized
implementations against the existing/reference calculation on small matrices and
low moment counts using `numpy.testing.assert_allclose`. Test complex-valued inputs
where relevant.

For notebook edits, also verify that the file remains valid JSON:

```bash
python -c "import json; json.load(open('tutorials.ipynb'))"
```

Avoid using a full H2O calculation as a routine smoke test. Lanczos, FCI, NQS
training, and high-resolution KPM calculations can take minutes or substantially
longer. Use reduced synthetic cases first and clearly state when a full calculation
was not run. Report the test result briefly, including some numerical data.

## Scientific and API constraints

- Before interpreting saved result artifacts, timing histories, generated plots,
  or provenance-sensitive data, read `data_info.md` and apply its artifact
  provenance notes.
- Preserve complex dtypes and conjugation conventions in quantum-state operations.
- SciPy eigensolvers return arrays even when `k=1`; normalize scalar API results at
  the boundary when callers expect a single energy.
- KPM recurrence and spectrum reconstruction are sensitive to Hamiltonian scaling,
  moment count, kernel normalization, and energy-grid choice. Validate numerical
  equivalence before changing any of these.
- `KPM_AS` intentionally selects `N_moments` and `N_division` internally. Do not
  alter that public behavior without an explicit request.
- Keep public exports synchronized between `aurora_mkct/kpm/__init__.py` and
  `aurora_mkct/__init__.py` when adding or removing public KPM functions.
- Maintain compatibility with the tutorial unless the task explicitly changes its
  workflow.

## Editing discipline

This research workspace commonly contains modified binary molecular files,
checkpoints, notebook outputs, compiled extensions, caches, and generated figures.
Treat all pre-existing changes as user-owned.

- Inspect `git status` before editing.
- Do not delete, overwrite, clean, or revert unrelated generated files.
- Do not commit `__pycache__`, build output, checkpoints, or generated molecular
  results unless explicitly requested.
- Keep changes focused; avoid broad formatting or notebook-output rewrites.
- Do not regenerate molecule or training data merely to validate a source change.
- When saving spectra during tests, use `SAVE=False` or temporary paths.
- Do NOT change existing algorithm unless explicitly told to do so
- Add comment alongside the code in a precise manner

Follow the existing code style in the touched module. Prefer small, reviewable
changes and document non-obvious numerical assumptions near the implementation.

## Current work handoff (2026-07-02)

The workspace contains an active reproduction/debugging effort. Preserve the
following behavior unless the user explicitly requests a change.

### Artifact naming and cache reuse

- Persisted calculations use a sanitized basis and active-space identity, e.g.
  `NH3_sto3g_8_7`; punctuation is removed from basis tags (`def2-tzvp` becomes
  `def2tzvp`). Helpers live in `aurora_mkct/filenames.py`.
- `generate_mol_data()` returns this qualified dataset name and has
  `use_cache=True` by default. A cache is reused only when its required files,
  HDF5 container, basis, and actual finite results for every requested method
  (SCF/MP2/CISD/CCSD/CCSD(T)/FCI) are present. Otherwise generation resumes.
- NQS checkpoints, wavefunctions, training plots, exported source, and summaries
  include the basis and active-space suffix. `load_molecule()` reloads and prints
  CCSD(T) from `*_active_space.json`.
- `tutorials.ipynb` follows the qualified `data_name` returned by generation.

### Current spectrum behavior

- Keep the public signature
  `KPM_AS(mol_name, XLIM=50, PLOT=False, SAVE=True)`. It chooses moment/grid
  counts internally and applies no optional Gaussian broadening.
- The KPM recurrence centers each dipole by subtracting its ground-state
  expectation, removing the elastic zero-energy contribution.
- `KPM_AS` preserves relative X/Y/Z oscillator strengths and sums nonnegative
  directional spectra before one final normalization. Do not restore separate
  per-direction normalization: it amplified weak symmetry-forbidden noise into
  a false low-energy water peak.
- Summing `abs()` instead was tested for NH3 and was numerically identical because
  all 134,400 Jackson-spectrum samples were nonnegative.

### Current plotting defaults

- Use Python/matplotlib for manuscript-style spectra unless the user explicitly
  asks for another backend. For molecular stack spectra, preserve the previous
  PRX-serif spectrum width of about 8.89 cm unless the user explicitly requests
  a different width.
- Use compact serif typography for manuscript stack plots: `font.family="serif"`,
  `font.serif=["Times New Roman", "Times", "DejaVu Serif", "serif"]`, and
  `mathtext.fontset="dejavuserif"`. Keep labels, ticks, legends, and `N_e`
  annotations restrained enough for single-column figures.
- Typeset chemical formulas with proper subscripts in figure titles, labels,
  annotations, and legends, for example `NH₃`, `H₂O`, and `(H₂)ₙ`; do not leave
  stoichiometric indices as plain baseline numerals in display text.
- For final-production molecular stack plots, use old final-production data for
  all non-H2-chain molecules. Use adaptive data only for `H2_1`, `H2_2`, `H2_3`,
  etc., because old H2-chain data is not available.
- When comparing electronic IRL MKCT-NQS against previous references, take FCI
  curves from `result/final_production_suite_tight_electroniconly`, preferring
  old FCI runs when present. Keep FCI optional when generating new molecule-aware
  IRL spectra.
- Unless the user explicitly requests them, exclude `C2` and `O2` from manuscript
  stack plots because the current singlet-state definitions were flagged as
  poorly defined.
- Unless explicitly requested, do not plot bare `MKCT` curves in the molecular
  stack. Show only `FCI`, `MKCT-NQS`, and `MKCT-NQS-IRL` curves.
- Do not annotate `N_rec` or `e_g` in stack plots. Annotate only total electron
  count as `N_e`. Format H2-chain labels as `(H2)_n` in matplotlib math text.
- For IRL rows, draw FCI above the green `MKCT-NQS-IRL` curve so the FCI
  reference remains visible; keep the IRL line slightly thicker and partially
  transparent so it is still visible under the FCI overlay.
- Keep FCI visually present but not dominant: use a dark gray dashed line with
  moderate linewidth and alpha rather than a heavy black curve. Use accessible
  method colors: green for `MKCT-NQS-IRL`, orange for `MKCT-NQS`, and gray/black
  dashed for `FCI`.
- When both the final-production molecular stack and the molecule-aware IRL
  comparison are needed in the same deliverable, merge them into one figure with
  separate matplotlib subplots labeled `a` and `b` instead of exporting two
  standalone stack plots.
- The default molecule-aware electronic IRL suite order is `H2_1`, `H2_2`,
  `H2_3`, `N2`, `H2O`, `H2S`, `NH3`, `C6H6`, `C10H8`, `C14H10`.

### Publication-code diagnosis

Algorithmic issue status:

- **FIXED in this repository:** the absorption recurrence initializes
  `a0 = dipole @ psi` and uses the required `a1 = H_tilde @ a0` in
  `aurora_mkct/kpm/kpmpy.py`. The publication reference at
  <https://github.com/Weitheskmt/KPNQS> instead uses the incorrect
  `a1 = H_tilde @ psi` in `aurora_mkct/nqs/_base_moments.py`; `psi` is not
  dipole-transformed elsewhere.
- **FIXED in this repository:** the dipole-excited state is centered before the
  recurrence, removing the elastic ground-state contribution that otherwise
  appears as a false near-zero peak.
- **FIXED in this repository:** X/Y/Z spectra retain their relative oscillator
  strengths and are summed before a single normalization. Separate directional
  normalization amplified symmetry-forbidden numerical noise.
- **FIXED in the current generation path:** Hamiltonian and MO-basis dipole
  integrals come from the same Psi4 wavefunction. The publication workflow mixed
  PySCF dipoles with Psi4 Hamiltonian orbitals and also used an erroneous
  coordinate conversion.
- **NOT FIXED upstream:** the historical publication repository still contains
  the faulty recurrence and mixed-backend molecular workflow. The local
  `diagnostics/publication_recurrence/` copy intentionally preserves that behavior
  only for isolated reproduction; do not use it as production code.
- **NOT FULLY RESOLVED:** the precise provenance of every peak in the published
  NH3 figure cannot be established from the figure alone. The confirmed recurrence
  and dipole-generation faults make it unsuitable as a numerical reference.

- Reproducing that faulty recurrence creates a strong near-zero artifact and
  split replicas around the physical NH3 peaks (approximately 15.42/16.02,
  21.34/22.03, 24.30/24.99, and 27.74/28.43 eV).
- Full NH3 (10 electrons/8 orbitals) and frozen-core NH3 (8/7) were compared.
  Their normalized spectra differ by at most about 0.0044, so frozen core does
  not explain the publication figure discrepancy.
- The isolated historical diagnostic, instructions, and generated spectra are in
  `diagnostics/publication_recurrence/`. The entire `diagnostics/` tree is ignored
  via `.gitignore`; it intentionally does not modify production data.

### Workspace state and validation

- The user ran cache cleanup, leaving many tracked generated/build files marked
  deleted and new NH3 calculation outputs present. Treat all these deletions and
  generated files as user-owned; do not restore or remove them without a request.
- Focused checks completed: Python source parsing, notebook JSON validation,
  `git diff --check`, cache-compatibility tests, dipole-centering invariance, and
  NH3 KPM/FCI numerical comparisons. Full expensive workflows should still be
  rerun only when explicitly needed.
