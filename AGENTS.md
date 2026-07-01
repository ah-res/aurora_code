# Repository guidance for coding agents

## Project overview

KPNQS is a research Python codebase for molecular electronic-structure calculations,
neural quantum states, and Kernel Polynomial Method (KPM) absorption spectra. The
main package is `snqs_kpm`; `tutorials.ipynb` demonstrates the end-to-end workflow.

## Repository layout

- `snqs_kpm/chem/`: molecule generation and electronic-structure utilities.
- `snqs_kpm/kpm/`: KPM implementations and absorption-spectrum helpers.
- `snqs_kpm/nqs/`: neural quantum-state training and moment-generation entry points.
- `snqs_kpm/ops/`, `snqs_kpm/transforms/`: operator representations and mappings.
- `snqs_kpm/src_cpp/`: Cython extensions used by NQS routines.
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
python snqs_kpm/src_cpp/setup.py build_ext --inplace --force
```

On Linux, the build expects a compiler with OpenMP support.

## Running workflows

The primary command-line entry points are:

```bash
python -u -m snqs_kpm.nqs.run
python -u -m snqs_kpm.nqs.run_moments
```

Consult `tutorials.ipynb` for the required molecule, output, architecture, and
training arguments. Run commands from the repository root because several modules
use paths relative to the current directory.

## Validation

There is currently no formal automated test suite. For Python changes, always run:

```bash
python -m compileall -q snqs_kpm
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

- Preserve complex dtypes and conjugation conventions in quantum-state operations.
- SciPy eigensolvers return arrays even when `k=1`; normalize scalar API results at
  the boundary when callers expect a single energy.
- KPM recurrence and spectrum reconstruction are sensitive to Hamiltonian scaling,
  moment count, kernel normalization, and energy-grid choice. Validate numerical
  equivalence before changing any of these.
- `KPM_AS` intentionally selects `N_moments` and `N_division` internally. Do not
  alter that public behavior without an explicit request.
- Keep public exports synchronized between `snqs_kpm/kpm/__init__.py` and
  `snqs_kpm/__init__.py` when adding or removing public KPM functions.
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
