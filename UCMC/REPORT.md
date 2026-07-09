# UCMC Reproduction Attempt

This folder contains an isolated attempt to reproduce results from
`literature/UCMC.pdf` without touching the existing KPNQS source code.

## Scope

I focused on the static density reconstruction in Fig. 2.  The manuscript also
contains a moment-closure dynamics example in Fig. 3, but the first pass here is
limited to the static three-Gaussian benchmark because it is fully specified in
the text apart from a few numerical implementation choices.

Files:

- `reproduce_static.py`: self-contained reproduction script.
- `static_density_reconstruction.png`: plotted exact and attempted UCMC
  reconstructions for 20 and 40 known raw moments.
- `static_density_metrics.csv`: numerical summary of the static reconstruction.
- `UCMC_manuscript.txt`: text extracted from the PDF for local inspection.

## What Was Implemented

The script implements the manuscript's three-Gaussian target density:

| weight | mean | sigma |
| ---: | ---: | ---: |
| 0.3 | -4.8 | 0.35 |
| 0.2 | 2.5 | 0.45 |
| 0.5 | 0.0 | 0.25 |

The reproduction path is:

1. Compute exact raw moments of the Gaussian mixture.
2. Map raw moments to bounded Chebyshev/unit-circle moments using
   `y = (x - xc) / L`.
3. Continue the mapped moments using a Prony tail fit.
4. Reconstruct a density from the continued Chebyshev moments with Jackson
   damping.
5. Compare the result with the exact Gaussian-mixture density.

The center and scale used here are:

```text
xc = -1.0
L  =  6.0
```

The paper states that a center and scale are chosen, but does not give the
numeric values used for Fig. 2.  These values cover the plotted support and keep
the relevant density mostly inside `|y| < 1`.

## Results

Run command:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python UCMC/reproduce_static.py
```

Observed metrics:

| known raw moments | max known `|q_n|` | L1 error | L2 error | stable Prony roots |
| ---: | ---: | ---: | ---: | ---: |
| 20 | 1.0 | 0.1563075 | 0.1063547 | 6 |
| 40 | 1.0 | 0.0465695 | 0.0310581 | 6 |

The qualitative trend matches the manuscript: the mapped moments remain bounded,
the Prony continuation finds a small set of stable roots, and the reconstruction
improves substantially when increasing from 20 to 40 known raw moments.  The
`N=40` curve recovers all three peak locations clearly.

## What Went Well

- The raw Gaussian-mixture benchmark was reproducible from the values stated in
  the manuscript.
- The unit-circle/Chebyshev mapping behaved as advertised: the known mapped
  moments stayed bounded with `max |q_n| = 1`.
- The Prony tail found six stable roots, matching the manuscript's description
  that the three-peak example is represented by six dominant mapped roots.
- Increasing the known moment count from 20 to 40 reduced the reconstruction
  error by about a factor of three in both L1 and L2 metrics.

## What Did Not Match Or Remains Unresolved

- This is not an exact reproduction of Fig. 2.  The paper does not specify the
  numerical `xc`, `L`, Prony order, density reconstruction formula, quadrature
  grid, or regularization choices used in the plotted curves.
- The manuscript names a Takagi-Prony procedure.  This script uses a standard
  SVD null-vector fit on a Hankel matrix, not a full Autonne-Takagi
  decomposition of the complex-symmetric problem.
- The reconstructed curve is visibly smoothed and slightly biased in peak
  height.  Jackson damping was used for stability, but the manuscript's final
  plotting/reconstruction kernel is not stated.
- I did not implement the MaxEnt and Pade baselines from Fig. 2, so this folder
  compares only exact density versus the UCMC-style attempt.
- I did not reproduce the dynamics benchmark in Fig. 3.  That requires closing
  the time-dependent hierarchy
  `mu_dot_n = D n(n-1) mu_{n-2} + a n mu_n - n mu_{n+2}` and comparing against a
  direct Fokker-Planck solve; those solver and closure details are not included
  in this first static reproduction.

## Validation

Completed checks:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python -m compileall -q UCMC/reproduce_static.py
git diff --check -- UCMC/reproduce_static.py
```

Both checks passed.  No existing project code was modified for this reproduction.
