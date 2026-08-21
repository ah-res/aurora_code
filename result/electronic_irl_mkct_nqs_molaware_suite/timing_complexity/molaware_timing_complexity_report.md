# Molecule-Aware MKCT-NQS-IRL Timing Complexity

This report is derived only from saved JSON files under `result/electronic_irl_mkct_nqs_molaware_suite`. It does not rerun molecular generation, NQS training, KPM, or IRL workflows.

## Complexity Model

- Effective state dimension is the sampled-sector `sector_dimension` (`D`).
- Selected cutoff `N_cutoff` is treated as the moment/Krylov depth (`N`).
- A fixed-cutoff spectrum is approximately `O(n_dir * N * matvec(D))`; for these sampled-sector runs the observed candidate timings are close to `O(ND)` except for the largest C10H8 case.
- The adaptive scan evaluates cutoffs `10, 30, 50, ... N`, so its expected scan work is `O(D * sum_i N_i) ~= O(D * N^2 / step)`.

## Timing Table

| Molecule | e/o | D | n_samps_max | unique cap | N | candidates | selected s | scan s | overhead | cutoff exponent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| N2 | 10/8 | 3136 | 50000 | 3136 | 210 | 11 | 0.214 | 1.28 | 6.01 | 0.93 |
| H2O | 8/6 | 225 | 50000 | 225 | 130 | 7 | 0.131 | 0.494 | 3.77 | 1 |
| H2S | 8/6 | 225 | 50000 | 225 | 150 | 8 | 0.149 | 0.644 | 4.32 | 1 |
| NH3 | 8/7 | 1225 | 50000 | 1225 | 210 | 11 | 0.213 | 1.27 | 5.95 | 0.95 |
| C6H6 | 6/6 | 400 | 50000 | 400 | 70 | 4 | 0.0734 | 0.166 | 2.27 | 1 |
| C10H8 | 10/10 | 63504 | 50000 | 5000 | 690 | 35 | 3.93 | 54.8 | 14 | 1.5 |
| C14H10 | 14/14 | 11778624 | 50000 | 5000 | NA | NA | NA | NA | NA | NA |

Omitted from this analysis:

- `H2_1`: Excluded from the fixed-70 active-space scaling because it has no N_cutoff=70 candidate.
- `H2_2`: Excluded because the current singlet-state definitions are poorly defined.
- `H2_3`: Excluded because the current singlet-state definitions are poorly defined.
- `C2`: Excluded because the current singlet-state definitions are poorly defined.
- `O2`: Excluded because the current singlet-state definitions are poorly defined.

`C14H10` has sampling metadata but no timing info JSON.

## Fixed N=70 Active-Space Scaling

This table compares the recorded candidate time at the same cutoff `N_cutoff=70` against the sampled active-space sector dimension `D`.

| Molecule | e/o | D | N_cutoff | candidate time s | candidate error |
|---|---:|---:|---:|---:|---:|
| N2 | 10/8 | 3136 | 70 | 0.0764 | 0.000186 |
| H2O | 8/6 | 225 | 70 | 0.0688 | 0.000157 |
| H2S | 8/6 | 225 | 70 | 0.0689 | 6.23e-05 |
| NH3 | 8/7 | 1225 | 70 | 0.0736 | 0.000425 |
| C6H6 | 6/6 | 400 | 70 | 0.0734 | 1.2e-07 |
| C10H8 | 10/10 | 63504 | 70 | 0.151 | 0.00339 |

Fixed-cutoff fit: candidate time scales as `D^0.13` over 6 retained points.

## Readout

- The largest adaptive overhead is C10H8: 54.8 s scan / 3.93 s selected = 14x.
- The slowest timed scan is C10H8 at 54.8 s over 35 candidates.
- Per-molecule cutoff exponents use N_cutoff >= 70 when at least three points are available; otherwise all positive candidate timings are used and noted in the CSV.

## Optimization Suggestions

- Reduce adaptive scan overhead with coarse-to-fine cutoff selection or early stopping after repeated small spectral changes.
- Cache or bypass expensive per-candidate spectrum reconstruction when a cheaper convergence proxy is sufficient.
- Add future phase timers for loading, recurrence/Jacobi work, spectrum reconstruction, normalization, GPU transfer/cache clearing, and saving.
- Predict initial cutoff by molecule family or `D`; the retained small and medium systems converge by 70-210 moments, while C10H8 requires a much higher cutoff.
- Investigate C10H8 specifically because its fixed selected run is much shorter than its full adaptive scan and its candidate scaling is superlinear.
