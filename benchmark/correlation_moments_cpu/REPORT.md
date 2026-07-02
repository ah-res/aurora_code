# NumPy versus Torch CPU correlation moments

## Result

For the current frozen-core H2O/STO-3G workload, the NumPy/SciPy backend is
approximately **4.40 times faster** than the Torch sparse CPU backend.

| Backend | Mean (s) | Median (s) | Minimum (s) | Maximum (s) | Population std. (s) |
|---|---:|---:|---:|---:|---:|
| NumPy/SciPy (`cpu`) | 1.223426 | 1.222305 | 1.220804 | 1.226546 | 0.002202 |
| Torch sparse CPU (`torch_cpu`) | 5.387966 | 5.378908 | 5.369417 | 5.430563 | 0.022353 |

Raw NumPy timings were 1.220804, 1.222305, 1.221977, 1.225497, and
1.226546 seconds. Raw Torch CPU timings were 5.371945, 5.369417, 5.388998,
5.378908, and 5.430563 seconds.

## Method

- Dataset: `H2O_sto3g_8_6`
- Fixed-spin Hilbert-space dimension: 225
- Hamiltonian nonzero entries: 8,093
- Chebyshev moments: 30,000
- Dipole directions: three, propagated as one dense block
- Torch CPU threads: four
- Five measured calls per backend after one 20-moment warm-up
- File loading and the ground-state eigensolver were outside the timed region
- Backend conversion was included because it occurs inside `correlation_moments`

The final NumPy and Torch moment arrays agreed with
`rtol=1e-10, atol=1e-10`. The fifth Torch timing and an additional NumPy call
were collected in a follow-up process after the original terminal session
returned only four Torch samples; the follow-up outputs also passed the same
numerical comparison.

## Reproduction

From the repository root:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  benchmark/correlation_moments_cpu/benchmark.py
```

To retain machine-readable results:

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  benchmark/correlation_moments_cpu/benchmark.py \
  --output benchmark/correlation_moments_cpu/results.json
```

This result is specific to the small 225-state problem. Torch CPU may scale
differently for larger sparse matrices, so larger active spaces should be
benchmarked independently rather than extrapolated from this measurement.
