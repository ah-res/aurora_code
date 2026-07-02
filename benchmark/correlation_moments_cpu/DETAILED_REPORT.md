# Detailed CPU backend phase benchmark

## Conclusion

Torch's pre-calculation work is slower, but it is not the primary reason for
the total runtime difference. For this H2O workload:

- NumPy pre-calculation: **0.348 ms**
- Torch CPU pre-calculation: **1.328 ms**
- NumPy recurrence: **1.214 s**
- Torch CPU recurrence: **6.288 s**

Torch spends approximately 0.98 ms more on preparation, while it spends about
5.07 seconds more in the repeated Chebyshev loop. The main bottleneck is
therefore the overhead of 14,999 small `torch.sparse.mm` calls, not sparse
conversion or state initialization.

## Mean phase timings

| Phase | NumPy/SciPy (s) | Torch CPU (s) | Torch/NumPy |
|---|---:|---:|---:|
| Input conversion and normalization | 0.000055 | 0.000129 | 2.37x |
| Hamiltonian setup | 0.000000 | 0.000128 | n/a |
| Dipole setup and application | 0.000103 | 0.000552 | 5.34x |
| Dipole centering | 0.000040 | 0.000062 | 1.57x |
| First Hamiltonian application | 0.000056 | 0.000339 | 6.07x |
| Moment allocation and initialization | 0.000089 | 0.000111 | 1.24x |
| **Total pre-calculation** | **0.000348** | **0.001328** | **3.81x** |
| **Chebyshev recurrence** | **1.213953** | **6.287606** | **5.18x** |
| Result conversion to NumPy | 0.000000 | 0.000024 | n/a |
| **Total** | **1.214304** | **6.288961** | **5.18x** |

Pre-calculation includes all work through initialization of moments zero and
one. The recurrence measurement contains the remaining 14,999 loop iterations.

## Method and limitations

- Dataset: `H2O_sto3g_8_6`
- Hilbert-space dimension: 225
- Hamiltonian nonzero entries: 8,093
- Moment count: 30,000
- Torch CPU threads: four
- Two complete measured repetitions after a short warm-up
- Garbage collection was performed before each measured call
- File loading, ground-state diagonalization, and Hamiltonian scaling were
  excluded because they are shared by both backends
- NumPy and Torch results agreed with `rtol=1e-10, atol=1e-10`

The detailed run used two repetitions because the execution environment stops
long-running commands at approximately 30 seconds. The separate end-to-end
benchmark in `REPORT.md` contains five repetitions per backend and reports a
4.40x overall difference. Instrumentation and run-to-run CPU conditions changed
the detailed ratio, but both measurements identify Torch CPU as substantially
slower for this small sparse problem.

## Reproduction

```bash
/home/ah494165/miniforge3/envs/KPNQS/bin/python \
  benchmark/correlation_moments_cpu/detailed_benchmark.py \
  --repeats 5 \
  --output benchmark/correlation_moments_cpu/detailed_results.json
```

The phase-level raw samples from this run are stored in
`detailed_results.json`.
