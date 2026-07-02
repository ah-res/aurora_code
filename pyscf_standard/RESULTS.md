# H2O/STO-3G PBE0 TDDFT result

Using the exact geometry of the `H2O_sto3g_8_6` calculation, the standalone
PySCF 2.13.1 calculation converged to an RKS/PBE0 energy of
`-75.248329113948` Hartree. Full TDDFT returned ten positive excitation roots.

The transitions inside the plotted 0–50 eV window are:

| State | Energy (eV) | Oscillator strength |
|---:|---:|---:|
| 1 | 11.565562 | 0.002265 |
| 2 | 13.773780 | 0.000000 |
| 3 | 14.674676 | 0.066281 |
| 4 | 17.769852 | 0.054463 |
| 5 | 21.476495 | 0.958774 |
| 6 | 26.788454 | 0.443225 |
| 7 | 36.882598 | 0.133996 |
| 8 | 37.043170 | 0.054282 |

States 9 and 10 are oxygen-core excitations near 520–522 eV and are outside
the plotted window. The continuous spectrum uses unit-area Gaussian lines with
a 0.32 eV FWHM and is peak-normalized only after all oscillator-strength-weighted
lines are summed.

Generated numerical data and the plot are under
`results/H2O_sto3g_pbe0/`. Change the functional with `--xc`; each functional
is saved in its own output directory.
