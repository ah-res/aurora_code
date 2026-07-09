# Analytical FCI Matrix Test

This note documents the self-defined matrix test in
`py_scripts/compare_toy_fci_spectrum.py`.  The purpose is to isolate the FCI
diagonalization and transition-dipole calculation from all molecular chemistry
details.

## Goal

The reference code and the current package should give the same FCI absorption
spectrum if they are given the same Hamiltonian matrix and the same dipole
matrices.  This test checks that statement on a toy system that can be solved
analytically.

It also checks a deliberately inconsistent case where the Hamiltonian is rotated
to one basis but the dipoles are left in another basis.  That mimics the kind of
Hamiltonian/dipole basis mismatch that can happen when molecular data are mixed
between packages or orbital conventions.

## Toy Hamiltonian

The exact Hamiltonian is diagonal:

```text
H = diag(0, 1, 2)
```

So the exact eigenstates are:

```text
|0>, |1>, |2>
```

and the exact excitation energies from the ground state are:

```text
omega_10 = E1 - E0 = 1 Hartree
omega_20 = E2 - E0 = 2 Hartree
```

## Toy Dipoles

Three dipole components are defined.  The X dipole couples only the ground state
to state 1:

```text
X =
[[0, 2, 0],
 [2, 0, 0],
 [0, 0, 0]]
```

The Y dipole couples only the ground state to state 2:

```text
Y =
[[0, 0, 0.5],
 [0, 0, 0  ],
 [0.5, 0, 0]]
```

The Z dipole is zero:

```text
Z = 0
```

Therefore the analytic transition weights are:

```text
|<1|X|0>|^2 = |2|^2   = 4
|<2|Y|0>|^2 = |0.5|^2 = 0.25
```

All other transition dipole weights are zero.

## Step-by-Step Calculation

1. Diagonalize the Hamiltonian:

   ```text
   H |n> = E_n |n>
   ```

   For the diagonal toy Hamiltonian, this gives exactly:

   ```text
   E = [0, 1, 2]
   ```

2. Identify the ground state:

   ```text
   |0> = eigenvector with minimum E_n
   ```

3. Apply each dipole operator to the ground state:

   ```text
   X|0>, Y|0>, Z|0>
   ```

4. Project each dipole-transformed ground state onto every excited eigenstate:

   ```text
   <n|X|0>, <n|Y|0>, <n|Z|0>
   ```

5. Square the absolute values to get transition weights:

   ```text
   w_nx = |<n|X|0>|^2
   w_ny = |<n|Y|0>|^2
   w_nz = |<n|Z|0>|^2
   ```

6. Place broadened peaks at the excitation energies:

   ```text
   E_n - E_0
   ```

   The script uses a Gaussian delta approximation:

   ```text
   delta_sigma(x) = exp[-x^2 / (2 sigma^2)] / sqrt(2 pi sigma^2)
   ```

7. Sum the directional spectra:

   ```text
   I(omega) = I_x(omega) + I_y(omega) + I_z(omega)
   ```

## Current-Style Formula

The current package uses a vectorized calculation equivalent to:

```text
weights[n, a] = |<n|D_a|0>|^2
```

for dipole directions `a = X, Y, Z`, then evaluates all broadened peaks at once.

## Reference-Style Formula

The reference code uses an explicit loop over states:

```text
I_a(omega) = 2 pi sum_n |<n|D_a|0>|^2
             delta_sigma(E_n - E_0 - omega)
```

The test implements this loop separately and compares it against the current
vectorized formula.

## Basis-Rotation Test

A rotation matrix `Q` is applied to the Hamiltonian and dipoles:

```text
H' = Q H Q^T
D'_a = Q D_a Q^T
```

This is only a basis change.  If the Hamiltonian and dipoles are transformed
consistently, the spectrum must be unchanged.

The script also tests a wrong case:

```text
H' = Q H Q^T
D_a = unchanged
```

This is intentionally inconsistent.  It mimics using a Hamiltonian in one basis
and dipoles in another basis.

## Results

The script writes:

```text
result/toy_fci_matrix_check.csv
result/toy_fci_matrix_check.png
```

The CSV transition weights are:

```text
case,state,excitation_energy_hartree,weight_x,weight_y,weight_z,weight_total
exact_basis,1,1.0,4.0,0.0,0.0,4.0
exact_basis,2,2.0,0.0,0.25,0.0,0.25
rotated_consistent,1,1.0,4.0,0.0,0.0,4.0
rotated_consistent,2,2.0,0.0,0.25,0.0,0.25
rotated_wrong_dipole_basis,1,1.0,2.1813432489286186,0.0,0.0,2.1813432489286186
rotated_wrong_dipole_basis,2,2.0,0.0,0.21730856984119845,0.0,0.21730856984119845
```

The printed comparison was:

```text
current-vs-reference max abs diff: 1.976e-323
consistent basis-change max abs diff: 0.000e+00
inconsistent dipole-basis max abs diff: 1.139e+02
```

The first number is numerical underflow-level roundoff, so the current
vectorized formula and the reference loop formula agree.

## Conclusion

This toy test shows that the current FCI spectrum formula and the reference FCI
spectrum formula are equivalent when given the same Hamiltonian and dipoles.

It also shows that a consistent basis rotation does not change the spectrum, as
expected analytically.

The intentionally inconsistent case changes the transition weights and the
broadened spectrum strongly.  Therefore, if the molecular FCI spectra differ
between implementations, the likely issue is not diagonalization itself.  The
more likely issue is an inconsistent Hamiltonian/dipole basis, active-space
definition, orbital source, or dipole integral convention.
