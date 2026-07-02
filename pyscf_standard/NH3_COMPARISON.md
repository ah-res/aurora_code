# Independent NH3 TDDFT comparison

## Conclusion

The independent TDDFT calculations support the corrected local KPM/FCI band
structure, not the split-peak structure produced by the publication recurrence.
TDDFT is approximate and does not establish the exact peak energies, but the
conclusion is strengthened by the local KPM spectrum already matching direct
FCI diagonalization.

All calculations use the exact NH3 dataset geometry, STO-3G, full linear-response
TDDFT, and all 15 positive single-excitation roots.

## Principal bands

| Band | Local FCI/KPM (eV) | PBE0 (eV) | B3LYP (eV) | CAM-B3LYP (eV) |
|---:|---:|---:|---:|---:|
| 1 | 15.77–15.81 | 14.930/14.931 | 14.708/14.708 | 14.842/14.843 |
| 2 | 21.72–21.73 | 20.512/20.513 | 20.166/20.167 | 20.394/20.394 |
| 3 | 24.67–24.69 | 23.694/23.694 | 23.339/23.339 | 23.455/23.456 |
| 4 | 28.13–28.19 | 26.524 | 26.110 | 26.421 |

The pairs separated by less than 0.001 eV are symmetry-degenerate TDDFT roots,
not distinct spectral bands. With the chosen broadening, each pair produces one
peak. Functional choice shifts the bands by several tenths of an eV but does not
create replicas separated by approximately 0.6–0.7 eV.

## Relation to the publication discrepancy

The historical recurrence creates split replicas near approximately
15.42/16.02, 21.34/22.03, 24.30/24.99, and 27.74/28.43 eV, together with a
near-zero artifact. The independent TDDFT calculations instead produce one
physical band in each corresponding energy region. This agrees qualitatively
with the corrected recurrence and direct FCI spectrum.

TDDFT systematically places the first four bands below FCI in this small basis,
so it should not be used as an exact numerical reference. The decisive checks
remain:

1. Corrected KPM agrees with direct FCI for the same Hamiltonian.
2. Reintroducing the historical faulty recurrence generates the publication-like
   splitting.
3. Three independent XC functionals do not reproduce that splitting.

Generated outputs are under:

- `results/NH3_sto3g_pbe0/`
- `results/NH3_sto3g_b3lyp/`
- `results/NH3_sto3g_camb3lyp/`
