# DFT results: Si diffusion in fcc Al with PBE and PBEsol

Quantum ESPRESSO 7.3.1, SSSP 1.3.0 efficiency pseudopotentials, 30 / 240 Ry, cold smearing 0.02 Ry, cubic cell with 108 sites. Atoms are relaxed on
a 4x4x4 k-point mesh; final energies use 8x8x8 at these geometries. The numbers are in the `summary.json` and `diffusion.json` files next to this text;
published values are collected in `../LITERATURE.md`. The raw inputs and outputs are in the data archive (`../DATA.md`).

## Energies and diffusion parameters (`2026-12-16/step3/`)

| Quantity | PBE | PBEsol | Phase-field model tables |
|---|---|---|---|
| Lattice constant of Al (A) | 4.039 | 4.014 | |
| E_f vacancy (eV) | 0.651 | 0.756 | |
| E_b Si-vacancy, first shell (eV), negative = attraction | -0.055 | -0.051 | |
| w0, Al jump in pure Al (eV) | 0.600 | 0.629 | |
| w1, Al jump around the pair (eV) | 0.526 | 0.548 | |
| w2, Si-vacancy exchange (eV) | 0.519 | 0.561 | |
| w3 to shell 2 / 3 / 4 (eV) | 0.663 / 0.617 / 0.623 | 0.692 / 0.644 / 0.652 | |
| w4 from shell 2 / 3 / 4 (eV) | 0.604 / 0.565 / 0.556 | 0.637 / 0.595 / 0.588 | |
| Q, Al self-diffusion (kJ/mol) | 120.8 | 133.6 | |
| **Q, Si (kJ/mol)** | **109.2** | **122.7** | 118.18 |
| D0, Si (m^2/s) | 1.20e-6 | 1.13e-6 | 2.717e-5 |

D0 and Q are fitted between 500 and 900 K (five-frequency model). D0 is not a first-principles result: the attempt frequency is assumed
(10 THz) and all entropies are zero. With 16 THz and a vacancy formation entropy of 1.2 k_B from the literature, D0 is 5.3 times larger and Q is unchanged.

Ratio of the diffusivity of the model tables to this work:

| T (K) | PBE | PBEsol | PBE, literature prefactors | PBEsol, literature prefactors |
|---|---|---|---|---|
| 500 | 2.6 | 72 | 0.49 | 13 |
| 700 | 4.9 | 52 | 0.91 | 9.9 |
| 900 | 6.8 | 44 | 1.29 | 8.3 |

- The functional changes Q by 13.5 kJ/mol and the Si diffusivity by a factor of 27 at 500 K, 11 at 700 K and 6.4 at 900 K. This is
  far above the errors from mesh, cutoff and cell size.
- PBE is closer to the measured vacancy formation energy (0.67 +/- 0.03 eV, as cited in the DFT papers). The measured activation energies for Si
  (117.6 to 136 kJ/mol, as cited) include the PBEsol value and not the PBE value. No functional is preferred.
- The agreement of PBE with the model tables within about 30 % between 700 and 900 K (literature prefactors) is partly a compensation of a lower Q and
  a lower D0. It is not a validation.

## Convergence

**Supercell and cutoff** (`2026-12-12/runs/02_point_defects/`, 4x4x4 mesh for 108 sites, 3x3x3 for 256 sites):

| Functional | Sites | Cutoff (Ry) | E_f vacancy (eV) | Solution energy of Si (eV) | E_b Si-vacancy (eV) |
|---|---|---|---|---|---|
| PBE | 108 | 30 | 0.659 | 0.396 | -0.043 |
| PBE | 256 | 30 | 0.665 | 0.396 | -0.041 |
| PBE | 108 | 40 | 0.659 | 0.395 | -0.043 |
| PBEsol | 108 | 30 | 0.772 | 0.275 | -0.039 |
| PBEsol | 256 | 30 | 0.779 | 0.275 | -0.037 |
| PBEsol | 108 | 40 | 0.772 | 0.274 | -0.039 |

The cell size changes the energies by less than 7 meV, the cutoff by less than 1 meV. The solution energy refers to diamond Si.

**k-points** (`2026-12-14/`, PBE, 108 sites):

| Energies on / geometry from | E_f vacancy (eV) | Solution energy of Si (eV) | E_b Si-vacancy (eV) |
|---|---|---|---|
| 4x4x4 / 4x4x4 | 0.6593 | 0.3961 | -0.0432 |
| 6x6x6 / 6x6x6 | 0.6377 | 0.4269 | -0.0544 |
| 6x6x6 / 4x4x4 | 0.6383 | 0.4271 | -0.0544 |
| 8x8x8 / 6x6x6 | 0.6509 | 0.4215 | -0.0545 |

The 4x4x4 energies are not converged, but the 4x4x4 geometries are good enough (at most 0.6 meV). Final energies therefore use 8x8x8. On 8x8x8,
10x10x10 and 12x12x12 the vacancy formation energy varies by 2.4 meV for each functional.

## Checks

- All calculations ended normally, and all relaxations and nudged-elastic-band runs converged.
- The three symmetric saddle points (w0, w1, w2) were displaced along the jump; the force then points away from the saddle.
- Detailed balance (the barrier of w4 minus that of w3 equals E_b) holds within 13 meV for every shell and both functionals.
- All energies and barriers were recomputed from the raw outputs and agree with the summaries. `paper/check_numbers.py` recomputes the values of the preprint.
