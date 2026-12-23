# KKS results: which input matters for what

21 Dec 2026. 16 full-size runs (735 x 735 points, 0.5 nm spacing, 73 Si precipitates, 2D), heated from 400 to 700 K at 20 K/min.
Material factors of the article (preprint 2407.11580, Table 2), smooth starting condition, adaptive scheme off.
Figures: `figures/kks_overview`, `figures/kks_ranking`; table: `figures/ranking.csv` (`figure_kks.py`, `losses.py`).

| Case | Runs | Matrix Si half dropped (K) | Interface length per area at 700 K (1/um) | Dissolved, 600 to 700 K | Left at 700 K |
|---|---|---|---|---|---|
| Reference (model tables) | 3 | 513.0 to 513.2 | 9.7 to 10.3 | 11, 12, 16 | 10, 12, 13 |
| PBE | 3 | 513.1 to 513.3 | 11.3 to 11.7 | 6, 11, 13 | 16, 14, 16 |
| PBE, published prefactors | 1 | 513.2 | 9.6 | 11 | 10 |
| PBEsol | 3 | 516.4 to 516.6 | 16.2 to 17.2 | 0, 0, 1 | 24, 25, 27 |
| PBEsol, published prefactors | 1 | 513.8 | 13.3 | 2 | 20 |
| Mobility x3 | 1 | 492.7 | 8.5 | 13 | 8 |
| Mobility x3, PBEsol | 1 | 497.3 | 16.7 | 0 | 23 |
| No excess vacancies | 1 | 531.9 | 10.5 | 9 | 13 |
| Interface energy factor 1.0 | 1 | 512.7 | 11.0 | 15 | 13 |
| Half the time step | 1 | 513.0 | 9.2 | 12 | 9 |

## Reading
1. Precipitation is set by the interface mobility (20 K earlier with a factor 3) and the excess vacancies (19 K later without
   them). The diffusion data shift it by at most 4 K (5 K at the higher mobility).
2. Below 600 K, 38 to 50 of the 73 precipitates are lost, and every one of them by merging with a neighbour. This depends on
   where the precipitates were put, and it is not coarsening.
3. Above 600 K small precipitates dissolve, which is coarsening. This depends on the diffusion data: with PBEsol it almost stops
   (0 or 1 dissolved against 11 to 16), also with the published prefactors (2) and at the higher mobility (0).
4. The interface length (`surface.py`) does not need counting and scatters much less. It starts at 22.5 per um in every run. At
   700 K PBE keeps about 15 % more interface than the model tables and PBEsol about 68 % more; the three ranges do not overlap.
   The PBE effect is small (half the time step alone changes the value by 5 %) and is not visible in the number dissolved.
   With the published prefactors PBE gives the same value as the model tables (9.6), PBEsol a larger one (13.3).
5. Why: the kinetic length, the thickness of matrix with the same resistance as the interface reaction, is far larger than the distances in
   the matrix (at most 115 nm) during precipitation. It falls below them at 531 K with PBEsol and at 604 K with PBE (`checks/kinetic_length.py`).
6. Part of the coarsening effect comes from the calibration factor of the interface kinetics (next section).

## Control runs of the interface calibration (23 Dec 2026)
First arrangement, one run each (`checks/channel.py`; folder `runs/checks/channel735`).

| Allen-Cahn coefficient | Interface length at 700 K (1/um): model tables, PBE, PBEsol | Half drop (K) | PBEsol against PBE |
|---|---|---|---|
| as calibrated | 9.7, 11.7, 17.0 | 513.2, 513.3, 516.6 | +45 % |
| corrected | 9.4, 10.4, 12.7 | 513.1, 513.2, 515.2 | +22 % |

With the PBEsol diffusivity only in the Cahn-Hilliard equation the interface length is 12.8 per um.

## Checks
- Half the time step: 0.2 K in the half drop, 5 % in the interface length at 700 K, at most 0.016 at. % in the matrix Si, one precipitate at 700 K. Differences
  of one or two precipitates therefore mean nothing.
- Order parameter at most 1.000 and total Si unchanged in all 16 runs.
- With other measures of the precipitation temperature (matrix Si at 1.25 at. %, steepest drop) the ranking is the same; the
  shifts are 3 to 5 K for PBEsol, 21 K for the mobility and 21 K for the excess vacancies.
- Dissolved and merged are counted from maps 10 K apart, so a precipitate that merges and shrinks within one interval can be put in the wrong group.

## Note on the reference diffusivity (checked 21 Dec 2026)
The model tables hold D0 = 2.717e-5 m^2/s and Q = 118.18 kJ/mol. The article text (Eq. 19) gives 3.66e-6 m^2/s and 111 kJ/mol (LDA values
of Mantina et al. 2009). **The archived runs used the table values.** The code sets the first step to N dx^2 / D with a whole number N; the
stored times of all eight histories, at two start temperatures (400 and 438 K), give N = 250, 500, 75 or 25 to four decimals with the table
values and no whole number with the text values (`checks/which_diffusivity.py`). This includes the 1420 x 1420 run behind the published
maps, with N = 250 as in Table 2 of the article. In the code the text values enter only the loss of excess vacancies. The run behind the
DSC figure (Fig. 8) is not identified in the archive, so nothing is known about that one. Where the table values come from is not documented.

## Limits
- 2D, one heating rate, one set of sizes. The two further arrangements deal the same radii out anew and correlate by about
  0.65 with the original ones, so the ranges are smaller than those of independent microstructures.
- The cases with one run have no range.
- The mobility factor 3 is a test value, not an uncertainty taken from data. The ranking holds for the changes tested.
- D0 of both functionals rests on an assumed attempt frequency and zero entropies.
- The precipitates are given at the start; nucleation is not modelled. No comparison with experiment.
