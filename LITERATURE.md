# Literature values for Si diffusion in Al

Every number below was read in the source named next to it, at the table or section given. "(conv.)" marks unit conversions
(1 eV = 96.485 kJ/mol) that are not printed in the source. Values marked "as cited in X" come from the comparison table of that paper; the primary source was not read.

## Sources and reading status

| Key | Source | Status |
|---|---|---|
| Mantina09 | M. Mantina, Y. Wang, L.Q. Chen, Z.K. Liu, C. Wolverton, "First principles impurity diffusion coefficients", Acta Mater. 57 (2009) 4102-4108, doi:10.1016/j.actamat.2009.05.006 | Read in full (author copy, PSU). Tables 1 to 5 checked on the page images. |
| Mantina08 | M. Mantina et al., "First-Principles Calculation of Self-Diffusion Coefficients", PRL 100 (2008) 215901, doi:10.1103/PhysRevLett.100.215901 | Read; Tables I and II checked on the page images. |
| SS09 | D. Simonovic, M.H.F. Sluiter, "Impurity diffusion activation energies in Al from first principles", PRB 79 (2009) 054304, doi:10.1103/PhysRevB.79.054304 | Read (TU Delft repository copy). Tables I to V checked on the page images. |
| Wu16 | H. Wu, T. Mayeshiba, D. Morgan, "High-throughput ab-initio dilute solute diffusion database", Sci. Data (2016); arXiv:1602.01725 | arXiv version read. The published version and the Figshare data (doi:10.6084/m9.figshare.1546772) were NOT read (PMC bot check; Figshare 403). The Si-in-Al and Fe-in-Al numbers are only in the data, so they are still unread. |
| Fujikawa78 | S.-I. Fujikawa, K.-I. Hirano, Y. Fukushima, Metall. Trans. A 9 (1978) 1811 | Found as a reference in Mantina09 and SS09; paper not read (Springer login). |

## 1. Pure Al: vacancy and self-diffusion

| Quantity | Value | Method | Source, location |
|---|---|---|---|
| H_f (eV) | 0.71 LDA, 0.55 GGA | VASP PAW, 32 sites, no surface correction | Mantina09 Table 1 |
| H_f (eV) | 0.77 LDA, 0.70 GGA | same, with surface correction (+0.06 LDA, +0.15 GGA) | Mantina08 Table I, p. 2 |
| H_f (eV) | 0.485 PBE, 0.580 LDA, 0.461 PW91, 0.632 PBEsol | VASP PAW, 108 sites, 350 eV | Wu16 Table II |
| H_f (kJ/mol) | 61.7 / 65.6 / 71.9 / 77.2 at a = 4.040 / 4.050 / 4.085 / 4.120 A (0.639 / 0.680 / 0.745 / 0.800 eV conv.) | PBE, 64 sites, fixed a | SS09 Table III |
| H_m (eV) | 0.58 LDA, 0.52 GGA (no surface corr.); 0.60 LDA, 0.57 GGA (with) | | Mantina09 Table 1; Mantina08 Table I |
| H_m (eV) | 0.581 PBE, 0.603 LDA, 0.538 PW91, 0.606 PBEsol | | Wu16 Table II |
| H_m (kJ/mol) | 57.3 / 53.3 / 49.3 / 45.5 at the same four a (0.594 / 0.552 / 0.511 / 0.472 eV conv.) | | SS09 Table III |
| S_f (k_B) | 1.21 LDA, 1.18 GGA | harmonic phonons, ATAT | Mantina09 Table 1; Mantina08 Table I |
| nu* (THz) | 16.6 LDA, 19.3 GGA | Vineyard, Gamma point | Mantina08 Table I |
| nu~ (THz) | 16 (extrapolated to N = infinity) | Gamma point, PBE | SS09 Sec. IV, Table IV |
| D0, Q | 6.6e-6 m^2/s, 1.37 eV (LDA); 7.75e-6 m^2/s, 1.27 eV (GGA) | with surface correction | Mantina08 Table II |
| D0, Q | 6.6e-6 m^2/s, 1.29 eV (used as the Al reference in Mantina09) | | Mantina09 Table 5 caption |
| D0, Q | 0.07e-4 m^2/s; Q = 121 kJ/mol (1.254 eV conv.) at a = 4.085 A | PBE, S_f = 1.2 k_B taken from elsewhere | SS09 Sec. IV, Table V |
| Experiment | H_f 0.67 +/- 0.03 eV, S_f 1.10 k_B, H_m 0.59 +/- 0.03 eV | as cited in Mantina09 Table 1 (refs Erhart et al., Landolt-Bornstein 1991; Peterson and Rothman 1970) | |
| Experiment | H_f 0.67 +/- 0.03 eV, H_m 0.61 +/- 0.03 eV | as cited in Wu16 Table II | |
| Experiment | Q 120.4-144.4 kJ/mol, D0 0.035-1.7e-4 m^2/s | as cited in SS09 Table V | |

Notes.
- Mantina08 adds a surface correction and Mantina09 does not. That is why the Al self-diffusion Q used in
  Mantina09 (1.29 eV = 0.71 + 0.58, LDA) differs from Mantina08 Table II (1.37 eV, LDA).
- SS09 Table III: the vacancy energies depend strongly on the fixed lattice parameter, and the two terms
  partly cancel (H_f + H_m = 119.0 kJ/mol at 4.040 A and 121.2 kJ/mol at 4.085 A). SS09 run everything at
  4.085 A to mimic 630 K. This work uses the PBE value at 0 K (4.039 A), which is closest to their 4.040 A row.
- SS09 Table II: in a 64-site Al cell, H_f changes by 24 kJ/mol (about 0.25 eV) between 3x3x3 and 5x5x5
  k-points. Our own k-point tests are in `results/RESULTS.md`.

## 2. Si in Al: binding, jumps, diffusion

Sign conventions differ between sources. Ours (02_point_defects.py): E_b = E[pair] + E[perfect] - E[Si_sub] -
E[vac], negative = attraction. Mantina09 (Eq. 9) and SS09 (Eq. 4): positive = attraction. Wu16 (Fig. 4):
negative = attraction.

| Quantity | Value | Source, location |
|---|---|---|
| Solute-vacancy binding H_b | +0.11 eV LDA, +0.10 eV GGA (attractive); in our convention -0.11 / -0.10 eV | Mantina09 Table 1 |
| Binding entropy S_b | 0.44 k_B LDA, 0.33 k_B GGA | Mantina09 Table 1 |
| Binding H_bind | +5 kJ/mol (0.052 eV conv., attractive); in our convention -0.052 eV | SS09 Table V |
| Experiment, binding | H_b 0.03 eV, S_b -2.00 k_B; as cited in Mantina09 Table 1 (Balluffi and Ho 1973) | |
| Jump barriers, LDA (eV) | w0 0.58, w1 0.52, w2 0.55, w3 0.66, w4 0.55 | Mantina09 Table 2 |
| nu* for the jumps, LDA (THz) | w0 16.6, w1 10.9, w2 15.7, w3 22.3, w4 13.7 | Mantina09 Table 3 |
| Jump rates at 400 K (Hz) | w0 8.31e5, w1 3.35e6, w2 1.86e6, w3 1.24e5, w4 1.76e6; f2 = 0.66 | Mantina09 Table 4 |
| Si jump H_m (w2) | 0.55 eV LDA, 0.479 eV GGA | Mantina09 Table 1 |
| Barriers, PBE (kJ/mol) | H_m^Si 44, H_m^Al(1) 46, H_m^Al(3) 54 (0.456 / 0.477 / 0.560 eV conv.) | SS09 Table V |
| Rate-limiting step | Al-vacancy interchanges near Si (Si marked * in Table V) | SS09 Table V |
| D0, Q (Si) | 3.66e-6 m^2/s, 1.15 eV (LDA, full five-frequency, harmonic phonons) | Mantina09 Table 5 |
| Q (Si) | 113 kJ/mol (1.171 eV conv.), PBE, from the simplified Eq. 7 at a = 4.085 A | SS09 Table V |
| Experiment, Si | Q 117.6-136 kJ/mol (1.219-1.410 eV conv.), D0 0.35 and 2.02 (x 1e-4 m^2/s); as cited in SS09 Table V (refs Du et al. 2003; Bergner and Cyrener 1973; Fujikawa et al. 1978) | |
| Experiment, Si | D0 2e-4 +/- 0.66e-4, Q 1.41 +/- 0.03 eV (Fujikawa and Takada 1997); D0 3.1e-5, Q 1.33 (Beerwald 1939); D0 3.5e-5 +/- 5e-6, Q 1.28 (Bergner and Cyrener 1973); assessed D0 1.38e-5, Q 1.22 (Du et al. 2003); all as cited in Mantina09 Table 5 | |
| Other DFT, Si | Q 1.28 eV, D0 3.46e-5 (Adams 1989); Q 1.0 eV (Sandberg and Holmestad 2006); Q 1.15 eV (SS09); as cited in Mantina09 Table 5 | |

## 3. Notes on the methods

- **w3/w4 dissociation shells.** Mantina09 (Sec. 2, Fig. 1) treat dissociation to the 2nd, 3rd and 4th
  neighbour shells as equivalent, as the five-frequency model assumes. Wu16 (validation section) compute
  w3/w4 between 1NN and 4NN, and find a KRA correction for longer-range binding changes almost nothing.
  SS09 give one H_m^Al(3) without naming the shell.
- **Attempt frequency nu.** Mantina09 use full Gamma-point phonons, with jump-specific values of 10.9 to
  50.7 THz (Table 3). SS09 extrapolate to 16 THz, because nu~ converges slowly with the number of atoms
  included (Table IV: 2.23 THz for one atom, 14.12 THz for the whole 63-atom cell). Wu16 use only the
  hopping atom's modes, and including four neighbours lowers nu by about 2x; a uniform scaling cancels in Q
  but not in D0. So a single assumed nu moves D0, not Q.
- **Vacancy formation entropy.** 1.21 k_B LDA and 1.18 k_B GGA (Mantina09 Table 1); SS09 use 1.2 k_B from
  earlier work. The cited experimental value is 1.10 k_B.
- **Detailed balance.** Mantina09 Eq. 6: w4/w3 = exp(dG_b / k_B T). Their Table 2 is consistent with it:
  w3 - w4 = 0.66 - 0.55 = 0.11 eV = H_b (LDA).
