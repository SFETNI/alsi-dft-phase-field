# Data

The large data are archived on Zenodo: https://doi.org/10.5281/zenodo.25559695

| Data | Place in this folder structure | Size |
|---|---|---|
| DFT inputs and outputs (Quantum ESPRESSO), `dft_raw.zip` | `results/` | 57 MB unpacked |
| 16 phase-field simulations, `kks_<case>.zip`: `history.npz` (time series and last state) and `saved_maps/` (every 10 K) | `kks/runs/full/<case>/` | about 2 GB |
| 4 control runs of the interface calibration, `kks_control_<name>.zip` | `kks/runs/checks/channel735/<name>/` (see the README there) | about 0.5 GB |

Unpack them in the main folder. Then `paper/check_numbers.py`, `kks/figure_kks.py` and `paper/make_figures.py` reproduce all numbers
and figures of the preprint. The settings of every simulation are in `case.json` in its folder, which is part of this repository.

| Case | Meaning |
|---|---|
| `ref`, `ref_a1`, `ref_a2` | diffusion data of the model tables, three arrangements of the precipitates |
| `PBE`, `PBEsol` (also `_a1`, `_a2`) | diffusion data from DFT |
| `PBE-lit`, `PBEsol-lit` | the same with published attempt frequency and vacancy formation entropy |
| `mobility3`, `PBEsol_mobility3` | interface mobility three times higher |
| `no_excess_vacancies` | no quenched-in vacancies |
| `gamma1` | interface energy factor 1.0 instead of 2.15 |
| `ref_half_step` | half the time step |
