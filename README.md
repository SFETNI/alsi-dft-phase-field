# When does the density functional matter for the microstructure?

Si diffusion in fcc Al from density functional theory (PBE and PBEsol), propagated through a phase-field model of Si
precipitation in AlSi10Mg heated from 400 to 700 K. Code, summaries and figures of the preprint of the same title.

![Workflow, diffusivity, interface-reaction share and maps at 700 K](paper/figures/fig1_overview.png)

**Result in short.** The functional changes the Si diffusivity by a factor of 27 at 500 K, yet it moves precipitation by
only a few kelvin, because the interface reaction limits growth during precipitation. Above 600 K diffusion takes over
and the functional decides coarsening: with PBEsol almost no precipitate dissolves. The share of the interface reaction
in the interface resistance of the phase-field model, computable from its inputs, tells in advance which regime applies.

| | PBE | PBEsol |
|---|---|---|
| Activation energy of Si diffusion (kJ/mol) | 109.2 | 122.7 |
| Prefactor D0 (m²/s), assumed attempt frequency 10 THz, no entropies | 1.20e-6 | 1.13e-6 |
| Temperature at which the matrix Si has dropped half way (K) | 513.1 to 513.3 | 516.4 to 516.6 |
| Interface length per area at 700 K (1/µm) | 11.3 to 11.7 | 16.2 to 17.2 |

**Limits.** Two-dimensional simulations, one heating rate, precipitates present from the start. The diffusion
prefactors rest on an assumed attempt frequency and zero entropies. No comparison with experiments.

## Contents

| Folder | Content |
|---|---|
| `paper/` | preprint (`preprint.tex`, `preprint.pdf`), `make_figures.py` (all figures), `check_numbers.py` (recomputes every number of the text) |
| `src/`, `workflows/`, `slurm/` | DFT part: input generation, analysis, five-frequency model, job scripts (Quantum ESPRESSO 7.3.1) |
| `results/` | DFT summaries (`RESULTS.md`, `summary.json`, `diffusion.json`); literature values in `LITERATURE.md` |
| `kks/` | phase-field part: run script, analysis, results (`RESULTS_KKS.md`) |
| `kks/model/` | copy of the [KKS model](https://github.com/SFETNI/Extended-Kim-Kim-Suzuki-KKS--Phase-Field-model-for-prediction-of-Materials-Properties) with one small addition (`ORIGIN.txt`) |
| `tests/` | tests of the DFT part; they need no Quantum ESPRESSO |

The raw DFT inputs and outputs and the 16 simulations (about 2 GB) are archived separately; see `DATA.md`.

## Check it

Run everything from the repository root. The two parts use separate environments because they need different numpy
versions (DFT part: Python 3.12; phase-field part and figures: Python 3.14).

DFT part (Linux or macOS; on Windows activate with `.venv-dft\Scripts\activate`):

```
python3.12 -m venv .venv-dft && source .venv-dft/bin/activate
python -m pip install -r requirements-dft.txt
python -m pytest tests -q
```

Phase-field part, numbers and figures:

```
python3.14 -m venv .venv-kks && source .venv-kks/bin/activate
python -m pip install -r requirements-kks.txt
python paper/check_numbers.py --dft-only     # DFT numbers of the paper, from the total energies
python paper/check_numbers.py                # all numbers; needs the simulation data (DATA.md)
python paper/make_figures.py                 # all figures; needs the simulation data
```

Run one phase-field case (735 x 735 points; 25 minutes to 2 hours on a laptop):

```
python kks/run_case.py --n 735 --t-end 900 --diffusion PBE --out kks/runs/full/PBE
```

The DFT calculations need Quantum ESPRESSO 7.3.1 and the SSSP 1.3.0 efficiency pseudopotentials (not included; see the
preprint). `slurm/` was written for one cluster: set your own account, partition, modules and work directory before use.

## Licence and citation

Code: Apache License 2.0 (`LICENSE`). Please cite the preprint and the archived data (`CITATION.cff`). The thermodynamic
description of Al-Si comes from the COST 507 database (I. Ansara, A. T. Dinsdale, M. H. Rand, eds., *COST 507:
Thermochemical database for light metal alloys*, vol. 2, EUR 18499 EN, 1998), whose report allows reproduction with
acknowledgement of the source.
