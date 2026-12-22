#!/bin/bash
# Pilot with the article's material factors (runs/pilot used those of reproducible_run.toml): 160 x 160 cell to 700 K, four cases at a time. Finished cases are skipped.
cd "$(dirname "$0")"; PY="${PY:?python with numpy, scipy, numba}"; export PY
one() { n=$1; shift; [ -f runs/pilot2/$n/history.npz ] || "$PY" run_case.py --n 160 --t-end 900 --maps 100 --out runs/pilot2/$n "$@" > runs/pilot2/$n.txt 2>&1; tail -n 1 runs/pilot2/$n.txt; }
export -f one
xargs -P 4 -L 1 bash -c 'one "$@"' _ <<'END'
ref_half_step --dt 0.037 --safety 0.1
mobility3 --mobility 3
ref
ref_sharp --sharp
PBE --diffusion PBE
PBEsol --diffusion PBEsol
PBEsol_mobility3 --diffusion PBEsol --mobility 3
no_excess_vacancies --no-excess-vacancies
END
