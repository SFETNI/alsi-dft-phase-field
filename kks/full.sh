#!/bin/bash
# Six full-size runs (735 x 735, 73 precipitates, 400 to 700 K), side by side, low priority. Run it again after an
# interruption: finished cases are skipped, the others continue from their last checkpoint (every 15 minutes).
cd "$(dirname "$0")"; PY="${PY:?python with numpy, scipy, numba}"
one() { n=$1; shift; [ -f runs/full/$n/history.npz ] || nice -n 10 "$PY" run_case.py --n 735 --t-end 900 --out runs/full/$n "$@" >> runs/full/$n.txt 2>&1; tail -n 1 runs/full/$n.txt; }
one ref &
one PBE --diffusion PBE &
one PBEsol --diffusion PBEsol &
one mobility3 --mobility 3 &
one PBEsol_mobility3 --diffusion PBEsol --mobility 3 &
one no_excess_vacancies --no-excess-vacancies &
wait
