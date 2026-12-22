#!/bin/bash
# Ten more full-size runs: two further arrangements of the radii, and the remaining inputs. Five at a time, low
# priority. Run it again after an interruption (see full.sh).
cd "$(dirname "$0")"; export PY="${PY:?python with numpy, scipy, numba}"
one() { n=$1; shift; [ -f runs/full/$n/history.npz ] || nice -n 10 "$PY" run_case.py --n 735 --t-end 900 --out runs/full/$n "$@" >> runs/full/$n.txt 2>&1; tail -n 1 runs/full/$n.txt; }
export -f one
xargs -P 5 -L 1 bash -c 'one "$@"' _ <<'END'
ref_half_step --dt 0.037 --safety 0.1
ref_a1 --arrangement 1
ref_a2 --arrangement 2
gamma1 --gamma 1.0
PBE-lit --diffusion PBE-lit
PBE_a1 --diffusion PBE --arrangement 1
PBE_a2 --diffusion PBE --arrangement 2
PBEsol-lit --diffusion PBEsol-lit
PBEsol_a1 --diffusion PBEsol --arrangement 1
PBEsol_a2 --diffusion PBEsol --arrangement 2
END
