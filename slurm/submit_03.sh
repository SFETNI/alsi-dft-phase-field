#!/bin/bash
# Submit all of step 3 for one functional from a login node:  bash slurm/submit_03.sh PBE
# The login node packs the inputs; the jobs use only ~/dft03 and their local disk.
# Safe to repeat when no step-3 job of this functional is in the queue: finished runs are skipped.
#   bash slurm/submit_03.sh PBE neb    only the NEBs, then the dense energies; needs the finished endpoints.
#                                      Allowed while a dense job runs: the new one then waits for it.
set -euo pipefail
F="${1:?usage: bash slurm/submit_03.sh PBE|PBEsol}"
case "$F" in PBE|PBEsol) ;; *) echo "unknown functional $F" >&2; exit 1 ;; esac
ONLY="${2:-all}"
case "$ONLY" in all|neb) ;; *) echo "unknown option $ONLY" >&2; exit 1 ;; esac
BUSY="^DFT03.*_$F\$"
if [ "$ONLY" = neb ]; then
    BUSY="^DFT03(end|sad|neb)_$F\$"
    if [ ! -s "$HOME/dft03/state_$F/endpoints.tar.gz" ]; then echo "no finished endpoints of $F" >&2; exit 1; fi
fi
if squeue -h -u "$USER" -o "%j" | grep -qE "$BUSY"; then
    echo "step-3 jobs of $F are still in the queue; nothing submitted" >&2; exit 1
fi
CODE="$(cd "$(dirname "$0")/.." && pwd)"
WS="${WS:?set WS to your work directory}"
H="$HOME/dft03"
P="SSSP_1.3.0_${F}_efficiency"
mkdir -p "$H/logs" "$H/state_$F"
B=$(mktemp -d /tmp/dft03_pack_XXXXXX)
trap 'rm -rf "$B"' EXIT
mkdir -p "$B/code" "$B/pseudo/$P" "$B/step2"
cp -r "$CODE/src" "$CODE/workflows" "$B/code/"
cp -r "$WS/pylib" "$B/pylib"
cp "$WS/pseudo/$P.json" "$B/pseudo/"
for E in Al Si; do cp "$WS/pseudo/$P/$E".*UPF "$B/pseudo/$P/"; done
cp "$WS/runs/01_convergence/summary.json" "$B/step1.json"
cp "$WS/runs/02_point_defects/$F/summary.json" "$B/step2/"
mkdir "$B/step2/si_sub"
cp "$WS/runs/02_point_defects/$F/n3_ec30/si_sub/"{pw.in,pw.out} "$B/step2/si_sub/"
tar -C "$B" -czf "$H/input_$F.new" . && mv "$H/input_$F.new" "$H/input_$F.tar.gz"
ls -lh "$H/input_$F.tar.gz"
S="$CODE/slurm/03_neb.sh"
X="${EXCLUDE:+--exclude=$EXCLUDE}"
E="ALL,FUNCTIONAL=$F"
if ! grep -qs "SMOKE TEST PASSED" "$H/logs/smoke_${F}_"*.txt; then
    J0=$(sbatch --parsable $X --job-name="DFT03smoke_$F" --output="$H/logs/smoke_${F}_%j.txt" --export="$E" "$CODE/slurm/03_smoke.sh")
    echo "$F: neb.x smoke test $J0"
fi
if [ "$ONLY" = neb ]; then
    WAIT=$(squeue -h -u "$USER" -n "DFT03dense_$F" -o "%A" | sort -u | tr '\n' ':')
    J3=$(sbatch --parsable $X --job-name="DFT03neb_$F" --time=48:00:00 --output="$H/logs/neb_${F}_%A_%a.txt" --array=0-2 \
         --export="$E,STAGE=neb" "$S")
    J4=$(sbatch --parsable $X --job-name="DFT03dense_$F" --time=24:00:00 --output="$H/logs/dense_${F}_%j.txt" \
         --dependency=afterany:"$WAIT$J3" --export="$E,STAGE=dense" "$S")
    echo "$F: NEB array $J3, dense energies $J4 (after ${WAIT}$J3)"
    exit 0
fi
J1=$(sbatch --parsable $X --job-name="DFT03end_$F" --time=24:00:00 --output="$H/logs/end_${F}_%j.txt" --export="$E,STAGE=endpoints" "$S")
J2=$(sbatch --parsable $X --job-name="DFT03sad_$F" --time=24:00:00 --output="$H/logs/sad_${F}_%j.txt" --export="$E,STAGE=saddle" "$S")
J3=$(sbatch --parsable $X --job-name="DFT03neb_$F" --time=48:00:00 --output="$H/logs/neb_${F}_%A_%a.txt" --array=0-2 \
     --dependency=afterok:"$J1" --kill-on-invalid-dep=yes --export="$E,STAGE=neb" "$S")
J4=$(sbatch --parsable $X --job-name="DFT03dense_$F" --time=24:00:00 --output="$H/logs/dense_${F}_%j.txt" \
     --dependency=afterany:"$J1":"$J2":"$J3" --export="$E,STAGE=dense" "$S")
echo "$F: endpoints $J1, saddles $J2, NEB array $J3, dense energies $J4"
