#!/bin/bash
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --chdir=/tmp

# Step 3 on one node, entirely on its local disk. Submit with slurm/submit_03.sh, which sets:
#   STAGE=endpoints   relax the 5 endpoint structures (4x4x4 mesh)
#   STAGE=saddle      symmetric saddles of w0, w1, w2 and their curvature checks (4x4x4)
#   STAGE=neb         one NEB per array task: 0 w3_2nn, 1 w3_3nn, 2 w3_4nn (4x4x4)
#   STAGE=dense       8x8x8 energies at all fixed geometries, E_f also on 10x10x10 and 12x12x12, summary
#
# The compute node does not use the shared work directory. Inputs come from
# ~/dft03; each job keeps its own small archive in ~/dft03/state_<F> (no wavefunctions or densities), renewed
# every 30 minutes and at the end. A repeated job starts from these archives: finished runs are skipped and an
# interrupted NEB continues from its last complete path.
#
# The local path must be the same in every job: it is part of pw.in, and the done-check compares pw.in.
set -euo pipefail
: "${FUNCTIONAL:?}" "${STAGE:?}"
F="$FUNCTIONAL"
H="$HOME/dft03"
STATE="$H/state_$F"
L="/tmp/dft03_$F"
NEB_JUMPS=(w3_2nn w3_3nn w3_4nn)
JUMPS="w0 w1 w2 ${NEB_JUMPS[*]}"
NAME="$STAGE"
EXTRA=""
case "$STAGE" in
    endpoints) PARTS="endpoints" ;;
    saddle) PARTS="saddle" ;;
    neb) JUMPS="${NEB_JUMPS[${SLURM_ARRAY_TASK_ID:?}]}"; NAME="neb_$JUMPS"; PARTS="neb/$JUMPS" ;;
    dense) PARTS="dense_k8 ef_k10 ef_k12 summary.json diffusion.json diffusion_relax_mesh.json"
           EXTRA="--kpts-dense 8 --ef-kpts 10 12" ;;
    *) echo "unknown stage $STAGE" >&2; exit 1 ;;
esac
echo "node $(hostname) functional $F stage $STAGE jumps $JUMPS start $(date -Is)"
rm -rf "$L"
mkdir -p "$L/runs/$F/n3" "$STATE"
tar -C "$L" -xzf "$H/input_$F.tar.gz"
for A in "$STATE"/*.tar.gz; do
    if [ -e "$A" ]; then tar -C "$L/runs/$F/n3" -xzf "$A"; echo "restored $(basename "$A")"; fi
done
module load release/24.10 GCC/13.2.0 OpenMPI/4.1.6 QuantumESPRESSO/7.3.1 SciPy-bundle/2023.11
export PYTHONPATH="$L/pylib" OMP_NUM_THREADS=1
export PW_COMMAND="srun --ntasks=128 --cpus-per-task=1 pw.x -nk 4"
export NEB_COMMAND="srun --ntasks=128 --cpus-per-task=1 neb.x -nk 4"
save() {
    local list="$L/list_$BASHPID" new="$STATE/$NAME.new"
    ( cd "$L/runs/$F/n3" && find $PARTS -type f \( ! -path '*/tmp/*' -o -path '*/tmp/neb.path*' \) 2>/dev/null ) > "$list" || true
    if [ -s "$list" ]; then
        tar -C "$L/runs/$F/n3" -czf "$new" -T "$list" && mv "$new" "$STATE/$NAME.tar.gz" && echo "saved $(date -Is)"
    fi
    if [ "$STAGE" = neb ]; then
        grep -E "iteration|activation energy \(->\)|convergence" "$L/runs/$F/n3/$PARTS/neb.out" 2>/dev/null | tail -n 3 || true
    fi
}
( while sleep 1800; do save || true; done ) &
SAVER=$!
trap 'kill $SAVER 2>/dev/null || true; save || true' EXIT
cd "$L/code"
python workflows/03_neb.py --root "$L/runs" --pseudo-dir "$L/pseudo" --functional "$F" \
    --step1 "$L/step1.json" --step2 "$L/step2/summary.json" --si-sub "$L/step2/si_sub" \
    --stage "$STAGE" --jumps $JUMPS $EXTRA
echo "DFT03 $F $NAME done $(date -Is)"
