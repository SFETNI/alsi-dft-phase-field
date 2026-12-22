#!/bin/bash
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=01:00:00
#SBATCH --chdir=/tmp

# Real neb.x test on a 31-atom cell (minutes): first run stopped after two iterations, then continued to the end.
# Submitted by slurm/submit_03.sh; result in ~/dft03/logs/smoke_<F>_<jobid>.txt.
set -euo pipefail
: "${FUNCTIONAL:?}"
H="$HOME/dft03"
L="/tmp/dft03_smoke_$SLURM_JOB_ID"
echo "node $(hostname) smoke test start $(date -Is)"
mkdir -p "$L"
tar -C "$L" -xzf "$H/input_$FUNCTIONAL.tar.gz"
module load release/24.10 GCC/13.2.0 OpenMPI/4.1.6 QuantumESPRESSO/7.3.1 SciPy-bundle/2023.11
export PYTHONPATH="$L/pylib" OMP_NUM_THREADS=1
export NEB_COMMAND="srun --ntasks=128 --cpus-per-task=1 neb.x -nk 4"
# stops neb.x once it has written the path of iteration 2 (tmp/neb.path2)
cat > "$L/short.sh" <<'END'
$NEB_COMMAND "$@" &
P=$!
while kill -0 $P 2>/dev/null; do
    if [ -s tmp/neb.path2 ]; then kill -TERM $P; break; fi
    sleep 1
done
wait $P || true
exit 1
END
export NEB_SHORT="bash $L/short.sh"
trap 'tar -C "$L" --exclude=tmp -czf "$H/smoke_$SLURM_JOB_ID.tar.gz" runs || true' EXIT
mkdir -p "$L/runs"
cd "$L/code"
python workflows/03_smoke.py --root "$L/runs" --pseudo-dir "$L/pseudo" --functional "$FUNCTIONAL"
echo "smoke test done $(date -Is)"
