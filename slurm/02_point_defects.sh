#!/bin/bash
#SBATCH --job-name=DFT02_defects
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=128
#SBATCH --cpus-per-task=1
#SBATCH --mem=200G
#SBATCH --time=24:00:00
#SBATCH --output=dft02_defects_%x_%j.log

# Step 2: vacancy, Si substitution and Si-vacancy pair in 108- and 256-site Al supercells.
# Submit once per functional:  sbatch --export=ALL,FUNCTIONAL=PBE slurm/02_point_defects.sh
set -euo pipefail
: "${FUNCTIONAL:?set FUNCTIONAL=PBE or PBEsol}"
module load release/24.10 GCC/13.2.0 OpenMPI/4.1.6 QuantumESPRESSO/7.3.1 SciPy-bundle/2023.11
WS="${WS:?set WS to your work directory}"
export PYTHONPATH="$WS/pylib" OMP_NUM_THREADS=1
export PW_COMMAND="srun --ntasks=128 --cpus-per-task=1 pw.x -nk 4"
cd "$WS/code"
python workflows/02_point_defects.py --root "$WS/runs/02_point_defects" --pseudo-dir "$WS/pseudo" \
    --step1 "$WS/runs/01_convergence/summary.json" --functional "$FUNCTIONAL"
echo "DFT02 $FUNCTIONAL done $(date -Is)"
