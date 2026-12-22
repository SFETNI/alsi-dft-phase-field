#!/bin/bash
#SBATCH --job-name=DFT01_conv
#SBATCH --account=YOUR_PROJECT
#SBATCH --partition=YOUR_PARTITION
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=60G
#SBATCH --time=04:00:00
#SBATCH --output=dft01_conv_%j.log

# Step 1: cutoff, k-point and smearing convergence (fcc Al), then E-V curves of Al and Si (PBE, PBEsol).
set -euo pipefail
module load release/24.10 GCC/13.2.0 OpenMPI/4.1.6 QuantumESPRESSO/7.3.1 SciPy-bundle/2023.11
WS="${WS:?set WS to your work directory}"
export PYTHONPATH="$WS/pylib" OMP_NUM_THREADS=1
export PW_COMMAND="srun --ntasks=32 --cpus-per-task=1 pw.x -nk 8"
cd "$WS/code"
python -c "import ase, numpy, scipy; print('ase', ase.__version__, 'numpy', numpy.__version__, 'scipy', scipy.__version__)"
which pw.x
python workflows/01_convergence.py --root "$WS/runs/01_convergence" --pseudo-dir "$WS/pseudo"
echo "DFT01 done $(date -Is)"
