#!/bin/bash
#SBATCH --array=1990-2026
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=01:00:00
# one job per year (job number = year)
set -e
export OMP_NUM_THREADS=2
year=$SLURM_ARRAY_TASK_ID

for d in 5 12 30 49; do
    python backtest.py --industries $d --years $year $year
done
if (( year >= 2000 )); then
    python hedging.py --year $year
fi
