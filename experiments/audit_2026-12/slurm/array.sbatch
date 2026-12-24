#!/bin/bash
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH --requeue
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/audit_2026-12/%x_%A_%a.out
# Runs line N of a task list. usage: sbatch -J name --array=1-N slurm/array.sbatch slurm/tasks_name.txt
set -eo pipefail
cd ~/medicare-fraud-pm/experiments/audit_2026-12
CMD=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$1"); echo "TASK $CMD | $(hostname) | $(date)"
OMP_NUM_THREADS=8 ~/miniforge3/envs/mfraud/bin/python $CMD
