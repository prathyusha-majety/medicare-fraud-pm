#!/bin/bash
#SBATCH -p main
#SBATCH -c 4
#SBATCH --mem=48G
#SBATCH -t 72:00:00
#SBATCH -J sweep
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
# Usage: sbatch -J sweep_lgbm slurm/model_sweep.sbatch lgbm
# Resubmit the same command to resume; finished settings are skipped.
MODEL=$1
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
cd ~/medicare-fraud-pm
NB_OUT=/scratch/sm3664/medicare-fraud/results/part_b/model_sweep/notebooks
mkdir -p $NB_OUT
papermill notebooks/14_model_sweep.ipynb $NB_OUT/14_model_sweep_${MODEL}.ipynb \
  -p MODEL "$MODEL" -p SMOKE False --log-output