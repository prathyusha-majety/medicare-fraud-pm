#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH -J dl
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
# Usage: sbatch -J dl_mlp slurm/dl_sweep.sbatch mlp [True|False]   (second argument = SMOKE, default False)
# Resubmit the same command to resume; finished settings are skipped.
MODEL=$1
SMOKE=${2:-False}
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud-dl
cd ~/medicare-fraud-pm
NB_OUT=/scratch/sm3664/medicare-fraud/results/part_b/dl_sweep/notebooks
mkdir -p $NB_OUT
SUFFIX=$([ "$SMOKE" = "True" ] && echo "_smoke")
papermill notebooks/15_dl_sweep.ipynb $NB_OUT/15_dl_sweep_${MODEL}${SUFFIX}.ipynb \
  -k mfraud-dl -p MODEL "$MODEL" -p SMOKE $SMOKE --log-output