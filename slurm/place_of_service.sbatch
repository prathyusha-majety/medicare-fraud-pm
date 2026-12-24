#!/bin/bash
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -J pos
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
# Usage: sbatch slurm/place_of_service.sbatch [True|False]   (argument = SMOKE, default False)
# Resubmit the same command to resume; finished fits are skipped.
set -eo pipefail
SMOKE=${1:-False}
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
cd ~/medicare-fraud-pm
NB_OUT=/scratch/sm3664/medicare-fraud/results/part_b/place_of_service/notebooks
mkdir -p $NB_OUT
SUFFIX=""; if [ "$SMOKE" = "True" ]; then SUFFIX="_smoke"; fi
papermill notebooks/19_place_of_service.ipynb $NB_OUT/19_place_of_service${SUFFIX}.ipynb \
  -k python3 -l python -p SMOKE $SMOKE --log-output
echo "FINISHED OK: place of service"
