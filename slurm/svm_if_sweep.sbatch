#!/bin/bash
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 48:00:00
#SBATCH -J svmif
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
# Usage: sbatch -J svm_rbf slurm/svm_if_sweep.sbatch svm_rbf [True|False]   (second argument = SMOKE, default False)
# Resubmit the same command to resume; finished fits are skipped.
set -eo pipefail
MODEL=${1:?model name missing}
SMOKE=${2:-False}
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
cd ~/medicare-fraud-pm
NB_OUT=/scratch/sm3664/medicare-fraud/results/part_b/svm_if_sweep/notebooks
mkdir -p $NB_OUT
SUFFIX=""; if [ "$SMOKE" = "True" ]; then SUFFIX="_smoke"; fi
papermill notebooks/16_svm_if_sweep.ipynb $NB_OUT/16_svm_if_sweep_${MODEL}${SUFFIX}.ipynb \
  -k python3 -l python -p MODEL "$MODEL" -p SMOKE $SMOKE --log-output
echo "FINISHED OK: $MODEL"
