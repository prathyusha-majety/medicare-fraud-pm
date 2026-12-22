#!/bin/bash
#SBATCH -p gpu
#SBATCH --gres=gpu:1
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -J topk
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
# Usage: sbatch -J topk_mlp slurm/topk_dl.sbatch mlp      (mlp | tabm | ftt)
set -eo pipefail
MODEL=${1:?model name missing}
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud-dl
cd ~/medicare-fraud-pm
NB_OUT=/scratch/sm3664/medicare-fraud/results/part_b/topk/notebooks
mkdir -p $NB_OUT
papermill notebooks/18_topk_dl.ipynb $NB_OUT/18_topk_dl_${MODEL}.ipynb \
  -k mfraud-dl -p MODEL "$MODEL" -p SMOKE False --log-output
echo "FINISHED OK: $MODEL"
