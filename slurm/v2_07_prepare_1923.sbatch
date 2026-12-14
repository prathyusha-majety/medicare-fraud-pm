#!/bin/bash
#SBATCH -J v2_prep1923
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/sm3664/medicare-fraud/v2_paper_era/logs/%x_%j.out

# Job 1, prepare Part B 2019-2023 with the replication pipeline, run the notebook with papermill
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
export DATA_DIR=/scratch/sm3664/medicare-fraud
cd ~/medicare-fraud-pm

papermill notebooks/v2_07_prepare_part_b_1923.ipynb \
  "$DATA_DIR/v2_paper_era/logs/v2_07_prepare_part_b_1923_${SLURM_JOB_ID}.ipynb" \
  -k python3 --log-output
