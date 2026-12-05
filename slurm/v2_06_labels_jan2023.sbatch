#!/bin/bash
#SBATCH -J v2_lab2023
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/sm3664/medicare-fraud/v2_paper_era/logs/%x_%j.out

# Job 1, label check: exclusion list as of Jan 2023 (J&K 2023 replication), run the notebook with papermill
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
export DATA_DIR=/scratch/sm3664/medicare-fraud
cd ~/medicare-fraud-pm

papermill notebooks/v2_06_labels_jan2023_check.ipynb \
  "$DATA_DIR/v2_paper_era/logs/v2_06_labels_jan2023_check_${SLURM_JOB_ID}.ipynb" \
  -k python3 --log-output
