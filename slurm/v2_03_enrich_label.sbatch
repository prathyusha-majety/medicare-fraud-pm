#!/bin/bash
#SBATCH -J v2_enrich1319
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH -o /scratch/sm3664/medicare-fraud/v2_paper_era/logs/%x_%j.out

# Job 1, step 3: enrich + label Part B 2013-2019 (J&K 2023 replication), run the notebook with papermill
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
export DATA_DIR=/scratch/sm3664/medicare-fraud
cd ~/medicare-fraud-pm

papermill notebooks/v2_03_enrich_label_part_b_1319.ipynb \
  "$DATA_DIR/v2_paper_era/logs/v2_03_enrich_label_part_b_1319_${SLURM_JOB_ID}.ipynb" \
  -k python3 --log-output
