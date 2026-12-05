#!/bin/bash
#SBATCH -J v2_eval2023
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 12:00:00
#SBATCH --array=0-11
#SBATCH -o /scratch/sm3664/medicare-fraud/v2_paper_era/logs/%x_%A_%a.out

# Label check: XGBoost only, labels as of Jan 2023. 12 tasks = 2 data sets x 6 repeats, 5 folds each.
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
export DATA_DIR=/scratch/sm3664/medicare-fraud
cd ~/medicare-fraud-pm

DATASETS=(agg agg_enriched)
i=$SLURM_ARRAY_TASK_ID
DATASET=${DATASETS[$(( i / 6 ))]}
REPEAT=$(( i % 6 ))

mkdir -p "$DATA_DIR/v2_paper_era/logs/eval"
papermill notebooks/v2_04_evaluate_part_b_1319.ipynb \
  "$DATA_DIR/v2_paper_era/logs/eval/v2_04_jan2023_${DATASET}_xgb_r${REPEAT}_${SLURM_ARRAY_JOB_ID}.ipynb" \
  -p MODEL xgb -p DATASET "$DATASET" -p REPEAT "$REPEAT" \
  -p DATA_FILE processed/part_b_1319_enriched_labeled_jan2023.parquet -p RES_NAME eval_1319_jan2023 \
  -k python3 --log-output
