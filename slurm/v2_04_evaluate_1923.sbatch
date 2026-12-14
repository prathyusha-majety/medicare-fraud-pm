#!/bin/bash
#SBATCH -J v2_eval1923
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 24:00:00
#SBATCH --array=0-23
#SBATCH -o /scratch/sm3664/medicare-fraud/v2_paper_era/logs/%x_%A_%a.out

# Job 1, evaluate Part B 2019-2023 with the replication protocol. 24 tasks = 2 models x 2 data sets x 6 repeats, 5 folds each.
# Index order: XGBoost tasks first (0-11, fast), Random Forest after (12-23, slow).
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
export DATA_DIR=/scratch/sm3664/medicare-fraud
cd ~/medicare-fraud-pm

MODELS=(xgb rf)
DATASETS=(agg agg_enriched)
i=$SLURM_ARRAY_TASK_ID
MODEL=${MODELS[$(( i / 12 ))]}
DATASET=${DATASETS[$(( (i / 6) % 2 ))]}
REPEAT=$(( i % 6 ))

mkdir -p "$DATA_DIR/v2_paper_era/logs/eval"
papermill notebooks/v2_04_evaluate_part_b_1319.ipynb \
  "$DATA_DIR/v2_paper_era/logs/eval/v2_04_1923_${DATASET}_${MODEL}_r${REPEAT}_${SLURM_ARRAY_JOB_ID}.ipynb" \
  -p MODEL "$MODEL" -p DATASET "$DATASET" -p REPEAT "$REPEAT" \
  -p DATA_FILE processed/part_b_1923_enriched_labeled.parquet -p FEATURES_FILE results/feature_lists_1923.json -p RES_NAME eval_1923 \
  -k python3 --log-output
