#!/bin/bash
#SBATCH -p main
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 04:00:00
#SBATCH -o /scratch/sm3664/medicare-fraud/logs/%x_%j.out
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud
cd ~/medicare-fraud-pm
python -u src/tune.py "$1" "$2"