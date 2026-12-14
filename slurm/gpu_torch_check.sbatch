#!/bin/bash
#SBATCH --job-name=gpu_torch_check
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=/scratch/sm3664/medicare-fraud/logs/%x_%j.out
source ~/miniforge3/etc/profile.d/conda.sh
conda activate mfraud-dl
hostname
python ~/medicare-fraud-pm/src/gpu_check.py
