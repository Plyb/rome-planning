#!/bin/bash --login
#SBATCH --job-name=generate_synthetic_ds
#SBATCH --time=04:00:00
#SBATCH --gpus-per-node=h200:1
#SBATCH --mem-per-cpu=16G
#SBATCH --array=0-39
#SBATCH --output=slurm_logs/slurm-%A/%a.out


mamba activate ./.env

NUM_CHUNKS=40

python scripts/create_synthetic_dataset.py --chunk-id $SLURM_ARRAY_TASK_ID --num-chunks $NUM_CHUNKS --lang es