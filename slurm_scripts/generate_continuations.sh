#!/bin/bash --login
#SBATCH --job-name=continuations
#SBATCH --time=08:00:00
#SBATCH --gpus-per-node=h200:1
#SBATCH --mem-per-cpu=32G
#SBATCH --array=0-9
#SBATCH --output=slurm_logs/slurm-%A/%a.out


mamba activate ./.env

NUM_CHUNKS=10

python scripts/generate_continuations.py --chunk-id $SLURM_ARRAY_TASK_ID --num-chunks $NUM_CHUNKS --lang es --present