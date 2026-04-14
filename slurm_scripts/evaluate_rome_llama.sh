#!/bin/bash --login
#SBATCH --job-name=rome_eval
#SBATCH --time=4:00:00
#SBATCH --gpus-per-node=a100:1
#SBATCH --mem-per-cpu=32G
#SBATCH --output=slurm_logs/slurm-%A.out
#SBATCH --qos=dw87

cd /home/kobyjl/experiments/interp_project

mamba activate ./.env

# Run ROME evaluation on Llama
# python -m src.experiments.evaluate \
#     --alg_name ROME \
#     --model_name meta-llama/Llama-3.1-8B \
#     --hparams_fname llama.json \
#     --ds_name cf \
#     --dataset_size_limit 100

# Generate report
python scripts/generate_rome_report.py
