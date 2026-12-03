#!/bin/bash
# Fine-tunes Laya on Phoenix. inferno is charged; -q embers is free but waits and can be preempted.
#SBATCH -J laya-train
#SBATCH -A gts-apadmanabh3
#SBATCH -q inferno
# Laya is 0.4B parameters and fits any of these, so take whichever starts first.
#SBATCH -p gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 03:00:00
#SBATCH -o slurm/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
uv run --no-sync python -m critique_retrieval train --output "models/laya-reasoned-$SLURM_JOB_ID" "$@"
