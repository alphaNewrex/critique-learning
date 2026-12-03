#!/bin/bash
# Scores val and test short lists with a fine-tuned Laya. Pass --model-dir models/<run>.
#SBATCH -J laya-score
#SBATCH -A gts-apadmanabh3
#SBATCH -q inferno
#SBATCH -p gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -c 8
#SBATCH --mem=32G
#SBATCH -t 01:00:00
#SBATCH -o slurm/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source env.sh
uv run --no-sync python -m critique_retrieval score "$@"
