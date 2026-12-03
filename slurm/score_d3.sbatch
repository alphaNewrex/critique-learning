#!/bin/bash
# Scores val and test short lists with an untrained d3 model. Pass --hub vllm-sr/d3-ultra or vllm-sr/d3.
# The 27B models need about 52 GB, so only 80 GB-class GPUs are listed.
#SBATCH -J d3-score
#SBATCH -A gts-apadmanabh3
#SBATCH -q inferno
#SBATCH -p gpu-h100,gpu-h200,gpu-a100
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200|A100-80GB"
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 04:00:00
#SBATCH -o slurm/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env-d3.sh
export D3_FAST=0
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
python -m critique_retrieval score "$@"
