#!/bin/bash
# Trains LoRA adapters on d3-mini (4.5B), then scores val and test short lists with them.
#SBATCH -J d3-mini-lora
#SBATCH -A gts-apadmanabh3
#SBATCH -q inferno
#SBATCH -p gpu-h100,gpu-h200,gpu-a100,gpu-l40s
#SBATCH --gres=gpu:1
#SBATCH -C "H100|H200|A100-80GB|L40S"
#SBATCH -c 8
#SBATCH --mem=96G
#SBATCH -t 05:00:00
#SBATCH -o slurm/logs/%x-%j.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source slurm/env-d3.sh
# The ROCm fast path never applies on NVIDIA GPUs; keep it off so the adapters always run.
export D3_FAST=0
nvidia-smi --query-gpu=name,memory.total --format=csv
out="models/d3-mini-lora-$SLURM_JOB_ID"
python -m critique_retrieval train-d3 --output "$out" "$@"
python -m critique_retrieval score --adapter "$out"
