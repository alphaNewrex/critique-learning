#!/bin/bash
# Builds .venv-d3 and downloads the pinned d3 weights. Run once on a Phoenix login node:
#   nohup bash slurm/setup_d3.sh > setup-d3.log 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/env-d3.sh
unset HF_HUB_OFFLINE

uv venv -q --allow-existing .venv-d3 --python "$(which python3.11)"
uv pip install -q --python .venv-d3 --torch-backend cu126 \
    "transformers==5.17.0" "torch>=2.8" torchvision "accelerate>=1.10" "safetensors>=0.6" \
    "huggingface_hub>=1.0" "flash-linear-attention==0.5.2" einops "pillow>=10" \
    opencv-python-headless numpy tqdm "openai>=1.65.4,<2" peft
echo ENV_DONE

.venv-d3/bin/python - <<'EOF'
from huggingface_hub import snapshot_download

from critique_retrieval.config import D3_MODELS

for repo, revision in D3_MODELS.items():
    print(snapshot_download(repo, revision=revision, ignore_patterns=["assets/*"]), flush=True)
EOF
echo DOWNLOAD_DONE
