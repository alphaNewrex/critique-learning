# The d3 models need transformers 5.17, so they get their own environment beside Laya's.
module load uv/0.9.17 python/3.11.9
# XALT hooks every Python import, which makes loading transformers take many minutes.
module unload xalt 2>/dev/null
export UV_CACHE_DIR=$HOME/scratch/cache/uv
export HF_HOME=$HOME/scratch/cache/hf
export HF_HUB_OFFLINE=1
# Kernel compilers default to the 20 GB home quota; a full home makes training fail.
export TRITON_CACHE_DIR=$HOME/scratch/cache/triton
export TORCHINDUCTOR_CACHE_DIR=$HOME/scratch/cache/inductor
export XDG_CACHE_HOME=$HOME/scratch/cache/xdg
export PYTHONPATH=$HOME/scratch/critique-learning/src
export PATH=$HOME/scratch/critique-learning/.venv-d3/bin:$PATH
# Listwise training holds a whole short list's activations; this avoids fragmentation.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
