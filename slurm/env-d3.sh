# The d3 models need transformers 5.17, so they get their own environment beside Laya's.
module load uv/0.9.17 python/3.11.9
# XALT hooks every Python import, which makes loading transformers take many minutes.
module unload xalt 2>/dev/null
export UV_CACHE_DIR=$HOME/scratch/cache/uv
export HF_HOME=$HOME/scratch/cache/hf
export HF_HUB_OFFLINE=1
export PYTHONPATH=$HOME/scratch/critique-learning/src
export PATH=$HOME/scratch/critique-learning/.venv-d3/bin:$PATH
