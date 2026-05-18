# Build:   docker build -t critique-learning .
# Verify:  docker run --rm critique-learning
#          (runs scripts/reproduce_paper_tables.py against the shipped logs/)
#
# See README.md "Installation via Docker" for the recipes that mount logs/,
# pass API keys, and persist the HuggingFace cache across runs.

FROM python:3.10.16-slim-bookworm

# git is needed by huggingface_hub for some model downloads;
# build-essential covers any wheel fallbacks (none expected with the
# pinned wheels, but cheap insurance).
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install Python deps in their own layer so code edits don't invalidate the
# (large) wheel cache.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Avoid an OpenMP-runtime collision between PyTorch and faiss-cpu that
# segfaults the FAISS build step on some platforms (notably macOS / Apple
# Silicon when run via Docker Desktop).
ENV OMP_NUM_THREADS=1 \
    KMP_DUPLICATE_LIB_OK=TRUE \
    PYTHONUNBUFFERED=1

# Default HF cache to a path users can volume-mount so the ~1.5B sentence
# embedder isn't re-downloaded on every container run.
ENV HF_HOME=/workspace/.cache/huggingface

CMD ["python", "scripts/reproduce_paper_tables.py"]
