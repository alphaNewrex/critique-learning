from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PROCESSED = DATA / "processed"
LABELS = DATA / "labels"

# OpenAI shuts this snapshot down on 2027-01-14. Labels and test runs need it.
MODEL = "gpt-4o-mini-2024-07-18"

# Runs the room check and test runs on Azure. It keeps the stored critiques from
# MODEL, so the short lists and reasoned labels stay valid.
ANSWER_MODEL = "gpt-6-luna"
LABEL_MODELS = ("claude-opus-5-5-medium", "gpt-6-1-sol-medium", "gemini-4-argon-medium")

# The paper's retrieval encoder. Its remote code is pinned by commit and was
# reviewed on 2026-11-02: no network, subprocess or eval calls.
ENCODER = "blevlabs/stella_en_v5"
ENCODER_REVISION = "917cec62c2c4586ca074f4e3ee9243ec9773f6c9"

LAYA = "convaiinnovations/laya"
LAYA_REVISION = "7b928d828b7b0e022f929d9bd2e44165aa270148"
LAYA_MAX_TOKENS = 1024

# Untrained decision models, scored as released. Their remote code is pinned by
# commit and was reviewed on 2026-11-03: network calls only fetch images, videos
# or the repo's own files, with no subprocess or eval calls.
D3_MODELS = {
    "vllm-sr/d3-ultra": "ccdcfa611649a59e095e0b5e1732a15cedafadd6",
    "vllm-sr/d3": "62f07e54c6c3a5ff5f695107377edc43e1a86ea8",
    "vllm-sr/d3-mini": "df99bf4ca4418bc6908ee68e9b7479af1f3b8800",
}

SHORTLIST_SIZE = 10
NOISE_BASELINE_REPEATS = 3
NOISE_PAIR_FRACTION = 0.1
SPLIT_FRACTIONS = {"train": 0.7, "val": 0.15, "calib": 0.15}
SEED = 42

# USD per million tokens, for the dry-run estimate only.
PRICE_INPUT = 0.15
PRICE_OUTPUT = 0.60

_USERS = range(1, 11)
TASK_DIRS = {
    "steam": [f"steam_sample_{i}" for i in _USERS],
    "mcr": ["multi_condition_ranking_multichoice"],
    "anime": [f"anime_sample_{i}" for i in _USERS],
    "book": [f"book_sample_{i}" for i in _USERS],
    "movie": [f"movie_sample_{i}" for i in _USERS],
}
# Hypothesis tests run on these. The rest only add training questions.
CORE_TASKS = ("steam", "mcr", "movie", "anime")
# No test question in these tasks names an item that memory names, but many train
# questions do, and the judges rank those examples first. Training drops them so it
# sees what test sees.
ITEM_DISJOINT_TASKS = ("steam", "anime", "book", "movie")
