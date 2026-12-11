"""Similarity short lists, matching the paper's retrieval.

The paper uses FAISS IndexFlatL2 over raw stella_en_v5 embeddings of the prompts,
drops exact prompt matches, and searches one memory per user. This is the same
exact search in numpy.
"""

import hashlib
import re

import numpy as np

from critique_retrieval.config import ENCODER, ENCODER_REVISION, PROCESSED

_UNUSED_HEADS = [f"2_Dense_{d}/*" for d in (256, 768, 2048, 4096, 6144, 8192)] + ["2_Dense/*"]
EMBEDDINGS = PROCESSED / "embeddings.npz"


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:24]


def embed(texts: list[str], device: str | None = None, batch_size: int = 8) -> np.ndarray:
    from huggingface_hub import snapshot_download
    from sentence_transformers import SentenceTransformer

    path = snapshot_download(
        ENCODER, revision=ENCODER_REVISION, ignore_patterns=["*.bin", *_UNUSED_HEADS]
    )
    model = SentenceTransformer(path, trust_remote_code=True, device=device)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True)


def embedding_table(texts: list[str], device: str | None = None) -> dict[str, np.ndarray]:
    table: dict[str, np.ndarray] = {}
    if EMBEDDINGS.exists():
        with np.load(EMBEDDINGS) as saved:
            table = {key: saved[key] for key in saved.files}
    missing = sorted({t for t in texts if text_key(t) not in table})
    if missing:
        for text, vector in zip(missing, embed(missing, device)):
            table[text_key(text)] = vector
        EMBEDDINGS.parent.mkdir(parents=True, exist_ok=True)
        np.savez(EMBEDDINGS, **table)
    return table


def items(prompt: str) -> set[str]:
    """The quoted item names in a question, before its answer instructions."""
    return set(re.findall(r'"([^"]+)"', prompt.split("?")[0]))


def shares_item(a: str, b: str) -> bool:
    return bool(items(a) & items(b))


def rank(query: dict, entries: list[dict], table: dict[str, np.ndarray], k: int) -> list[dict]:
    """Returns the k nearest entries in the query's own memory, nearest first."""
    pool = [e for e in entries if e["group"] == query["group"] and e["prompt"] != query["prompt"]]
    if len(pool) < k:
        raise ValueError(f"{query['question_id']}: only {len(pool)} candidates")
    target = table[text_key(query["prompt"])]
    matrix = np.stack([table[text_key(e["prompt"])] for e in pool])
    distances = ((matrix - target) ** 2).sum(axis=1)
    order = np.argsort(distances, kind="stable")[:k]
    return [
        {"entry_id": pool[i]["entry_id"], "rank": r, "distance": float(distances[i])}
        for r, i in enumerate(order)
    ]


def build(questions: list[dict], memory: list[dict], k: int, device=None) -> list[dict]:
    texts = [q["prompt"] for q in questions] + [e["prompt"] for e in memory]
    table = embedding_table(texts, device)
    return [
        {"question_id": q["question_id"], "candidates": rank(q, memory, table, k)}
        for q in questions
    ]
