import json

import pandas as pd
import torch  # noqa: F401  must load before faiss (pipeline.rag_utils) or torch segfaults on macOS

from pipeline.rag_utils import RAG_Pipeline_DF
from retrieval import data

OUT = data.ROOT / "logs/retrieval/steam_stella_rank.json"


def main():
    questions, memory = data.load_steam()
    ranks = {}
    for user in range(1, 11):
        group = f"steam_sample_{user}/"
        train = pd.DataFrame.from_dict({m: v for m, v in memory.items() if m.startswith(group)}, orient="index")
        rag = RAG_Pipeline_DF(train, "prompt")
        for q in questions:
            if q["id"].startswith(group):
                ranks[q["id"]] = [m for _, m in rag.search(q["prompt"], k=len(q["pool"]))]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(ranks))


if __name__ == "__main__":
    main()
