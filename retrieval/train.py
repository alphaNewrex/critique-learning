import json
import math
import random
import statistics
import sys
from collections import defaultdict

import laya
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from laya.train import (
    TrainConfig,
    items_from_rows,
    load_checkpoint,
    save_checkpoint,
    train_model,
)
from tqdm import tqdm
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

from retrieval import data, pairs

OUT = data.ROOT / "logs/retrieval/models"
LAYA, LAYA_REVISION = "convaiinnovations/laya", "7b928d828b7b0e022f929d9bd2e44165aa270148"
BERT = "answerdotai/ModernBERT-large"
EPOCHS = 3
BATCH = 16
FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def report(rows, scores, no_memory):
    ranks = json.loads(data.RANKS.read_text(encoding="utf-8"))
    candidates = defaultdict(list)
    for row, score in zip(rows, scores):
        candidates[row["question"]].append((score, -ranks[row["question"]].index(row["entry"]), row))
    top10 = [[t for t in c if t[1] > -10] for c in candidates.values()]
    picks = {
        "learned": [max(c, key=lambda t: t[:2])[2] for c in candidates.values()],
        "learned in top-10": [max(c, key=lambda t: t[:2])[2] for c in top10],
        "stella top-1": [max(c, key=lambda t: t[1])[2] for c in candidates.values()],
        "oracle": [max(c, key=lambda t: (t[2]["correct"], t[2]["p"]))[2] for c in candidates.values()],
        "oracle in top-10": [max(c, key=lambda t: (t[2]["correct"], t[2]["p"]))[2] for c in top10],
    }
    out = {
        "no memory": [statistics.fmean(no_memory[q][i] for q in candidates) for i in (0, 1)],
        "random": [statistics.fmean(statistics.fmean(t[2][k] for t in c) for c in candidates.values()) for k in ("correct", "p")],
    }
    for name, chosen in picks.items():
        out[name] = [statistics.fmean(r[k] for r in chosen) for k in ("correct", "p")]
    result: dict = {name: {"accuracy": round(a, 3), "p_correct": round(p, 3)} for name, (a, p) in out.items()}
    for name in ("learned", "learned in top-10"):
        matched = list(zip(picks[name], picks["stella top-1"]))
        result[name]["vs stella"] = {
            "questions": len(matched),
            "only learned right": sum(a["correct"] and not s["correct"] for a, s in matched),
            "only stella right": sum(s["correct"] and not a["correct"] for a, s in matched),
        }
    return result


def train_laya(rows, fold):
    base = snapshot_download(LAYA, revision=LAYA_REVISION, allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"])
    question = {"correct": {"type": "noul", "instructions": pairs.QUESTION}}

    def scores(path):
        answers = laya.load(path, device=DEVICE.type).predict_batch([r["text"] for r in rows["val"]], question, batch_size=BATCH)
        return [a["answers"]["correct"]["noul"] for a in answers]

    model, tok, cfg = load_checkpoint(base)
    model.to(DEVICE)
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    train = [{"state": r["text"], "questions": question, "gold": {"correct": {"probabilities": {"false": 1 - r["p"], "true": r["p"]}}}} for r in rows["train"]]
    items, _ = items_from_rows(tok, train, max_len, head_max_len)
    config = TrainConfig(epochs=EPOCHS, loss="soft-ce", micro_batch=BATCH, grad_accum=1, calib_frac=0.0, seed=0)

    def save(epoch, _loss):
        save_checkpoint(model, tok, dict(cfg, max_len=max_len, head_max_len=head_max_len), str(OUT / f"laya/fold{fold}/epoch{epoch + 1}"))

    train_model(model, tok, items, config, DEVICE, max_len, head_max_len, on_epoch_end=save)
    return {epoch: scores(str(OUT / f"laya/fold{fold}/epoch{epoch}") if epoch else base) for epoch in range(EPOCHS + 1)}


def train_bert(rows, fold):
    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=1).to(DEVICE)
    model.gradient_checkpointing_enable()
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = EPOCHS * math.ceil(len(rows["train"]) / BATCH)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)

    def encode(batch):
        return tok([r["text"] for r in batch], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEVICE)

    rng = random.Random(0)
    scores = {}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        train = rows["train"][:]
        rng.shuffle(train)
        for i in tqdm(range(0, len(train), BATCH), desc=f"epoch {epoch}"):
            batch = train[i:i + BATCH]
            logits = model(**encode(batch)).logits.squeeze(-1)
            F.binary_cross_entropy_with_logits(logits, torch.tensor([r["p"] for r in batch], device=DEVICE)).backward()
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        model.eval()
        with torch.no_grad():
            scores[epoch] = [s for i in range(0, len(rows["val"]), BATCH) for s in model(**encode(rows["val"][i:i + BATCH])).logits.squeeze(-1).tolist()]
    model.save_pretrained(OUT / f"bert/fold{fold}")
    tok.save_pretrained(OUT / f"bert/fold{fold}")
    return scores


def cross_validate(kind):
    rows, scores, no_memory = [], defaultdict(list), {}
    for fold in range(FOLDS):
        fold_rows, no_memory = pairs.load(fold)
        rows += fold_rows["val"]
        for epoch, s in json.loads((OUT / f"{kind}_fold{fold}.json").read_text(encoding="utf-8")).items():
            scores[epoch] += s
    return {epoch: report(rows, s, no_memory) for epoch, s in scores.items()}


def main(kind, fold):
    if fold == "cv":
        results = cross_validate(kind)
    else:
        torch.manual_seed(0)
        rows, no_memory = pairs.load(int(fold))
        scores = {"laya": train_laya, "bert": train_bert}[kind](rows, int(fold))
        (OUT / f"{kind}_fold{fold}.json").write_text(json.dumps(scores), encoding="utf-8")
        results = {epoch: report(rows["val"], s, no_memory) for epoch, s in scores.items()}
    (OUT / f"{kind}_{fold}_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
