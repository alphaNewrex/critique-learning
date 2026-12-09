import json
import random
import statistics
import sys
from collections import defaultdict
from typing import Any

import torch
from huggingface_hub import snapshot_download
from laya.common import collate_items
from laya.train import encode_item, items_from_rows, load_checkpoint
from tqdm import tqdm
from transformers.models.auto.modeling_auto import AutoModelForSequenceClassification
from transformers.models.auto.tokenization_auto import AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup

from retrieval import data, pairs

SCORES = data.ROOT / "logs/retrieval/scores"
REPORTS = data.ROOT / "logs/retrieval/reports"
MODELS = data.ROOT / "logs/retrieval/models"
LAYA, LAYA_REVISION = "convaiinnovations/laya", "7b928d828b7b0e022f929d9bd2e44165aa270148"
BERT = "answerdotai/ModernBERT-large"
EPOCHS = 3
FOLDS = 5
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


def report(rows, scores, no_memory):
    candidates = defaultdict(list)
    for row, score in zip(rows, scores):
        candidates[row["question"]].append((score, -row["rank"], row))
    top10 = [[t for t in c if t[1] >= -10] for c in candidates.values()]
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


def laya():
    model, tok, cfg = load_checkpoint(snapshot_download(LAYA, revision=LAYA_REVISION, allow_patterns=["rl_agent_config.json", "model.safetensors", "tokenizer/*", "encoder/*"]))
    encoder: Any = model.encoder
    encoder.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    max_len, head_max_len = cfg.get("max_len", 512), cfg.get("head_max_len", 192)
    question = {"correct": {"type": "noul", "instructions": pairs.QUESTION}}
    gold = {"correct": {"probabilities": {"false": 0.5, "true": 0.5}}}

    def score(rows):
        items, _ = items_from_rows(tok, [{"state": r["text"], "questions": question, "gold": gold} for r in rows], max_len, head_max_len)
        batch: Any = collate_items([[encode_item(tok, it, max_len, head_max_len) for it in items]], tok.pad_token_id)
        logits, _ = model(*(batch[k].to(DEVICE) for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")))
        return logits[:, 1] - logits[:, 0]

    params = dict(model.named_parameters())
    return model, score, [
        {"params": [p for n, p in params.items() if n.startswith("encoder.")], "lr": 2.5e-5},
        {"params": [p for n, p in params.items() if not n.startswith("encoder.")], "lr": 1e-4},
    ]


def bert():
    tok = AutoTokenizer.from_pretrained(BERT)
    model = AutoModelForSequenceClassification.from_pretrained(BERT, num_labels=1)
    model.gradient_checkpointing_enable()

    def score(rows):
        encoded = tok([r["text"] for r in rows], truncation=True, max_length=512, padding=True, return_tensors="pt").to(DEVICE)
        return model(**encoded).logits.squeeze(-1)

    return model, score, [{"params": list(model.parameters()), "lr": 2e-5}]


def train(kind, rows, save=None):
    model, score, groups = {"laya": laya, "bert": bert}[kind]()
    model.to(DEVICE)
    by_question = defaultdict(list)
    for r in rows["train"]:
        by_question[r["question"]].append(r)
    questions = list(by_question.values())
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    steps = EPOCHS * len(questions)
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    rng = random.Random(0)
    scores = {}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        rng.shuffle(questions)
        for group in tqdm(questions, desc=f"epoch {epoch}"):
            p = torch.tensor([r["p"] for r in group], device=DEVICE)
            with torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
                logits = score(group)
            loss = -(p / p.sum() * torch.log_softmax(logits.float(), 0)).sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        model.eval()
        with torch.no_grad(), torch.autocast(DEVICE.type, dtype=torch.bfloat16, enabled=DEVICE.type == "cuda"):
            scores[epoch] = [s for i in range(0, len(rows["val"]), 24) for s in score(rows["val"][i:i + 24]).float().tolist()]
    if save:
        save.parent.mkdir(exist_ok=True)
        torch.save(model.state_dict(), save)
    return scores


def cross_validate(name, size):
    rows, scores, no_memory = [], defaultdict(list), {}
    for fold in range(FOLDS):
        fold_rows, no_memory = pairs.load(fold, size)
        rows += fold_rows["val"]
        for epoch, s in json.loads((SCORES / f"{name}_fold{fold}.json").read_text(encoding="utf-8")).items():
            scores[epoch] += s
    return {epoch: report(rows, s, no_memory) for epoch, s in scores.items()}


def main(kind, fold, size, flip=""):
    name = f"{kind}{'_flip' if flip else ''}_n{size}"
    if fold == "cv":
        results = cross_validate(name, int(size))
    else:
        torch.manual_seed(0)
        rows, no_memory = pairs.load(fold if fold == "test" else int(fold), int(size), bool(flip))
        scores = train(kind, rows, MODELS / f"{name}.pt" if fold == "test" else None)
        (SCORES / f"{name}_fold{fold}.json").write_text(json.dumps(scores), encoding="utf-8")
        if fold == "test":
            return
        results = {epoch: report(rows["val"], s, no_memory) for epoch, s in scores.items()}
    (REPORTS / f"{name}_{fold}_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
