"""LoRA fine-tuning of d3-mini on the consensus scores.

d3 ships for inference only: its runtime refuses train() and runs under
inference_mode. This reuses the runtime's own prompt, noncausal forward pass and
readout, and trains low-rank adapters inside the backbone's linear layers. The
released backbone and readout weights never change.
"""

import json
import math
import random
from pathlib import Path

from critique_retrieval.config import D3_MODELS, SEED
from critique_retrieval.io import read_jsonl
from critique_retrieval.selection import QUESTION

HUB = "vllm-sr/d3-mini"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
ADAPTER = "adapter.safetensors"
META = "adapter.json"


def load_runtime(hub: str):
    """The released model at its pinned commit, loaded from the local snapshot."""
    from huggingface_hub import snapshot_download
    from transformers import AutoModel

    path = snapshot_download(hub, revision=D3_MODELS[hub], ignore_patterns=["assets/*"])
    return AutoModel.from_pretrained(path, trust_remote_code=True)


def add_adapters(runtime, rank: int, alpha: int) -> list:
    """Injects LoRA into the text layers in place, so the runtime's encoder runs through it."""
    from peft import LoraConfig, inject_adapter_in_model

    config = LoraConfig(r=rank, lora_alpha=alpha, lora_dropout=0.0, target_modules=TARGETS)
    inject_adapter_in_model(config, runtime.backbone.language_model)
    runtime.backbone.language_model.to(runtime.device)
    params = [p for n, p in runtime.backbone.language_model.named_parameters() if "lora_" in n]
    if not params:
        raise ValueError("no LoRA layers were added: the target module names did not match")
    for p in params:
        p.requires_grad_(True)
    return params


def encode(runtime, rows: list[dict]) -> list[tuple[list[int], float]]:
    """Each row's prompt tokens, exactly as the runtime builds them, and its target P(helpful)."""
    items = []
    for row in rows:
        prepared = runtime.prepare(row["state"], QUESTION)
        if "helpful" not in prepared.sequences:
            raise ValueError(f"{row['question_id']}: {prepared.errors.get('helpful')}")
        items.append((prepared.sequences["helpful"], row["gold"]["helpful"]["probabilities"]["true"]))
    return items


def logits(runtime, sequences: list[list[int]]):
    """[false, true] logits for a left-padded batch, as the runtime's plain text path computes them."""
    torch = runtime.torch
    width = max(len(s) for s in sequences)
    ids = torch.full((len(sequences), width), runtime.pad_id, dtype=torch.long)
    mask = torch.zeros((len(sequences), width), dtype=torch.long)
    for i, sequence in enumerate(sequences):
        ids[i, width - len(sequence):] = torch.as_tensor(sequence, dtype=torch.long)
        mask[i, width - len(sequence):] = 1
    ids, mask = ids.to(runtime.device), mask.to(runtime.device)
    embeds = runtime.backbone.get_input_embeddings()(ids)
    hidden = runtime.encoder(embeds, mask)[:, -1]
    return hidden.float() @ runtime.readout[:2].float().T


def soft_loss(scores, targets, temperature: float = 1.0):
    """Cross-entropy against the soft target [1 - p, p]."""
    import torch

    log_probs = torch.log_softmax(scores / temperature, dim=-1)
    return -(targets * log_probs[:, 1] + (1 - targets) * log_probs[:, 0]).mean()


def fit_temperature(scores, targets) -> float:
    """One temperature that minimizes the soft cross-entropy on held-out rows."""
    import torch

    log_t = torch.zeros((), requires_grad=True)
    optimizer = torch.optim.LBFGS([log_t], lr=0.1, max_iter=100)

    def closure():
        optimizer.zero_grad()
        loss = soft_loss(scores, targets, log_t.exp())
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_t.exp().clamp(0.05, 20.0))


def _predict(runtime, items, batch: int):
    import torch

    scores = []
    with torch.no_grad():
        for start in range(0, len(items), batch):
            scores.append(logits(runtime, [s for s, _ in items[start:start + batch]]).cpu())
    targets = torch.tensor([t for _, t in items])
    return torch.cat(scores), targets


def _report(scores, targets, temperature: float = 1.0) -> dict:
    probs = (scores / temperature).softmax(-1)[:, 1]
    return {
        "loss": round(float(soft_loss(scores, targets, temperature)), 4),
        "accuracy": round(float(((probs > 0.5) == (targets > 0.5)).float().mean()), 4),
        "mean_abs_error": round(float((probs - targets).abs().mean()), 4),
    }


def train(data: Path, output: Path, epochs: int, micro_batch: int, grad_accum: int,
          lr: float, rank: int, alpha: int) -> dict:
    import torch
    from safetensors.torch import save_file

    model = load_runtime(HUB)
    runtime = model.runtime
    params = add_adapters(runtime, rank, alpha)
    train_items = encode(runtime, read_jsonl(data / "train.jsonl"))
    val_items = encode(runtime, read_jsonl(data / "val.jsonl"))
    calib_items = encode(runtime, read_jsonl(data / "calib.jsonl"))
    before = _report(*_predict(runtime, val_items, micro_batch * 2))
    print(f"train {len(train_items)}, val {len(val_items)}, calib {len(calib_items)}; val before {before}", flush=True)

    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    per_epoch = math.ceil(len(train_items) / (micro_batch * grad_accum))
    total = per_epoch * epochs
    warmup = max(1, total // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: min(1.0, (step + 1) / warmup) * max(0.0, (total - step) / max(1, total - warmup))
    )
    rng = random.Random(SEED)
    history = []
    for epoch in range(epochs):
        order = list(range(len(train_items)))
        rng.shuffle(order)
        batches = [order[i:i + micro_batch] for i in range(0, len(order), micro_batch)]
        running, updates = [], 0
        for n, batch in enumerate(batches, start=1):
            scores = logits(runtime, [train_items[i][0] for i in batch])
            targets = torch.tensor([train_items[i][1] for i in batch], device=scores.device)
            loss = soft_loss(scores, targets)
            (loss / grad_accum).backward()
            running.append(float(loss))
            if n % grad_accum == 0 or n == len(batches):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad(set_to_none=True)
                updates += 1
                if updates % 20 == 0:
                    print(f"epoch {epoch + 1} update {updates}/{per_epoch} loss {sum(running[-grad_accum * 20:]) / len(running[-grad_accum * 20:]):.4f}", flush=True)
        val = _report(*_predict(runtime, val_items, micro_batch * 2))
        history.append({"epoch": epoch + 1, "train_loss": round(sum(running) / len(running), 4), "val": val})
        print(history[-1], flush=True)

    temperature = fit_temperature(*_predict(runtime, calib_items, micro_batch * 2))
    after = _report(*_predict(runtime, val_items, micro_batch * 2), temperature)
    output.mkdir(parents=True, exist_ok=True)
    state = {n: p.detach().cpu().contiguous() for n, p in runtime.backbone.language_model.named_parameters() if "lora_" in n}
    save_file(state, str(output / ADAPTER))
    result = {
        "hub": HUB, "revision": D3_MODELS[HUB], "rank": rank, "alpha": alpha, "targets": TARGETS,
        "epochs": epochs, "micro_batch": micro_batch, "grad_accum": grad_accum, "lr": lr,
        "temperature": temperature, "val_before": before, "val_after": after, "history": history,
        "trainable_parameters": sum(p.numel() for p in params),
    }
    (output / META).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_tuned(adapter_dir: Path):
    """The released model with a trained adapter and its fitted temperature."""
    from safetensors.torch import load_file

    meta = json.loads((adapter_dir / META).read_text(encoding="utf-8"))
    if meta["revision"] != D3_MODELS[meta["hub"]]:
        raise ValueError("the adapter was trained on a different commit of the model")
    model = load_runtime(meta["hub"])
    runtime = model.runtime
    add_adapters(runtime, meta["rank"], meta["alpha"])
    state = load_file(str(adapter_dir / ADAPTER))
    missing, unexpected = runtime.backbone.language_model.load_state_dict(state, strict=False)
    lora_missing = [k for k in missing if "lora_" in k]
    if lora_missing or unexpected:
        raise ValueError(f"adapter mismatch: missing {lora_missing[:3]}, unexpected {unexpected[:3]}")
    runtime.temperature = meta["temperature"]
    return model
