"""Fine-tunes Laya on the consensus scores and calibrates it on our own calib split.

Laya's trainer would hold out random rows for calibration, splitting questions
across train and calib. This turns that off and fits temperatures on calib.jsonl,
which holds whole questions only. val.jsonl is the held-out evaluation.
"""

import json
from pathlib import Path

from critique_retrieval.config import LAYA_MAX_TOKENS
from critique_retrieval.io import read_jsonl

HEAD_MAX_TOKENS = 256


def calibration_pairs(rows: list[dict]) -> list[tuple]:
    """`(state, questions, targets)` in the option order Laya scores them."""
    from laya.train import target_from_gold, to_internal

    pairs = []
    for row in rows:
        targets = {
            qid: target_from_gold(to_internal(qid, question), row["gold"][qid])
            for qid, question in row["questions"].items()
        }
        pairs.append((row["state"], row["questions"], targets))
    return pairs


def run(data: Path, model_dir: Path, output_dir: Path, epochs: int, micro_batch: int, grad_accum: int) -> dict:
    import laya
    from laya.calibrate import records_from_labeled
    from laya.train import TrainConfig, finetune

    config = TrainConfig(
        epochs=epochs,
        micro_batch=micro_batch,
        grad_accum=grad_accum,
        calib_frac=0.0,
        max_len=LAYA_MAX_TOKENS,
        head_max_len=HEAD_MAX_TOKENS,
        eval_data=str(data / "val.jsonl"),
    )
    summary = finetune(str(data / "train.jsonl"), str(model_dir), str(output_dir), config)

    agent = laya.load(str(output_dir))
    records = records_from_labeled(agent, calibration_pairs(read_jsonl(data / "calib.jsonl")))
    fitted = agent.fit_temperatures(records)
    agent.save_calibration(str(output_dir / "calibration.json"))

    result = {
        "train_items": summary["train_items"],
        "epoch_loss": summary["epoch_loss"],
        "val": summary["train_report"]["comparison"],
        "val_mode": summary["train_report"]["eval_mode"],
        "calib_records": len(records),
        "temperature": fitted["temperature"],
    }
    (output_dir / "run_summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
