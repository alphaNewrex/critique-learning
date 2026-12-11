import argparse
import json
import os
import sys
from pathlib import Path

from critique_retrieval import answering, judging, labeling, memory, pairs, shortlist
from critique_retrieval.config import (
    ANSWER_MODEL,
    CORE_TASKS,
    D3_MODELS,
    ITEM_DISJOINT_TASKS,
    LABEL_MODELS,
    LABELS,
    LAYA,
    LAYA_MAX_TOKENS,
    LAYA_REVISION,
    PROCESSED,
    ROOT,
    SHORTLIST_SIZE,
)
from critique_retrieval.io import read_jsonl, write_jsonl
from critique_retrieval.prompts import SCORING_QUESTION, pair_text

QUESTIONS = PROCESSED / "questions.jsonl"
MEMORY = PROCESSED / "memory.jsonl"
SHORTLISTS = PROCESSED / "shortlists.jsonl"
RESPONSES = LABELS / "responses.jsonl"
JUDGMENTS = LABELS / "judgments.jsonl"
ANSWERS = LABELS / "answers.jsonl"
TEST_ANSWERS = LABELS / "test_answers.jsonl"
CRITIQUES = LABELS / "critiques.jsonl"
LAYA_SCORES = LABELS / "laya_scores"


def build(_):
    questions, entries = memory.build(ROOT)
    print(f"{write_jsonl(QUESTIONS, questions)} questions, {write_jsonl(MEMORY, entries)} memory entries")


def make_shortlists(args):
    rows = shortlist.build(read_jsonl(QUESTIONS), read_jsonl(MEMORY), SHORTLIST_SIZE, args.device)
    print(f"{write_jsonl(SHORTLISTS, rows)} short lists")


def _labeling_calls():
    return labeling.plan_calls(read_jsonl(QUESTIONS), read_jsonl(SHORTLISTS), read_jsonl(MEMORY))


def tokens(_):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    # Transformers doesn't recognize Laya's config, so read the tokenizer file directly.
    tokenizer = Tokenizer.from_file(
        hf_hub_download(LAYA, "tokenizer/tokenizer.json", revision=LAYA_REVISION)
    )
    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS)}
    entries = {e["entry_id"]: e for e in read_jsonl(MEMORY)}
    extra = len(tokenizer.encode(SCORING_QUESTION).ids)
    lengths: dict[str, list[int]] = {}
    for row in read_jsonl(SHORTLISTS):
        question = questions[row["question_id"]]
        for candidate in row["candidates"]:
            text = pair_text(question["prompt"], entries[candidate["entry_id"]])
            size = len(tokenizer.encode(text).ids) + extra
            lengths.setdefault(question["task"], []).append(size)
    for task, values in lengths.items():
        values.sort()
        over = sum(v > LAYA_MAX_TOKENS for v in values)
        print(f"{task}: pairs={len(values)} median={values[len(values) // 2]} max={values[-1]} over_{LAYA_MAX_TOKENS}={over}")


def label(args):
    calls = _labeling_calls()
    if args.tasks:
        calls = [c for c in calls if c["task"] in args.tasks]
    if args.limit:
        calls = calls[: args.limit]
    print(json.dumps(labeling.estimate(calls)))
    if not args.run:
        print("dry run: pass --run to call the API")
        return
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set")
    from openai import OpenAI

    result = labeling.run(OpenAI(max_retries=5, timeout=60), calls, RESPONSES, args.workers)
    print(json.dumps(result))
    if result["failed"]:
        sys.exit("some calls failed: rerun to retry them")


def judge(args):
    tasks = judging.build_tasks(read_jsonl(QUESTIONS), read_jsonl(SHORTLISTS), read_jsonl(MEMORY))
    if args.tasks:
        tasks = [t for t in tasks if t["task"] in args.tasks]
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} questions for {args.model}")
    if not args.run:
        print("dry run: pass --run to call Devin")
        return
    result = judging.run(tasks, args.model, JUDGMENTS, args.workers)
    print(json.dumps(result))
    if result["failed"]:
        sys.exit("some questions failed: rerun to retry them")


def compare(args):
    report_data = judging.compare(read_jsonl(JUDGMENTS), read_jsonl(SHORTLISTS), args.models)
    print(json.dumps(report_data, indent=2))


def room(args):
    questions = read_jsonl(QUESTIONS)
    picks = judging.consensus(read_jsonl(JUDGMENTS), list(LABEL_MODELS))
    calls = answering.plan_room_check(
        questions, read_jsonl(SHORTLISTS), read_jsonl(MEMORY), picks, CORE_TASKS, ANSWER_MODEL
    )
    if args.limit:
        calls = calls[: args.limit]
    print(f"{len(calls)} calls on {ANSWER_MODEL}")
    if args.run:
        result = answering.run(answering.azure_client(), calls, ANSWERS, args.workers)
        print(json.dumps(result))
    print(json.dumps(answering.summarize(read_jsonl(ANSWERS)), indent=2))


def _test_like_exclude(questions: dict, entries: dict):
    """True for examples naming one of the question's items, which test never offers."""
    return lambda q, e: questions[q]["task"] in ITEM_DISJOINT_TASKS and shortlist.shares_item(
        questions[q]["prompt"], entries[e]["prompt"]
    )


def score(args):
    from critique_retrieval import selection

    if args.adapter:
        from critique_retrieval import d3_lora

        adapter = args.adapter.resolve()
        model, distance_weight, temperature = d3_lora.load_tuned(adapter)
        agent, name = selection.SystemOne(model), adapter.name
    elif args.hub:
        from critique_retrieval import d3_lora

        agent, name = selection.SystemOne(d3_lora.load_runtime(args.hub)), args.hub.split("/")[-1]
    else:
        import laya

        model_dir = args.model_dir.resolve()
        agent = laya.load(str(model_dir), calibration=str(model_dir / "calibration.json"))
        name = model_dir.name
    records = read_jsonl(JUDGMENTS)
    val = {
        q for q, split in pairs.assign_splits(sorted(judging.consensus(records, list(LABEL_MODELS)))).items()
        if split == "val"
    }
    keep = lambda q: q["question_id"] in val or (q["split"] == "test" and q["task"] in CORE_TASKS)
    shortlists = read_jsonl(SHORTLISTS)
    rows = selection.score(agent, read_jsonl(QUESTIONS), shortlists, read_jsonl(MEMORY), keep)
    if args.adapter and distance_weight:
        rows = d3_lora.add_distance(rows, shortlists, distance_weight, temperature)
    print(f"{write_jsonl(LAYA_SCORES / f'{name}.jsonl', rows)} short lists scored")
    pick_report(rows)


def train_d3(args):
    from critique_retrieval import d3_lora

    result = d3_lora.train(
        args.data.resolve(), args.output.resolve(), args.epochs, args.micro_batch,
        args.grad_accum, args.lr, args.rank, args.alpha,
        args.listwise, args.sharpness, args.distance, SHORTLISTS,
    )
    keys = ("val_before", "val_after", "temperature", "distance_weight", "trainable_parameters")
    print(json.dumps({k: result[k] for k in keys if k in result}, indent=2))


def pick_report(rows):
    from critique_retrieval import selection

    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS)}
    entries = {e["entry_id"]: e for e in read_jsonl(MEMORY)}
    exclude = _test_like_exclude(questions, entries)
    consensus = judging.consensus(read_jsonl(JUDGMENTS), list(LABEL_MODELS), exclude)
    print(json.dumps(selection.pick_report(rows, consensus, read_jsonl(SHORTLISTS), exclude), indent=2))


def evaluate(args):
    # Each scored model adds a condition named after its run folder, or its Hub name for d3.
    picks = {
        (f"laya:{path.stem}" if path.stem.startswith("laya") else path.stem):
            {r["question_id"]: r["scores"] for r in read_jsonl(path)}
        for path in sorted(LAYA_SCORES.glob("*.jsonl"))
        if not args.picks or path.stem in args.picks
    }
    memory = read_jsonl(PROCESSED / f"memory_{args.memory}.jsonl" if args.memory else MEMORY)
    calls = answering.plan_test(
        read_jsonl(QUESTIONS), read_jsonl(SHORTLISTS), memory, CORE_TASKS, ANSWER_MODEL, picks
    )
    if args.memory:
        # Rewritten memory is a separate experiment, so its conditions carry the memory's name.
        calls = [{**c, "condition": f"{c['condition']}|{args.memory}"} for c in calls if c["condition"] != "no_memory"]
    if args.limit:
        calls = calls[: args.limit]
    print(f"{len(calls)} calls on {ANSWER_MODEL}")
    if args.run:
        result = answering.run(answering.azure_client(), calls, TEST_ANSWERS, args.workers)
        print(json.dumps(result))
    if TEST_ANSWERS.exists():
        print(json.dumps(answering.summarize(read_jsonl(TEST_ANSWERS)), indent=2))


def critique(args):
    from critique_retrieval import critiques

    memory = [e for e in read_jsonl(MEMORY) if e["task"] in CORE_TASKS]
    answers = {r["question_id"]: r for r in read_jsonl(ANSWERS) if r["condition"] == "no_memory"}
    print(f"{len(memory)} entries to critique with {args.model}")
    if args.run:
        print(json.dumps(critiques.run(memory, answers, args.model, CRITIQUES, args.workers)))
    if CRITIQUES.exists():
        rewritten = critiques.rewrite_memory(memory, read_jsonl(CRITIQUES), args.model)
        out = PROCESSED / f"memory_{args.model}.jsonl"
        print(f"{write_jsonl(out, rewritten)} entries written to {out.name}")


def outcomes(args):
    questions = read_jsonl(QUESTIONS)
    by_id = {q["question_id"]: q for q in questions}
    memory = read_jsonl(PROCESSED / f"memory_{args.memory}.jsonl")
    entries = {e["entry_id"]: e for e in memory}
    exclude = _test_like_exclude(by_id, {e["entry_id"]: e for e in read_jsonl(MEMORY)})
    calls = answering.plan_outcomes(
        questions, read_jsonl(SHORTLISTS), memory, CORE_TASKS, ANSWER_MODEL, args.samples, exclude
    )
    log = LABELS / f"outcomes_{args.memory}.jsonl"
    print(f"{len(calls)} calls on {ANSWER_MODEL}")
    if args.run:
        print(json.dumps(answering.run(answering.azure_client(), calls, log, args.workers)))
    if not log.exists():
        return
    rates = answering.outcome_rates(read_jsonl(log))
    # The same question splits as the judge-label files, so val and calib stay comparable.
    splits = pairs.assign_splits(sorted(judging.consensus(read_jsonl(JUDGMENTS), list(LABEL_MODELS))))
    blank = {"prompt": "(no past example)", "response": "", "reflection": ""}
    rows = {}
    for question_id, by_entry in sorted(rates.items()):
        for entry_id, rate in sorted(by_entry.items()):
            example = blank if entry_id == answering.NO_MEMORY else entries[entry_id]
            rows.setdefault(splits[question_id], []).append({
                "state": pair_text(by_id[question_id]["prompt"], example),
                "questions": {"helpful": {"type": "noul", "instructions": SCORING_QUESTION}},
                "gold": {"helpful": {"probabilities": {"false": 1 - rate, "true": rate}}},
                "question_id": question_id,
                "entry_id": entry_id,
            })
    for split, split_rows in rows.items():
        print(f"{split}: {write_jsonl(PROCESSED / f'outcomes_{args.memory}' / f'{split}.jsonl', split_rows)} rows")


def robust(args):
    from scipy.stats import binomtest

    from critique_retrieval import shuffle

    questions = read_jsonl(QUESTIONS)
    candidates = {s["question_id"]: [c["entry_id"] for c in s["candidates"]] for s in read_jsonl(SHORTLISTS)}
    examples = {}
    for condition in args.conditions:
        if condition == "no_memory":
            examples[condition] = {q: [] for q in candidates}
        elif condition in ("top3", "top5"):
            examples[condition] = {q: ids[: int(condition[3:])] for q, ids in candidates.items()}
        else:
            # "name@3" shows the model's 3 best, as in evaluate; plain "name" shows its best.
            name, _, k = condition.partition("@")
            scores = {r["question_id"]: r["scores"] for r in read_jsonl(LAYA_SCORES / f"{name}.jsonl")}
            examples[condition] = {
                q: sorted(sorted(s), key=lambda e, s=s: -s[e])[: int(k or 1)] for q, s in scores.items()
            }
    kinds = ("repeat",) if args.repeats_only else ("shuffle", "repeat")
    calls = answering.plan_robust(
        questions, read_jsonl(SHORTLISTS), read_jsonl(MEMORY), CORE_TASKS, ANSWER_MODEL, examples, kinds
    )
    print(f"{len(calls)} calls on {ANSWER_MODEL}")
    if args.run:
        print(json.dumps(answering.run(answering.azure_client(), calls, TEST_ANSWERS, args.workers)))
    records = read_jsonl(TEST_ANSWERS)
    by_id = {q["question_id"]: q for q in questions}
    for condition in args.conditions:
        for task, rows in sorted(shuffle.ensembles(records, condition, by_id).items()):
            line = {kind: round(sum(r[kind] for r in rows.values()) / len(rows), 3) for kind in ("single", "shuffle", "repeat")}
            for kind in ("shuffle", "repeat"):
                wins = sum(r[kind] and not r["single"] for r in rows.values())
                losses = sum(r["single"] and not r[kind] for r in rows.values())
                line[f"{kind}_vs_single"] = f"{wins}-{losses} p={binomtest(wins, wins + losses).pvalue:.3f}" if wins + losses else "0-0"
            print(json.dumps({"condition": condition, "task": task, "questions": len(rows), **line}))
    print(f"mean over {shuffle.VARIANTS} unchanged runs per question:")
    for condition in args.conditions:
        for task, means in sorted(shuffle.repeat_means(records, condition).items()):
            print(json.dumps({"condition": condition, "task": task, "questions": len(means),
                              "accuracy": round(sum(means.values()) / len(means), 3)}))


def report(_):
    records = read_jsonl(RESPONSES)
    print(json.dumps(pairs.room_report(records, read_jsonl(SHORTLISTS)), indent=2))
    print(f"unparsed responses: {sum(r['pred'] is None for r in records)} of {len(records)}")
    print(f"noise margin (95th percentile): {pairs.noise_margin(records):.4f}")


def export(args):
    records = read_jsonl(RESPONSES)
    margin = args.margin if args.margin is not None else pairs.noise_margin(records)
    labeled = pairs.build_pairs(records)
    write_jsonl(PROCESSED / "pairs.jsonl", labeled)
    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS)}
    entries = {e["entry_id"]: e for e in read_jsonl(MEMORY)}
    result = pairs.export_rows(labeled, margin, questions, entries)
    for split, rows in result["rows"].items():
        write_jsonl(PROCESSED / "laya" / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)} rows, {sum(r['expected']['helpful'] for r in rows)} helpful")
    print(f"margin {margin:.4f}: dropped {result['dropped']} of {len(labeled)} pairs")


def export_reasoned(args):
    records = read_jsonl(JUDGMENTS)
    questions = {q["question_id"]: q for q in read_jsonl(QUESTIONS)}
    entries = {e["entry_id"]: e for e in read_jsonl(MEMORY)}
    # Splits come from every scored question, so dropping entries never moves a question.
    splits = pairs.assign_splits(sorted(judging.consensus(records, list(LABEL_MODELS))))
    exclude = _test_like_exclude(questions, entries) if args.test_like else None
    picks = judging.consensus(records, list(LABEL_MODELS), exclude)
    folder = PROCESSED / ("laya_test_like" if args.test_like else "laya_reasoned")
    for split, rows in pairs.export_reasoned_rows(picks, questions, entries, splits).items():
        write_jsonl(folder / f"{split}.jsonl", rows)
        print(f"{split}: {len(rows)} rows, {len({r['question_id'] for r in rows})} questions")


def train(args):
    from critique_retrieval import finetune

    result = finetune.run(
        args.data.resolve(), args.model_dir.resolve(), args.output.resolve(),
        args.epochs, args.micro_batch, args.grad_accum,
    )
    print(json.dumps(result, indent=2))


def main():
    parser = argparse.ArgumentParser(prog="critique_retrieval")
    commands = parser.add_subparsers(required=True)
    commands.add_parser("build", help="normalize questions and memory").set_defaults(func=build)
    p = commands.add_parser("shortlist", help="find each question's ten candidates")
    p.add_argument("--device")
    p.set_defaults(func=make_shortlists)
    commands.add_parser("tokens", help="check pairs fit Laya's input limit").set_defaults(func=tokens)
    p = commands.add_parser("label", help="estimate, or with --run collect, labels")
    p.add_argument("--run", action="store_true")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=label)
    p = commands.add_parser("judge", help="estimate, or with --run collect, Devin's reasoned scores")
    p.add_argument("--model", required=True)
    p.add_argument("--run", action="store_true")
    p.add_argument("--tasks", nargs="+")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(func=judge)
    p = commands.add_parser("compare", help="measure agreement between models' reasoned scores")
    p.add_argument("--models", nargs="+", required=True)
    p.set_defaults(func=compare)
    p = commands.add_parser("room", help="measure accuracy by example choice on train questions")
    p.add_argument("--run", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=16)
    p.set_defaults(func=room)
    p = commands.add_parser("evaluate", help="run the baselines on test questions")
    p.add_argument("--run", action="store_true")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--memory", help="a rewritten memory, e.g. gemini-4-argon-medium")
    p.add_argument("--picks", nargs="*", help="score files to use as conditions; all if omitted")
    p.set_defaults(func=evaluate)
    p = commands.add_parser("score", help="score val and test short lists with a decision model")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--model-dir", type=Path, help="a fine-tuned Laya folder")
    source.add_argument("--hub", choices=sorted(D3_MODELS), help="an untrained d3 model, at its pinned commit")
    source.add_argument("--adapter", type=Path, help="a d3-mini LoRA folder from train-d3")
    p.set_defaults(func=score)
    p = commands.add_parser("train-d3", help="train LoRA adapters on d3-mini with the consensus scores")
    p.add_argument("--data", type=Path, default=PROCESSED / "laya_test_like")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--listwise", type=float, default=0.0, help="weight of the per-list loss; 0 trains pairs only")
    p.add_argument("--sharpness", type=float, default=0.1, help="label temperature of the per-list target")
    p.add_argument("--distance", action="store_true", help="learn a weight on each candidate's similarity")
    p.set_defaults(func=train_d3)
    p = commands.add_parser("critique", help="rewrite the core tasks' critiques with a stronger critic")
    p.add_argument("--model", default="gemini-4-argon-medium")
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.set_defaults(func=critique)
    p = commands.add_parser("outcomes", help="measure each candidate's effect on train questions")
    p.add_argument("--memory", default="gemini-4-argon-medium")
    p.add_argument("--samples", type=int, default=3)
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    p.set_defaults(func=outcomes)
    p = commands.add_parser("robust", help="shuffle options and vote on test questions")
    p.add_argument("--conditions", nargs="+", default=["no_memory", "top5", "d3-mini-lora-15047576"])
    p.add_argument("--run", action="store_true")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--repeats-only", action="store_true", help="skip shuffled variants")
    p.set_defaults(func=robust)
    commands.add_parser("report", help="measure room to improve on train data").set_defaults(func=report)
    p = commands.add_parser("export", help="write labeled pairs and Laya training files")
    p.add_argument("--margin", type=float)
    p.set_defaults(func=export)
    p = commands.add_parser("export-reasoned", help="write Laya training files from the consensus scores")
    p.add_argument("--test-like", action="store_true", help="drop examples naming the question's items")
    p.set_defaults(func=export_reasoned)
    p = commands.add_parser("train", help="fine-tune Laya on the consensus scores and calibrate it")
    p.add_argument("--data", type=Path, default=PROCESSED / "laya_reasoned")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models" / "laya-base")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--grad-accum", type=int, default=8)
    p.set_defaults(func=train)
    args = parser.parse_args()
    args.func(args)
