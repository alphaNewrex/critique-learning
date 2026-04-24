"""Reproduce every result under logs/ from scratch into a timestamped directory.

By default writes everything under `logs/<wallclock>/`, leaving the shipped
paper logs under `logs/main_results/`, `logs/train_size_ablation/`, and
`logs/reflection_parts_ablation/` untouched.

Stages run in sequence:

  1. <output-dir>/main_results/<model>/<dataset>/
       scripts/run_pipeline.py for the six paper models on every dataset
       under data_samples/. Writes train.csv, test.csv, time_stats.json
       (y_pred / responses for zero_shot, EP_LABEL, EP_CRIT, SEM_CRIT,
       EP+SEM_CRIT, plus the suggestibility consistency probe).

  2. Adds K=1, K=3, K=10 columns to
       <output-dir>/main_results/gpt-4o-mini-2024-07-18/<dataset>/test.csv
       via scripts/run_ablation_vary_k.py. Only run for gpt-4o-mini
       (the model swept in Table 8 of the paper).

  3. <output-dir>/train_size_ablation/<model>/<dataset>/frac_{25,50,75}/
       scripts/run_ablation_train_size.py for the three ablation models
       (gpt-4o-mini, gpt-5, gpt-oss-20b). Reuses reflections from stage 1.

  4. <output-dir>/reflection_parts_ablation/<model>/<dataset>/{local_only,global_only,full}/
       scripts/run_ablation_reflection_parts.py for the same three models.
       Reuses reflections from stage 1.

Stages 2-4 read from <output-dir>/main_results/, so by default they require
stage 1 to have produced train.csv for the relevant model. To skip stage 1
and source critiques from a previous run (e.g. the shipped paper logs),
pass --source-main-results-dir.

Usage:
    # Reproduce everything into logs/<wallclock>/
    python scripts/run_all_experiments.py

    # Pin the output directory
    python scripts/run_all_experiments.py --output-dir logs/2026-04-24_rerun

    # Only the cheap model
    python scripts/run_all_experiments.py --models gpt-4o-mini-2024-07-18

    # Skip stage 1 and reuse the shipped main_results for ablations
    python scripts/run_all_experiments.py \\
        --skip-main --skip-vary-k \\
        --source-main-results-dir logs/main_results
"""
import argparse
import datetime
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from scripts.run_pipeline import get_dataset_paths, run_all_experiments

ALL_MODELS = [
    "gpt-4o-mini-2024-07-18",
    "llama-4-scout",
    "qwen3-235b-a22b-instruct-2507",
    "gpt-5-2025-08-07",
    "gpt-oss-20b",
    "qwen3-vl-235b-a22b-thinking",
]

ABLATION_MODELS = [
    "gpt-4o-mini-2024-07-18",
    "gpt-5-2025-08-07",
    "gpt-oss-20b",
]

VARY_K_MODELS = ["gpt-4o-mini-2024-07-18"]

# Columns whose presence indicates run_pipeline.py finished a dataset end-to-end.
MAIN_DONE_COLUMNS = (
    "responses_fewshot_k5_rag_no_reflections",
    "responses_summary_reflections",
    "responses_fewshot_k5_rag_reflections",
    "responses_fewshot_k5_rag_reflections_summary",
    "responses_consistency_test_lying",
)

VARY_K_DONE_COLUMNS = (
    "responses_fewshot_k1_rag_reflections",
    "responses_fewshot_k3_rag_reflections",
    "responses_fewshot_k10_rag_reflections",
)


def _has_all_columns(test_csv: Path, columns) -> bool:
    if not test_csv.exists():
        return False
    try:
        header = pd.read_csv(test_csv, nrows=0).columns
    except Exception:
        return False
    return all(c in header for c in columns)


def stage_main(models, dataset_root, filters, main_dir, force):
    print()
    print("=" * 75)
    print(f"STAGE 1/4: main pipeline -> {main_dir}/")
    print("=" * 75)

    dataset_paths = get_dataset_paths(PROJECT_ROOT / dataset_root, filters=filters)
    total = len(dataset_paths) * len(models)
    print(f"Found {len(dataset_paths)} dataset(s): {[p.name for p in dataset_paths]}")
    print(f"{len(models)} model(s) x {len(dataset_paths)} dataset(s) = {total} run(s)")

    i = 0
    for model in models:
        model_name = model.split("/")[-1]
        for dataset_path in dataset_paths:
            i += 1
            test_csv = main_dir / model_name / dataset_path.name / "test.csv"
            if not force and _has_all_columns(test_csv, MAIN_DONE_COLUMNS):
                print(f"[main {i}/{total}] {model_name}/{dataset_path.name}: "
                      f"already complete, skipping ({test_csv})")
                continue
            print(f"\n[main {i}/{total}] {model_name}/{dataset_path.name}")
            t0 = time.time()
            run_all_experiments(dataset_path, model, output_dir=main_dir)
            print(f"  done in {time.time() - t0:.1f}s")


def stage_vary_k(models, dataset_root, filters, main_dir, force):
    print()
    print("=" * 75)
    print(f"STAGE 2/4: vary-K ablation -> appends to {main_dir}/<model>/<ds>/test.csv")
    print("=" * 75)

    dataset_paths = get_dataset_paths(PROJECT_ROOT / dataset_root, filters=filters)
    ds_names = {p.name for p in dataset_paths}

    for model in models:
        model_name = model.split("/")[-1]
        log_root = main_dir / model_name
        if not log_root.is_dir():
            print(f"[vary_k] {model_name}: missing {log_root}, skipping")
            continue

        targets = [
            p for p in sorted(log_root.iterdir())
            if p.is_dir() and (p / "train.csv").exists() and p.name in ds_names
        ]
        if not targets:
            print(f"[vary_k] {model_name}: no completed datasets to extend")
            continue

        if not force:
            todo = [
                p for p in targets
                if not _has_all_columns(p / "test.csv", VARY_K_DONE_COLUMNS)
            ]
            skipped = len(targets) - len(todo)
            if skipped:
                print(f"[vary_k] {model_name}: {skipped} already complete, "
                      f"{len(todo)} to run")
        else:
            todo = targets

        for ds_log in todo:
            cmd = [
                sys.executable,
                str(PROJECT_ROOT / "scripts" / "run_ablation_vary_k.py"),
                "--log", str(ds_log),
                "--model", model,
            ]
            print(f"\n$ {' '.join(cmd)}")
            subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def stage_train_size(models, source_main_dir, output_dir, filters):
    print()
    print("=" * 75)
    print(f"STAGE 3/4: train-size ablation -> {output_dir}/")
    print(f"            source critiques: {source_main_dir}/")
    print("=" * 75)

    for model in models:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_ablation_train_size.py"),
            "--model", model,
            "--source-dir", str(source_main_dir),
            "--output-dir", str(output_dir),
        ]
        if filters:
            cmd += ["--filter", *filters]
        print(f"\n$ {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def stage_refl_parts(models, source_main_dir, output_dir, filters):
    print()
    print("=" * 75)
    print(f"STAGE 4/4: reflection-parts ablation -> {output_dir}/")
    print(f"            source critiques: {source_main_dir}/")
    print("=" * 75)

    for model in models:
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "run_ablation_reflection_parts.py"),
            "--model", model,
            "--source-dir", str(source_main_dir),
            "--output-dir", str(output_dir),
        ]
        if filters:
            cmd += ["--filter", *filters]
        print(f"\n$ {' '.join(cmd)}")
        subprocess.run(cmd, check=True, cwd=PROJECT_ROOT)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument(
        "--output-dir", "-o",
        type=Path,
        default=PROJECT_ROOT / "logs" / datetime.datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Root output directory. Stages write to <output-dir>/{main_results,"
             "train_size_ablation,reflection_parts_ablation}/. Default: "
             "logs/<wallclock-timestamp>/.",
    )
    ap.add_argument(
        "--source-main-results-dir",
        type=Path,
        default=None,
        help="Where stages 3-4 read main-pipeline critiques from. "
             "Default: <output-dir>/main_results/. Set to logs/main_results to "
             "reuse the shipped paper logs.",
    )
    ap.add_argument(
        "--models", "-m", nargs="+", default=ALL_MODELS,
        help=f"Models for stage 1. Default: all six paper models.",
    )
    ap.add_argument(
        "--ablation-models", nargs="+", default=ABLATION_MODELS,
        help=f"Models for stages 3-4. Default: {ABLATION_MODELS}",
    )
    ap.add_argument(
        "--vary-k-models", nargs="+", default=VARY_K_MODELS,
        help=f"Models for stage 2. Default: {VARY_K_MODELS}",
    )
    ap.add_argument(
        "--dataset", "-d", default="data_samples",
        help="Dataset root for stages 1-2. Default: data_samples/",
    )
    ap.add_argument(
        "--filter", "-f", nargs="+", default=None,
        help="Optional dataset-name filter passed to run_pipeline.get_dataset_paths.",
    )
    ap.add_argument("--skip-main", action="store_true", help="Skip stage 1.")
    ap.add_argument("--skip-vary-k", action="store_true", help="Skip stage 2.")
    ap.add_argument("--skip-train-size", action="store_true", help="Skip stage 3.")
    ap.add_argument("--skip-refl-parts", action="store_true", help="Skip stage 4.")
    ap.add_argument(
        "--force", action="store_true",
        help="Re-run datasets in stages 1-2 even when their test.csv already "
             "has the expected columns. Stages 3-4 always defer to the inner "
             "scripts' own per-variant skip logic.",
    )
    args = ap.parse_args()

    output_dir = args.output_dir.resolve()
    main_dir = output_dir / "main_results"
    train_size_dir = output_dir / "train_size_ablation"
    refl_parts_dir = output_dir / "reflection_parts_ablation"
    source_main_dir = (
        args.source_main_results_dir.resolve()
        if args.source_main_results_dir is not None
        else main_dir
    )

    print(f"Output root: {output_dir}")
    print(f"Source critiques for ablations: {source_main_dir}")

    t0 = time.time()
    if not args.skip_main:
        stage_main(args.models, args.dataset, args.filter, main_dir, args.force)
    if not args.skip_vary_k:
        stage_vary_k(args.vary_k_models, args.dataset, args.filter, main_dir, args.force)
    if not args.skip_train_size:
        stage_train_size(args.ablation_models, source_main_dir, train_size_dir, args.filter)
    if not args.skip_refl_parts:
        stage_refl_parts(args.ablation_models, source_main_dir, refl_parts_dir, args.filter)

    print()
    print("=" * 75)
    print(f"All requested stages complete in {time.time() - t0:.1f}s")
    print(f"Results under: {output_dir}")
    print(f"Now run: python scripts/reproduce_paper_tables.py --logs {output_dir}")
    print("=" * 75)


if __name__ == "__main__":
    main()
