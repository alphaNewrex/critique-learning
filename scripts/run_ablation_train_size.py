import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd

from pipeline.pipeline import CritiquePipeline
from pipeline.prompt_library import (
    SYSTEM_PROMPT_BASE,
    prompt_template_base,
    prompt_template_summary,
)
from pipeline.utils import matches_filters

DEFAULT_SOURCE_DIR = Path("logs") / "main_results"
DEFAULT_OUTPUT_DIR = Path("logs") / "train_size_ablation"
FRACTIONS = [0.25, 0.50, 0.75]
SUBSAMPLE_SEED = 42

DATASETS = [
    "multi_condition_ranking_multichoice",
    *[f"steam_sample_{i}" for i in range(1, 11)],
]


def nested_subsamples(train_df, fractions, seed):
    shuffled = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    n = len(shuffled)
    return {frac: shuffled.iloc[: max(1, int(round(n * frac)))].copy() for frac in fractions}


EP_CRIT_SUFFIX = "_fewshot_k5_rag_reflections"
EP_SEM_CRIT_SUFFIX = "_fewshot_k5_rag_reflections_summary"


def run_fraction(pipeline, train_subset, test_df, log_dir):
    log_dir.mkdir(parents=True, exist_ok=True)
    pipeline.logfile = str(log_dir / "test.csv")

    existing_test_path = log_dir / "test.csv"
    if existing_test_path.exists():
        existing_test = pd.read_csv(existing_test_path, index_col=0)
        for col in existing_test.columns:
            if col not in test_df.columns:
                test_df[col] = existing_test[col].values

    need_ep_crit = f"y_pred{EP_CRIT_SUFFIX}" not in test_df.columns
    need_ep_sem_crit = f"y_pred{EP_SEM_CRIT_SUFFIX}" not in test_df.columns

    if not need_ep_crit and not need_ep_sem_crit:
        print("    [skip] both experiments already present")
        return test_df

    pipeline.load_from_df(train_subset, train_rag=True)

    time_stats = {"n_train": len(train_subset)}

    existing_train_path = log_dir / "train.csv"
    need_summary = need_ep_sem_crit
    if need_summary and existing_train_path.exists():
        existing_train = pd.read_csv(existing_train_path, index_col=0)
        if "summary" in existing_train.columns and existing_train["summary"].notna().any():
            pipeline.summary = existing_train["summary"].dropna().iloc[0]
            pipeline.train_df = pipeline.train_df.copy()
            pipeline.train_df["summary"] = [pipeline.summary] * len(pipeline.train_df)
            need_summary = False
            print("    [reuse] summary from existing train.csv")

    if need_summary:
        start = time.time()
        pipeline.summary = pipeline.generate_summary(
            train_subset, col_name="reflections"
        )
        pipeline.train_df = pipeline.train_df.copy()
        pipeline.train_df["summary"] = [pipeline.summary] * len(pipeline.train_df)
        pipeline.train_df.to_csv(log_dir / "train.csv")
        time_stats["generate_summary"] = time.time() - start

    if need_ep_crit:
        start = time.time()
        test_df = pipeline.generate_predictions_few_shot(
            test_df,
            EP_CRIT_SUFFIX,
            k=5,
            use_reflections=True,
        )
        time_stats["EP_CRIT"] = time.time() - start
    else:
        print(f"    [skip] {EP_CRIT_SUFFIX} already present")

    if need_ep_sem_crit:
        start = time.time()
        test_df = pipeline.generate_predictions_few_shot(
            test_df,
            EP_SEM_CRIT_SUFFIX,
            k=5,
            use_reflections=True,
            use_summary_reflections=True,
        )
        time_stats["EP+SEM_CRIT"] = time.time() - start
    else:
        print(f"    [skip] {EP_SEM_CRIT_SUFFIX} already present")

    time_stats["total"] = sum(
        v for k, v in time_stats.items() if k != "n_train"
    )
    with open(log_dir / "time_stats.json", "w") as f:
        json.dump(time_stats, f, indent=2)

    return test_df


def run_dataset(model, dataset_name, project_root, source_dir, output_dir):
    model_name = model.split("/")[-1]
    source_train_path = (
        Path(source_dir) / model_name / dataset_name / "train.csv"
    )
    test_path = project_root / "data_samples" / dataset_name / "test.csv"

    if not source_train_path.exists():
        print(f"  [skip] missing source train.csv: {source_train_path}")
        return
    if not test_path.exists():
        print(f"  [skip] missing test.csv: {test_path}")
        return

    source_train = pd.read_csv(source_train_path, index_col=0)
    if "reflections" not in source_train.columns:
        print(f"  [skip] no reflections column in {source_train_path}")
        return

    subsets = nested_subsamples(source_train, FRACTIONS, SUBSAMPLE_SEED)

    for frac, subset in subsets.items():
        frac_tag = f"frac_{int(round(frac * 100)):02d}"
        log_dir = (
            Path(output_dir)
            / model_name
            / dataset_name
            / frac_tag
        )
        print(
            f"  [{frac_tag}] n_train={len(subset)}/{len(source_train)} -> {log_dir}"
        )

        test_df = pd.read_csv(test_path)

        pipeline = CritiquePipeline(
            system_prompt=SYSTEM_PROMPT_BASE,
            prompt_template=prompt_template_base,
            test_log_path=str(log_dir / "test.csv"),
            base_model=model,
        )
        run_fraction(pipeline, subset, test_df, log_dir)


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Training-set-size ablation for EP_CRIT and EP+SEM_CRIT. "
            "Reuses per-example reflections from an existing log folder and "
            "regenerates only the summary on each subset."
        )
    )
    parser.add_argument("--model", "-m", type=str, required=True)
    parser.add_argument(
        "--source-dir",
        type=str,
        default=str(DEFAULT_SOURCE_DIR),
        help="Directory holding the main pipeline run that supplies the per-example "
             "reflections. Layout: <source-dir>/<model>/<dataset>/train.csv. "
             f"Default: {DEFAULT_SOURCE_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory to write ablation outputs to. Layout: "
             f"<output-dir>/<model>/<dataset>/frac_XX/. Default: {DEFAULT_OUTPUT_DIR}",
    )
    parser.add_argument(
        "--filter", "-f", nargs="+", default=None,
        help='Optional filter keywords. Only run datasets whose name equals or starts with (keyword + "_").',
    )
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    source_dir = Path(args.source_dir)
    output_dir = Path(args.output_dir)

    datasets = [d for d in DATASETS if matches_filters(d, args.filter)]

    print(f"Model: {args.model}")
    print(f"Source critiques: {source_dir}")
    print(f"Output: {output_dir}")
    print(f"Fractions: {FRACTIONS} (nested, seed={SUBSAMPLE_SEED})")
    print(f"Datasets ({len(datasets)}): {datasets}")
    if args.filter:
        skipped = [d for d in DATASETS if d not in datasets]
        if skipped:
            print(f"Skipped by --filter {args.filter}: {skipped}")
    print()

    for i, dataset_name in enumerate(datasets, 1):
        print(f"[{i}/{len(datasets)}] {dataset_name}")
        run_dataset(args.model, dataset_name, project_root, source_dir, output_dir)
        print()


if __name__ == "__main__":
    main()
