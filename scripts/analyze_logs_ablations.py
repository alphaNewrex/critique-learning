"""Analyze outputs of the ablation runners.

Usage:
    python scripts/analyze_logs_ablations.py <logs_root>

<logs_root> is the parent directory that contains one or more of:
    train_size_ablation/        (run_ablation_train_size.py output)
    reflection_parts_ablation/  (run_ablation_reflection_parts.py output)
    main_results/               (needed for the 100%-train-size column)

Each present ablation is analyzed; missing ones are skipped. vary-K analysis
is intentionally omitted here because run_ablation_vary_k.py writes its k=1/3/10
columns back into the source test.csv rather than to a separate ablation tree;
analyze it with scripts/analyze_logs.py against whatever logs/ directory the
vary-K run updated.

Follows the same logic as scripts/reproduce_paper_tables.py but auto-discovers
models and datasets.
"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import reproduce_paper_tables as R


def display_name(ds: str) -> str:
    return R.DATASET_DISPLAY.get(ds, ds)


def ordered_datasets(canon_set: set[str]) -> list[str]:
    ordered = [d for d in R.DATASET_ORDER if d in canon_set]
    extras = sorted(d for d in canon_set if d not in R.DATASET_ORDER)
    return ordered + extras


# ---------------------------------------------------------------------------
# Train-size ablation
# ---------------------------------------------------------------------------


def train_size_table(train_size_root: Path, main_root: Path | None):
    ablation_root = Path(train_size_root)
    if not ablation_root.is_dir():
        return
    R.section_header("Train-size ablation (EP_CRIT, EP+SEM_CRIT)")

    # 100%-train column comes from main_results, if present.
    main_data_cache: dict[str, dict] = {}

    def main_data_for(model: str):
        if model not in main_data_cache:
            main_data_cache[model] = (R.load_model(main_root, model)
                                      if main_root is not None and main_root.is_dir()
                                      else {})
        return main_data_cache[model]

    models = sorted(p.name for p in ablation_root.iterdir() if p.is_dir())
    fractions = R.TRAIN_SIZE_FRACS + [1.00]

    for m in models:
        print(f"[{m}]")
        header = f"{'Dataset / Exp':<22}" + "".join(f"{int(f*100):>7}%" for f in fractions)
        print(header)
        print("-" * len(header))

        run_root = ablation_root / m
        ds_dirs = sorted(p.name for p in run_root.iterdir() if p.is_dir())
        canon_to_dirs = defaultdict(list)
        for d in ds_dirs:
            canon, _ = R.parse_dataset_dir(d)
            canon_to_dirs[canon].append(d)

        for canon in ordered_datasets(set(canon_to_dirs)):
            print(f"  {display_name(canon)}")
            for exp in R.TRAIN_SIZE_EXPS:
                row = f"    {exp:<18}"
                for f in R.TRAIN_SIZE_FRACS:
                    per_sample = [R._ablation_acc_frac(ablation_root, m, ds_dir, f, exp)
                                  for ds_dir in canon_to_dirs[canon]]
                    per_sample = [v for v in per_sample if v is not None]
                    row += (f"{np.mean(per_sample) * 100:>6.1f} "
                            if per_sample else f"{'--':>7}")
                v100 = R.mean_accuracy(main_data_for(m), canon, exp)
                row += f"{v100 * 100:>6.1f} " if v100 is not None else f"{'--':>7}"
                print(row)
        print()


# ---------------------------------------------------------------------------
# Reflection-parts ablation
# ---------------------------------------------------------------------------


def reflection_parts_table(refl_parts_root: Path):
    ablation_root = Path(refl_parts_root)
    if not ablation_root.is_dir():
        return
    R.section_header("Reflection-parts ablation (EP_CRIT only)")

    models = sorted(p.name for p in ablation_root.iterdir() if p.is_dir())
    for m in models:
        print(f"[{m}]")
        header = (f"{'Dataset':<22}"
                  + "".join(f"{v:>14}" for v in R.REFL_VARIANTS))
        print(header)
        print("-" * len(header))

        run_root = ablation_root / m
        ds_dirs = sorted(p.name for p in run_root.iterdir() if p.is_dir())
        canon_to_dirs = defaultdict(list)
        for d in ds_dirs:
            canon, _ = R.parse_dataset_dir(d)
            canon_to_dirs[canon].append(d)

        for canon in ordered_datasets(set(canon_to_dirs)):
            row = f"  {display_name(canon):<20}"
            for variant in R.REFL_VARIANTS:
                per_sample = [R._refl_acc(ablation_root, m, ds_dir, variant)
                              for ds_dir in canon_to_dirs[canon]]
                per_sample = [v for v in per_sample if v is not None]
                row += (f"{np.mean(per_sample) * 100:>13.1f} "
                        if per_sample else f"{'--':>14}")
            print(row)
        print()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs_root", type=Path,
                    help="Parent directory containing train_size_ablation/ and/or "
                         "reflection_parts_ablation/. Pass either ./logs (shipped) "
                         "or a wrapper output dir like logs/<timestamp>/.")
    ap.add_argument("--main-results-dir", type=Path, default=None,
                    help="Override main_results location (used for the 100%% "
                         "train-size column). Default: <logs_root>/main_results")
    ap.add_argument("--train-size-dir", type=Path, default=None,
                    help="Override train_size_ablation location. "
                         "Default: <logs_root>/train_size_ablation")
    ap.add_argument("--refl-parts-dir", type=Path, default=None,
                    help="Override reflection_parts_ablation location. "
                         "Default: <logs_root>/reflection_parts_ablation")
    args = ap.parse_args()

    if not args.logs_root.is_dir():
        sys.exit(f"not a directory: {args.logs_root}")

    main_root = args.main_results_dir or (args.logs_root / "main_results")
    train_size_root = args.train_size_dir or (args.logs_root / "train_size_ablation")
    refl_parts_root = args.refl_parts_dir or (args.logs_root / "reflection_parts_ablation")

    ran = False
    if train_size_root.is_dir():
        train_size_table(train_size_root, main_root)
        ran = True
    if refl_parts_root.is_dir():
        reflection_parts_table(refl_parts_root)
        ran = True
    if not ran:
        sys.exit(f"no train_size_ablation/ or reflection_parts_ablation/ found "
                 f"(checked {train_size_root} and {refl_parts_root})")


if __name__ == "__main__":
    main()
