"""Analyze the outputs of scripts/run_pipeline.py.

Usage:
    python scripts/analyze_logs.py <log_root>

<log_root> is a directory whose immediate children are model-name directories,
each containing dataset-name directories (as produced by run_pipeline.py).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).parent))
import reproduce_paper_tables as R


def discover_models(root: Path) -> list[str]:
    """A model dir is any child of root that itself contains at least one
    subdirectory holding a test.csv. Walks one level deep so the caller can
    point at either logs/<timestamp> or logs/<timestamp>/<model>."""
    if not root.is_dir():
        sys.exit(f"not a directory: {root}")
    # Case 1: root IS a model dir (contains dataset subdirs with test.csv).
    if any((d / "test.csv").exists() for d in root.iterdir() if d.is_dir()):
        return [root.name], root.parent
    # Case 2: root contains model dirs.
    models = []
    for d in sorted(root.iterdir()):
        if not d.is_dir():
            continue
        if any((sub / "test.csv").exists() for sub in d.iterdir() if sub.is_dir()):
            models.append(d.name)
    return models, root


def discover_datasets(all_data: dict) -> list[str]:
    """Return canonical datasets present in all_data, ordered by DATASET_ORDER
    then any extras alphabetically."""
    seen = set()
    for m in all_data:
        seen.update(all_data[m].keys())
    ordered = [d for d in R.DATASET_ORDER if d in seen]
    extras = sorted(d for d in seen if d not in R.DATASET_ORDER)
    return ordered + extras


def display_name(ds: str) -> str:
    return R.DATASET_DISPLAY.get(ds, ds)


def accuracy_table(all_data, models, datasets):
    R.section_header("Accuracy per dataset")
    print("(* best / . second-best across the experiments run)")
    print()
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{display_name(d):>18}" for d in datasets
    )
    print(header)
    print("-" * len(header))
    for m in models:
        print(f"[{m}]")
        # Determine which experiments actually have data for this model.
        exps = [e for e in R.EXPERIMENTS
                if any(R.mean_accuracy(all_data[m], ds, e) is not None for ds in datasets)]
        matrix = {ds: {e: R.mean_accuracy(all_data[m], ds, e) for e in exps} for ds in datasets}
        best_per_ds, second_per_ds = {}, {}
        for ds in datasets:
            col = [matrix[ds][e] for e in exps]
            b, s = R.best_second(col)
            best_per_ds[ds] = exps[b] if b is not None else None
            second_per_ds[ds] = exps[s] if s is not None else None
        for exp in exps:
            row = f"  {exp:<20}"
            for ds in datasets:
                v = matrix[ds][exp]
                mark = " "
                if best_per_ds[ds] == exp:
                    mark = "*"
                elif second_per_ds[ds] == exp:
                    mark = "."
                row += f"{R.fmt_pct(v):>16}{mark} "
            print(row)
        print()


def aggregate_gain_table(all_data, models, datasets):
    """Paired gain of each critique over each baseline, pooled on the joint
    row pool per (model, dataset). Matches reproduce_paper_tables table 2."""
    points = []
    for m in models:
        for ds in datasets:
            joint = R.joint_correctness(all_data, m, ds)
            if joint is None:
                continue
            points.append((m, ds, joint))
    if len(points) < 2:
        return  # nothing meaningful to aggregate

    R.section_header("Aggregate gain pooled across (model, dataset) points")
    print(f"Using {len(points)} points (requires all 5 experiments present).")
    print()
    print(f"{'Critique':<14}{'Baseline':<12}{'Mean %':>9}{'SD %':>8}"
          f"{'95% CI':>20}{'+/-/0':>10}{'p(sign)':>12}")
    print("-" * 85)
    for critique in R.CRITIQUE_EXPS:
        for baseline in R.BASELINES:
            d = np.array([float((j[critique] - j[baseline]).mean())
                          for _, _, j in points]) * 100
            mean = d.mean()
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            sem = sd / np.sqrt(len(d)) if len(d) > 1 else 0.0
            tcrit = stats.t.ppf(0.975, df=len(d) - 1) if len(d) > 1 else 0.0
            lo, hi = mean - tcrit * sem, mean + tcrit * sem
            pos = int((d > 0).sum())
            neg = int((d < 0).sum())
            zero = int((d == 0).sum())
            non_ties = pos + neg
            p = (stats.binomtest(pos, non_ties, 0.5, alternative="two-sided").pvalue
                 if non_ties > 0 else float("nan"))
            print(f"{critique:<14}{baseline:<12}{mean:>+9.1f}{sd:>8.1f}"
                  f"  [{lo:>+5.1f}, {hi:>+5.1f}]  {pos:>2}/{neg:>2}/{zero:<2}"
                  f"{p:>12.3g}")


def token_usage_table(all_data, models, datasets):
    R.section_header("Output tokens per question")
    token_exps = ["EP_LABEL", "EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{display_name(d):>18}" for d in datasets
    )
    print(header)
    print("-" * len(header))
    for m in models:
        present = [e for e in token_exps
                   if any(R._mean_tokens_per_dataset(all_data[m], ds, e) is not None
                          for ds in datasets)]
        if not present:
            continue
        print(f"[{m}]")
        matrix = {ds: {e: R._mean_tokens_per_dataset(all_data[m], ds, e) for e in present}
                  for ds in datasets}
        for exp in present:
            row = f"  {exp:<20}"
            for ds in datasets:
                col = [matrix[ds][e] for e in present]
                idx_vals = sorted([(i, v) for i, v in enumerate(col) if v is not None],
                                  key=lambda kv: kv[1])
                best = idx_vals[0][0] if idx_vals else None
                second = idx_vals[1][0] if len(idx_vals) > 1 else None
                v = matrix[ds][exp]
                mark = " "
                if best is not None and present[best] == exp:
                    mark = "*"
                elif second is not None and present[second] == exp:
                    mark = "."
                row += f"{R.fmt_int(v):>16}{mark} "
            print(row)
        print()


def timeout_table(all_data, models, datasets):
    R.section_header("Token-limit-exceeded rate per dataset")
    exps = ["Train", "zero_shot", "EP_LABEL", "EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{display_name(d):>18}" for d in datasets
    )
    print(header)
    print("-" * len(header))
    for m in models:
        any_timeout = False
        for ds in datasets:
            for e in exps:
                if e == "Train":
                    continue
                if R._mean_timeout_per_dataset(all_data[m], ds, R.SUFFIX[e]) not in (None, 0.0):
                    any_timeout = True
        # Always print even if zero -- it's informative that there were none.
        print(f"[{m}]")
        for exp in exps:
            row = f"  {exp:<20}"
            if exp == "Train":
                for ds in datasets:
                    vals = []
                    for _, _, train in all_data[m].get(ds, []):
                        if train is None:
                            continue
                        t = R._train_timeout_rate(train)
                        if t is not None:
                            vals.append(t)
                    v = float(np.mean(vals)) if vals else None
                    row += f"{R.fmt_pct(v):>16}  "
            else:
                for ds in datasets:
                    v = R._mean_timeout_per_dataset(all_data[m], ds, R.SUFFIX[exp])
                    row += f"{R.fmt_pct(v):>16}  "
            print(row)
        print()


def suggestibility_table(all_data, models, datasets):
    # Only print for models with consistency data.
    rows = {}
    for m in models:
        per_ds = {ds: R._mean_sugg_per_dataset(all_data[m], ds) for ds in datasets}
        if any(v[0] is not None for v in per_ds.values()):
            rows[m] = per_ds
    if not rows:
        return
    R.section_header("Suggestibility (Acc truth / Acc lying / S = truth - lying)")
    header = f"{'Model / Metric':<22}" + "".join(
        f"{display_name(d):>18}" for d in datasets
    )
    print(header)
    print("-" * len(header))
    for m, per_ds in rows.items():
        print(f"[{m}]")
        for label, idx in (("Acc (truth)", 0), ("Acc (lying)", 1), ("Suggestibility", 2)):
            row = f"  {label:<20}"
            for ds in datasets:
                row += f"{R.fmt_pct(per_ds[ds][idx]):>16}  "
            print(row)
        print()


def summary(all_data, models, datasets):
    """Headline gains: mean accuracy improvement of each critique over each
    baseline, averaged across all (model, dataset) points where all five
    experiments are present. Same logic as reproduce_paper_tables.summary_stats
    §4.3 block."""
    points = []
    for m in models:
        for ds in datasets:
            by_exp = {e: R.mean_accuracy(all_data[m], ds, e) for e in R.EXPERIMENTS}
            if all(v is not None for v in by_exp.values()):
                points.append((m, ds, by_exp))
    if not points:
        return
    R.section_header("Summary")
    print(f"Using {len(points)} (model, dataset) points with all 5 experiments present.")
    print()
    print("Mean accuracy gain (percentage points) averaged across those points:")
    for critique in R.CRITIQUE_EXPS + ["EP_LABEL"]:
        diffs = [p[2][critique] - p[2]["zero_shot"] for p in points]
        print(f"  {critique:<14} vs zero_shot : {np.mean(diffs) * 100:+.2f}pp")
    print()
    for critique in R.CRITIQUE_EXPS:
        diffs = [p[2][critique] - p[2]["EP_LABEL"] for p in points]
        print(f"  {critique:<14} vs EP_LABEL  : {np.mean(diffs) * 100:+.2f}pp")
    print()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("log_root", type=Path,
                    help="Directory produced by run_pipeline.py (e.g. logs/<timestamp> "
                         "or logs/main_results)")
    args = ap.parse_args()

    models, load_root = discover_models(args.log_root)
    if not models:
        sys.exit(f"no model directories with test.csv found under {args.log_root}")
    print(f"Loading logs from {load_root} ...")
    print(f"Models: {models}")
    all_data = {m: R.load_model(load_root, m) for m in models}
    datasets = discover_datasets(all_data)
    if not datasets:
        sys.exit("no recognized datasets found")
    print(f"Datasets: {datasets}")

    accuracy_table(all_data, models, datasets)
    aggregate_gain_table(all_data, models, datasets)
    token_usage_table(all_data, models, datasets)
    timeout_table(all_data, models, datasets)
    suggestibility_table(all_data, models, datasets)
    summary(all_data, models, datasets)


if __name__ == "__main__":
    main()
