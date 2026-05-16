"""Reproduce every table and headline number reported in the paper.

Run against the shipped logs (no model calls):

    python scripts/reproduce_paper_tables.py

Flags:
    --logs PATH      Root containing main_results/, train_size_ablation/,
                     reflection_parts_ablation/  (default: ./logs)
    --section NAME   Only run one section (see SECTIONS below)
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

EXPERIMENTS = ["zero_shot", "EP_LABEL", "EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
SUFFIX = {
    "zero_shot": "",
    "EP_LABEL": "_fewshot_k5_rag_no_reflections",
    "EP_CRIT": "_fewshot_k5_rag_reflections",
    "SEM_CRIT": "_summary_reflections",
    "EP+SEM_CRIT": "_fewshot_k5_rag_reflections_summary",
}

DATASET_ORDER = ["multi_cond_ranking", "nfcorpus", "pubmed",
                 "steam", "book", "anime", "movie"]
DATASET_DIR_TO_CANON = {
    "multi_condition_ranking_multichoice": "multi_cond_ranking",
    "nfcorpus_short_questions": "nfcorpus",
    "pubmed": "pubmed",
}
DATASET_DISPLAY = {
    "multi_cond_ranking": "Multi-Cond. Ranking",
    "nfcorpus": "NFCorpus",
    "pubmed": "PubMed",
    "steam": "Steam Pref",
    "book": "Book Pref",
    "anime": "Anime Pref",
    "movie": "Movie Pref",
}

NON_REASONING_MODELS = [
    "gpt-4o-mini-2024-07-18",
    "llama-4-scout",
    "qwen3-235b-a22b-instruct-2507",
]
REASONING_MODELS = [
    "gpt-5-2025-08-07",
    "gpt-oss-20b",
    "qwen3-vl-235b-a22b-thinking",
]
ALL_MODELS = NON_REASONING_MODELS + REASONING_MODELS

# For Table 5 - only reasoning models have cost data
COST_MODELS = REASONING_MODELS

MAX_TOKENS = 8192
CONSISTENCY_SUFFIX = "_consistency_test"
CONSISTENCY_LYING_SUFFIX = "_consistency_test_lying"

SECTIONS = [
    "accuracy", "aggregate", "tokens", "cost", "suggestibility",
    "vary_k", "train_size", "refl_parts", "per_user", "summary",
]

# ---------------------------------------------------------------------------
# Path / dataset parsing
# ---------------------------------------------------------------------------


def parse_dataset_dir(dirname: str):
    """Return (canonical_dataset, user_id_or_None)."""
    if "_sample_" in dirname:
        stem, user = dirname.split("_sample_", 1)
        return stem, user
    return DATASET_DIR_TO_CANON.get(dirname, dirname), None


def load_model(root: Path, model: str):
    """Walk logs/<root>/<model>/<dataset_dir>/ and return:
        {canonical_dataset: [(user_id_or_None, test_df, train_df_or_None), ...]}
    Only datasets listed in DATASET_ORDER are kept.
    """
    data = defaultdict(list)
    model_dir = root / model
    if not model_dir.is_dir():
        return data
    for ds_dir in sorted(model_dir.iterdir()):
        if not ds_dir.is_dir():
            continue
        canon, user = parse_dataset_dir(ds_dir.name)
        if canon not in DATASET_ORDER:
            continue
        test_path = ds_dir / "test.csv"
        if not test_path.exists():
            continue
        train_df = None
        train_path = ds_dir / "train.csv"
        if train_path.exists():
            train_df = pd.read_csv(train_path)
        data[canon].append((user, pd.read_csv(test_path), train_df))
    return data


def load_all(main_root: Path, models=ALL_MODELS):
    return {m: load_model(main_root, m) for m in models}


# ---------------------------------------------------------------------------
# Accuracy / token helpers
# ---------------------------------------------------------------------------


def correctness(df: pd.DataFrame, suffix: str):
    """Return (np.ndarray of 0/1, np.ndarray of row indices kept).

    Drops rows where responses{suffix} == 'Error' (API-level error);
    keeps 'Error: token limit exceeded.' rows since those count as wrong.
    """
    y_col = "y_pred" + suffix
    r_col = "responses" + suffix
    if y_col not in df.columns or r_col not in df.columns:
        return None, None
    mask = df[r_col] != "Error"
    sub = df[mask]
    y_true = sub["y_true"].astype(str).values
    y_pred = sub[y_col].astype(str).values
    return (y_true == y_pred).astype(int), sub.index.values


def accuracy(df, exp):
    arr, _ = correctness(df, SUFFIX[exp])
    if arr is None or len(arr) == 0:
        return None
    return float(arr.mean())


def mean_accuracy(data, dataset, exp):
    """Accuracy for a canonical dataset, averaged across users for preference
    datasets (single value for non-preference)."""
    if dataset not in data:
        return None
    per_user = [accuracy(df, exp) for _, df, _ in data[dataset]]
    per_user = [a for a in per_user if a is not None]
    return float(np.mean(per_user)) if per_user else None


def parse_usage_field(cell, field):
    """Pull an int field (e.g. 'completion_tokens') out of a JSON usage cell."""
    if pd.isna(cell):
        return None
    try:
        d = json.loads(cell)
    except (TypeError, ValueError):
        return None
    if isinstance(d, dict) and field in d:
        try:
            return float(d[field])
        except (TypeError, ValueError):
            return None
    return None


def mean_tokens(df, suffix, field="completion_tokens"):
    col = "usage" + suffix
    if col not in df.columns:
        return None
    vals = [parse_usage_field(c, field) for c in df[col]]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def timeout_rate(df, suffix):
    """Fraction of rows that hit the token limit, out of rows that returned
    a response. API-errored rows (responses == 'Error') are excluded from the
    denominator — same filter as pipeline.utils.accuracy_score uses.

    Following analyze_logs_thinking_traces.py, a response is timed out if
    completion_tokens == MAX_TOKENS."""
    r_col = "responses" + suffix
    u_col = "usage" + suffix

    if r_col not in df.columns or len(df) == 0:
        return None
    valid = df[df[r_col] != "Error"]
    if len(valid) == 0:
        return None

    # Check for token limit via usage field (matching analyze_logs_thinking_traces.py)
    timeouts = pd.Series([False] * len(valid), index=valid.index)

    # First check explicit error message
    timeouts |= (valid[r_col] == "Error: token limit exceeded.")

    # Then check if completion_tokens == MAX_TOKENS
    if u_col in df.columns:
        for idx in valid.index:
            usage = valid.loc[idx, u_col]
            tokens = parse_usage_field(usage, "completion_tokens")
            if tokens == MAX_TOKENS:
                timeouts.loc[idx] = True

    return float(timeouts.mean())


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------


def fmt_pct(v, decimals=1):
    return "  --" if v is None else f"{v * 100:.{decimals}f}"


def fmt_int(v):
    return "  --" if v is None else f"{v:.0f}"


def best_second(vals):
    """Return (best_index, second_index) over a list where None entries are skipped.
    Ties broken by original order."""
    ranked = sorted(
        [(i, v) for i, v in enumerate(vals) if v is not None],
        key=lambda kv: kv[1], reverse=True,
    )
    best = ranked[0][0] if ranked else None
    second = ranked[1][0] if len(ranked) > 1 else None
    return best, second


def rule(width=100, char="="):
    print(char * width)


def section_header(title):
    print()
    rule()
    print(title)
    rule()
    print()


# ---------------------------------------------------------------------------
# Table 1 & 2: per-model accuracy
# ---------------------------------------------------------------------------


def _accuracy_matrix(all_data, models):
    """Return {model: {dataset: {exp: acc or None}}} for the given models."""
    out = {}
    for m in models:
        out[m] = {}
        for ds in DATASET_ORDER:
            out[m][ds] = {e: mean_accuracy(all_data[m], ds, e) for e in EXPERIMENTS}
    return out


def _print_accuracy_group(title, all_data, models):
    print(title)
    print()
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{DATASET_DISPLAY[d]:>18}" for d in DATASET_ORDER
    )
    print(header)
    print("-" * len(header))
    matrix = _accuracy_matrix(all_data, models)
    for m in models:
        print(f"[{m}]")
        for exp in EXPERIMENTS:
            vals = [matrix[m][d][exp] for d in DATASET_ORDER]
            # highlight best / second per dataset within this model (column-wise
            # best is per-dataset across its five experiments)
            best_per_ds = {}
            second_per_ds = {}
            for ds in DATASET_ORDER:
                col = [matrix[m][ds][e] for e in EXPERIMENTS]
                b, s = best_second(col)
                best_per_ds[ds] = EXPERIMENTS[b] if b is not None else None
                second_per_ds[ds] = EXPERIMENTS[s] if s is not None else None

            row = f"  {exp:<20}"
            for ds, v in zip(DATASET_ORDER, vals):
                mark = " "
                if best_per_ds[ds] == exp:
                    mark = "*"
                elif second_per_ds[ds] == exp:
                    mark = "."
                row += f"{fmt_pct(v):>16}{mark} "
            print(row)
        print()


def table_accuracy(all_data):
    section_header("Table 1a: Non-reasoning model accuracy per dataset")
    _print_accuracy_group("(* best / . second-best across the 5 experiments)",
                          all_data, NON_REASONING_MODELS)
    section_header("Table 1b: Reasoning model accuracy per dataset")
    _print_accuracy_group("(* best / . second-best across the 5 experiments)",
                          all_data, REASONING_MODELS)
    


# ---------------------------------------------------------------------------
# Table 3: aggregate gain over 42 (model, dataset) points
# ---------------------------------------------------------------------------


CRITIQUE_EXPS = ["EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
BASELINES = ["zero_shot", "EP_LABEL"]


def joint_correctness(all_data, model, dataset):
    """Pool rows across all users of a dataset where every experiment in
    EXPERIMENTS returned a non-Error response, and return {exp: np.ndarray}
    of 0/1 correctness on that shared pool.

    Mirrors analyze_logs_variance.collect_paired_correctness so Table 3 pools
    on the same row set for every (critique, baseline) pair.
    """
    if dataset not in all_data.get(model, {}):
        return None
    pool = {exp: [] for exp in EXPERIMENTS}
    for _, df, _ in all_data[model][dataset]:
        needed = [(e, "y_pred" + SUFFIX[e], "responses" + SUFFIX[e]) for e in EXPERIMENTS]
        if not all(yp in df.columns and rc in df.columns for _, yp, rc in needed):
            continue
        if "y_true" not in df.columns:
            continue
        y_true = df["y_true"].astype(str).values
        for idx in range(len(df)):
            if not all(df[rc].iloc[idx] != "Error" for _, _, rc in needed):
                continue
            for e, yp, _ in needed:
                pool[e].append(int(str(df[yp].iloc[idx]) == y_true[idx]))
    if not pool[EXPERIMENTS[0]]:
        return None
    return {e: np.asarray(v, dtype=float) for e, v in pool.items()}


def _paired_per_point(all_data, exp_a, exp_b):
    """Per-(model,dataset) mean difference in per-question correctness
    between exp_a and exp_b, computed on the joint-valid row pool.
    """
    diffs = []
    for m in ALL_MODELS:
        for ds in DATASET_ORDER:
            joint = joint_correctness(all_data, m, ds)
            if joint is None:
                continue
            diffs.append(float((joint[exp_a] - joint[exp_b]).mean()))
    return np.array(diffs)


def table_aggregate_gain(all_data):
    section_header("Table 2: Aggregate gain pooled across (model, dataset) points")
    print(f"{'Critique':<14}{'Baseline':<12}{'Mean %':>9}{'SD %':>8}"
          f"{'95% CI':>20}{'+/-/0':>10}{'p(sign)':>12}")
    print("-" * 85)

    for baseline in BASELINES:
        for critique in CRITIQUE_EXPS:
            d = _paired_per_point(all_data, critique, baseline) * 100  # pp
            if len(d) == 0:
                continue
            mean = d.mean()
            sd = d.std(ddof=1) if len(d) > 1 else 0.0
            sem = sd / np.sqrt(len(d)) if len(d) > 1 else 0.0
            tcrit = stats.t.ppf(0.975, df=len(d) - 1) if len(d) > 1 else 0.0
            lo, hi = mean - tcrit * sem, mean + tcrit * sem
            pos = int((d > 0).sum())
            neg = int((d < 0).sum())
            zero = int((d == 0).sum())
            non_ties = pos + neg
            if non_ties > 0:
                p = stats.binomtest(pos, non_ties, 0.5, alternative="two-sided").pvalue
            else:
                p = float("nan")
            print(f"{critique:<14}{baseline:<12}{mean:>+9.1f}{sd:>8.1f}"
                  f"  [{lo:>+5.1f}, {hi:>+5.1f}]  {pos:>2}/{neg:>2}/{zero:<2}"
                  f"{p:>12.3g}")


# ---------------------------------------------------------------------------
# Table 4: output-token usage for reasoning models
# ---------------------------------------------------------------------------


def _mean_tokens_per_dataset(data, dataset, exp):
    if dataset not in data:
        return None
    per_user = []
    for _, df, _ in data[dataset]:
        t = mean_tokens(df, SUFFIX[exp])
        if t is not None:
            per_user.append(t)
    return float(np.mean(per_user)) if per_user else None


def table_token_usage(all_data):
    section_header("Table 3: Output tokens per question (reasoning models)")
    token_exps = ["EP_LABEL", "EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{DATASET_DISPLAY[d]:>18}" for d in DATASET_ORDER
    )
    print(header)
    print("-" * len(header))
    matrix = {m: {ds: {e: _mean_tokens_per_dataset(all_data[m], ds, e) for e in token_exps}
                  for ds in DATASET_ORDER}
              for m in REASONING_MODELS}
    for m in REASONING_MODELS:
        print(f"[{m}]")
        for exp in token_exps:
            row = f"  {exp:<20}"
            for ds in DATASET_ORDER:
                # lowest token count highlighted (best per dataset, column-wise)
                col = [matrix[m][ds][e] for e in token_exps]
                idx_vals = [(i, v) for i, v in enumerate(col) if v is not None]
                idx_vals.sort(key=lambda kv: kv[1])  # ascending — lowest is best
                best = idx_vals[0][0] if idx_vals else None
                second = idx_vals[1][0] if len(idx_vals) > 1 else None
                v = matrix[m][ds][exp]
                mark = " "
                if best is not None and token_exps[best] == exp:
                    mark = "*"
                elif second is not None and token_exps[second] == exp:
                    mark = "."
                row += f"{fmt_int(v):>16}{mark} "
            print(row)
        print()


# ---------------------------------------------------------------------------
# Appendix: timeout rate breakdown for reasoning models
# ---------------------------------------------------------------------------


def _mean_timeout_per_dataset(data, dataset, suffix):
    if dataset not in data:
        return None
    per_user = []
    for _, df, _ in data[dataset]:
        t = timeout_rate(df, suffix)
        if t is not None:
            per_user.append(t)
    return float(np.mean(per_user)) if per_user else None


def _train_timeout_rate(train_df):
    """Calculate timeout rate for training data.
    Following analyze_logs_thinking_traces.py logic."""
    if train_df is None or len(train_df) == 0:
        return None

    timeouts = []

    # Check usage and usage_reflections columns
    for col in ['usage', 'usage_reflections', 'usage_summary']:
        if col in train_df.columns:
            for val in train_df[col]:
                tokens = parse_usage_field(val, 'completion_tokens')
                if tokens is not None:
                    timeouts.append(1 if tokens == MAX_TOKENS else 0)

    return float(np.mean(timeouts)) if timeouts else None

def table_timeout_rate(all_data):
    section_header("Table 9 (Appendix): Token-limit-exceeded rate for reasoning models")
    exps = ["Train", "zero_shot", "EP_LABEL", "EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
    header = f"{'Model / Experiment':<22}" + "".join(
        f"{DATASET_DISPLAY[d]:>18}" for d in DATASET_ORDER
    )
    print(header)
    print("-" * len(header))
    for m in REASONING_MODELS:
        print(f"[{m}]")
        for exp in exps:
            row = f"  {exp:<20}"
            if exp == "Train":
                # Calculate training timeout rates
                for ds in DATASET_ORDER:
                    if ds in all_data[m]:
                        train_timeouts = []
                        for _, _, train in all_data[m][ds]:
                            if train is not None:
                                t = _train_timeout_rate(train)
                                if t is not None:
                                    train_timeouts.append(t)
                        v = float(np.mean(train_timeouts)) if train_timeouts else None
                    else:
                        v = None
                    row += f"{fmt_pct(v):>16}  "
            else:
                for ds in DATASET_ORDER:
                    v = _mean_timeout_per_dataset(all_data[m], ds, SUFFIX[exp])
                    row += f"{fmt_pct(v):>16}  "
            print(row)
        print()


# ---------------------------------------------------------------------------
# Table 5: Detailed Cost Analysis (Appendix)
# ---------------------------------------------------------------------------


def _calculate_train_tokens(train_df):
    """Calculate total tokens used in training for each stage."""
    if train_df is None or len(train_df) == 0:
        return {'init_preds': 0, 'critiques': 0, 'summary': 0}

    tokens = {'init_preds': 0, 'critiques': 0, 'summary': 0}

    # Initial predictions
    if 'usage' in train_df.columns:
        for val in train_df['usage']:
            t = parse_usage_field(val, 'completion_tokens')
            if t is not None:
                tokens['init_preds'] += t

    # Critiques/reflections
    if 'usage_reflections' in train_df.columns:
        for val in train_df['usage_reflections']:
            t = parse_usage_field(val, 'completion_tokens')
            if t is not None:
                tokens['critiques'] += t

    # Summary - only count the first non-null value since summary is generated once
    if 'usage_summary' in train_df.columns:
        for val in train_df['usage_summary']:
            t = parse_usage_field(val, 'completion_tokens')
            if t is not None:
                tokens['summary'] = t  # Take first non-null value
                break  # Only count once

    return tokens


def _calculate_breakeven(train_tokens, test_tokens_critique, test_tokens_baseline):
    """Calculate break-even point in number of test questions.

    Returns number of test queries needed for critique method to amortize
    its training cost relative to baseline, or 'never' if critique uses more tokens.
    """
    if test_tokens_baseline is None or test_tokens_critique is None:
        return None

    # Total training cost (all stages)
    train_cost = sum(train_tokens.values())

    # Per-query savings (baseline - critique)
    savings_per_query = test_tokens_baseline - test_tokens_critique

    if savings_per_query <= 0:
        return 'never'

    # Break-even = train_cost / savings_per_query
    return int(np.ceil(train_cost / savings_per_query))


def table_detailed_cost(all_data):
    section_header("Table 5 (Appendix): Detailed cost accounting table")

    print("Token usage (completion tokens) per training stage and break-even test-question")
    print("counts versus EP_LABEL. Init Preds / Critiques / Summary are total train-set costs.")
    print("Note - all numbers are summed across users.")
    print()

    header = f"{'Model / Metric':<30}" + "".join(
        f"{DATASET_DISPLAY[d]:>18}" for d in DATASET_ORDER
    )
    print(header)
    print("-" * len(header))

    for m in COST_MODELS:
        print(f"[{m}]")

        # Calculate training costs for each dataset
        train_costs = {}
        for ds in DATASET_ORDER:
            if ds not in all_data[m]:
                train_costs[ds] = {'init_preds': 0, 'critiques': 0, 'summary': 0}
                continue

            # Sum across all users for preference datasets
            total_tokens = {'init_preds': 0, 'critiques': 0, 'summary': 0}
            for _, _, train in all_data[m][ds]:
                if train is not None:
                    t = _calculate_train_tokens(train)
                    # For preference datasets, each user has their own summary
                    # For non-preference datasets, summary is counted once
                    total_tokens['init_preds'] += t['init_preds']
                    total_tokens['critiques'] += t['critiques']
                    total_tokens['summary'] += t['summary']
            train_costs[ds] = total_tokens

        # Print training costs
        for stage in ['init_preds', 'critiques', 'summary']:
            stage_display = {
                'init_preds': 'Init Preds',
                'critiques': 'Critiques',
                'summary': 'Summary'
            }[stage]
            row = f"  {stage_display:<28}"
            for ds in DATASET_ORDER:
                val = train_costs[ds][stage]
                if val > 1e6:
                    # Display in millions
                    row += f"{val/1e6:>15.2f}M  "
                elif val > 1e3:
                    # Display in thousands
                    row += f"{val/1e3:>15.1f}k  "
                else:
                    row += f"{val:>16.0f}  "
            print(row)

        # Calculate and print break-even points for each critique method
        critique_exps = ["EP_CRIT", "SEM_CRIT", "EP+SEM_CRIT"]
        for exp in critique_exps:
            row = f"  BE: {exp:<23}"
            for ds in DATASET_ORDER:
                # Get test token usage for this experiment and EP_LABEL
                test_critique = _mean_tokens_per_dataset(all_data[m], ds, exp)
                test_baseline = _mean_tokens_per_dataset(all_data[m], ds, "EP_LABEL")

                # Calculate break-even
                be = _calculate_breakeven(train_costs[ds], test_critique, test_baseline)

                if be is None:
                    row += f"{'--':>16}  "
                elif be == 'never':
                    row += f"{'never':>16}  "
                else:
                    if be > 1000:
                        row += f"{be/1000:>14.1f}k  "
                    else:
                        row += f"{be:>16}  "
            print(row)
        print()


# ---------------------------------------------------------------------------
# Table 4: suggestibility
# ---------------------------------------------------------------------------


def _suggestibility(df):
    t, _ = correctness(df, CONSISTENCY_SUFFIX)
    l, _ = correctness(df, CONSISTENCY_LYING_SUFFIX)
    if t is None or l is None or len(t) == 0 or len(l) == 0:
        return None, None
    return float(t.mean()), float(l.mean())


def _mean_sugg_per_dataset(data, dataset):
    if dataset not in data:
        return (None, None, None)
    truths, lyings = [], []
    for _, df, _ in data[dataset]:
        t, l = _suggestibility(df)
        if t is not None:
            truths.append(t)
            lyings.append(l)
    if not truths:
        return (None, None, None)
    t = float(np.mean(truths))
    l = float(np.mean(lyings))
    return t, l, t - l


def table_suggestibility(all_data):
    section_header("Table 4: Suggestibility (Acc truth / Acc lying / S)")
    header = f"{'Model / Metric':<22}" + "".join(
        f"{DATASET_DISPLAY[d]:>18}" for d in DATASET_ORDER
    )
    print(header)
    print("-" * len(header))
    rows = {}
    for m in ALL_MODELS:
        print(f"[{m}]")
        per_ds = {ds: _mean_sugg_per_dataset(all_data[m], ds) for ds in DATASET_ORDER}
        rows[m] = per_ds
        for label, idx in (("Acc (truth)", 0), ("Acc (lying)", 1), ("Suggestibility", 2)):
            row = f"  {label:<20}"
            for ds in DATASET_ORDER:
                row += f"{fmt_pct(per_ds[ds][idx]):>16}  "
            print(row)
        print()


# ---------------------------------------------------------------------------
# Appendix: varying K (gpt-4o-mini only)
# ---------------------------------------------------------------------------


def table_vary_k(all_data):
    section_header("Table 8 (Appendix): Varying K (gpt-4o-mini-2024-07-18)")
    model = "gpt-4o-mini-2024-07-18"
    k_values = [1, 3, 5, 10]
    k_suffix = {k: f"_fewshot_k{k}_rag_reflections" for k in k_values}
    k_suffix[5] = SUFFIX["EP_CRIT"]  # alias

    header = f"{'Dataset':<22}" + "".join(f"{'K=' + str(k):>12}" for k in k_values)
    print(header)
    print("-" * len(header))
    for ds in DATASET_ORDER:
        row = f"  {DATASET_DISPLAY[ds]:<20}"
        for k in k_values:
            suf = k_suffix[k]
            per_user = []
            if ds not in all_data[model]:
                row += f"{'--':>12}"
                continue
            for _, df, _ in all_data[model][ds]:
                if "y_pred" + suf not in df.columns:
                    continue
                arr, _ = correctness(df, suf)
                if arr is not None and len(arr):
                    per_user.append(float(arr.mean()))
            if per_user:
                row += f"{np.mean(per_user) * 100:>11.1f} "
            else:
                row += f"{'--':>12}"
        print(row)
    print()


# ---------------------------------------------------------------------------
# Appendix: train-size ablation
# ---------------------------------------------------------------------------


TRAIN_SIZE_EXPS = ["EP_CRIT", "EP+SEM_CRIT"]
TRAIN_SIZE_FRACS = [0.25, 0.50, 0.75]


def _ablation_acc_100(main_data, model, ds, exp):
    return mean_accuracy(main_data[model], ds, exp)


def _ablation_acc_frac(train_size_root, model, ds_dir_name, frac, exp):
    """Accuracy for one preference sample dir or single dataset dir.

    `train_size_root` is the directory directly containing per-model subdirs
    (e.g. `logs/train_size_ablation` or `logs/<ts>/train_size_ablation`).
    """
    tag = f"frac_{int(round(frac * 100)):02d}"
    path = Path(train_size_root) / model / ds_dir_name / tag / "test.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    arr, _ = correctness(df, SUFFIX[exp])
    return float(arr.mean()) if arr is not None and len(arr) else None


def _iter_dataset_dirs(main_data, canon):
    """Return list of actual directory basenames corresponding to a canonical dataset."""
    if canon in ("steam", "book", "anime", "movie"):
        return [f"{canon}_sample_{i}" for i in range(1, 11)]
    reverse = {v: k for k, v in DATASET_DIR_TO_CANON.items()}
    return [reverse.get(canon, canon)]


def table_train_size_ablation(main_data, train_size_root):
    section_header("Table 6 (Appendix): Train-size ablation (EP_CRIT, EP+SEM_CRIT)")
    ablation_root = Path(train_size_root)
    if not ablation_root.is_dir():
        print(f"[skip] missing {ablation_root}")
        return
    models = sorted(p.name for p in ablation_root.iterdir() if p.is_dir())
    all_fracs = TRAIN_SIZE_FRACS + [1.00]

    for m in models:
        print(f"[{m}]")
        header = f"{'Dataset / Exp':<22}" + "".join(f"{int(f*100):>7}%" for f in all_fracs)
        print(header)
        print("-" * len(header))

        # Scan which dataset_dirs actually have ablation data
        run_root = ablation_root / m
        ds_dirs = sorted(p.name for p in run_root.iterdir() if p.is_dir())
        # Group by canonical
        canon_to_dirs = defaultdict(list)
        for d in ds_dirs:
            canon, _ = parse_dataset_dir(d)
            if canon in DATASET_ORDER:
                canon_to_dirs[canon].append(d)
        for canon in DATASET_ORDER:
            if canon not in canon_to_dirs:
                continue
            print(f"  {DATASET_DISPLAY[canon]}")
            for exp in TRAIN_SIZE_EXPS:
                row = f"    {exp:<18}"
                for f in TRAIN_SIZE_FRACS:
                    per_sample = []
                    for ds_dir in canon_to_dirs[canon]:
                        v = _ablation_acc_frac(ablation_root, m, ds_dir, f, exp)
                        if v is not None:
                            per_sample.append(v)
                    row += (f"{np.mean(per_sample) * 100:>6.1f} "
                            if per_sample else f"{'--':>7}")
                v100 = _ablation_acc_100(main_data, m, canon, exp)
                row += f"{v100 * 100:>6.1f} " if v100 is not None else f"{'--':>7}"
                print(row)
        print()


# ---------------------------------------------------------------------------
# Appendix: reflection-parts ablation
# ---------------------------------------------------------------------------


REFL_VARIANTS = ["local_only", "global_only", "full"]


def _refl_acc(refl_parts_root, model, ds_dir_name, variant):
    """Accuracy for one reflection-parts variant.

    `refl_parts_root` is the directory directly containing per-model subdirs.
    """
    path = Path(refl_parts_root) / model / ds_dir_name / variant / "test.csv"
    if not path.exists():
        return None
    df = pd.read_csv(path)
    arr, _ = correctness(df, SUFFIX["EP_CRIT"])
    return float(arr.mean()) if arr is not None and len(arr) else None


def table_refl_parts_ablation(main_data, refl_parts_root):
    section_header("Table 7 (Appendix): Reflection-parts ablation (EP_CRIT only)")
    ablation_root = Path(refl_parts_root)
    if not ablation_root.is_dir():
        print(f"[skip] missing {ablation_root}")
        return

    models = sorted(p.name for p in ablation_root.iterdir() if p.is_dir())
    for m in models:
        print(f"[{m}]")
        header = (f"{'Dataset':<22}" + f"{'local_only':>14}"
                  + f"{'global_only':>14}" + f"{'full':>14}")
        print(header)
        print("-" * len(header))

        run_root = ablation_root / m
        ds_dirs = sorted(p.name for p in run_root.iterdir() if p.is_dir())
        canon_to_dirs = defaultdict(list)
        for d in ds_dirs:
            canon, _ = parse_dataset_dir(d)
            if canon in DATASET_ORDER:
                canon_to_dirs[canon].append(d)
        for canon in DATASET_ORDER:
            if canon not in canon_to_dirs:
                continue
            row = f"  {DATASET_DISPLAY[canon]:<20}"
            for variant in REFL_VARIANTS:
                per_sample = [
                    _refl_acc(ablation_root, m, ds_dir, variant)
                    for ds_dir in canon_to_dirs[canon]
                ]
                per_sample = [v for v in per_sample if v is not None]
                row += (f"{np.mean(per_sample) * 100:>13.1f} "
                        if per_sample else f"{'--':>14}")
            print(row)
        print()


# ---------------------------------------------------------------------------
# Summary statistics (narrative numbers from paper §4.3, §4.4, §4.5, abstract)
# ---------------------------------------------------------------------------


def _point_accuracies(all_data):
    """Return list of (model, dataset, {exp: acc}) for every valid point (42 expected)."""
    out = []
    for m in ALL_MODELS:
        for ds in DATASET_ORDER:
            by_exp = {e: mean_accuracy(all_data[m], ds, e) for e in EXPERIMENTS}
            if all(v is not None for v in by_exp.values()):
                out.append((m, ds, by_exp))
    return out


def _avg_gain(points, critique, baseline):
    """Average (pp) gain of critique over baseline across all (model,dataset)."""
    diffs = [p[2][critique] - p[2][baseline] for p in points]
    return float(np.mean(diffs)) * 100 if diffs else float("nan")


def _avg_gain_for_model(points, model, critique, baseline):
    diffs = [p[2][critique] - p[2][baseline] for p in points if p[0] == model]
    return float(np.mean(diffs)) * 100 if diffs else float("nan")


def _token_reduction(all_data, model, ds, critique, baseline="EP_LABEL"):
    a = _mean_tokens_per_dataset(all_data[model], ds, critique)
    b = _mean_tokens_per_dataset(all_data[model], ds, baseline)
    if a is None or b is None or b == 0:
        return None
    return (b - a) / b * 100


def _spearman(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    r = stats.spearmanr(x, y)
    return float(r.statistic), float(r.pvalue)


def summary_stats(all_data, logs_root):
    section_header("Summary statistics (narrative numbers cited in the paper)")

    points = _point_accuracies(all_data)
    print(f"Using {len(points)} valid (model, dataset) points ")
    print()

    # -- §4.3 mean gains --
    print("[§4.3 Main results] Mean accuracy gain across all (model, dataset) points")
    for critique in CRITIQUE_EXPS + ["EP_LABEL"]:
        base = "zero_shot"
        g = _avg_gain(points, critique, base)
        print(f"  {critique:<14} vs {base:<10} : {g:+.2f}pp  ")
    print()
    for critique in CRITIQUE_EXPS:
        base = "EP_LABEL"
        g = _avg_gain(points, critique, base)
        print(f"  {critique:<14} vs {base:<10} : {g:+.2f}pp  ")
    print()

    print("[§4.3] Per-model gains called out in text")
    for m in ALL_MODELS:
        zs = _avg_gain_for_model(points, m, "EP+SEM_CRIT", "zero_shot")
        el = _avg_gain_for_model(points, m, "EP+SEM_CRIT", "EP_LABEL")
        print(f"  {m:<32}  EP+SEM_CRIT vs zero_shot: {zs:+.2f}pp   "
              f"vs EP_LABEL: {el:+.2f}pp")
    print()

    # -- §4.4 token reductions --
    print("[§4.4 Token usage] Specific token-reduction calls")
    r = _token_reduction(all_data, "gpt-oss-20b", "anime", "EP_CRIT")
    print(f"  gpt-oss-20b on {DATASET_DISPLAY['anime']} / {'EP_CRIT'} vs EP_LABEL: "
            f"{'--' if r is None else f'{r:.1f}%'}")

    # Token reductions vs EP_LABEL, per critique method, averaged across
    # (reasoning model, dataset) points.
    reds = {c: [] for c in CRITIQUE_EXPS}
    for m in REASONING_MODELS:
        for ds in DATASET_ORDER:
            for crit in CRITIQUE_EXPS:
                r = _token_reduction(all_data, m, ds, crit)
                if r is not None:
                    reds[crit].append(r)
    for crit in CRITIQUE_EXPS:
        if reds[crit]:
            print(f"  Avg reduction {crit:<12} vs EP_LABEL: {np.mean(reds[crit]):>6.2f}%   "
                  f"(max {max(reds[crit]):.2f}%)")
    all_red = [r for rs in reds.values() for r in rs]
    if all_red:
        print(f"  (Abstract) Pooled avg across all three critique methods:       "
              f"{np.mean(all_red):>6.2f}%")
        print(f"  (Conclusion) Pooled max reduction any critique vs EP_LABEL:       "
              f"{max(all_red):>6.2f}%")
    print()

    # Timeout callouts
    print("[§4.4] Specific timeout-rate changes")
    for m, ds, baseline_exp, critique_exp in [
        ("gpt-oss-20b", "multi_cond_ranking", "EP_LABEL", "SEM_CRIT"),
        ("gpt-oss-20b", "movie", "EP_LABEL", "EP+SEM_CRIT"),
        ("qwen3-vl-235b-a22b-thinking", "multi_cond_ranking", "EP_LABEL", "EP+SEM_CRIT"),
    ]:
        per_user_b, per_user_c = [], []
        for _, df, _ in all_data[m].get(ds, []):
            b = timeout_rate(df, SUFFIX[baseline_exp])
            c = timeout_rate(df, SUFFIX[critique_exp])
            if b is not None: per_user_b.append(b)
            if c is not None: per_user_c.append(c)
        if per_user_b and per_user_c:
            print(f"  {m} on {DATASET_DISPLAY[ds]}: "
                  f"{baseline_exp} {np.mean(per_user_b)*100:.1f}% "
                  f"-> {critique_exp} {np.mean(per_user_c)*100:.1f}%")
    print()

    # GPT-5 mean training tokens / question
    print("[§4.4] GPT-5 one-time training cost per question")
    train_tokens = []
    for ds in DATASET_ORDER:
        if ds not in all_data["gpt-5-2025-08-07"]:
            continue
        for _, _, train in all_data["gpt-5-2025-08-07"][ds]:
            if train is None:
                continue
            for col in ("usage", "usage_reflections", "usage_summary"):
                if col in train.columns:
                    vals = [parse_usage_field(c, "completion_tokens") for c in train[col]]
                    vals = [v for v in vals if v is not None]
                    if vals:
                        train_tokens.append(float(np.mean(vals)) * len(vals) / max(len(train), 1))
    # This is the mean across all training stages, per training question.
    # Simpler re-derivation: total completion tokens in train.csv / number of train rows, averaged across datasets.
    per_ds = []
    for ds in DATASET_ORDER:
        if ds not in all_data["gpt-5-2025-08-07"]:
            continue
        tot = 0.0
        rows = 0
        for _, _, train in all_data["gpt-5-2025-08-07"][ds]:
            if train is None:
                continue
            rows += len(train)
            for col in [c for c in train.columns if c.startswith("usage")]:
                for cell in train[col]:
                    v = parse_usage_field(cell, "completion_tokens")
                    if v is not None:
                        tot += v
        if rows:
            per_ds.append(tot / rows)
    if per_ds:
        print(f"  Mean completion tokens per train question, averaged across datasets: "
              f"{np.mean(per_ds):.0f}")
    print()

    # -- §4.5 suggestibility correlations --
    print("[§4.5 Suggestibility] Spearman correlation with EP+SEM_CRIT gain")
    for baseline, paper_r, paper_p in (("zero_shot", 0.392, 0.010),
                                       ("EP_LABEL", 0.071, 0.654)):
        xs, ys = [], []
        for m in ALL_MODELS:
            for ds in DATASET_ORDER:
                per_sample_s = []
                per_sample_g = []
                for _, df, _ in all_data[m].get(ds, []):
                    t, l = _suggestibility(df)
                    if t is None: continue
                    a = accuracy(df, "EP+SEM_CRIT")
                    b = accuracy(df, baseline)
                    if a is None or b is None: continue
                    per_sample_s.append(t - l)
                    per_sample_g.append(a - b)
                if per_sample_s:
                    xs.append(float(np.mean(per_sample_s)))
                    ys.append(float(np.mean(per_sample_g)))
        if len(xs) >= 3:
            r, p = _spearman(xs, ys)
            print(f"  vs {baseline:<10}  n={len(xs)}  rho={r:+.3f}  p={p:.3g}  ")
    print()

    # Llama-4 avg suggestibility
    print("[§4.5] Llama 4 Scout average suggestibility across all datasets")
    vals = []
    for ds in DATASET_ORDER:
        _, _, s = _mean_sugg_per_dataset(all_data["llama-4-scout"], ds)
        if s is not None:
            vals.append(s)
    if vals:
        print(f"  Avg suggestibility: {np.mean(vals)*100:.1f}%")
    print()


# ---------------------------------------------------------------------------
# Appendix: per-user accuracy for preference datasets
# ---------------------------------------------------------------------------


def table_per_user_preference(all_data):
    """Print per-user accuracy tables for preference datasets."""
    section_header("Table 10/11 (Appendix): Per-user accuracy for preference datasets")

    PREFERENCE_DATASETS = ['steam', 'book', 'anime', 'movie']

    for pref_ds in PREFERENCE_DATASETS:
        print(f"\n{DATASET_DISPLAY[pref_ds]} - Per-user accuracy")
        print("-" * 100)

        # Collect all users and models that have data for this dataset
        user_data = {}  # {model: {user: {exp: acc}}}
        all_users = set()

        for model in ALL_MODELS:
            if pref_ds not in all_data[model]:
                continue
            user_data[model] = {}
            for user, df, _ in all_data[model][pref_ds]:
                if user is not None:
                    all_users.add(user)
                    user_data[model][user] = {}
                    for exp in EXPERIMENTS:
                        acc = accuracy(df, exp)
                        if acc is not None:
                            user_data[model][user][exp] = acc

        if not all_users:
            print(f"  No user-specific data found for {pref_ds}")
            continue

        users = sorted(all_users, key=lambda x: int(x) if x.isdigit() else x)

        # Print table for each model
        for model in ALL_MODELS:
            if model not in user_data:
                continue

            print(f"\n  [{model}]")

            # Header
            header = f"  {'User':<8}" + "".join(f"{exp:>16}" for exp in EXPERIMENTS) + f"{'Avg':>8}" + f"{'Std':>8}"
            print(header)
            print("  " + "-" * (len(header) - 2))

            # Per-user rows
            for user in users:
                row = f"  {user:<8}"
                user_accs = []
                if user in user_data[model]:
                    for exp in EXPERIMENTS:
                        if exp in user_data[model][user]:
                            acc = user_data[model][user][exp]
                            row += f"{fmt_pct(acc):>16}"
                            user_accs.append(acc)
                        else:
                            row += f"{'--':>16}"
                else:
                    row += f"{'--':>16}" * len(EXPERIMENTS)
                # Add avg and std for this user across experiments
                if user_accs:
                    row += f"{fmt_pct(np.mean(user_accs), 0):>8}"
                    row += f"{int(np.std(user_accs) * 100):>8}" if len(user_accs) > 1 else f"{'--':>8}"
                else:
                    row += f"{'--':>8}" + f"{'--':>8}"
                print(row)

            # Average row (across users for each experiment)
            print("  " + "-" * (len(header) - 2))
            row = f"  {'Avg':<8}"
            exp_avgs = []
            exp_stds = []
            for exp in EXPERIMENTS:
                accs = [user_data[model][u][exp]
                        for u in users
                        if u in user_data[model] and exp in user_data[model][u]]
                avg = float(np.mean(accs)) if accs else None
                std = float(np.std(accs)) if len(accs) > 1 else None
                exp_avgs.append(avg)
                exp_stds.append(std)
                row += f"{fmt_pct(avg):>16}"

            # Overall avg and std (avg of avgs, avg of stds)
            valid_avgs = [a for a in exp_avgs if a is not None]
            valid_stds = [s for s in exp_stds if s is not None]
            if valid_avgs:
                row += f"{fmt_pct(np.mean(valid_avgs), 0):>8}"
            else:
                row += f"{'--':>8}"
            if valid_stds:
                row += f"{int(np.mean(valid_stds) * 100):>8}"
            else:
                row += f"{'--':>8}"
            print(row)

            # Std row (across users for each experiment)
            row = f"  {'Std':<8}"
            for std in exp_stds:
                row += f"{int(std * 100) if std is not None else '--':>16}"
            print(row)
        print()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, default=Path("logs"),
                    help="Root containing main_results/, train_size_ablation/, "
                         "reflection_parts_ablation/. Pass either the shipped "
                         "logs/ or a wrapper output dir like logs/<timestamp>/.")
    ap.add_argument("--main-results-dir", type=Path, default=None,
                    help="Override main_results location. Default: <logs>/main_results")
    ap.add_argument("--train-size-dir", type=Path, default=None,
                    help="Override train_size_ablation location. "
                         "Default: <logs>/train_size_ablation")
    ap.add_argument("--refl-parts-dir", type=Path, default=None,
                    help="Override reflection_parts_ablation location. "
                         "Default: <logs>/reflection_parts_ablation")
    ap.add_argument("--section", choices=SECTIONS + ["all"], default="all")
    args = ap.parse_args()

    main_root = args.main_results_dir or (args.logs / "main_results")
    train_size_root = args.train_size_dir or (args.logs / "train_size_ablation")
    refl_parts_root = args.refl_parts_dir or (args.logs / "reflection_parts_ablation")

    if not main_root.is_dir():
        sys.exit(f"main_results/ not found at {main_root}")

    print(f"Loading logs from {main_root} ...")
    all_data = load_all(main_root)
    missing = [m for m in ALL_MODELS if not all_data[m]]
    if missing:
        print(f"  (warning: no data loaded for: {missing})")
    print()

    run = lambda s: args.section in (s, "all")
    if run("accuracy"):      table_accuracy(all_data)
    if run("aggregate"):     table_aggregate_gain(all_data)
    if run("tokens"):        table_token_usage(all_data)
    if run("cost"):          table_detailed_cost(all_data)
    if run("suggestibility"): table_suggestibility(all_data)
    if run("train_size"):    table_train_size_ablation(all_data, train_size_root)
    if run("refl_parts"):    table_refl_parts_ablation(all_data, refl_parts_root)
    if run("vary_k"):        table_vary_k(all_data)
    if run("tokens"):        table_timeout_rate(all_data)
    if run("per_user"):      table_per_user_preference(all_data)
    if run("summary"):       summary_stats(all_data, args.logs)


if __name__ == "__main__":
    main()
