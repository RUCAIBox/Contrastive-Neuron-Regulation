#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 3 — analyze_neurons.py
──────────────────────────────
Identify candidate neurons that are more likely to be useful for intervention on
reasoning length, using paired long-CoT vs short-CoT activation data.

Main ideas:
1) Use paired analysis: delta = long - short for each matched pair
2) Keep direction: positive neurons (long > short) and negative neurons (long < short)
3) Add stability metrics: consistency of direction across pairs
4) Support single-stat analysis (mean/max/std) or fused multi-stat analysis
5) Optional bootstrap stability estimation

Input:
    --act_dir        activations/ directory from Step 2
    --paired_data    paired_data.jsonl from Step 1
    --out_dir        output directory

Output:
    neuron_rankings_positive.json
    neuron_rankings_negative.json
    top_neurons_positive.json
    top_neurons_negative.json
    neuron_rankings_positive_flat.csv
    neuron_rankings_negative_flat.csv
    summary.json
    analysis_figures/   (optional)

Recommended usage:
    python cnr/analyze_neurons.py \
      --act_dir /path/to/activations \
      --paired_data /path/to/paired_data.jsonl \
      --out_dir /path/to/out \
      --act_stat fused \
      --top_k_per_layer 50 \
      --bootstrap_runs 100
"""

from __future__ import annotations

import os
import json
import csv
import math
import argparse
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
from scipy import stats

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Basic utilities
# ─────────────────────────────────────────────────────────────────────────────

def zscore_normalize(arr: np.ndarray) -> np.ndarray:
    """Z-score normalize a 1-D array."""
    arr = np.asarray(arr, dtype=np.float64)
    mu = np.mean(arr)
    sigma = np.std(arr)
    if sigma < 1e-8:
        return np.zeros_like(arr, dtype=np.float64)
    return (arr - mu) / sigma


def safe_neg_log10_p(pvals: np.ndarray, eps: float = 1e-300) -> np.ndarray:
    """Convert p-values to -log10(p), safely clipped."""
    pvals = np.clip(np.asarray(pvals, dtype=np.float64), eps, 1.0)
    return -np.log10(pvals)


def rankdata_desc(values: np.ndarray) -> np.ndarray:
    """
    Return ranks for descending order.
    Largest value gets rank 1.
    """
    order = np.argsort(values)[::-1]
    ranks = np.empty_like(order, dtype=np.int64)
    ranks[order] = np.arange(1, len(values) + 1)
    return ranks


def load_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Paired metrics
# ─────────────────────────────────────────────────────────────────────────────

def paired_effect_size(delta: np.ndarray) -> np.ndarray:
    """
    Paired effect size per neuron:
        mean(delta) / std(delta)
    delta: (N, D)
    Returns: (D,)
    """
    mu = delta.mean(axis=0)
    sd = delta.std(axis=0, ddof=1)
    return mu / (sd + 1e-8)


def paired_ttest(delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    One-sample t-test on paired differences against 0.
    delta: (N, D)
    Returns:
        t_stats: (D,)
        p_vals : (D,)
    """
    D = delta.shape[1]
    t_arr = np.zeros(D, dtype=np.float64)
    p_arr = np.ones(D, dtype=np.float64)
    for d in range(D):
        try:
            t_stat, p_val = stats.ttest_1samp(delta[:, d], popmean=0.0, nan_policy="omit")
            t_arr[d] = 0.0 if np.isnan(t_stat) else float(t_stat)
            p_arr[d] = 1.0 if np.isnan(p_val) else float(p_val)
        except Exception:
            t_arr[d] = 0.0
            p_arr[d] = 1.0
    return t_arr, p_arr


def paired_wilcoxon(delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Wilcoxon signed-rank test on paired differences against 0.
    More robust than t-test, but slower.
    Returns:
        w_stats: (D,)
        p_vals : (D,)
    """
    D = delta.shape[1]
    w_arr = np.zeros(D, dtype=np.float64)
    p_arr = np.ones(D, dtype=np.float64)
    for d in range(D):
        x = delta[:, d]
        # If all values are identical or effectively zero, test is not informative
        if np.allclose(x, x[0], atol=1e-12):
            w_arr[d] = 0.0
            p_arr[d] = 1.0
            continue
        try:
            stat, p = stats.wilcoxon(x, zero_method="wilcox", correction=False, alternative="two-sided")
            w_arr[d] = 0.0 if np.isnan(stat) else float(stat)
            p_arr[d] = 1.0 if np.isnan(p) else float(p)
        except Exception:
            w_arr[d] = 0.0
            p_arr[d] = 1.0
    return w_arr, p_arr


def corr_with_length_gap(delta: np.ndarray, length_gap: np.ndarray) -> np.ndarray:
    """
    Correlation between per-pair activation delta and per-pair CoT length gap.
    delta:      (N, D)
    length_gap: (N,)
    Returns:    (D,)
    """
    D = delta.shape[1]
    r_arr = np.zeros(D, dtype=np.float64)

    lg_std = np.std(length_gap)
    if lg_std < 1e-8:
        return r_arr

    for d in range(D):
        x = delta[:, d]
        if np.std(x) < 1e-8:
            r_arr[d] = 0.0
            continue
        try:
            r, _ = stats.pearsonr(x, length_gap)
            r_arr[d] = 0.0 if np.isnan(r) else float(r)
        except Exception:
            r_arr[d] = 0.0
    return r_arr


def direction_consistency(delta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        consistency_pos = P(delta > 0)
        consistency_neg = P(delta < 0)
    """
    consistency_pos = (delta > 0).mean(axis=0).astype(np.float64)
    consistency_neg = (delta < 0).mean(axis=0).astype(np.float64)
    return consistency_pos, consistency_neg


# ─────────────────────────────────────────────────────────────────────────────
# Scoring
# ─────────────────────────────────────────────────────────────────────────────

def compute_directional_scores(
    delta: np.ndarray,              # (N, D)
    length_gap: np.ndarray,         # (N,)
    direction: str,                 # "positive" or "negative"
    test_name: str,                 # "ttest" or "wilcoxon"
    weights: Dict[str, float],
) -> Dict[str, np.ndarray]:
    """
    Compute directional scores for one layer.
    Positive means prefer neurons with long > short.
    Negative means prefer neurons with long < short.
    """
    assert direction in ("positive", "negative")
    assert test_name in ("ttest", "wilcoxon")

    mean_delta = delta.mean(axis=0)                            # (D,)
    paired_d   = paired_effect_size(delta)                     # (D,)
    cons_pos, cons_neg = direction_consistency(delta)          # (D,), (D,)
    r_gap      = corr_with_length_gap(delta, length_gap)       # (D,)

    if test_name == "ttest":
        test_stat, p_vals = paired_ttest(delta)
    else:
        test_stat, p_vals = paired_wilcoxon(delta)

    if direction == "positive":
        direction_mean = mean_delta
        direction_d    = paired_d
        direction_cons = cons_pos
        direction_corr = np.maximum(r_gap, 0.0)
        direction_test = test_stat
        keep_mask_base = mean_delta > 0
    else:
        # For negative neurons, flip sign so that "larger is better" under this direction
        direction_mean = -mean_delta
        direction_d    = -paired_d
        direction_cons = cons_neg
        direction_corr = np.maximum(-r_gap, 0.0)
        direction_test = np.abs(test_stat)
        keep_mask_base = mean_delta < 0

    neglogp = safe_neg_log10_p(p_vals)

    score = (
        weights["mean_delta"] * zscore_normalize(direction_mean)
        + weights["paired_d"] * zscore_normalize(direction_d)
        + weights["consistency"] * zscore_normalize(direction_cons)
        + weights["pvalue"] * zscore_normalize(neglogp)
        + weights["length_corr"] * zscore_normalize(direction_corr)
    )

    return {
        "mean_delta": mean_delta,
        "paired_d": paired_d,
        "consistency_pos": cons_pos,
        "consistency_neg": cons_neg,
        "length_corr": r_gap,
        "test_stat": test_stat,
        "p_vals": p_vals,
        "score": score,
        "keep_mask_base": keep_mask_base,
    }


def filter_directional_neurons(
    metrics: Dict[str, np.ndarray],
    direction: str,
    min_mean_delta: float,
    min_paired_d: float,
    min_consistency: float,
    p_threshold: float,
) -> np.ndarray:
    """
    Build filter mask for positive / negative neurons.
    """
    mean_delta = metrics["mean_delta"]
    paired_d   = metrics["paired_d"]
    p_vals     = metrics["p_vals"]
    cons_pos   = metrics["consistency_pos"]
    cons_neg   = metrics["consistency_neg"]

    if direction == "positive":
        mask = (
            (mean_delta >= min_mean_delta) &
            (paired_d >= min_paired_d) &
            (cons_pos >= min_consistency) &
            (p_vals <= p_threshold)
        )
    else:
        mask = (
            (mean_delta <= -min_mean_delta) &
            (paired_d <= -min_paired_d) &
            (cons_neg >= min_consistency) &
            (p_vals <= p_threshold)
        )
    return mask


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap stability
# ─────────────────────────────────────────────────────────────────────────────

def bootstrap_selection_frequency(
    delta: np.ndarray,                    # (N, D)
    length_gap: np.ndarray,               # (N,)
    direction: str,
    test_name: str,
    weights: Dict[str, float],
    top_k: int,
    n_runs: int,
    seed: int,
    min_mean_delta: float,
    min_paired_d: float,
    min_consistency: float,
    p_threshold: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap selection frequency and mean rank within a layer.

    Returns:
        select_freq: (D,)  fraction of bootstrap runs selected into top-k
        mean_rank  : (D,)  mean descending rank across runs (smaller = better)
    """
    N, D = delta.shape
    rng = np.random.default_rng(seed)

    if n_runs <= 0:
        return np.zeros(D, dtype=np.float64), np.full(D, np.inf, dtype=np.float64)

    selected_count = np.zeros(D, dtype=np.int64)
    rank_sum = np.zeros(D, dtype=np.float64)

    for _ in range(n_runs):
        idx = rng.integers(0, N, size=N)
        delta_b = delta[idx]
        gap_b   = length_gap[idx]

        metrics_b = compute_directional_scores(
            delta=delta_b,
            length_gap=gap_b,
            direction=direction,
            test_name=test_name,
            weights=weights,
        )

        filt_b = filter_directional_neurons(
            metrics=metrics_b,
            direction=direction,
            min_mean_delta=min_mean_delta,
            min_paired_d=min_paired_d,
            min_consistency=min_consistency,
            p_threshold=p_threshold,
        )

        scores_b = metrics_b["score"].copy()
        scores_b[~filt_b] = -np.inf

        finite_mask = np.isfinite(scores_b)
        if finite_mask.sum() == 0:
            continue

        ranks = np.full(D, np.inf, dtype=np.float64)
        valid_scores = scores_b.copy()
        valid_scores[~finite_mask] = -np.inf

        # descending rank
        valid_idx = np.where(finite_mask)[0]
        valid_ranks = rankdata_desc(valid_scores[valid_idx])
        ranks[valid_idx] = valid_ranks

        rank_sum[finite_mask] += ranks[finite_mask]

        top_idx = np.argsort(valid_scores)[::-1][:top_k]
        top_idx = [i for i in top_idx if np.isfinite(valid_scores[i])]
        selected_count[top_idx] += 1

    select_freq = selected_count.astype(np.float64) / max(n_runs, 1)

    mean_rank = np.full(D, np.inf, dtype=np.float64)
    chosen = rank_sum > 0
    mean_rank[chosen] = rank_sum[chosen] / max(n_runs, 1)

    return select_freq, mean_rank


# ─────────────────────────────────────────────────────────────────────────────
# Activation loading / fusion
# ─────────────────────────────────────────────────────────────────────────────

def load_activation_stat(act_dir: str, stat_name: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load one activation stat:
        returns long_acts, short_acts with shape (N, L, D)
    """
    long_acts = np.load(os.path.join(act_dir, f"long_{stat_name}.npy"))
    short_acts = np.load(os.path.join(act_dir, f"short_{stat_name}.npy"))
    return long_acts, short_acts


def fuse_scores(
    layer_metric_maps: Dict[str, Dict[str, np.ndarray]],
    fuse_weights: Dict[str, float],
) -> Dict[str, np.ndarray]:
    """
    Fuse metric maps from mean / max / std analyses at score level.
    Expects each stat to provide arrays with the same shape.
    """
    stats_present = list(layer_metric_maps.keys())
    assert len(stats_present) > 0

    ref = next(iter(layer_metric_maps.values()))
    out = {}

    # Keep original fields from reference when meaningful
    for key in ref.keys():
        # For raw descriptive metrics, we fuse with weighted average where possible
        if key in {
            "mean_delta", "paired_d", "consistency_pos", "consistency_neg",
            "length_corr", "test_stat", "p_vals", "score"
        }:
            arr = None
            total_w = 0.0
            for stat_name, m in layer_metric_maps.items():
                w = fuse_weights.get(stat_name, 0.0)
                if w <= 0:
                    continue
                if arr is None:
                    arr = w * m[key]
                else:
                    arr += w * m[key]
                total_w += w
            if arr is None or total_w <= 0:
                out[key] = ref[key].copy()
            else:
                out[key] = arr / total_w
        else:
            out[key] = ref[key].copy()

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Layer analysis
# ─────────────────────────────────────────────────────────────────────────────

def analyze_one_layer_one_stat(
    long_layer: np.ndarray,        # (N, D)
    short_layer: np.ndarray,       # (N, D)
    length_gap: np.ndarray,        # (N,)
    direction: str,
    test_name: str,
    weights: Dict[str, float],
) -> Dict[str, np.ndarray]:
    delta = long_layer - short_layer
    return compute_directional_scores(
        delta=delta,
        length_gap=length_gap,
        direction=direction,
        test_name=test_name,
        weights=weights,
    )


def select_top_indices(
    metrics: Dict[str, np.ndarray],
    direction: str,
    top_k_per_layer: int,
    min_mean_delta: float,
    min_paired_d: float,
    min_consistency: float,
    p_threshold: float,
    min_select_freq: float = 0.0,
    select_freq: Optional[np.ndarray] = None,
) -> Tuple[List[int], np.ndarray]:
    """
    Apply directional filters and return top indices.
    """
    filt = filter_directional_neurons(
        metrics=metrics,
        direction=direction,
        min_mean_delta=min_mean_delta,
        min_paired_d=min_paired_d,
        min_consistency=min_consistency,
        p_threshold=p_threshold,
    )

    if select_freq is not None:
        filt = filt & (select_freq >= min_select_freq)

    scores = metrics["score"].copy()
    scores[~filt] = -np.inf

    top_indices = np.argsort(scores)[::-1][:top_k_per_layer]
    top_indices = [int(i) for i in top_indices if np.isfinite(scores[i])]
    return top_indices, filt


def layer_score_from_top(metrics: Dict[str, np.ndarray], top_indices: List[int]) -> float:
    """
    Layer score = mean score of selected top neurons.
    If none selected, return -inf.
    """
    if not top_indices:
        return float("-inf")
    return float(np.mean(metrics["score"][top_indices]))


# ─────────────────────────────────────────────────────────────────────────────
# Output helpers
# ─────────────────────────────────────────────────────────────────────────────

def write_flat_csv(
    out_csv: str,
    layer_results: List[Dict],
    direction: str,
):
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "direction",
            "layer",
            "neuron",
            "score",
            "mean_delta",
            "paired_d",
            "consistency",
            "p_val",
            "length_corr",
            "bootstrap_select_freq",
            "bootstrap_mean_rank",
        ])
        for lr in layer_results:
            for row in lr["top_rows"]:
                writer.writerow([
                    direction,
                    lr["layer_idx"],
                    row["neuron_idx"],
                    round(row["score"], 6),
                    round(row["mean_delta"], 6),
                    round(row["paired_d"], 6),
                    round(row["consistency"], 6),
                    round(row["p_val"], 10),
                    round(row["length_corr"], 6),
                    round(row["bootstrap_select_freq"], 6),
                    round(row["bootstrap_mean_rank"], 6) if np.isfinite(row["bootstrap_mean_rank"]) else "inf",
                ])


def save_json(path: str, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def make_plots(
    pos_layer_results: List[Dict],
    neg_layer_results: List[Dict],
    out_dir: str,
):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not available, skipping plots")
        return

    fig_dir = os.path.join(out_dir, "analysis_figures")
    os.makedirs(fig_dir, exist_ok=True)

    # Plot 1: positive / negative layer scores
    for name, layer_results in [("positive", pos_layer_results), ("negative", neg_layer_results)]:
        xs = [lr["layer_idx"] for lr in layer_results]
        ys = [lr["layer_score"] if np.isfinite(lr["layer_score"]) else -10 for lr in layer_results]

        plt.figure(figsize=(12, 4))
        plt.bar(xs, ys)
        plt.xlabel("Layer")
        plt.ylabel("Layer score (mean of selected top neurons)")
        plt.title(f"Per-layer {name} neuron scores")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"layer_scores_{name}.png"), dpi=150)
        plt.close()

    # Plot 2: selected neuron count per layer
    for name, layer_results in [("positive", pos_layer_results), ("negative", neg_layer_results)]:
        xs = [lr["layer_idx"] for lr in layer_results]
        ys = [lr["n_selected"] for lr in layer_results]

        plt.figure(figsize=(12, 4))
        plt.bar(xs, ys)
        plt.xlabel("Layer")
        plt.ylabel("# selected neurons")
        plt.title(f"Selected {name} neurons per layer")
        plt.tight_layout()
        plt.savefig(os.path.join(fig_dir, f"selected_counts_{name}.png"), dpi=150)
        plt.close()

    logger.info(f"Plots saved to {fig_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# Argument parsing
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(
        description="Step 3 v2: Identify better intervention candidates from paired activation data"
    )
    ap.add_argument("--act_dir", required=True, help="activations/ directory from Step 2")
    ap.add_argument("--paired_data", required=True, help="paired_data.jsonl from Step 1")
    ap.add_argument("--out_dir", required=True)

    # Stats
    ap.add_argument(
        "--act_stat",
        default="fused",
        choices=["mean", "max", "std", "fused"],
        help="Which activation stat to analyze. 'fused' combines mean/max/std.",
    )
    ap.add_argument("--fuse_w_mean", type=float, default=0.5)
    ap.add_argument("--fuse_w_max",  type=float, default=0.3)
    ap.add_argument("--fuse_w_std",  type=float, default=0.2)

    # Selection size
    ap.add_argument("--top_k_per_layer", type=int, default=50)
    ap.add_argument(
        "--top_k_layers",
        type=int,
        default=-1,
        help="Keep only top-K layers by layer score. <=0 means keep all layers."
    )

    # Test
    ap.add_argument(
        "--test_name",
        default="ttest",
        choices=["ttest", "wilcoxon"],
        help="Paired statistical test"
    )

    # Directional filter thresholds
    ap.add_argument("--min_mean_delta", type=float, default=0.01)
    ap.add_argument("--min_paired_d", type=float, default=0.20)
    ap.add_argument("--min_consistency", type=float, default=0.65)
    ap.add_argument("--p_threshold", type=float, default=0.05)

    # Eq. (4) is implemented as a sum with signed coefficients.
    # The p-value feature itself is z(-log10(p)).
    cas = ap.add_argument_group("Signed CAS coefficients (Eq. 4)")
    cas.add_argument("--w_mean_delta", type=float, default=0.30, help="Mean difference (default: %(default)s)")
    cas.add_argument("--w_paired_d", type=float, default=-0.25, help="Paired effect size (default: %(default)s)")
    cas.add_argument("--w_consistency", type=float, default=-0.25, help="Consistency (default: %(default)s)")
    cas.add_argument("--w_pvalue", type=float, default=-0.10, help="-log10(p) (default: %(default)s)")
    cas.add_argument("--w_length_corr", type=float, default=-0.10, help="Length correlation (default: %(default)s)")

    # Bootstrap
    ap.add_argument("--bootstrap_runs", type=int, default=0,
                    help="Number of bootstrap runs for stability. 0 disables bootstrap.")
    ap.add_argument("--bootstrap_seed", type=int, default=42)
    ap.add_argument("--min_select_freq", type=float, default=0.0,
                    help="If bootstrap is enabled, require selection freq >= this value.")

    # Misc
    ap.add_argument("--plot", action="store_true")
    return ap.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    # Load meta
    meta_path = os.path.join(args.act_dir, "meta.json")
    with open(meta_path, "r") as f:
        meta = json.load(f)

    n_layers = meta["n_layers"]
    inter_dim = meta["intermediate_dim"]
    logger.info(f"Model: {meta['model_path']} | layers={n_layers} | dim={inter_dim}")

    # Load paired data
    pairs = load_jsonl(args.paired_data)

    # Load lengths
    long_lengths = np.array([r["long_cot_tokens"] for r in pairs], dtype=np.float64)
    short_lengths = np.array([r["short_cot_tokens"] for r in pairs], dtype=np.float64)
    length_gap = long_lengths - short_lengths

    # Load activations
    stats_to_load = ["mean", "max", "std"] if args.act_stat == "fused" else [args.act_stat]
    activation_maps = {}

    for stat_name in stats_to_load:
        long_acts, short_acts = load_activation_stat(args.act_dir, stat_name)
        activation_maps[stat_name] = {
            "long": long_acts,
            "short": short_acts,
        }
        logger.info(f"Loaded {stat_name}: {long_acts.shape}")

    # Align N
    N = min(
        len(pairs),
        min(v["long"].shape[0] for v in activation_maps.values()),
        min(v["short"].shape[0] for v in activation_maps.values()),
    )
    long_lengths = long_lengths[:N]
    short_lengths = short_lengths[:N]
    length_gap = length_gap[:N]

    for stat_name in activation_maps.keys():
        activation_maps[stat_name]["long"] = activation_maps[stat_name]["long"][:N]
        activation_maps[stat_name]["short"] = activation_maps[stat_name]["short"][:N]

    logger.info(f"Aligned sample count: N={N}")

    score_weights = {
        "mean_delta": args.w_mean_delta,
        "paired_d": args.w_paired_d,
        "consistency": args.w_consistency,
        "pvalue": args.w_pvalue,
        "length_corr": args.w_length_corr,
    }
    fuse_weights = {
        "mean": args.fuse_w_mean,
        "max": args.fuse_w_max,
        "std": args.fuse_w_std,
    }

    logger.info("Signed CAS coefficients: %s", json.dumps(score_weights, sort_keys=True))
    logger.info("Activation fusion weights: %s", json.dumps(fuse_weights, sort_keys=True))

    pos_layer_results = []
    neg_layer_results = []

    # Analyze each layer
    for layer_idx in range(n_layers):
        per_stat_metrics_pos = {}
        per_stat_metrics_neg = {}

        for stat_name in stats_to_load:
            la = activation_maps[stat_name]["long"][:, layer_idx, :]   # (N, D)
            sa = activation_maps[stat_name]["short"][:, layer_idx, :]  # (N, D)

            per_stat_metrics_pos[stat_name] = analyze_one_layer_one_stat(
                long_layer=la,
                short_layer=sa,
                length_gap=length_gap,
                direction="positive",
                test_name=args.test_name,
                weights=score_weights,
            )
            per_stat_metrics_neg[stat_name] = analyze_one_layer_one_stat(
                long_layer=la,
                short_layer=sa,
                length_gap=length_gap,
                direction="negative",
                test_name=args.test_name,
                weights=score_weights,
            )

        # Fuse if needed
        if args.act_stat == "fused":
            metrics_pos = fuse_scores(per_stat_metrics_pos, fuse_weights)
            metrics_neg = fuse_scores(per_stat_metrics_neg, fuse_weights)
            delta_for_bootstrap = None
        else:
            metrics_pos = per_stat_metrics_pos[args.act_stat]
            metrics_neg = per_stat_metrics_neg[args.act_stat]

        # Bootstrap uses one concrete delta source
        # If fused, bootstrap on mean by default (most stable baseline)
        boot_stat = "mean" if args.act_stat == "fused" else args.act_stat
        boot_long = activation_maps[boot_stat]["long"][:, layer_idx, :]
        boot_short = activation_maps[boot_stat]["short"][:, layer_idx, :]
        boot_delta = boot_long - boot_short

        # Positive bootstrap
        if args.bootstrap_runs > 0:
            pos_select_freq, pos_mean_rank = bootstrap_selection_frequency(
                delta=boot_delta,
                length_gap=length_gap,
                direction="positive",
                test_name=args.test_name,
                weights=score_weights,
                top_k=args.top_k_per_layer,
                n_runs=args.bootstrap_runs,
                seed=args.bootstrap_seed + layer_idx * 17 + 1,
                min_mean_delta=args.min_mean_delta,
                min_paired_d=args.min_paired_d,
                min_consistency=args.min_consistency,
                p_threshold=args.p_threshold,
            )
            neg_select_freq, neg_mean_rank = bootstrap_selection_frequency(
                delta=boot_delta,
                length_gap=length_gap,
                direction="negative",
                test_name=args.test_name,
                weights=score_weights,
                top_k=args.top_k_per_layer,
                n_runs=args.bootstrap_runs,
                seed=args.bootstrap_seed + layer_idx * 17 + 2,
                min_mean_delta=args.min_mean_delta,
                min_paired_d=args.min_paired_d,
                min_consistency=args.min_consistency,
                p_threshold=args.p_threshold,
            )
        else:
            pos_select_freq = np.zeros(inter_dim, dtype=np.float64)
            pos_mean_rank   = np.full(inter_dim, np.inf, dtype=np.float64)
            neg_select_freq = np.zeros(inter_dim, dtype=np.float64)
            neg_mean_rank   = np.full(inter_dim, np.inf, dtype=np.float64)

        # Select positive
        pos_top_indices, pos_filt = select_top_indices(
            metrics=metrics_pos,
            direction="positive",
            top_k_per_layer=args.top_k_per_layer,
            min_mean_delta=args.min_mean_delta,
            min_paired_d=args.min_paired_d,
            min_consistency=args.min_consistency,
            p_threshold=args.p_threshold,
            min_select_freq=args.min_select_freq,
            select_freq=pos_select_freq if args.bootstrap_runs > 0 else None,
        )

        # Select negative
        neg_top_indices, neg_filt = select_top_indices(
            metrics=metrics_neg,
            direction="negative",
            top_k_per_layer=args.top_k_per_layer,
            min_mean_delta=args.min_mean_delta,
            min_paired_d=args.min_paired_d,
            min_consistency=args.min_consistency,
            p_threshold=args.p_threshold,
            min_select_freq=args.min_select_freq,
            select_freq=neg_select_freq if args.bootstrap_runs > 0 else None,
        )

        pos_rows = []
        for i in pos_top_indices:
            pos_rows.append({
                "neuron_idx": int(i),
                "score": float(metrics_pos["score"][i]),
                "mean_delta": float(metrics_pos["mean_delta"][i]),
                "paired_d": float(metrics_pos["paired_d"][i]),
                "consistency": float(metrics_pos["consistency_pos"][i]),
                "p_val": float(metrics_pos["p_vals"][i]),
                "length_corr": float(metrics_pos["length_corr"][i]),
                "bootstrap_select_freq": float(pos_select_freq[i]),
                "bootstrap_mean_rank": float(pos_mean_rank[i]) if np.isfinite(pos_mean_rank[i]) else float("inf"),
            })

        neg_rows = []
        for i in neg_top_indices:
            neg_rows.append({
                "neuron_idx": int(i),
                "score": float(metrics_neg["score"][i]),
                "mean_delta": float(metrics_neg["mean_delta"][i]),
                "paired_d": float(metrics_neg["paired_d"][i]),
                "consistency": float(metrics_neg["consistency_neg"][i]),
                "p_val": float(metrics_neg["p_vals"][i]),
                "length_corr": float(metrics_neg["length_corr"][i]),
                "bootstrap_select_freq": float(neg_select_freq[i]),
                "bootstrap_mean_rank": float(neg_mean_rank[i]) if np.isfinite(neg_mean_rank[i]) else float("inf"),
            })

        pos_layer_score = layer_score_from_top(metrics_pos, pos_top_indices)
        neg_layer_score = layer_score_from_top(metrics_neg, neg_top_indices)

        pos_layer_results.append({
            "layer_idx": layer_idx,
            "layer_score": pos_layer_score,
            "n_selected": len(pos_top_indices),
            "n_filtered_pass": int(pos_filt.sum()),
            "top_rows": pos_rows,
        })
        neg_layer_results.append({
            "layer_idx": layer_idx,
            "layer_score": neg_layer_score,
            "n_selected": len(neg_top_indices),
            "n_filtered_pass": int(neg_filt.sum()),
            "top_rows": neg_rows,
        })

        if pos_top_indices:
            logger.info(
                f"[POS] Layer {layer_idx:3d} | pass={int(pos_filt.sum()):5d} "
                f"| selected={len(pos_top_indices):3d} "
                f"| top score={metrics_pos['score'][pos_top_indices[0]]:.3f}"
            )
        else:
            logger.info(
                f"[POS] Layer {layer_idx:3d} | pass={int(pos_filt.sum()):5d} | no neuron selected"
            )

        if neg_top_indices:
            logger.info(
                f"[NEG] Layer {layer_idx:3d} | pass={int(neg_filt.sum()):5d} "
                f"| selected={len(neg_top_indices):3d} "
                f"| top score={metrics_neg['score'][neg_top_indices[0]]:.3f}"
            )
        else:
            logger.info(
                f"[NEG] Layer {layer_idx:3d} | pass={int(neg_filt.sum()):5d} | no neuron selected"
            )

    # Keep top-K layers if requested
    def select_active_layers(layer_results: List[Dict], top_k_layers: int) -> set:
        if top_k_layers <= 0:
            return set(lr["layer_idx"] for lr in layer_results)
        finite_pairs = [(lr["layer_idx"], lr["layer_score"]) for lr in layer_results if np.isfinite(lr["layer_score"])]
        finite_pairs = sorted(finite_pairs, key=lambda x: x[1], reverse=True)
        return set([x[0] for x in finite_pairs[:top_k_layers]])

    active_pos_layers = select_active_layers(pos_layer_results, args.top_k_layers)
    active_neg_layers = select_active_layers(neg_layer_results, args.top_k_layers)

    top_neurons_positive = {
        str(lr["layer_idx"]): [int(r["neuron_idx"]) for r in lr["top_rows"]]
        for lr in pos_layer_results
        if lr["layer_idx"] in active_pos_layers and len(lr["top_rows"]) > 0
    }
    top_neurons_negative = {
        str(lr["layer_idx"]): [int(r["neuron_idx"]) for r in lr["top_rows"]]
        for lr in neg_layer_results
        if lr["layer_idx"] in active_neg_layers and len(lr["top_rows"]) > 0
    }

    # Save outputs
    pos_rankings_path = os.path.join(args.out_dir, "neuron_rankings_positive.json")
    neg_rankings_path = os.path.join(args.out_dir, "neuron_rankings_negative.json")
    pos_top_path = os.path.join(args.out_dir, "top_neurons_positive.json")
    neg_top_path = os.path.join(args.out_dir, "top_neurons_negative.json")
    pos_csv_path = os.path.join(args.out_dir, "neuron_rankings_positive_flat.csv")
    neg_csv_path = os.path.join(args.out_dir, "neuron_rankings_negative_flat.csv")
    summary_path = os.path.join(args.out_dir, "summary.json")

    config_dump = {
        "act_stat": args.act_stat,
        "fuse_weights": fuse_weights,
        "test_name": args.test_name,
        "top_k_per_layer": args.top_k_per_layer,
        "top_k_layers": args.top_k_layers,
        "min_mean_delta": args.min_mean_delta,
        "min_paired_d": args.min_paired_d,
        "min_consistency": args.min_consistency,
        "p_threshold": args.p_threshold,
        "score_weights": score_weights,
        "bootstrap_runs": args.bootstrap_runs,
        "bootstrap_seed": args.bootstrap_seed,
        "min_select_freq": args.min_select_freq,
    }

    save_json(pos_rankings_path, {
        "meta": meta,
        "config": config_dump,
        "direction": "positive",
        "layer_results": pos_layer_results,
    })
    save_json(neg_rankings_path, {
        "meta": meta,
        "config": config_dump,
        "direction": "negative",
        "layer_results": neg_layer_results,
    })
    save_json(pos_top_path, top_neurons_positive)
    save_json(neg_top_path, top_neurons_negative)

    write_flat_csv(pos_csv_path, pos_layer_results, "positive")
    write_flat_csv(neg_csv_path, neg_layer_results, "negative")

    total_pos = sum(len(v) for v in top_neurons_positive.values())
    total_neg = sum(len(v) for v in top_neurons_negative.values())

    summary = {
        "total_positive_neurons": total_pos,
        "total_negative_neurons": total_neg,
        "positive_active_layers": len(top_neurons_positive),
        "negative_active_layers": len(top_neurons_negative),
        "top_neurons_positive_path": os.path.abspath(pos_top_path),
        "top_neurons_negative_path": os.path.abspath(neg_top_path),
        "positive_rankings_path": os.path.abspath(pos_rankings_path),
        "negative_rankings_path": os.path.abspath(neg_rankings_path),
        "positive_csv_path": os.path.abspath(pos_csv_path),
        "negative_csv_path": os.path.abspath(neg_csv_path),
    }
    save_json(summary_path, summary)

    logger.info(f"Positive neurons identified: {total_pos} across {len(top_neurons_positive)} layers")
    logger.info(f"Negative neurons identified: {total_neg} across {len(top_neurons_negative)} layers")
    logger.info(f"Saved to {args.out_dir}")
    print(json.dumps(summary, indent=2))

    if args.plot:
        make_plots(pos_layer_results, neg_layer_results, args.out_dir)


if __name__ == "__main__":
    main()
