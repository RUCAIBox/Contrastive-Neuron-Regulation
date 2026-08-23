#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1 — collect_paired_data.py
────────────────────────────────
For each question, sample N outputs at temperature T.
Keep only *correct* outputs; then pair:
    long_sample  = the correct output with the most CoT tokens
    short_sample = the correct output with the fewest CoT tokens

If a question has only one correct sample (cannot pair), it is skipped.

Output: paired_data.jsonl
Each line: {
    "question":     str,
    "gt_answer":    str,
    "long_output":  str,   # full model output (reasoning + \\boxed{})
    "short_output": str,
    "long_cot_tokens":  int,   # tokens before \\boxed{}
    "short_cot_tokens": int,
    "long_gen_tokens":  int,
    "short_gen_tokens": int,
    "subject":      str,
    "level":        str,
}

Uses vLLM for fast sampling (temperature > 0, multiple completions per prompt).
"""

from __future__ import annotations

import os
import sys
import re
import json
import argparse
import logging
from typing import Dict, Any, List, Optional, Tuple

import numpy as np
import torch
from vllm import LLM, SamplingParams
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Answer extraction (copy from baseline, self-contained) ───────────────────

def extract_last_boxed(text: str) -> str:
    last_content = ""
    for m in re.finditer(r"\\boxed\s*\{", text):
        i = m.end()
        depth, start = 1, i
        while i < len(text) and depth > 0:
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
            i += 1
        if depth == 0:
            c = text[start:i - 1].strip()
            if c:
                last_content = c
    return last_content


def find_boxed_start(text: str) -> int:
    """Return char index of the LAST \\boxed occurrence, or len(text) if not found."""
    positions = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    return positions[-1] if positions else len(text)


def count_tokens_simple(tokenizer, text: str) -> int:
    if not text:
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


# ── Evaluator ────────────────────────────────────────────────────────────────

def normalize_ans(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s


def is_correct_simple(pred: str, gt: str) -> bool:
    """Fallback: normalized string match."""
    return normalize_ans(pred) == normalize_ans(gt)


def load_evaluator():
    try:
        from evaluator.evaluator import MATHEvaluator
        ev = MATHEvaluator(data_name="math")
        logger.info("Using MATHEvaluator")
        return ev
    except ImportError:
        logger.warning("MATHEvaluator not found, using string-match fallback")
        return None


def check_correct(evaluator, output: str, gt_answer: str) -> bool:
    pred = extract_last_boxed(output)
    if not pred:
        nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?", output.replace(",", ""))
        pred = nums[-1].strip() if nums else ""
    if evaluator is not None:
        return bool(evaluator.score(output, {"answer": gt_answer}))
    return is_correct_simple(pred, gt_answer)


# ── Dataset loading ───────────────────────────────────────────────────────────

import pandas as pd

MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry",
    "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]


def _first_key(d, keys):
    for k in keys:
        if k in d and d[k] is not None:
            return k
    return None


def _extract_gt(row):
    if row.get("answer") is not None:
        return str(row["answer"])
    sol = str(row.get("solution", "") or "")
    boxed = extract_last_boxed(sol)
    if boxed:
        return boxed
    nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?", sol.replace(",", ""))
    return nums[-1].strip() if nums else sol.strip().splitlines()[-1]


def load_parquet(data_root: str, subject: str, split: str, max_samples: int) -> List[Dict]:
    path = os.path.join(data_root, subject, f"{split}-00000-of-00001.parquet")
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    rows = df.to_dict(orient="records")
    if max_samples > 0:
        rows = rows[:max_samples]
    out = []
    for r in rows:
        qk = _first_key(r, ["problem", "question", "input", "Question"])
        if qk is None:
            continue
        out.append({
            "question": str(r[qk]),
            "answer":   _extract_gt(r),
            "subject":  subject,
            "level":    str(r.get("level", "")),
            "type":     str(r.get("type", "")),
        })
    return out


# ── Prompt ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful math assistant. "
    "Solve the problem step by step and put your final answer in \\boxed{}."
)


def build_prompt(question: str, use_chat: bool) -> str:
    if use_chat:
        return (
            f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
            f"<|im_start|>user\n{question.strip()}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
    return (
        f"### System:\n{SYSTEM_PROMPT}\n\n"
        f"### User:\n{question.strip()}\n\n"
        f"### Assistant:\n"
    )


# ── Core pairing logic ────────────────────────────────────────────────────────

def pair_samples(
    correct_outputs: List[str],
    tokenizer,
) -> Optional[Tuple[str, str, int, int]]:
    """
    Given a list of correct outputs for one question,
    return (long_output, short_output, long_cot_tokens, short_cot_tokens)
    or None if fewer than 2 correct samples.
    """
    if len(correct_outputs) < 2:
        return None

    def cot_len(text):
        start = find_boxed_start(text)
        return count_tokens_simple(tokenizer, text[:start])

    scored = [(cot_len(o), o) for o in correct_outputs]
    scored.sort(key=lambda x: x[0])

    short_len, short_out = scored[0]
    long_len,  long_out  = scored[-1]

    if long_len == short_len:
        return None   # no variation in length, skip

    return long_out, short_out, long_len, short_len


# ── Main ──────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Step 1: Collect paired (long/short CoT) samples")
    ap.add_argument("--model_path",     required=True)
    ap.add_argument("--data_root",      required=True)
    ap.add_argument("--subjects",       default="all")
    ap.add_argument("--split",          default="train",
                    help="Which split to sample from (use train to avoid test leakage)")
    ap.add_argument("--max_questions",  type=int, default=500,
                    help="Max questions per subject")
    ap.add_argument("--n_samples",      type=int, default=8,
                    help="Number of samples per question (temperature sampling)")
    ap.add_argument("--temperature",    type=float, default=0.7)
    ap.add_argument("--top_p",          type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--batch_size",     type=int, default=64)
    ap.add_argument("--use_chat_template", action="store_true")
    # vLLM
    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_model_len",  type=int, default=8192)
    # Output
    ap.add_argument("--out_dir",        required=True)
    ap.add_argument("--min_len_ratio",  type=float, default=1.5,
                    help="Minimum ratio long_cot/short_cot to keep a pair (filter trivial pairs)")
    ap.add_argument("--seed",           type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    evaluator = load_evaluator()

    subjects = MATH_SUBJECTS if args.subjects.strip().lower() == "all" \
               else [s.strip() for s in args.subjects.split(",")]

    # Load all questions
    all_samples: List[Dict] = []
    for subj in subjects:
        try:
            rows = load_parquet(args.data_root, subj, args.split, args.max_questions)
            all_samples.extend(rows)
            logger.info(f"Loaded {len(rows)} from {subj}/{args.split}")
        except FileNotFoundError as e:
            logger.warning(f"Skipping {subj}: {e}")

    logger.info(f"Total questions: {len(all_samples)}")

    # vLLM engine
    logger.info("Initializing vLLM engine …")
    engine = LLM(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
    )
    tokenizer = engine.get_tokenizer()

    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_new_tokens,
        n=args.n_samples,
    )

    out_path    = os.path.join(args.out_dir, "paired_data.jsonl")
    stats_path  = os.path.join(args.out_dir, "paired_data_stats.json")

    batch_size  = args.batch_size
    num_batches = (len(all_samples) + batch_size - 1) // batch_size

    total_pairs   = 0
    total_skipped = 0
    len_ratios: List[float] = []

    with open(out_path, "w", encoding="utf-8") as fout:
        for b_idx in tqdm(range(num_batches), desc="Generating"):
            batch    = all_samples[b_idx * batch_size : (b_idx + 1) * batch_size]
            prompts  = [build_prompt(s["question"], args.use_chat_template) for s in batch]
            outputs  = engine.generate(prompts, sampling_params, use_tqdm=False)

            for sample, out_obj in zip(batch, outputs):
                # Collect all correct outputs
                correct_outs = [
                    o.text for o in out_obj.outputs
                    if check_correct(evaluator, o.text, sample["answer"])
                ]

                result = pair_samples(correct_outs, tokenizer)
                if result is None:
                    total_skipped += 1
                    continue

                long_out, short_out, long_cot, short_cot = result

                # Filter: require minimum length ratio
                ratio = long_cot / short_cot if short_cot > 0 else float("inf")
                if ratio < args.min_len_ratio:
                    total_skipped += 1
                    continue

                len_ratios.append(ratio)
                total_pairs += 1

                rec = {
                    "question":          sample["question"],
                    "gt_answer":         sample["answer"],
                    "subject":           sample["subject"],
                    "level":             sample.get("level", ""),
                    "long_output":       long_out,
                    "short_output":      short_out,
                    "long_cot_tokens":   long_cot,
                    "short_cot_tokens":  short_cot,
                    "long_gen_tokens":   count_tokens_simple(tokenizer, long_out),
                    "short_gen_tokens":  count_tokens_simple(tokenizer, short_out),
                    "len_ratio":         round(ratio, 3),
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "total_questions":  len(all_samples),
        "total_pairs":      total_pairs,
        "total_skipped":    total_skipped,
        "pair_rate":        round(total_pairs / len(all_samples), 4) if all_samples else 0,
        "len_ratio_mean":   round(float(np.mean(len_ratios)), 3) if len_ratios else 0,
        "len_ratio_median": round(float(np.median(len_ratios)), 3) if len_ratios else 0,
        "len_ratio_min":    round(float(np.min(len_ratios)), 3) if len_ratios else 0,
        "len_ratio_max":    round(float(np.max(len_ratios)), 3) if len_ratios else 0,
        "out_path":         os.path.abspath(out_path),
    }
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info(f"Pairs collected: {total_pairs} / {len(all_samples)} questions")
    logger.info(f"Avg long/short ratio: {stats['len_ratio_mean']:.2f}")
    logger.info(f"Saved to {out_path}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
