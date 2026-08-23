#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 2 — collect_activations.py
────────────────────────────────
For each paired sample (long CoT, short CoT), run a forward pass
and collect the MLP intermediate activations at every layer.

We aggregate per-token activations across the CoT region (before \\boxed{})
using three statistics:
    - mean:   mean activation over CoT tokens
    - max:    max  activation over CoT tokens (captures peak activity)
    - std:    std  activation over CoT tokens

These are stored as numpy arrays and saved to disk for the analysis step.

Output layout (--out_dir):
    activations/
        long_mean.npy     shape: (N_pairs, n_layers, intermediate_dim)
        long_max.npy
        long_std.npy
        short_mean.npy
        short_max.npy
        short_std.npy
        meta.json         {n_pairs, n_layers, intermediate_dim, model_path, …}
"""

from __future__ import annotations

import os
import sys
import re
import json
import argparse
import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cnr.model_utils import (
    detect_arch,
    collect_activations_context,
    get_transformer_layers,
    get_intermediate_dim,
    num_layers as get_num_layers,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Tokenizer utilities
# ─────────────────────────────────────────────────────────────────────────────

def find_cot_token_range(
    tokenizer,
    text: str,
    prompt: str,
) -> Tuple[int, int]:
    """
    Return (start, end) token indices of the CoT region in the full sequence
    (prompt + output).  CoT = after prompt, before \\boxed{}.

    start = number of prompt tokens
    end   = token index corresponding to \\boxed{} start (exclusive)
    """
    full_text   = prompt + text
    prompt_ids  = tokenizer.encode(prompt, add_special_tokens=False)
    full_ids    = tokenizer.encode(full_text, add_special_tokens=False)

    prompt_len  = len(prompt_ids)

    # Find char-level position of last \\boxed
    boxed_positions = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    if not boxed_positions:
        # No boxed found: whole output is "CoT"
        return prompt_len, len(full_ids)

    boxed_char_in_full = len(prompt) + boxed_positions[-1]

    # Binary search: find which token index corresponds to boxed_char_in_full
    # Decode prefix tokens until we exceed the char position
    prefix_ids   = full_ids[:prompt_len]
    decoded_so_far = tokenizer.decode(prefix_ids, skip_special_tokens=False)
    cot_start    = prompt_len

    cot_end = prompt_len
    for t_idx in range(prompt_len, len(full_ids)):
        decoded_so_far = tokenizer.decode(full_ids[:t_idx + 1], skip_special_tokens=False)
        if len(decoded_so_far) >= boxed_char_in_full:
            cot_end = t_idx
            break
    else:
        cot_end = len(full_ids)

    return cot_start, max(cot_start, cot_end)


# ─────────────────────────────────────────────────────────────────────────────
# Activation aggregation
# ─────────────────────────────────────────────────────────────────────────────

def aggregate_activations(
    hooks: Dict[int, any],
    cot_start: int,
    cot_end: int,
    n_layers: int,
    intermediate_dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    From hook activations, extract CoT-region stats.
    Returns mean, max, std arrays of shape (n_layers, intermediate_dim).
    """
    mean_arr = np.zeros((n_layers, intermediate_dim), dtype=np.float32)
    max_arr  = np.zeros((n_layers, intermediate_dim), dtype=np.float32)
    std_arr  = np.zeros((n_layers, intermediate_dim), dtype=np.float32)

    for layer_idx, hook in hooks.items():
        act = hook.activation  # (1, T_total, intermediate_dim)
        if act is None:
            continue
        act = act[0].float().cpu().numpy()  # (T_total, intermediate_dim)
        # Clip to CoT region
        start = min(cot_start, act.shape[0])
        end   = min(cot_end,   act.shape[0])
        if end <= start:
            # Fallback: use entire output
            cot_act = act
        else:
            cot_act = act[start:end]           # (T_cot, intermediate_dim)

        mean_arr[layer_idx] = cot_act.mean(axis=0)
        max_arr[layer_idx]  = cot_act.max(axis=0)
        std_arr[layer_idx]  = cot_act.std(axis=0)

    return mean_arr, max_arr, std_arr


# ─────────────────────────────────────────────────────────────────────────────
# Prompt builder (must match what was used during data collection)
# ─────────────────────────────────────────────────────────────────────────────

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


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Step 2: Collect MLP activations for paired data")
    ap.add_argument("--model_path",      required=True)
    ap.add_argument("--paired_data",     required=True, help="paired_data.jsonl from Step 1")
    ap.add_argument("--out_dir",         required=True)
    ap.add_argument("--use_chat_template", action="store_true")
    ap.add_argument("--max_pairs",       type=int, default=-1, help="<=0 = all")
    ap.add_argument("--batch_size",      type=int, default=4,
                    help="Number of sequences per forward pass (keep low to fit in memory)")
    ap.add_argument("--max_seq_len",     type=int, default=8192)
    ap.add_argument("--dtype",           default="bfloat16",
                    choices=["float32", "float16", "bfloat16"])
    ap.add_argument("--device",          default="cuda")
    ap.add_argument("--seed",            type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)
    act_dir = os.path.join(args.out_dir, "activations")
    os.makedirs(act_dir, exist_ok=True)

    # ── Load paired data ─────────────────────────────────────────────────────
    pairs: List[Dict] = []
    with open(args.paired_data, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                pairs.append(json.loads(line))
    if args.max_pairs > 0:
        pairs = pairs[:args.max_pairs]
    logger.info(f"Loaded {len(pairs)} pairs")

    # ── Load model ────────────────────────────────────────────────────────────
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    dtype = dtype_map[args.dtype]
    logger.info(f"Loading model: {args.model_path}")

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map=args.device,
        trust_remote_code=True,
    )
    model.eval()

    # ── Detect architecture ───────────────────────────────────────────────────
    arch, spec = detect_arch(model)
    n_layers   = get_num_layers(model, spec)
    inter_dim  = get_intermediate_dim(model, spec)
    logger.info(f"arch={arch} | layers={n_layers} | intermediate_dim={inter_dim}")

    # ── Allocate arrays ───────────────────────────────────────────────────────
    N = len(pairs)
    long_mean  = np.zeros((N, n_layers, inter_dim), dtype=np.float32)
    long_max   = np.zeros((N, n_layers, inter_dim), dtype=np.float32)
    long_std   = np.zeros((N, n_layers, inter_dim), dtype=np.float32)
    short_mean = np.zeros((N, n_layers, inter_dim), dtype=np.float32)
    short_max  = np.zeros((N, n_layers, inter_dim), dtype=np.float32)
    short_std  = np.zeros((N, n_layers, inter_dim), dtype=np.float32)

    # ── Collect activations ───────────────────────────────────────────────────
    def _run_one(question: str, output_text: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        prompt      = build_prompt(question, args.use_chat_template)
        full_text   = prompt + output_text
        encoding    = tokenizer(
            full_text,
            return_tensors="pt",
            truncation=True,
            max_length=args.max_seq_len,
            add_special_tokens=True,
        )
        input_ids   = encoding["input_ids"].to(args.device)

        prompt_ids  = tokenizer.encode(prompt, add_special_tokens=True)
        prompt_len  = len(prompt_ids)

        # Find cot end token (position of \\boxed in token space)
        cot_start, cot_end = find_cot_token_range(tokenizer, output_text, prompt)

        with torch.no_grad():
            with collect_activations_context(model, spec) as hooks:
                model(input_ids=input_ids)

        m, mx, s = aggregate_activations(
            hooks, cot_start, cot_end, n_layers, inter_dim
        )
        return m, mx, s

    for i, pair in enumerate(tqdm(pairs, desc="Collecting activations")):
        try:
            lm, lmx, ls = _run_one(pair["question"], pair["long_output"])
            sm, smx, ss = _run_one(pair["question"], pair["short_output"])
        except Exception as e:
            logger.warning(f"Pair {i} failed: {e}")
            continue

        long_mean[i]  = lm
        long_max[i]   = lmx
        long_std[i]   = ls
        short_mean[i] = sm
        short_max[i]  = smx
        short_std[i]  = ss

        if (i + 1) % 50 == 0:
            # Checkpoint save
            _save_arrays(act_dir, long_mean[:i+1], long_max[:i+1], long_std[:i+1],
                         short_mean[:i+1], short_max[:i+1], short_std[:i+1])
            logger.info(f"Checkpoint at {i+1} pairs")

    # ── Save ──────────────────────────────────────────────────────────────────
    _save_arrays(act_dir, long_mean, long_max, long_std, short_mean, short_max, short_std)

    meta = {
        "n_pairs":        N,
        "n_layers":       n_layers,
        "intermediate_dim": inter_dim,
        "arch":           arch,
        "model_path":     args.model_path,
        "dtype":          args.dtype,
        "use_chat_template": args.use_chat_template,
    }
    with open(os.path.join(act_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    logger.info(f"Activations saved to {act_dir}")
    print(json.dumps(meta, indent=2))


def _save_arrays(act_dir, long_mean, long_max, long_std, short_mean, short_max, short_std):
    np.save(os.path.join(act_dir, "long_mean.npy"),  long_mean)
    np.save(os.path.join(act_dir, "long_max.npy"),   long_max)
    np.save(os.path.join(act_dir, "long_std.npy"),   long_std)
    np.save(os.path.join(act_dir, "short_mean.npy"), short_mean)
    np.save(os.path.join(act_dir, "short_max.npy"),  short_max)
    np.save(os.path.join(act_dir, "short_std.npy"),  short_std)


if __name__ == "__main__":
    main()
