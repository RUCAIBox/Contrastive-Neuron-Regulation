#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Evaluate learned per-neuron alpha factors with vLLM.

Compared with intervene_and_eval_vllm.py:
1) No alpha sweep
2) Read learned alpha json: layer -> neuron -> alpha
3) Apply per-neuron scaling directly during vLLM inference
4) Optionally also run a baseline (no intervention) for comparison

Expected alpha json format:
{
  "12": {
    "45": 0.7812,
    "101": 0.8435
  },
  "13": {
    "77": 0.6941
  }
}
"""

from __future__ import annotations

import os
import sys
import re
import json
import csv
import math
import argparse
import logging
import random
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from vllm import LLM, SamplingParams
from tqdm import tqdm
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from cnr.model_utils import (
    detect_arch,
    get_transformer_layers,
    get_mlp_module,
    get_intermediate_dim,
    num_layers as get_num_layers,
    _getattr_path,
)

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s][%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Extract underlying HF model from vLLM
# ─────────────────────────────────────────────────────────────────────────────

_VLLM_MODEL_PATHS = [
    "llm_engine.model_executor.driver_worker.model_runner.model",
    "llm_engine.workers[0].model_runner.model",
    "llm_engine.model_executor.driver_worker.model_runner.model.model",
    "llm_engine.model_executor.driver_worker.model_runner.model.model.model",
]


def extract_hf_model(engine: LLM):
    import torch.nn as nn

    for path in _VLLM_MODEL_PATHS:
        try:
            obj = engine
            for part in path.split("."):
                if "[" in part:
                    attr, idx = part.rstrip("]").split("[")
                    obj = getattr(obj, attr)[int(idx)]
                else:
                    obj = getattr(obj, part)
            if isinstance(obj, nn.Module):
                logger.info(f"Found HF model via path: {path}")
                return obj
        except (AttributeError, IndexError, TypeError):
            continue

    logger.warning("Known paths failed. Attempting BFS search for nn.Module …")
    from collections import deque

    visited = set()
    queue = deque([(engine, "")])
    while queue:
        obj, path = queue.popleft()
        oid = id(obj)
        if oid in visited:
            continue
        visited.add(oid)

        if isinstance(obj, torch.nn.Module):
            try:
                n = sum(1 for _ in obj.named_modules())
                if n > 50:
                    logger.info(f"Found via BFS at path: '{path}' ({n} submodules)")
                    return obj
            except Exception:
                pass

        try:
            for attr in dir(obj):
                if attr.startswith("__"):
                    continue
                child = getattr(obj, attr, None)
                if child is not None and id(child) not in visited:
                    queue.append((child, f"{path}.{attr}" if path else attr))
        except Exception:
            pass

    raise RuntimeError(
        "Could not find the underlying HF model inside vLLM engine.\n"
        "Please check your vLLM version and update _VLLM_MODEL_PATHS in this file."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Hook registration
# ─────────────────────────────────────────────────────────────────────────────

class VllmInterventionHooks:
    def __init__(self):
        self._handles: List = []

    def register(
        self,
        hf_model,
        spec: Dict,
        intervention_fn: Callable[[torch.Tensor, int], torch.Tensor],
        layer_indices: Optional[List[int]] = None,
    ):
        layers = get_transformer_layers(hf_model, spec)
        if layer_indices is None:
            layer_indices = list(range(len(layers)))

        for layer_idx in layer_indices:
            mlp = get_mlp_module(layers[layer_idx], spec)
            target = _getattr_path(mlp, spec["down_proj"])

            def make_hook(lidx):
                def _pre_hook(module, inp):
                    modified = intervention_fn(inp[0], lidx)
                    return (modified,) + inp[1:]
                return _pre_hook

            handle = target.register_forward_pre_hook(make_hook(layer_idx))
            self._handles.append(handle)

        logger.info(f"Registered {len(self._handles)} intervention hooks")
        return self

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles.clear()
        logger.info("Intervention hooks removed")


@contextmanager
def vllm_intervention_context(
    hf_model,
    spec: Dict,
    intervention_fn: Callable,
    layer_indices: Optional[List[int]] = None,
):
    hooks = VllmInterventionHooks()
    hooks.register(hf_model, spec, intervention_fn, layer_indices)
    try:
        yield
    finally:
        hooks.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loading
# ─────────────────────────────────────────────────────────────────────────────

MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry",
    "intermediate_algebra", "number_theory", "prealgebra", "precalculus",
]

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


def extract_last_boxed(text: str) -> str:
    last_content = ""
    for m in re.finditer(r"\\boxed\s*\{", text):
        i, depth, start = m.end(), 1, m.end()
        while i < len(text) and depth > 0:
            depth += (text[i] == "{") - (text[i] == "}")
            i += 1
        if depth == 0:
            c = text[start:i - 1].strip()
            if c:
                last_content = c
    return last_content


def find_boxed_start(text: str) -> int:
    pos = [m.start() for m in re.finditer(r"\\boxed\s*\{", text)]
    return pos[-1] if pos else len(text)


def _first_key(d, keys):
    return next((k for k in keys if k in d and d[k] is not None), None)


def _extract_gt(row):
    if row.get("answer") is not None:
        return str(row["answer"])
    sol = str(row.get("solution", "") or "")
    boxed = extract_last_boxed(sol)
    if boxed:
        return boxed
    nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?", sol.replace(",", ""))
    return nums[-1].strip() if nums else sol.strip().splitlines()[-1]


def load_evaluator():
    try:
        from evaluator.evaluator import MATHEvaluator
        return MATHEvaluator(data_name="math")
    except ImportError:
        return None


def check_correct(evaluator, output: str, gt: str) -> bool:
    pred = extract_last_boxed(output)
    if not pred:
        nums = re.findall(r"-?\d*\.?\d+(?:/\d+)?", output.replace(",", ""))
        pred = nums[-1].strip() if nums else ""
    if evaluator is not None:
        return bool(evaluator.score(output, {"answer": gt}))
    return re.sub(r"\s+", " ", pred.strip().lower()) == re.sub(r"\s+", " ", gt.strip().lower())


def load_samples(data_root, subjects, split, max_per_subject) -> List[Dict]:
    out = []
    for subj in subjects:
        path = os.path.join(data_root, subj, f"{split}-00000-of-00001.parquet")
        if not os.path.exists(path):
            logger.warning(f"Not found: {path}")
            continue
        rows = pd.read_parquet(path).to_dict(orient="records")
        if max_per_subject > 0:
            rows = rows[:max_per_subject]
        for r in rows:
            qk = _first_key(r, ["problem", "question", "input", "Question"])
            if qk:
                out.append({
                    "question": str(r[qk]),
                    "answer": _extract_gt(r),
                    "subject": subj,
                    "level": str(r.get("level", "")),
                })
    return out


def sort_samples_deterministically(samples: List[Dict]) -> List[Dict]:
    return sorted(
        samples,
        key=lambda x: (
            str(x.get("subject", "")),
            str(x.get("level", "")),
            str(x.get("question", "")),
            str(x.get("answer", "")),
        ),
    )


# ─────────────────────────────────────────────────────────────────────────────
# Token stats
# ─────────────────────────────────────────────────────────────────────────────

def count_tok(tokenizer, text: str) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False)) if text else 0


def tok_stats(arr: List[int]) -> Dict:
    if not arr:
        return {"n": 0, "mean": 0, "median": 0, "std": 0, "min": 0, "max": 0, "p90": 0}
    a = np.array(arr, dtype=np.float64)
    return {
        "n": len(arr),
        "mean": round(float(a.mean()), 2),
        "median": round(float(np.median(a)), 2),
        "std": round(float(a.std()), 2),
        "min": int(a.min()),
        "max": int(a.max()),
        "p90": round(float(np.percentile(a, 90)), 2),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Learned alpha loading + intervention
# ─────────────────────────────────────────────────────────────────────────────

def load_learned_alpha(alpha_json_path: str) -> Dict[int, Dict[int, float]]:
    with open(alpha_json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    alpha_map: Dict[int, Dict[int, float]] = {}
    for layer_str, neuron_map in raw.items():
        layer_idx = int(layer_str)
        alpha_map[layer_idx] = {int(n): float(a) for n, a in neuron_map.items()}
    return alpha_map


def build_layer_scale_vectors(
    alpha_map: Dict[int, Dict[int, float]],
    inter_dim: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Dict[int, torch.Tensor]:
    """
    Returns:
        layer_idx -> vector of shape [inter_dim]
    Default scale = 1.0, selected neurons overwritten by learned alpha.
    """
    out = {}
    for layer_idx, neuron_map in alpha_map.items():
        vec = torch.ones(inter_dim, device=device, dtype=dtype)
        for neuron_idx, alpha in neuron_map.items():
            if 0 <= neuron_idx < inter_dim:
                vec[neuron_idx] = float(alpha)
        out[layer_idx] = vec
    return out


def make_learned_scale_intervention(
    layer_scales: Dict[int, torch.Tensor]
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    def fn(activation: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if layer_idx not in layer_scales:
            return activation
        scale = layer_scales[layer_idx].to(
            device=activation.device,
            dtype=activation.dtype,
        )
        return activation * scale
    return fn


# ─────────────────────────────────────────────────────────────────────────────
# vLLM init
# ─────────────────────────────────────────────────────────────────────────────

def build_llm_engine(args) -> LLM:
    common_kwargs = dict(
        model=args.model_path,
        tensor_parallel_size=args.tensor_parallel_size,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
        trust_remote_code=True,
        enforce_eager=True,
    )

    # 某些 vLLM 版本支持 seed，某些不支持；这里做兼容，不改接口
    try:
        return LLM(seed=args.seed, **common_kwargs)
    except TypeError:
        logger.warning("This vLLM version does not accept LLM(seed=...). Falling back without engine seed.")
        return LLM(**common_kwargs)


# ─────────────────────────────────────────────────────────────────────────────
# Batched evaluation using vLLM + hooks
# ─────────────────────────────────────────────────────────────────────────────

def run_eval_vllm(
    engine: LLM,
    hf_model,
    tokenizer,
    evaluator,
    samples: List[Dict],
    prompt_builder: Callable,
    intervention_fn: Optional[Callable],
    arch_spec: Dict,
    layer_indices: List[int],
    args,
) -> Tuple[Dict[str, Any], List[Dict]]:
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        max_tokens=args.max_new_tokens,
    )

    all_records: List[Dict] = []
    correct_list: List[int] = []
    gen_tok_list: List[int] = []
    cot_tok_list: List[int] = []

    n_chunks = math.ceil(len(samples) / args.batch_size) if samples else 0
    logger.info(f"Running evaluation in {n_chunks} chunks with batch_size={args.batch_size}")

    chunk_iter = range(0, len(samples), args.batch_size)
    for start in tqdm(chunk_iter, total=n_chunks, desc="Chunks"):
        chunk_samples = samples[start:start + args.batch_size]
        prompts = [prompt_builder(s["question"]) for s in chunk_samples]

        if intervention_fn is not None:
            with vllm_intervention_context(hf_model, arch_spec, intervention_fn, layer_indices):
                outputs = engine.generate(prompts, sampling_params, use_tqdm=False)
        else:
            outputs = engine.generate(prompts, sampling_params, use_tqdm=False)

        for sample, out_obj in zip(chunk_samples, outputs):
            out_text = out_obj.outputs[0].text
            ok = check_correct(evaluator, out_text, sample["answer"])
            gen_tok = count_tok(tokenizer, out_text)
            cot_tok = count_tok(tokenizer, out_text[:find_boxed_start(out_text)])

            correct_list.append(int(ok))
            gen_tok_list.append(gen_tok)
            cot_tok_list.append(cot_tok)

            all_records.append({
                "question": sample["question"],
                "gt_answer": sample["answer"],
                "subject": sample.get("subject", ""),
                "level": sample.get("level", ""),
                "model_output": out_text,
                "pred": extract_last_boxed(out_text),
                "correct": ok,
                "gen_tokens": gen_tok,
                "cot_tokens": cot_tok,
            })

    n = len(correct_list)
    ok_count = sum(correct_list)

    summary = {
        "n": n,
        "correct": ok_count,
        "accuracy": round(ok_count / n, 6) if n else 0.0,
        "gen_tok_stats": tok_stats(gen_tok_list),
        "cot_tok_stats": tok_stats(cot_tok_list),
    }
    return summary, all_records


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    ap = argparse.ArgumentParser(description="Evaluate learned per-neuron alpha with vLLM")

    ap.add_argument("--model_path", required=True)
    ap.add_argument("--use_chat_template", action="store_true")

    ap.add_argument("--data_root", required=True)
    ap.add_argument("--subjects", default="all")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max_per_subject", type=int, default=-1)
    ap.add_argument("--math500_jsonl", default="")

    ap.add_argument("--learned_alpha_json", required=True,
                    help="Path to best_alpha.json / final_alpha.json")
    ap.add_argument("--run_baseline", action="store_true",
                    help="Also run baseline without intervention for comparison")

    ap.add_argument("--act_dir", default="",
                    help="Optional. If provided, read intermediate_dim from act_dir/meta.json")

    ap.add_argument("--tensor_parallel_size", type=int, default=1)
    ap.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    ap.add_argument("--max_model_len", type=int, default=8192)
    ap.add_argument("--max_new_tokens", type=int, default=8192)
    ap.add_argument("--batch_size", type=int, default=64)

    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--save_per_sample", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    return ap.parse_args()


def main():
    args = parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    os.makedirs(args.out_dir, exist_ok=True)

    evaluator = load_evaluator()

    subjects = MATH_SUBJECTS if args.subjects.strip().lower() == "all" \
        else [s.strip() for s in args.subjects.split(",")]

    if args.math500_jsonl:
        samples = []
        with open(args.math500_jsonl, "r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line.strip())
                qk = _first_key(r, ["problem", "question", "input"])
                if qk:
                    samples.append({
                        "question": str(r[qk]),
                        "answer": _extract_gt(r),
                        "subject": "math500",
                        "level": str(r.get("level", "")),
                    })
    else:
        samples = load_samples(args.data_root, subjects, args.split, args.max_per_subject)

    samples = sort_samples_deterministically(samples)
    logger.info(f"Evaluation samples: {len(samples)}")

    logger.info("Initialising vLLM engine (enforce_eager=True) …")
    engine = build_llm_engine(args)
    tokenizer = engine.get_tokenizer()
    hf_model = extract_hf_model(engine)

    arch, spec = detect_arch(hf_model)
    n_layers = get_num_layers(hf_model, spec)

    inter_dim = None
    if args.act_dir:
        meta_path = os.path.join(args.act_dir, "meta.json")
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                act_meta = json.load(f)
            inter_dim = int(act_meta["intermediate_dim"])
            logger.info(f"Loaded intermediate_dim={inter_dim} from {meta_path}")

    if inter_dim is None:
        inter_dim = get_intermediate_dim(hf_model, spec)

    logger.info(f"arch={arch} | layers={n_layers} | intermediate_dim={inter_dim}")

    alpha_map = load_learned_alpha(args.learned_alpha_json)
    layer_indices = sorted(alpha_map.keys())
    total_neurons = sum(len(v) for v in alpha_map.values())
    logger.info(f"Loaded learned alpha: {total_neurons} neurons across {len(layer_indices)} layers")

    use_chat = args.use_chat_template
    prompt_builder = lambda q: build_prompt(q, use_chat)

    results = []

    # baseline: before constructing learned intervention tensors
    if args.run_baseline:
        logger.info(f"\n{'=' * 60}\nRunning baseline (no intervention)")
        summary, records = run_eval_vllm(
            engine=engine,
            hf_model=hf_model,
            tokenizer=tokenizer,
            evaluator=evaluator,
            samples=samples,
            prompt_builder=prompt_builder,
            intervention_fn=None,
            arch_spec=spec,
            layer_indices=layer_indices,
            args=args,
        )
        results.append({"setting": "baseline", **summary})

        logger.info(
            f"[baseline] acc={summary['accuracy']:.4f} "
            f"({summary['correct']}/{summary['n']}) "
            f"| gen_tok={summary['gen_tok_stats']['mean']:.0f} "
            f"| cot_tok={summary['cot_tok_stats']['mean']:.0f}"
        )

        if args.save_per_sample:
            pp = os.path.join(args.out_dir, "per_sample_baseline.jsonl")
            with open(pp, "w", encoding="utf-8") as f:
                for rec in records:
                    rec["setting"] = "baseline"
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # build learned-alpha intervention only after baseline
    param = next(hf_model.parameters())
    layer_scales = build_layer_scale_vectors(
        alpha_map=alpha_map,
        inter_dim=inter_dim,
        device=param.device,
        dtype=param.dtype,
    )
    learned_intervention_fn = make_learned_scale_intervention(layer_scales)

    # learned alpha
    logger.info(f"\n{'=' * 60}\nRunning learned-alpha intervention")
    summary, records = run_eval_vllm(
        engine=engine,
        hf_model=hf_model,
        tokenizer=tokenizer,
        evaluator=evaluator,
        samples=samples,
        prompt_builder=prompt_builder,
        intervention_fn=learned_intervention_fn,
        arch_spec=spec,
        layer_indices=layer_indices,
        args=args,
    )
    results.append({"setting": "learned_alpha", **summary})

    logger.info(
        f"[learned_alpha] acc={summary['accuracy']:.4f} "
        f"({summary['correct']}/{summary['n']}) "
        f"| gen_tok={summary['gen_tok_stats']['mean']:.0f} "
        f"| cot_tok={summary['cot_tok_stats']['mean']:.0f}"
    )

    if args.save_per_sample:
        pp = os.path.join(args.out_dir, "per_sample_learned_alpha.jsonl")
        with open(pp, "w", encoding="utf-8") as f:
            for rec in records:
                rec["setting"] = "learned_alpha"
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    # save summary
    summary_path = os.path.join(args.out_dir, "results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump({
            "model_path": args.model_path,
            "learned_alpha_json": args.learned_alpha_json,
            "total_neurons": total_neurons,
            "n_layers_used": len(layer_indices),
            "n_eval_samples": len(samples),
            "batch_size": args.batch_size,
            "results": results,
        }, f, indent=2, ensure_ascii=False)

    csv_path = os.path.join(args.out_dir, "results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "setting", "accuracy", "correct", "n",
            "gen_tok_mean", "cot_tok_mean", "gen_tok_p90", "cot_tok_p90"
        ])
        for r in results:
            writer.writerow([
                r["setting"],
                r["accuracy"],
                r["correct"],
                r["n"],
                r["gen_tok_stats"].get("mean", ""),
                r["cot_tok_stats"].get("mean", ""),
                r["gen_tok_stats"].get("p90", ""),
                r["cot_tok_stats"].get("p90", ""),
            ])

    print(f"\n{'=' * 80}")
    print(f"{'Setting':>16} | {'Accuracy':>10} | {'Gen tok mean':>14} | {'CoT tok mean':>14}")
    print(f"{'─' * 16}-+-{'─' * 10}-+-{'─' * 14}-+-{'─' * 14}")
    for r in results:
        print(
            f"{r['setting']:>16} | {r['accuracy']:>10.4f} | "
            f"{r['gen_tok_stats']['mean']:>14.1f} | "
            f"{r['cot_tok_stats']['mean']:>14.1f}"
        )
    print(f"{'=' * 80}")

    logger.info(f"Results saved to {args.out_dir}")


if __name__ == "__main__":
    main()
