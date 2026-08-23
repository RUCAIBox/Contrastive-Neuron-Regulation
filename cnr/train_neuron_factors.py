#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import json
import math
import argparse
import random
from dataclasses import dataclass
from typing import Dict, List, Any

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    get_cosine_schedule_with_warmup,
)
from tqdm.auto import tqdm
from accelerate import Accelerator


# =========================================================
# Utils
# =========================================================

def set_seed(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def save_json(path: str, obj: Any):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


# =========================================================
# Prompt
# =========================================================

def build_prompt(question: str) -> str:
    return (
        "You are a helpful math solver.\n"
        "Solve the following problem carefully and give the final answer clearly.\n\n"
        f"Problem: {question}\n\n"
        "Solution:"
    )


# =========================================================
# Dataset from parquet
# =========================================================

class MathParquetDataset(Dataset):
    def __init__(
        self,
        parquet_path: str,
        tokenizer,
        max_length: int,
        split: str = "train",
        dev_ratio: float = 0.05,
        seed: int = 42,
        question_col: str = "problem",
        answer_col: str = "solution",
    ):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.question_col = question_col
        self.answer_col = answer_col

        df = pd.read_parquet(parquet_path)

        if question_col not in df.columns or answer_col not in df.columns:
            raise ValueError(
                f"Expected columns not found.\n"
                f"Found columns: {df.columns.tolist()}\n"
                f"question_col={question_col}, answer_col={answer_col}"
            )

        rows = df[[question_col, answer_col]].to_dict(orient="records")

        rng = random.Random(seed)
        rng.shuffle(rows)

        n_total = len(rows)
        n_dev = max(1, int(n_total * dev_ratio))

        if split == "train":
            self.rows = rows[n_dev:]
        elif split == "dev":
            self.rows = rows[:n_dev]
        else:
            raise ValueError(f"Unsupported split: {split}")

        print(
            f"[INFO] Loaded parquet={parquet_path} | split={split} | "
            f"size={len(self.rows)} / total={n_total} | dev_ratio={dev_ratio}"
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx: int):
        row = self.rows[idx]
        question = str(row[self.question_col]).strip()
        answer = str(row[self.answer_col]).strip()

        prompt = build_prompt(question)
        full_text = prompt + " " + answer

        tok_prompt = self.tokenizer(
            prompt,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )
        tok_full = self.tokenizer(
            full_text,
            add_special_tokens=False,
            truncation=True,
            max_length=self.max_length,
        )

        input_ids = tok_full["input_ids"]
        attention_mask = tok_full["attention_mask"]

        prompt_len = len(tok_prompt["input_ids"])
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        labels = labels[:len(input_ids)]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


@dataclass
class Collator:
    tokenizer: Any

    def __call__(self, batch: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id

        max_len = max(len(x["input_ids"]) for x in batch)

        input_ids, attention_mask, labels = [], [], []
        for x in batch:
            L = len(x["input_ids"])
            pad_len = max_len - L

            input_ids.append(x["input_ids"] + [pad_id] * pad_len)
            attention_mask.append(x["attention_mask"] + [0] * pad_len)
            labels.append(x["labels"] + [-100] * pad_len)

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# =========================================================
# Learnable neuron factors
# =========================================================

class LearnableNeuronFactors(nn.Module):
    def __init__(
        self,
        selected_neurons: Dict[int, List[int]],
        alpha_init: float = 0.8,
        alpha_min: float = 0.5,
        alpha_max: float = 1.0,
        mode: str = "per_neuron",   # "per_neuron" or "per_layer"
    ):
        super().__init__()
        assert 0.0 < alpha_min < alpha_max
        assert alpha_min <= alpha_init <= alpha_max
        assert mode in ("per_neuron", "per_layer")

        self.mode = mode
        self.selected_neurons = {
            int(k): [int(v) for v in vals]
            for k, vals in selected_neurons.items()
        }
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)

        init_p = (alpha_init - alpha_min) / (alpha_max - alpha_min)
        init_p = min(max(init_p, 1e-4), 1.0 - 1e-4)
        init_raw = math.log(init_p / (1.0 - init_p))

        self.raw_params = nn.ParameterDict()
        self.index_tensors: Dict[int, torch.Tensor] = {}

        for layer_idx, neurons in self.selected_neurons.items():
            k = len(neurons)
            shape = (k,) if mode == "per_neuron" else (1,)

            self.raw_params[str(layer_idx)] = nn.Parameter(
                torch.full(shape, init_raw, dtype=torch.float32)
            )
            self.register_buffer(
                f"idx_{layer_idx}",
                torch.tensor(neurons, dtype=torch.long),
                persistent=False,
            )
            self.index_tensors[layer_idx] = getattr(self, f"idx_{layer_idx}")

    def alpha(self, layer_idx: int) -> torch.Tensor:
        raw = self.raw_params[str(layer_idx)]
        sig = torch.sigmoid(raw)
        return self.alpha_min + (self.alpha_max - self.alpha_min) * sig

    def regularization_loss(self, target_alpha: float = 0.8) -> torch.Tensor:
        losses = []
        device = next(self.parameters()).device
        for k in self.raw_params.keys():
            layer_idx = int(k)
            alpha = self.alpha(layer_idx)
            losses.append(((alpha - target_alpha) ** 2).mean())

        if not losses:
            return torch.tensor(0.0, device=device)
        return torch.stack(losses).mean()

    def export_alpha_json(self) -> Dict[str, Dict[str, float]]:
        out = {}
        for layer_idx, neurons in self.selected_neurons.items():
            alpha = self.alpha(layer_idx).detach().float().cpu().tolist()
            if self.mode == "per_layer":
                alpha = [alpha[0]] * len(neurons)

            out[str(layer_idx)] = {
                str(neuron): float(a)
                for neuron, a in zip(neurons, alpha)
            }
        return out

    def summary_stats(self) -> Dict[str, float]:
        vals = []
        for layer_idx in sorted(self.selected_neurons.keys()):
            a = self.alpha(layer_idx).detach().float().cpu()
            if self.mode == "per_layer":
                vals.append(a.repeat(len(self.selected_neurons[layer_idx])))
            else:
                vals.append(a)

        if len(vals) == 0:
            return {"min": 1.0, "mean": 1.0, "max": 1.0}

        all_a = torch.cat(vals)
        return {
            "min": float(all_a.min().item()),
            "mean": float(all_a.mean().item()),
            "max": float(all_a.max().item()),
        }


# =========================================================
# MLP patching
# =========================================================

class HookedCausalLM(nn.Module):
    def __init__(self, model, factors: LearnableNeuronFactors):
        super().__init__()
        self.model = model
        self.factors = factors
        self._patched = {}
        self._install_hooks()

    def _get_layers(self):
        if hasattr(self.model, "model") and hasattr(self.model.model, "layers"):
            return self.model.model.layers
        raise ValueError("Cannot find transformer layers at model.model.layers")

    def _install_hooks(self):
        layers = self._get_layers()

        for layer_idx in sorted(self.factors.selected_neurons.keys()):
            mlp = layers[layer_idx].mlp
            idx_tensor = self.factors.index_tensors[layer_idx]

            if not hasattr(mlp, "gate_proj"):
                raise ValueError(f"Layer {layer_idx} mlp has no gate_proj")
            if not hasattr(mlp, "up_proj"):
                raise ValueError(f"Layer {layer_idx} mlp has no up_proj")
            if not hasattr(mlp, "down_proj"):
                raise ValueError(f"Layer {layer_idx} mlp has no down_proj")
            if not hasattr(mlp, "act_fn"):
                raise ValueError(f"Layer {layer_idx} mlp has no act_fn")

            orig_forward = mlp.forward
            self._patched[layer_idx] = orig_forward

            def make_new_forward(mlp_module, layer_idx_local, idx_tensor_local):
                def new_forward(x):
                    gate = mlp_module.act_fn(mlp_module.gate_proj(x))
                    up = mlp_module.up_proj(x)

                    alpha = self.factors.alpha(layer_idx_local).to(
                        device=gate.device,
                        dtype=gate.dtype,
                    )

                    gate = gate.clone()

                    if self.factors.mode == "per_layer":
                        gate[..., idx_tensor_local] = gate[..., idx_tensor_local] * alpha[0]
                    else:
                        gate[..., idx_tensor_local] = gate[..., idx_tensor_local] * alpha

                    out = mlp_module.down_proj(gate * up)
                    return out

                return new_forward

            mlp.forward = make_new_forward(mlp, layer_idx, idx_tensor)

    def forward(self, **kwargs):
        return self.model(**kwargs)


# =========================================================
# Eval by NLL
# =========================================================

@torch.no_grad()
def evaluate_nll(accelerator: Accelerator, model, dataloader) -> float:
    model.eval()
    total_loss = torch.tensor(0.0, device=accelerator.device)
    total_tokens = torch.tensor(0.0, device=accelerator.device)

    pbar = tqdm(
        dataloader,
        desc="Eval",
        leave=False,
        disable=not accelerator.is_local_main_process,
    )

    for batch in pbar:
        out = model(**batch)
        loss = out.loss
        n_tokens = (batch["labels"] != -100).sum().float()

        total_loss += loss.detach() * n_tokens
        total_tokens += n_tokens

        avg_local = (total_loss / total_tokens.clamp(min=1)).item()
        pbar.set_postfix(nll=f"{avg_local:.4f}")

    total_loss = accelerator.gather_for_metrics(total_loss).sum()
    total_tokens = accelerator.gather_for_metrics(total_tokens).sum()

    if total_tokens.item() == 0:
        return float("inf")
    return (total_loss / total_tokens).item()


# =========================================================
# Main train
# =========================================================

def train(args):
    accelerator = Accelerator(mixed_precision="bf16" if args.bf16 else ("fp16" if args.fp16 else "no"))
    set_seed(args.seed)

    if accelerator.is_main_process:
        ensure_dir(args.out_dir)

    accelerator.wait_for_everyone()

    accelerator.print(f"[INFO] device={accelerator.device}")
    accelerator.print(f"[INFO] num_processes={accelerator.num_processes}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = (
        torch.bfloat16 if args.bf16 else
        torch.float16 if args.fp16 else
        torch.float32
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        trust_remote_code=True,
    )

    for p in base_model.parameters():
        p.requires_grad = False

    with open(args.top_neurons_json, "r", encoding="utf-8") as f:
        selected_neurons_raw = json.load(f)

    selected_neurons: Dict[int, List[int]] = {
        int(k): [int(x) for x in v]
        for k, v in selected_neurons_raw.items()
        if len(v) > 0
    }
    if len(selected_neurons) == 0:
        raise ValueError("No selected neurons found in top_neurons_json")

    if args.limit_layers > 0:
        layer_ids = sorted(selected_neurons.keys())[:args.limit_layers]
        selected_neurons = {k: selected_neurons[k] for k in layer_ids}

    total_selected = sum(len(v) for v in selected_neurons.values())
    accelerator.print(
        f"[INFO] selected layers={len(selected_neurons)} | "
        f"selected neurons={total_selected} | mode={args.factor_mode}"
    )

    factors = LearnableNeuronFactors(
        selected_neurons=selected_neurons,
        alpha_init=args.alpha_init,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        mode=args.factor_mode,
    )

    model = HookedCausalLM(base_model, factors)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    trainable_count = sum(p.numel() for p in trainable_params)
    accelerator.print(f"[INFO] Trainable params: {trainable_count}")

    train_ds = MathParquetDataset(
        parquet_path=args.train_parquet,
        tokenizer=tokenizer,
        max_length=args.max_length,
        split="train",
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        question_col=args.question_col,
        answer_col=args.answer_col,
    )
    dev_ds = MathParquetDataset(
        parquet_path=args.train_parquet,
        tokenizer=tokenizer,
        max_length=args.max_length,
        split="dev",
        dev_ratio=args.dev_ratio,
        seed=args.seed,
        question_col=args.question_col,
        answer_col=args.answer_col,
    )

    collator = Collator(tokenizer)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        collate_fn=collator,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=args.lr,
        betas=(0.9, 0.999),
        weight_decay=0.0,
    )

    total_steps = max(1, args.epochs * len(train_loader))
    warmup_steps = int(total_steps * args.warmup_ratio)

    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
    )

    # Accelerate: prepare model / optimizer / dataloaders / scheduler together
    model, optimizer, train_loader, dev_loader, scheduler = accelerator.prepare(
        model, optimizer, train_loader, dev_loader, scheduler
    )

    best_dev_nll = float("inf")
    global_step = 0

    if accelerator.is_main_process:
        config_dump = vars(args).copy()
        config_dump["device"] = str(accelerator.device)
        config_dump["num_processes"] = accelerator.num_processes
        config_dump["trainable_params"] = trainable_count
        config_dump["selected_layers"] = len(selected_neurons)
        config_dump["selected_neurons"] = total_selected
        save_json(os.path.join(args.out_dir, "train_config.json"), config_dump)

    for epoch in range(1, args.epochs + 1):
        model.train()

        running_task = 0.0
        running_reg = 0.0
        running_total = 0.0
        running_tokens = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Train Epoch {epoch}",
            leave=True,
            disable=not accelerator.is_local_main_process,
        )

        for batch in train_pbar:
            global_step += 1

            out = model(**batch)
            task_loss = out.loss

            # unwrap to access custom module
            raw_model = accelerator.unwrap_model(model)
            reg_loss = raw_model.factors.regularization_loss(target_alpha=args.alpha_init)

            loss = task_loss + args.reg_lambda * reg_loss

            optimizer.zero_grad(set_to_none=True)
            accelerator.backward(loss)

            if args.grad_clip > 0:
                accelerator.clip_grad_norm_(trainable_params, args.grad_clip)

            optimizer.step()
            scheduler.step()

            n_tokens = (batch["labels"] != -100).sum().item()
            running_task += float(task_loss.item()) * n_tokens
            running_reg += float(reg_loss.item()) * n_tokens
            running_total += float(loss.item()) * n_tokens
            running_tokens += n_tokens

            task_avg = running_task / max(running_tokens, 1)
            reg_avg = running_reg / max(running_tokens, 1)
            total_avg = running_total / max(running_tokens, 1)
            a_stats = raw_model.factors.summary_stats()

            train_pbar.set_postfix(
                task_nll=f"{task_avg:.4f}",
                reg=f"{reg_avg:.4f}",
                total=f"{total_avg:.4f}",
                a_min=f"{a_stats['min']:.3f}",
                a_mean=f"{a_stats['mean']:.3f}",
                a_max=f"{a_stats['max']:.3f}",
                lr=f"{scheduler.get_last_lr()[0]:.2e}",
            )

            if global_step % args.log_every == 0:
                accelerator.print(
                    f"[train] epoch={epoch} step={global_step} "
                    f"task_nll={task_avg:.6f} reg={reg_avg:.6f} total={total_avg:.6f} "
                    f"alpha_min={a_stats['min']:.4f} alpha_mean={a_stats['mean']:.4f} alpha_max={a_stats['max']:.4f}"
                )

        dev_nll = evaluate_nll(accelerator, model, dev_loader)
        raw_model = accelerator.unwrap_model(model)
        a_stats = raw_model.factors.summary_stats()

        accelerator.print(
            f"[eval] epoch={epoch} dev_nll={dev_nll:.6f} "
            f"alpha_min={a_stats['min']:.4f} alpha_mean={a_stats['mean']:.4f} alpha_max={a_stats['max']:.4f}"
        )

        if accelerator.is_main_process:
            alpha_json = raw_model.factors.export_alpha_json()
            save_json(os.path.join(args.out_dir, f"alpha_epoch{epoch}.json"), alpha_json)

            epoch_metrics = {
                "epoch": epoch,
                "global_step": global_step,
                "dev_nll": dev_nll,
                "alpha_stats": a_stats,
            }
            save_json(os.path.join(args.out_dir, f"metrics_epoch{epoch}.json"), epoch_metrics)

            if dev_nll < best_dev_nll:
                best_dev_nll = dev_nll
                save_json(os.path.join(args.out_dir, "best_alpha.json"), alpha_json)
                save_json(
                    os.path.join(args.out_dir, "best_metrics.json"),
                    {
                        "epoch": epoch,
                        "best_dev_nll": best_dev_nll,
                        "alpha_stats": a_stats,
                    },
                )
                accelerator.print(f"[best] epoch={epoch} best_dev_nll={best_dev_nll:.6f}")

        accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        best_alpha_path = os.path.join(args.out_dir, "best_alpha.json")
        if os.path.exists(best_alpha_path):
            with open(best_alpha_path, "r", encoding="utf-8") as f:
                best_alpha = json.load(f)
        else:
            best_alpha = accelerator.unwrap_model(model).factors.export_alpha_json()

        save_json(os.path.join(args.out_dir, "final_alpha.json"), best_alpha)
        accelerator.print(f"[done] saved to {args.out_dir}")


# =========================================================
# Args
# =========================================================

def parse_args():
    ap = argparse.ArgumentParser()

    ap.add_argument("--model_path", type=str, required=True)
    ap.add_argument("--top_neurons_json", type=str, required=True)
    ap.add_argument("--train_parquet", type=str, required=True)
    ap.add_argument("--out_dir", type=str, required=True)

    ap.add_argument("--question_col", type=str, default="problem")
    ap.add_argument("--answer_col", type=str, default="solution")
    ap.add_argument("--dev_ratio", type=float, default=0.05)

    ap.add_argument("--max_length", type=int, default=4096)
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--eval_batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=2)

    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--warmup_ratio", type=float, default=0.05)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--reg_lambda", type=float, default=1e-3)

    ap.add_argument("--alpha_init", type=float, default=0.8)
    ap.add_argument("--alpha_min", type=float, default=0.5)
    ap.add_argument("--alpha_max", type=float, default=1.0)

    ap.add_argument(
        "--factor_mode",
        type=str,
        default="per_neuron",
        choices=["per_neuron", "per_layer"],
    )

    ap.add_argument("--limit_layers", type=int, default=-1)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--seed", type=int, default=42)

    ap.add_argument("--bf16", action="store_true")
    ap.add_argument("--fp16", action="store_true")

    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)