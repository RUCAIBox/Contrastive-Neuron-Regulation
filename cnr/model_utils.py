#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
model_utils.py
──────────────
Model-agnostic utilities for finding MLP layers and registering hooks.

Supported architectures (auto-detected):
  - LLaMA / LLaMA-2 / LLaMA-3
  - Qwen / Qwen-2 / DeepSeek-R1-Distill-Qwen
  - Mistral / Mixtral
  - Gemma / Gemma-2
  - Phi-2 / Phi-3
  - GPT-2 / GPT-J (legacy)
  - Falcon
  - InternLM

The key abstraction: every Transformer layer has an MLP sub-module.
We hook the *intermediate activation* (after the nonlinearity, before down-projection),
because that is the "neuron" level most papers refer to.

For SwiGLU / GeGLU models (LLaMA, Qwen, Mistral, …):
    gate   = gate_proj(x)          shape: [B, T, intermediate]
    up     = up_proj(x)
    hidden = act_fn(gate) * up     ← we hook HERE
    out    = down_proj(hidden)

For GEGLU / standard GELU models (GPT-2, Falcon, …):
    hidden = act_fn(fc(x))         ← we hook HERE
    out    = proj(hidden)
"""

from __future__ import annotations

import re
import logging
from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Architecture detection
# ─────────────────────────────────────────────────────────────────────────────

# Maps regex on model class name → architecture key
_ARCH_PATTERNS: List[Tuple[str, str]] = [
    (r"llama",         "llama"),
    (r"qwen2?",        "qwen"),
    (r"deepseek",      "qwen"),   # DeepSeek-R1 distills are Qwen-based
    (r"mistral",       "llama"),  # same MLP structure
    (r"mixtral",       "llama"),
    (r"gemma",         "gemma"),
    (r"phi3?",         "phi"),
    (r"falcon",        "falcon"),
    (r"internlm",      "llama"),
    (r"gpt2",          "gpt2"),
    (r"gptj",          "gptj"),
    (r"bloom",         "bloom"),
    (r"opt",           "opt"),
]

# For each arch: (layers_attr, layer_mlp_attr, gate_proj, up_proj, down_proj, act_key)
# act_key: "swiglu" | "geglu" | "gelu" | "relu"
_ARCH_MLP_SPEC: Dict[str, Dict] = {
    "llama": {
        "layers_attr":    "model.layers",
        "mlp_attr":       "mlp",
        "gate_proj":      "gate_proj",
        "up_proj":        "up_proj",
        "down_proj":      "down_proj",
        "act_type":       "swiglu",
    },
    "qwen": {
        "layers_attr":    "model.layers",
        "mlp_attr":       "mlp",
        "gate_proj":      "gate_proj",
        "up_proj":        "up_proj",
        "down_proj":      "down_proj",
        "act_type":       "swiglu",
    },
    "gemma": {
        "layers_attr":    "model.layers",
        "mlp_attr":       "mlp",
        "gate_proj":      "gate_proj",
        "up_proj":        "up_proj",
        "down_proj":      "down_proj",
        "act_type":       "geglu",
    },
    "phi": {
        "layers_attr":    "model.layers",
        "mlp_attr":       "mlp",
        "gate_proj":      "gate_proj",
        "up_proj":        "up_proj",
        "down_proj":      "down_proj",
        "act_type":       "swiglu",
    },
    "falcon": {
        "layers_attr":    "transformer.h",
        "mlp_attr":       "mlp",
        "gate_proj":      None,
        "up_proj":        "dense_h_to_4h",
        "down_proj":      "dense_4h_to_h",
        "act_type":       "gelu",
    },
    "gpt2": {
        "layers_attr":    "transformer.h",
        "mlp_attr":       "mlp",
        "gate_proj":      None,
        "up_proj":        "c_fc",
        "down_proj":      "c_proj",
        "act_type":       "gelu",
    },
    "gptj": {
        "layers_attr":    "transformer.h",
        "mlp_attr":       None,           # GPT-J has fc_in / fc_out directly on block
        "gate_proj":      None,
        "up_proj":        "mlp.fc_in",
        "down_proj":      "mlp.fc_out",
        "act_type":       "gelu",
    },
    "bloom": {
        "layers_attr":    "transformer.h",
        "mlp_attr":       "mlp",
        "gate_proj":      None,
        "up_proj":        "dense_h_to_4h",
        "down_proj":      "dense_4h_to_h",
        "act_type":       "gelu",
    },
    "opt": {
        "layers_attr":    "model.decoder.layers",
        "mlp_attr":       None,
        "gate_proj":      None,
        "up_proj":        "fc1",
        "down_proj":      "fc2",
        "act_type":       "relu",
    },
}


def detect_arch(model: nn.Module) -> Tuple[str, Dict]:
    """
    Auto-detect architecture from model class name.
    Returns (arch_key, spec_dict).
    """
    cls_name = type(model).__name__.lower()
    for pattern, arch in _ARCH_PATTERNS:
        if re.search(pattern, cls_name):
            if arch in _ARCH_MLP_SPEC:
                spec = _ARCH_MLP_SPEC[arch]
                logger.info(f"Detected architecture: {arch} (matched '{pattern}' in '{cls_name}')")
                return arch, spec
    # Fallback: try to infer from named modules
    logger.warning(f"Unknown architecture '{cls_name}'. Attempting generic detection.")
    return _generic_detect(model)


def _generic_detect(model: nn.Module) -> Tuple[str, Dict]:
    """Heuristic fallback for unknown architectures."""
    named = dict(model.named_modules())
    # Look for LLaMA/Qwen style
    for name in named:
        if re.search(r"layers\.\d+\.mlp\.gate_proj", name):
            logger.info(f"Generic detection → llama-style MLP")
            return "llama", _ARCH_MLP_SPEC["llama"]
    # GPT-2 style
    for name in named:
        if re.search(r"\bmlp\.c_fc\b", name):
            logger.info(f"Generic detection → gpt2-style MLP")
            return "gpt2", _ARCH_MLP_SPEC["gpt2"]
    raise RuntimeError(
        f"Cannot detect MLP structure. Please add your model to _ARCH_MLP_SPEC in model_utils.py."
    )


# ─────────────────────────────────────────────────────────────────────────────
# Layer enumeration
# ─────────────────────────────────────────────────────────────────────────────

def _getattr_path(obj, path: str):
    """Get nested attribute: 'model.layers' → obj.model.layers"""
    for part in path.split("."):
        obj = getattr(obj, part)
    return obj


def get_transformer_layers(model: nn.Module, spec: Dict) -> nn.ModuleList:
    return _getattr_path(model, spec["layers_attr"])


def get_mlp_module(layer: nn.Module, spec: Dict) -> nn.Module:
    """Return the MLP sub-module from a transformer layer."""
    if spec["mlp_attr"] is not None:
        return getattr(layer, spec["mlp_attr"])
    return layer   # e.g. GPT-J: projections are directly on the layer


def get_intermediate_dim(model: nn.Module, spec: Dict) -> int:
    """
    Return the size of the MLP intermediate (hidden) dimension.

    Works for:
      - standard nn.Linear            -> use .in_features
      - tensor-parallel wrappers      -> infer from weight shape
      - some custom/vLLM layers       -> try input_size / input_dim
    """
    layers = get_transformer_layers(model, spec)
    first = layers[0]
    mlp = get_mlp_module(first, spec)

    down = _getattr_path(mlp, spec["down_proj"])

    # 1) Standard HF Linear
    if hasattr(down, "in_features"):
        return int(down.in_features)

    # 2) Common fallback: module has a weight tensor
    # For down projection: weight shape is usually [out_features, in_features]
    if hasattr(down, "weight") and down.weight is not None:
        w = down.weight
        if hasattr(w, "shape") and len(w.shape) >= 2:
            return int(w.shape[1])

    # 3) Some parallel/custom layers expose input_size
    if hasattr(down, "input_size"):
        return int(down.input_size)

    # 4) Some implementations expose input_dim
    if hasattr(down, "input_dim"):
        return int(down.input_dim)

    # 5) Last-resort heuristics for wrapped modules
    for attr in ["linear", "base_layer", "layer", "proj"]:
        if hasattr(down, attr):
            sub = getattr(down, attr)
            if hasattr(sub, "in_features"):
                return int(sub.in_features)
            if hasattr(sub, "weight") and sub.weight is not None and len(sub.weight.shape) >= 2:
                return int(sub.weight.shape[1])

    raise AttributeError(
        f"Cannot infer intermediate dim from module type={type(down).__name__}. "
        f"Tried in_features / weight.shape[1] / input_size / input_dim / wrapped submodules."
    )

def num_layers(model: nn.Module, spec: Dict) -> int:
    return len(get_transformer_layers(model, spec))


# ─────────────────────────────────────────────────────────────────────────────
# Hook helpers
# ─────────────────────────────────────────────────────────────────────────────

class MlpIntermediateHook:
    """
    Hooks the *intermediate* activation of a single MLP block.

    For SwiGLU/GeGLU:   captures act_fn(gate) * up   (before down_proj)
    For GELU/ReLU:       captures act_fn(fc(x))        (before proj)

    Attach via .register(mlp_module, spec) and remove via .remove().
    """

    def __init__(self, layer_idx: int):
        self.layer_idx  = layer_idx
        self.activation: Optional[torch.Tensor] = None
        self._handle    = None

    def register(self, mlp: nn.Module, spec: Dict):
        act_type  = spec["act_type"]
        down_name = spec["down_proj"]
        if "." in down_name:
            down_name = down_name.split(".")[-1]

        if act_type in ("swiglu", "geglu"):
            # Hook the INPUT to down_proj (= act_fn(gate) * up)
            target = _getattr_path(mlp, down_name)
            def _hook(module, inp, out):
                self.activation = inp[0].detach()   # (B, T, intermediate)
            self._handle = target.register_forward_hook(_hook)

        else:  # gelu / relu: hook input to down/proj
            target = _getattr_path(mlp, down_name)
            def _hook(module, inp, out):
                self.activation = inp[0].detach()
            self._handle = target.register_forward_hook(_hook)

        return self

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None

    def clear(self):
        self.activation = None


class MlpInterventionHook:
    """
    Registers a *modification* hook on the intermediate activation.

    intervention_fn: (activation: Tensor, layer_idx: int) -> Tensor
        Called with shape (B, T, intermediate_dim).
        Return the modified tensor (same shape).
    """

    def __init__(self, layer_idx: int, intervention_fn: Callable):
        self.layer_idx       = layer_idx
        self.intervention_fn = intervention_fn
        self._handle         = None

    def register(self, mlp: nn.Module, spec: Dict):
        down_name = spec["down_proj"]
        if "." in down_name:
            down_name = down_name.split(".")[-1]
        target = _getattr_path(mlp, down_name)

        layer_idx = self.layer_idx
        fn        = self.intervention_fn

        def _hook(module, inp, out):
            modified = fn(inp[0], layer_idx)
            # Recompute down_proj with modified input
            new_out = module(modified)
            return new_out

        self._handle = target.register_forward_pre_hook(
            lambda m, inp: (fn(inp[0], layer_idx),)
        )
        return self

    def remove(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


# ─────────────────────────────────────────────────────────────────────────────
# Convenience context managers
# ─────────────────────────────────────────────────────────────────────────────

@contextmanager
def collect_activations_context(
    model: nn.Module,
    spec: Dict,
    layer_indices: Optional[List[int]] = None,
) -> Iterator[Dict[int, MlpIntermediateHook]]:
    """
    Context manager that attaches collection hooks to all (or specified) layers.

    Usage:
        with collect_activations_context(model, spec) as hooks:
            model(input_ids=...)
            acts = {i: h.activation for i, h in hooks.items()}
    """
    layers = get_transformer_layers(model, spec)
    if layer_indices is None:
        layer_indices = list(range(len(layers)))

    hooks: Dict[int, MlpIntermediateHook] = {}
    for i in layer_indices:
        mlp = get_mlp_module(layers[i], spec)
        h = MlpIntermediateHook(i).register(mlp, spec)
        hooks[i] = h

    try:
        yield hooks
    finally:
        for h in hooks.values():
            h.remove()


@contextmanager
def intervene_context(
    model: nn.Module,
    spec: Dict,
    intervention_fn: Callable[[torch.Tensor, int], torch.Tensor],
    layer_indices: Optional[List[int]] = None,
):
    """
    Context manager that applies an intervention function to MLP activations.

    intervention_fn(activation, layer_idx) -> modified_activation
    """
    layers = get_transformer_layers(model, spec)
    if layer_indices is None:
        layer_indices = list(range(len(layers)))

    hooks: List[MlpInterventionHook] = []
    for i in layer_indices:
        mlp = get_mlp_module(layers[i], spec)
        h = MlpInterventionHook(i, intervention_fn).register(mlp, spec)
        hooks.append(h)

    try:
        yield
    finally:
        for h in hooks:
            h.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Neuron mask builder (used during intervention)
# ─────────────────────────────────────────────────────────────────────────────

def build_neuron_mask(
    key_neurons: Dict[int, List[int]],
    intermediate_dim: int,
    scale: float,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
) -> Dict[int, torch.Tensor]:
    """
    Build a per-layer scaling mask tensor.

    key_neurons: {layer_idx: [neuron_idx, ...]}
    Returns:     {layer_idx: tensor of shape (intermediate_dim,)}
                 where identified neurons are set to `scale`, others to 1.0
    """
    masks: Dict[int, torch.Tensor] = {}
    for layer_idx, neuron_list in key_neurons.items():
        mask = torch.ones(intermediate_dim, device=device, dtype=dtype)
        if neuron_list:
            idx_t = torch.tensor(neuron_list, dtype=torch.long, device=device)
            mask[idx_t] = torch.tensor(scale, device=device, dtype=dtype)
        masks[layer_idx] = mask
    return masks

def make_scale_intervention(
    masks: Dict[int, torch.Tensor],
) -> Callable[[torch.Tensor, int], torch.Tensor]:
    """
    Returns an intervention function that element-wise scales neuron activations.
    activation shape: (B, T, intermediate_dim)
    """
    def fn(activation: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if layer_idx not in masks:
            return activation
        mask = masks[layer_idx].to(device=activation.device, dtype=activation.dtype)
        out = activation * mask
        return out.to(dtype=activation.dtype)
    return fn