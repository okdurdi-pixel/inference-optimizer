"""Quantization tradeoff model.

Closed-form memory arithmetic (weights + KV cache) plus a clearly-labelled
heuristic throughput/quality model. The memory numbers are exact given the
model geometry; the throughput factors and quality deltas are *assumptions*
for planning, not measurements of any kernel. Every result carries the
assumptions used so a reader can audit or replace them.
"""
from __future__ import annotations

from dataclasses import dataclass

GIB = 1024**3


@dataclass(frozen=True)
class ModelSpec:
    name: str
    params_billions: float
    layers: int
    kv_heads: int
    head_dim: int
    hidden_size: int

    def __post_init__(self) -> None:
        if self.params_billions <= 0 or self.layers <= 0:
            raise ValueError("model geometry must be positive")


# Illustrative geometries in the shape of common open models.
MODELS: dict[str, ModelSpec] = {
    "7B": ModelSpec("7B-class", 7.0, layers=32, kv_heads=32, head_dim=128, hidden_size=4096),
    "8B-GQA": ModelSpec("8B GQA-class", 8.0, layers=32, kv_heads=8, head_dim=128, hidden_size=4096),
    "13B": ModelSpec("13B-class", 13.0, layers=40, kv_heads=40, head_dim=128, hidden_size=5120),
    "70B-GQA": ModelSpec("70B GQA-class", 70.0, layers=80, kv_heads=8, head_dim=128, hidden_size=8192),
}


@dataclass(frozen=True)
class QuantScheme:
    name: str
    weight_bits: int
    kv_bits: int
    # Heuristic planning assumptions, NOT measured kernel results.
    relative_decode_throughput: float  # vs FP16, memory-bound decode assumption
    quality_delta_pp: float  # assumed benchmark delta in percentage points
    group_overhead_fraction: float = 0.0  # scales/zero-points overhead

    @property
    def weight_bytes_per_param(self) -> float:
        return self.weight_bits / 8 * (1 + self.group_overhead_fraction)

    @property
    def kv_bytes_per_element(self) -> float:
        return self.kv_bits / 8


SCHEMES: dict[str, QuantScheme] = {
    "FP16": QuantScheme("FP16", 16, 16, 1.00, 0.0),
    "INT8": QuantScheme("INT8 weights / FP16 KV", 8, 16, 1.55, -0.3, 0.01),
    "INT8-KV8": QuantScheme("INT8 weights / INT8 KV", 8, 8, 1.70, -0.6, 0.01),
    "INT4": QuantScheme("INT4 weights (g128) / FP16 KV", 4, 16, 2.10, -1.2, 0.03),
    "INT4-KV8": QuantScheme("INT4 weights (g128) / INT8 KV", 4, 8, 2.35, -1.6, 0.03),
}


@dataclass(frozen=True)
class MemoryPlan:
    model: str
    scheme: str
    weights_gib: float
    kv_bytes_per_token: int
    gpu_memory_gib: float
    usable_fraction: float
    kv_budget_gib: float
    max_kv_tokens: int
    fits: bool
    relative_decode_throughput: float
    quality_delta_pp: float

    def max_concurrent(self, context_tokens: int) -> int:
        if context_tokens <= 0:
            raise ValueError("context_tokens must be positive")
        return self.max_kv_tokens // context_tokens


def kv_bytes_per_token(model: ModelSpec, scheme: QuantScheme) -> int:
    """K and V, every layer, every KV head: 2 * layers * kv_heads * head_dim * bytes."""
    return int(2 * model.layers * model.kv_heads * model.head_dim * scheme.kv_bytes_per_element)


def plan(
    model: ModelSpec,
    scheme: QuantScheme,
    gpu_memory_gib: float,
    usable_fraction: float = 0.90,
) -> MemoryPlan:
    if gpu_memory_gib <= 0:
        raise ValueError("gpu_memory_gib must be positive")
    if not 0 < usable_fraction <= 1:
        raise ValueError("usable_fraction must be in (0, 1]")
    weights_gib = model.params_billions * 1e9 * scheme.weight_bytes_per_param / GIB
    budget = gpu_memory_gib * usable_fraction - weights_gib
    per_token = kv_bytes_per_token(model, scheme)
    max_tokens = max(0, int(budget * GIB // per_token)) if budget > 0 else 0
    return MemoryPlan(
        model=model.name,
        scheme=scheme.name,
        weights_gib=round(weights_gib, 3),
        kv_bytes_per_token=per_token,
        gpu_memory_gib=gpu_memory_gib,
        usable_fraction=usable_fraction,
        kv_budget_gib=round(budget, 3),
        max_kv_tokens=max_tokens,
        fits=budget > 0,
        relative_decode_throughput=scheme.relative_decode_throughput,
        quality_delta_pp=scheme.quality_delta_pp,
    )


def compare(model_key: str, gpu_memory_gib: float, context_tokens: int = 4096) -> list[MemoryPlan]:
    model = MODELS[model_key]
    return [plan(model, s, gpu_memory_gib) for s in SCHEMES.values()]


def recommend(
    model_key: str,
    gpu_memory_gib: float,
    context_tokens: int,
    min_concurrent: int,
    max_quality_loss_pp: float = 1.0,
) -> MemoryPlan | None:
    """Highest-throughput scheme meeting concurrency + quality constraints.

    Returns None when nothing fits; the caller must change the hardware,
    context, or constraints rather than silently degrading quality.
    """
    candidates = [
        p
        for p in compare(model_key, gpu_memory_gib, context_tokens)
        if p.fits
        and p.max_concurrent(context_tokens) >= min_concurrent
        and abs(p.quality_delta_pp) <= max_quality_loss_pp
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.relative_decode_throughput)
