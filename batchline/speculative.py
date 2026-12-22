"""Speculative decoding acceptance model.

A small draft model proposes ``gamma`` tokens; the target model verifies them
in one forward pass. With per-token acceptance probability ``alpha`` (assumed
independent -- a simplification stated wherever results are shown), the
expected tokens produced per verification step is the standard closed form

    E[tokens] = (1 - alpha^(gamma+1)) / (1 - alpha)

Speedup compares that against autoregressive decoding once draft cost is
charged. A seeded Monte-Carlo simulation cross-checks the closed form.
"""
from __future__ import annotations

import random
from dataclasses import dataclass


def _check_alpha(alpha: float) -> None:
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")


def expected_tokens_per_step(alpha: float, gamma: int) -> float:
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    if gamma == 0:
        return 1.0
    if alpha == 1.0:
        return float(gamma + 1)
    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def acceptance_distribution(alpha: float, gamma: int) -> list[float]:
    """P(exactly k draft tokens accepted), k = 0..gamma.

    Accepting k < gamma means k accepts then a rejection (the target still
    emits one corrected token, so tokens produced = k + 1). Accepting all
    gamma yields gamma + 1 tokens including the bonus token.
    """
    _check_alpha(alpha)
    if gamma < 0:
        raise ValueError("gamma must be >= 0")
    dist = [alpha**k * (1 - alpha) for k in range(gamma)]
    dist.append(alpha**gamma)
    return dist


def speedup(alpha: float, gamma: int, draft_cost_ratio: float) -> float:
    """Speedup vs plain autoregressive decoding.

    ``draft_cost_ratio`` = cost of one draft forward pass / one target pass.
    One speculative step costs gamma*draft + 1 target pass and yields
    E[tokens]; autoregressive yields 1 token per target pass.
    """
    if draft_cost_ratio < 0:
        raise ValueError("draft_cost_ratio must be >= 0")
    if gamma == 0:
        return 1.0
    return expected_tokens_per_step(alpha, gamma) / (1 + gamma * draft_cost_ratio)


def optimal_gamma(alpha: float, draft_cost_ratio: float, max_gamma: int = 16) -> tuple[int, float]:
    """Search gamma in [0, max_gamma] for the best modelled speedup."""
    best_gamma, best = 0, 1.0
    for gamma in range(1, max_gamma + 1):
        value = speedup(alpha, gamma, draft_cost_ratio)
        if value > best:
            best_gamma, best = gamma, value
    return best_gamma, best


@dataclass(frozen=True)
class SimulationResult:
    alpha: float
    gamma: int
    steps: int
    total_tokens: int
    mean_tokens_per_step: float
    theoretical_mean: float
    full_accept_rate: float


def simulate(alpha: float, gamma: int, steps: int = 20_000, seed: int = 7) -> SimulationResult:
    """Seeded Monte-Carlo cross-check of the closed form."""
    _check_alpha(alpha)
    if gamma < 0 or steps <= 0:
        raise ValueError("gamma >= 0 and steps > 0 required")
    rng = random.Random(seed)
    total = 0
    full = 0
    for _ in range(steps):
        accepted = 0
        while accepted < gamma and rng.random() < alpha:
            accepted += 1
        if accepted == gamma:
            full += 1
        total += accepted + 1  # corrected or bonus token always emitted
    return SimulationResult(
        alpha=alpha,
        gamma=gamma,
        steps=steps,
        total_tokens=total,
        mean_tokens_per_step=total / steps,
        theoretical_mean=expected_tokens_per_step(alpha, gamma),
        full_accept_rate=full / steps,
    )


def breakeven_alpha(gamma: int, draft_cost_ratio: float) -> float | None:
    """Smallest alpha (bisection) at which speculation beats autoregressive."""
    if gamma <= 0:
        return None
    if speedup(1.0, gamma, draft_cost_ratio) <= 1.0:
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if speedup(mid, gamma, draft_cost_ratio) > 1.0:
            hi = mid
        else:
            lo = mid
    return round(hi, 4)
