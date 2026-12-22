"""Latency / throughput simulator tying scheduler + KV cache together.

Cost model (all parameters explicit and replaceable):
  step_ms = base_step_ms
          + prefill_tokens / prefill_tokens_per_ms
          + decode_batch * decode_ms_per_sequence   (memory-bound growth)

These are planning assumptions, not GPU measurements. The value of the
simulator is comparative: how batch size, chunk size, KV capacity, prefix
reuse and quantization move TTFT / TPOT / throughput / goodput under the
*same* assumptions.
"""
from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field

from .kvcache import CacheExhausted, KVCacheManager
from .scheduler import (
    AdmissionController,
    ArrivalQueue,
    ContinuousBatchingScheduler,
    Request,
    SchedulerConfig,
)


@dataclass(frozen=True)
class EngineConfig:
    max_batch_size: int = 32
    max_tokens_per_step: int = 4096
    kv_blocks: int = 4096
    block_size: int = 16
    base_step_ms: float = 4.0
    prefill_tokens_per_ms: float = 180.0
    decode_ms_per_sequence: float = 0.35
    # Optional multipliers from the quantization model (assumptions).
    prefill_speedup: float = 1.0
    decode_speedup: float = 1.0

    def step_duration_ms(self, prefill_tokens: int, decode_batch: int) -> float:
        prefill_ms = prefill_tokens / (self.prefill_tokens_per_ms * self.prefill_speedup)
        decode_ms = (self.base_step_ms + decode_batch * self.decode_ms_per_sequence) / self.decode_speedup
        return prefill_ms + decode_ms if prefill_tokens else decode_ms


@dataclass
class SimulationReport:
    completed: int
    rejected: int
    preemptions: int
    makespan_ms: float
    output_tokens: int
    throughput_tokens_per_s: float
    requests_per_s: float
    ttft_p50_ms: float | None
    ttft_p95_ms: float | None
    tpot_p50_ms: float | None
    e2e_p50_ms: float | None
    e2e_p95_ms: float | None
    goodput_fraction: float | None  # fraction meeting SLO (None if no SLOs)
    kv_hit_ratio: float
    kv_evictions: int
    kv_peak_utilization: float
    steps: int
    requests: list[Request] = field(default_factory=list, repr=False)

    def summary_lines(self) -> list[str]:
        def fmt(v: float | None, unit: str = "ms") -> str:
            return "n/a" if v is None else f"{v:,.1f} {unit}"

        return [
            f"completed={self.completed} rejected={self.rejected} preemptions={self.preemptions} steps={self.steps}",
            f"makespan={fmt(self.makespan_ms)} throughput={self.throughput_tokens_per_s:,.1f} tok/s "
            f"({self.requests_per_s:.2f} req/s)",
            f"TTFT p50={fmt(self.ttft_p50_ms)} p95={fmt(self.ttft_p95_ms)} | "
            f"TPOT p50={fmt(self.tpot_p50_ms)} | E2E p50={fmt(self.e2e_p50_ms)} p95={fmt(self.e2e_p95_ms)}",
            f"goodput(SLO)={'n/a' if self.goodput_fraction is None else f'{self.goodput_fraction:.1%}'} "
            f"KV prefix-hit={self.kv_hit_ratio:.1%} evictions={self.kv_evictions} "
            f"peak KV util={self.kv_peak_utilization:.1%}",
        ]


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    rank = min(len(ordered) - 1, max(0, int(round(pct / 100 * (len(ordered) - 1)))))
    return ordered[rank]


def _prompt_token_ids(request: Request, shared_prefix_tokens: int) -> list[int]:
    """Deterministic synthetic token ids; the shared prefix is identical
    across requests so prefix caching has something real to reuse."""
    prefix = list(range(1000, 1000 + shared_prefix_tokens))
    seed = sum((i+1)*ord(c) for i,c in enumerate(request.request_id)) % 100_000
    body_len = max(0, request.prompt_tokens - shared_prefix_tokens)
    body = [seed + i for i in range(body_len)]
    return (prefix + body)[: request.prompt_tokens]


class InferenceSimulator:
    def __init__(
        self,
        config: EngineConfig | None = None,
        admission: AdmissionController | None = None,
        shared_prefix_tokens: int = 0,
    ) -> None:
        self.config = config or EngineConfig()
        self.admission = admission
        self.shared_prefix_tokens = shared_prefix_tokens

    def run(self, requests: list[Request], max_steps: int = 1_000_000) -> SimulationReport:
        cfg = self.config
        scheduler = ContinuousBatchingScheduler(
            SchedulerConfig(max_batch_size=cfg.max_batch_size, max_tokens_per_step=cfg.max_tokens_per_step)
        )
        cache = KVCacheManager(total_blocks=cfg.kv_blocks, block_size=cfg.block_size)
        arrivals = ArrivalQueue()
        by_id = {r.request_id: r for r in requests}
        for req in requests:
            arrivals.push(req)

        now = 0.0
        steps = 0
        rejected = 0
        preemptions = 0
        peak_util = 0.0
        allocated: set[str] = set()

        while steps < max_steps:
            for req in arrivals.pop_due(now):
                if self.admission is not None:
                    decision = self.admission.try_admit(req, now)
                    if not decision.admitted:
                        rejected += 1
                        continue
                scheduler.submit(req)

            if scheduler.waiting_count == 0 and scheduler.running_count == 0:
                nxt = arrivals.next_arrival_ms()
                if nxt is None:
                    break
                now = max(now, nxt)
                continue

            plan = scheduler.plan_step(now)
            if not plan.decode_ids and not plan.prefill_chunks:
                # Nothing schedulable (should not happen); advance to arrival.
                nxt = arrivals.next_arrival_ms()
                if nxt is None:
                    break
                now = max(now + 1.0, nxt)
                continue

            # KV allocation for newly admitted requests; preempt on pressure.
            admitted_ok: list[str] = []
            for request_id in plan.admitted_ids:
                req = by_id[request_id]
                tokens = _prompt_token_ids(req, self.shared_prefix_tokens)
                # Reserve prompt + full output so decode never deadlocks.
                reserve = tokens + [900_000 + i for i in range(req.max_output_tokens)]
                try:
                    cache.allocate(request_id, reserve)
                    allocated.add(request_id)
                    admitted_ok.append(request_id)
                except CacheExhausted:
                    victim = scheduler.lowest_priority_running()
                    if victim is not None and victim.priority <= req.priority:
                        scheduler.preempt(victim.request_id)
                        if victim.request_id in allocated:
                            cache.free(victim.request_id)
                            allocated.discard(victim.request_id)
                        preemptions += 1
                        try:
                            cache.allocate(request_id, reserve)
                            allocated.add(request_id)
                            admitted_ok.append(request_id)
                            continue
                        except CacheExhausted:
                            pass
                    # Leave waiting: drop it from this step's plan.
                    plan.prefill_chunks = [
                        (rid, n) for rid, n in plan.prefill_chunks if rid != request_id
                    ]
            plan.admitted_ids = admitted_ok
            if not plan.decode_ids and not plan.prefill_chunks:
                # KV full and nothing running to preempt: requests can never
                # fit. Reject the waiting head to guarantee termination.
                rejected += scheduler.waiting_count
                break

            prefill_tokens = sum(n for _, n in plan.prefill_chunks)
            duration = cfg.step_duration_ms(prefill_tokens, len(plan.decode_ids))
            finished = scheduler.apply_step(plan, now, duration)
            now += duration
            steps += 1
            if steps % 25 == 0:
                peak_util = max(peak_util, cache.stats().utilization)
            for req in finished:
                if req.request_id in allocated:
                    cache.free(req.request_id)
                    allocated.discard(req.request_id)
                if self.admission is not None:
                    self.admission.release(req.request_id)

        done = scheduler.finished
        makespan = max((r.finished_ms or 0.0) for r in done) if done else 0.0
        output_tokens = sum(r.generated_tokens for r in done)
        slo_results = [r.meets_slo() for r in done if r.meets_slo() is not None]
        stats = cache.stats()
        return SimulationReport(
            completed=len(done),
            rejected=rejected,
            preemptions=preemptions,
            makespan_ms=round(makespan, 1),
            output_tokens=output_tokens,
            throughput_tokens_per_s=round(output_tokens / (makespan / 1000), 1) if makespan else 0.0,
            requests_per_s=round(len(done) / (makespan / 1000), 3) if makespan else 0.0,
            ttft_p50_ms=_round(_percentile([r.ttft_ms for r in done if r.ttft_ms is not None], 50)),
            ttft_p95_ms=_round(_percentile([r.ttft_ms for r in done if r.ttft_ms is not None], 95)),
            tpot_p50_ms=_round(_percentile([r.tpot_ms for r in done if r.tpot_ms is not None], 50)),
            e2e_p50_ms=_round(_percentile([r.e2e_ms for r in done if r.e2e_ms is not None], 50)),
            e2e_p95_ms=_round(_percentile([r.e2e_ms for r in done if r.e2e_ms is not None], 95)),
            goodput_fraction=(sum(slo_results) / len(slo_results)) if slo_results else None,
            kv_hit_ratio=round(stats.hit_ratio, 4),
            kv_evictions=stats.evictions,
            kv_peak_utilization=round(peak_util, 4),
            steps=steps,
            requests=done,
        )


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 1)


def synthetic_workload(
    n: int = 64,
    seed: int = 11,
    arrival_rate_per_s: float = 20.0,
    prompt_range: tuple[int, int] = (256, 2048),
    output_range: tuple[int, int] = (32, 256),
    slo_ms: float | None = 8000.0,
    tenants: tuple[str, ...] = ("acme", "globex", "initech"),
) -> list[Request]:
    """Seeded Poisson arrivals with lognormal-ish prompt/output sizes."""
    rng = random.Random(seed)
    requests: list[Request] = []
    now = 0.0
    for i in range(n):
        now += rng.expovariate(arrival_rate_per_s) * 1000.0
        prompt = int(min(prompt_range[1], max(prompt_range[0], rng.lognormvariate(6.6, 0.7))))
        output = int(min(output_range[1], max(output_range[0], rng.lognormvariate(4.4, 0.6))))
        requests.append(
            Request(
                request_id=f"req-{i:04d}",
                prompt_tokens=prompt,
                max_output_tokens=output,
                arrival_ms=round(now, 1),
                priority=rng.choice([0, 0, 0, 1]),
                tenant=rng.choice(tenants),
                slo_ms=slo_ms,
            )
        )
    return requests


def static_batching_baseline(requests: list[Request], batch_size: int = 8,
                             config: EngineConfig | None = None) -> dict[str, float]:
    """Rough static-batching comparison: fixed batches wait for the slowest
    sequence (padding waste), no joining mid-batch. Same cost assumptions."""
    cfg = config or EngineConfig()
    ordered = sorted(requests, key=lambda r: r.arrival_ms)
    clock = 0.0
    total_output = 0
    e2e: list[float] = []
    for start in range(0, len(ordered), batch_size):
        batch = ordered[start : start + batch_size]
        clock = max(clock, max(r.arrival_ms for r in batch))
        prefill_ms = sum(r.prompt_tokens for r in batch) / cfg.prefill_tokens_per_ms
        decode_steps = max(r.max_output_tokens for r in batch)
        decode_ms = decode_steps * (cfg.base_step_ms + len(batch) * cfg.decode_ms_per_sequence)
        clock += prefill_ms + decode_ms
        for r in batch:
            e2e.append(clock - r.arrival_ms)
            total_output += r.max_output_tokens
    return {
        "makespan_ms": round(clock, 1),
        "throughput_tokens_per_s": round(total_output / (clock / 1000), 1) if clock else 0.0,
        "e2e_p50_ms": round(statistics.median(e2e), 1) if e2e else 0.0,
    }
