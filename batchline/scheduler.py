"""Continuous-batching scheduler + admission control (simulator).

Unlike static batching, sequences join and leave the running batch at every
engine step: a finished sequence frees its slot immediately and a waiting
sequence is admitted into the next step. Prefill is chunked so a long prompt
cannot monopolise a step and stall decoding sequences (the head-of-line
blocking problem chunked prefill exists to solve).

Time here is simulated milliseconds supplied by the caller; nothing sleeps.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from enum import Enum


class RequestState(Enum):
    WAITING = "waiting"
    PREFILLING = "prefilling"
    DECODING = "decoding"
    FINISHED = "finished"
    PREEMPTED = "preempted"
    REJECTED = "rejected"


@dataclass
class Request:
    request_id: str
    prompt_tokens: int
    max_output_tokens: int
    arrival_ms: float = 0.0
    priority: int = 0  # higher runs sooner, subject to aging
    tenant: str = "default"
    slo_ms: float | None = None  # end-to-end latency budget
    state: RequestState = RequestState.WAITING
    prefilled_tokens: int = 0
    generated_tokens: int = 0
    first_token_ms: float | None = None
    finished_ms: float | None = None
    preemptions: int = 0
    _seq: int = field(default=0, repr=False)

    def __post_init__(self) -> None:
        if self.prompt_tokens <= 0 or self.max_output_tokens <= 0:
            raise ValueError("prompt and output token counts must be positive")

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.generated_tokens

    @property
    def ttft_ms(self) -> float | None:
        return None if self.first_token_ms is None else self.first_token_ms - self.arrival_ms

    @property
    def e2e_ms(self) -> float | None:
        return None if self.finished_ms is None else self.finished_ms - self.arrival_ms

    @property
    def tpot_ms(self) -> float | None:
        """Mean time per output token after the first."""
        if self.first_token_ms is None or self.finished_ms is None or self.generated_tokens < 2:
            return None
        return (self.finished_ms - self.first_token_ms) / (self.generated_tokens - 1)

    def meets_slo(self) -> bool | None:
        if self.slo_ms is None or self.e2e_ms is None:
            return None
        return self.e2e_ms <= self.slo_ms


@dataclass(frozen=True)
class SchedulerConfig:
    max_batch_size: int = 32
    max_tokens_per_step: int = 4096  # prefill chunk + decode budget per step
    aging_boost_per_second: float = 0.5  # effective priority gained while waiting

    def __post_init__(self) -> None:
        if self.max_batch_size <= 0 or self.max_tokens_per_step <= 0:
            raise ValueError("batch and token budgets must be positive")


@dataclass
class StepPlan:
    decode_ids: list[str]
    prefill_chunks: list[tuple[str, int]]  # (request_id, tokens this step)
    admitted_ids: list[str]

    @property
    def scheduled_tokens(self) -> int:
        return len(self.decode_ids) + sum(n for _, n in self.prefill_chunks)


class ContinuousBatchingScheduler:
    """Step-wise scheduler: decode first, then chunked prefill with leftovers.

    Decode is scheduled before prefill because delaying a decode step directly
    inflates TPOT for every running sequence, while prefill delay only affects
    the waiting request's TTFT. Waiting order is effective priority
    (priority + aging) then arrival, which bounds starvation of low-priority
    tenants without giving up priority entirely.
    """

    def __init__(self, config: SchedulerConfig | None = None) -> None:
        self.config = config or SchedulerConfig()
        self._waiting: list[Request] = []
        self._running: dict[str, Request] = {}
        self._finished: dict[str, Request] = {}
        self._counter = 0

    def submit(self, request: Request) -> None:
        if request.request_id in self._running or any(
            r.request_id == request.request_id for r in self._waiting
        ):
            raise ValueError(f"duplicate request id {request.request_id!r}")
        self._counter += 1
        request._seq = self._counter
        request.state = RequestState.WAITING
        self._waiting.append(request)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @property
    def running_count(self) -> int:
        return len(self._running)

    @property
    def finished(self) -> list[Request]:
        return list(self._finished.values())

    def _effective_priority(self, req: Request, now_ms: float) -> float:
        waited_s = max(0.0, (now_ms - req.arrival_ms) / 1000.0)
        return req.priority + waited_s * self.config.aging_boost_per_second

    def plan_step(self, now_ms: float) -> StepPlan:
        """Decide this step's work without mutating token counters."""
        decode = [r.request_id for r in self._running.values() if r.state is RequestState.DECODING]
        budget = self.config.max_tokens_per_step - len(decode)
        prefill: list[tuple[str, int]] = []
        admitted: list[str] = []

        # Continue in-flight prefills first (they already hold KV blocks).
        in_flight = [r for r in self._running.values() if r.state is RequestState.PREFILLING]
        for req in sorted(in_flight, key=lambda r: r._seq):
            if budget <= 0:
                break
            chunk = min(budget, req.prompt_tokens - req.prefilled_tokens)
            if chunk > 0:
                prefill.append((req.request_id, chunk))
                budget -= chunk

        # Admit new requests into free batch slots while budget remains.
        ordered = sorted(
            self._waiting,
            key=lambda r: (-self._effective_priority(r, now_ms), r.arrival_ms, r._seq),
        )
        slots = self.config.max_batch_size - len(self._running)
        for req in ordered:
            if slots <= 0 or budget <= 0:
                break
            chunk = min(budget, req.prompt_tokens)
            prefill.append((req.request_id, chunk))
            admitted.append(req.request_id)
            budget -= chunk
            slots -= 1
        return StepPlan(decode_ids=decode, prefill_chunks=prefill, admitted_ids=admitted)

    def apply_step(self, plan: StepPlan, now_ms: float, step_duration_ms: float) -> list[Request]:
        """Apply a plan; returns requests that finished in this step."""
        end_ms = now_ms + step_duration_ms
        finished_now: list[Request] = []
        admitted = set(plan.admitted_ids)
        for request_id, chunk in plan.prefill_chunks:
            if request_id in admitted:
                req = next(r for r in self._waiting if r.request_id == request_id)
                self._waiting.remove(req)
                self._running[request_id] = req
                req.state = RequestState.PREFILLING
            else:
                req = self._running[request_id]
            req.prefilled_tokens += chunk
            if req.prefilled_tokens >= req.prompt_tokens:
                req.state = RequestState.DECODING
                if req.first_token_ms is None:
                    # Prefill completion emits the first token.
                    req.first_token_ms = end_ms
                    req.generated_tokens = max(req.generated_tokens, 1)
                    if req.generated_tokens >= req.max_output_tokens:
                        self._finish(req, end_ms)
                        finished_now.append(req)
        for request_id in plan.decode_ids:
            req = self._running.get(request_id)
            if req is None or req.state is not RequestState.DECODING:
                continue
            req.generated_tokens += 1
            if req.generated_tokens >= req.max_output_tokens:
                self._finish(req, end_ms)
                finished_now.append(req)
        return finished_now

    def _finish(self, req: Request, end_ms: float) -> None:
        req.state = RequestState.FINISHED
        req.finished_ms = end_ms
        self._running.pop(req.request_id, None)
        self._finished[req.request_id] = req

    def preempt(self, request_id: str) -> Request:
        """Evict a running request back to waiting (recompute preemption).

        Generated tokens are discarded and prefill restarts; this models
        recompute-style preemption, as opposed to swap-to-CPU preemption.
        """
        req = self._running.pop(request_id, None)
        if req is None:
            raise KeyError(f"request {request_id!r} is not running")
        req.state = RequestState.WAITING
        req.prefilled_tokens = 0
        req.generated_tokens = 0
        req.first_token_ms = None
        req.preemptions += 1
        self._waiting.append(req)
        return req

    def lowest_priority_running(self) -> Request | None:
        if not self._running:
            return None
        return min(self._running.values(), key=lambda r: (r.priority, -r._seq))


# ---------------------------------------------------------------------------
# Admission control
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AdmissionDecision:
    admitted: bool
    reason: str
    retry_after_ms: float | None = None


class AdmissionController:
    """Token-bucket rate limit + concurrency cap + per-tenant fairness.

    Rejecting early with a retry hint is cheaper than accepting work that
    will miss its SLO and waste GPU time; per-tenant caps stop one tenant
    from consuming the whole batch.
    """

    def __init__(
        self,
        max_concurrent: int = 64,
        rate_per_second: float = 50.0,
        burst: float = 100.0,
        per_tenant_concurrent: int = 32,
    ) -> None:
        if min(max_concurrent, per_tenant_concurrent) <= 0 or rate_per_second <= 0:
            raise ValueError("admission limits must be positive")
        self.max_concurrent = max_concurrent
        self.rate_per_second = rate_per_second
        self.burst = burst
        self.per_tenant_concurrent = per_tenant_concurrent
        self._tokens = burst
        self._last_refill_ms: float | None = None
        self._active: dict[str, str] = {}  # request_id -> tenant

    def _refill(self, now_ms: float) -> None:
        if self._last_refill_ms is None:
            self._last_refill_ms = now_ms
            return
        elapsed_s = max(0.0, (now_ms - self._last_refill_ms) / 1000.0)
        self._tokens = min(self.burst, self._tokens + elapsed_s * self.rate_per_second)
        self._last_refill_ms = now_ms

    def try_admit(self, request: Request, now_ms: float) -> AdmissionDecision:
        self._refill(now_ms)
        if request.request_id in self._active:
            return AdmissionDecision(False, "duplicate request id")
        tenant_active = sum(1 for t in self._active.values() if t == request.tenant)
        if tenant_active >= self.per_tenant_concurrent:
            return AdmissionDecision(False, f"per-tenant concurrency cap for {request.tenant!r}")
        if len(self._active) >= self.max_concurrent:
            return AdmissionDecision(False, "global concurrency cap reached", retry_after_ms=250.0)
        if self._tokens < 1.0:
            wait_ms = (1.0 - self._tokens) / self.rate_per_second * 1000.0
            return AdmissionDecision(False, "rate limit exceeded", retry_after_ms=round(wait_ms, 1))
        self._tokens -= 1.0
        self._active[request.request_id] = request.tenant
        return AdmissionDecision(True, "admitted")

    def release(self, request_id: str) -> None:
        self._active.pop(request_id, None)

    @property
    def active_count(self) -> int:
        return len(self._active)


class ArrivalQueue:
    """Min-heap of future arrivals for the simulator."""

    def __init__(self) -> None:
        self._heap: list[tuple[float, int, Request]] = []
        self._seq = 0

    def push(self, request: Request) -> None:
        self._seq += 1
        heapq.heappush(self._heap, (request.arrival_ms, self._seq, request))

    def pop_due(self, now_ms: float) -> list[Request]:
        due = []
        while self._heap and self._heap[0][0] <= now_ms:
            due.append(heapq.heappop(self._heap)[2])
        return due

    def next_arrival_ms(self) -> float | None:
        return self._heap[0][0] if self._heap else None

    def __len__(self) -> int:
        return len(self._heap)
