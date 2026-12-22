# Batchline architecture

Batchline is a CPU-side simulator of an LLM inference engine. It models the
*scheduling and memory-accounting* decisions a serving engine makes, not GPU
kernels. Every number it prints is computed from explicit, replaceable cost
assumptions stated in `batchline/simulator.py`.

## Components

| Module | Responsibility |
| --- | --- |
| `batchline/scheduler.py` | Continuous-batching scheduler (decode-first, chunked prefill, priority + aging, recompute preemption) and admission control (token bucket, concurrency caps, per-tenant fairness). |
| `batchline/kvcache.py` | Paged KV-cache block manager: fixed-size blocks, chained prefix hashing, reference counting, copy-on-write tail blocks, LRU eviction of unreferenced cached blocks, atomic allocation with rollback. |
| `batchline/speculative.py` | Speculative-decoding acceptance model: closed-form expected tokens/step, acceptance distribution, speedup with draft cost, optimal draft length, breakeven acceptance rate, seeded Monte-Carlo cross-check. |
| `batchline/quantization.py` | Memory planner: exact weight/KV arithmetic from model geometry; throughput and quality deltas are labelled planning assumptions, not kernel measurements. |
| `batchline/simulator.py` | Discrete-step engine tying scheduler + cache together; TTFT/TPOT/E2E percentiles, throughput, SLO goodput, KV hit ratio; static-batching baseline under identical assumptions. |

## Request lifecycle

1. Arrivals enter through admission control (rate, global and per-tenant
   concurrency). Rejections carry a reason and, where meaningful, a retry hint.
2. The scheduler plans each step: all decoding sequences first (protecting
   TPOT), then chunked prefill with the remaining token budget, admitting
   waiting requests into free batch slots by effective priority.
3. Admission to the running batch reserves KV blocks for prompt + full output
   up front, so decode can never deadlock on memory. On exhaustion the
   lowest-priority running request is preempted (recompute) if that frees
   enough space; otherwise the request stays waiting.
4. Finished sequences free their slot and blocks immediately; cached prefix
   blocks remain for reuse until evicted under pressure.

## Invariants

- A KV block is never double-allocated: reference counts gate reuse, and
  shared tail blocks are copy-on-write on append.
- Allocation is atomic: a failed allocation rolls back every partial block.
- The scheduler never exceeds `max_batch_size` or `max_tokens_per_step`.
- Aging bounds starvation against newly arriving higher-priority work.

## What is deliberately not modelled

Attention/MLP kernel time as a function of sequence length, tensor/pipeline
parallelism, network transfer, tokenizer cost, sampling cost, and real
hardware memory bandwidth. The step-cost function is the single seam where a
calibrated model (or measurements from a real engine) would plug in.
