# Batchline

**An LLM inference optimization simulator: continuous batching, paged
KV-cache accounting, speculative decoding and quantization planning — with
every number computed from stated assumptions, and no GPU required.**

![Python](https://img.shields.io/badge/python-3.10%2B-3776ab)
![License](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-29%20passing-brightgreen)
![Dependencies](https://img.shields.io/badge/dependencies-none-lightgrey)

Batchline is a **simulator, labelled as such everywhere**. It models the
scheduling and memory-accounting layer of an LLM serving engine — the part
that decides which requests run in each step, how KV-cache blocks are shared
and evicted, whether speculative decoding pays off, and which quantization
scheme fits a memory budget. It does not run attention kernels, allocate GPU
memory, or claim hardware performance. Its value is comparative: under one
explicit cost model, how do batch size, chunk size, prefix reuse, KV
capacity and quantization move TTFT, TPOT, throughput and SLO goodput?

## Why this exists

Inference optimization is usually discussed as a list of techniques —
continuous batching, paged attention, prefix caching, speculative decoding,
INT4 quantization — without a way to see how they interact. In a real engine
they do interact: a bigger batch raises throughput and TPOT together; prefix
reuse only helps if blocks survive eviction; speculative decoding only pays
above a breakeven acceptance rate once draft cost is charged; INT4 weights
only matter if the freed memory converts into KV capacity. Batchline makes
those interactions runnable, inspectable and testable on a laptop, with the
assumptions written down instead of hidden.

## Feature matrix

| Capability | Implementation | Notes |
| --- | --- | --- |
| Continuous batching | Decode-first step planning, requests join/leave every step | `batchline/scheduler.py` |
| Chunked prefill | Per-step token budget shared between decode and prefill | Prevents long prompts stalling decode |
| Priority + aging | Effective priority grows while waiting | Bounds starvation vs new high-priority work |
| Preemption | Recompute-style eviction under KV pressure | Lowest-priority running request first |
| Admission control | Token bucket + global/per-tenant concurrency caps | Rejections carry reasons and retry hints |
| Paged KV cache | Fixed-size blocks, reference counting, copy-on-write tail | `batchline/kvcache.py` |
| Prefix caching | Chained prefix hashing, LRU eviction of unreferenced blocks | No false sharing across different prefixes |
| Speculative decoding | Closed-form E[tokens/step], speedup with draft cost, optimal gamma, breakeven alpha | Monte-Carlo cross-check in tests |
| Quantization planner | Exact weight/KV arithmetic from model geometry | Throughput/quality deltas are labelled assumptions |
| Latency simulator | TTFT/TPOT/E2E percentiles, throughput, SLO goodput | Static-batching baseline, same assumptions |
| Web demo | Interactive sliders, charts, KV block map | `web/index.html`, no build step |

## Architecture

```mermaid
flowchart LR
    A[Arrivals] --> B[Admission control<br/>rate + concurrency + tenant caps]
    B -->|rejected with reason| X[Caller]
    B --> C[Continuous-batching scheduler<br/>decode first, chunked prefill]
    C --> D[KV-cache block manager<br/>prefix sharing, LRU eviction]
    C --> E[Step cost model<br/>explicit assumptions]
    D --> F[Simulator<br/>TTFT / TPOT / throughput / goodput]
    E --> F
    G[Quantization planner] -.->|memory budget, speedup assumptions| E
    H[Speculative model] -.->|acceptance analysis| F
```

```mermaid
sequenceDiagram
    participant Client
    participant Admission
    participant Scheduler
    participant KV as KV cache
    participant Sim as Simulator
    Client->>Admission: submit request
    Admission-->>Client: admitted / rejected + retry hint
    loop every engine step
        Scheduler->>Scheduler: plan decode set + prefill chunks
        Scheduler->>KV: reserve blocks (prompt + max output)
        alt KV exhausted
            Scheduler->>Scheduler: preempt lowest-priority running request
        end
        Sim->>Sim: charge step duration from cost model
        Scheduler-->>Sim: finished requests free slots immediately
    end
    Sim-->>Client: percentiles, throughput, goodput, KV hit ratio
```

## Quickstart

No installs, no API keys, Python 3.10+ standard library only.

```bash
python3 demo.py                              # deterministic demo, real computed numbers
python3 -m unittest discover -s tests -v     # 29 tests
open web/index.html                          # interactive demo (any static server works)
```

```python
from batchline import EngineConfig, InferenceSimulator, synthetic_workload

report = InferenceSimulator(
    EngineConfig(max_batch_size=16), shared_prefix_tokens=512
).run(synthetic_workload(n=64, seed=11))
print("\n".join(report.summary_lines()))
```

## Demo output (captured)

Real output of `python3 demo.py` on this codebase. Throughput figures are
simulated milliseconds under the stated cost model — comparative, not
hardware measurements.

```text
Batchline - LLM inference optimization simulator (CPU model, not a GPU kernel)

== Continuous batching vs static batching (same cost assumptions) ==
  continuous: completed=64 rejected=0 preemptions=0 steps=747
  continuous: makespan=5,470.7 ms throughput=1,129.8 tok/s (11.70 req/s)
  continuous: TTFT p50=16.1 ms p95=28.6 ms | TPOT p50=8.4 ms | E2E p50=689.7 ms p95=1,820.7 ms
  continuous: goodput(SLO)=100.0% KV prefix-hit=46.3% evictions=0 peak KV util=14.3%
  static    : makespan=10,995.3 ms throughput=562.1 tok/s e2e_p50=3,383.5 ms

== Batch-size sweep (same workload, fresh copies) ==
  max_batch=4   throughput=   690.9 tok/s TTFT p95= 4,425.4 ms TPOT p50=5.5 ms goodput=100.0%
  max_batch=8   throughput= 1,018.8 tok/s TTFT p95= 1,606.8 ms TPOT p50=7.1 ms goodput=100.0%
  max_batch=16  throughput= 1,129.8 tok/s TTFT p95=    28.6 ms TPOT p50=8.4 ms goodput=100.0%
  max_batch=32  throughput= 1,129.8 tok/s TTFT p95=    28.6 ms TPOT p50=8.4 ms goodput=100.0%
  max_batch=64  throughput= 1,129.8 tok/s TTFT p95=    28.6 ms TPOT p50=8.4 ms goodput=100.0%

== Quantization memory plan: 8B GQA-class on 24 GiB, 4k context ==
  FP16                             weights= 14.90 GiB kv/token=131,072 B max_kv_tokens=   54,876 concurrent@4k=  13 rel.decode=1.00x (assumption)
  INT8 weights / FP16 KV           weights=  7.53 GiB kv/token=131,072 B max_kv_tokens=  115,301 concurrent@4k=  28 rel.decode=1.55x (assumption)
  INT8 weights / INT8 KV           weights=  7.53 GiB kv/token= 65,536 B max_kv_tokens=  230,603 concurrent@4k=  56 rel.decode=1.70x (assumption)
  INT4 weights (g128) / FP16 KV    weights=  3.84 GiB kv/token=131,072 B max_kv_tokens=  145,514 concurrent@4k=  35 rel.decode=2.10x (assumption)
  INT4 weights (g128) / INT8 KV    weights=  3.84 GiB kv/token= 65,536 B max_kv_tokens=  291,028 concurrent@4k=  71 rel.decode=2.35x (assumption)
  recommendation (>=16 concurrent, <=1.0pp assumed quality loss): INT8 weights / INT8 KV

== Speculative decoding ==
  alpha=0.5 optimal_gamma=2 modelled_speedup=1.46x E[tokens/step]=1.750 simulated=1.755
  alpha=0.7 optimal_gamma=4 modelled_speedup=1.98x E[tokens/step]=2.773 simulated=2.785
  alpha=0.9 optimal_gamma=10 modelled_speedup=3.43x E[tokens/step]=6.862 simulated=6.873
  breakeven alpha at gamma=4, draft cost 0.1x: 0.2871
  speedup(alpha=0.8, gamma=4, draft=0.1x) = 2.40x
```

## How the pieces work

### Continuous batching with chunked prefill

Static batching pads every sequence to the slowest one and admits nobody
mid-batch. Batchline's scheduler re-plans every step: all decoding sequences
are scheduled first (delaying decode directly inflates TPOT for everyone),
then prefill consumes the remaining per-step token budget in chunks, so a
4k-token prompt cannot monopolise a step. Waiting requests are ordered by
effective priority — base priority plus an aging term — which bounds
starvation against newly arriving high-priority work without abandoning
priority altogether.

### Paged KV cache with prefix sharing

A sequence's KV cache is split into fixed-size blocks (default 16 tokens)
that need not be contiguous. Full blocks are content-addressed by a *chained*
prefix hash — hash of the parent block's key plus this block's tokens — so
identical prefixes share blocks while identical token blocks under different
prefixes correctly do not. Blocks are reference-counted; unreferenced cached
blocks survive for reuse and are evicted LRU under pressure. Allocation is
atomic with rollback, tail blocks are copy-on-write on append, and stats
report hit ratio, evictions, utilisation and internal fragmentation.

### Admission reserves worst-case KV

A request is admitted to the running batch only when blocks for its prompt
plus full maximum output can be reserved. That trades some peak utilisation
for a hard guarantee: decode never deadlocks waiting for a block. When a
high-priority arrival cannot fit, the lowest-priority running request is
preempted (recompute-style: progress discarded, prefill restarts) if that
frees enough space.

### Speculative decoding, with draft cost charged

With per-token acceptance probability `alpha` and draft length `gamma`, the
expected tokens per verification step are `(1 - alpha^(gamma+1)) / (1 -
alpha)`. Batchline also computes the full acceptance distribution, speedup
after charging `gamma` draft passes, the optimal `gamma` for a given draft
cost, and the breakeven `alpha` below which speculation loses money. A seeded
Monte-Carlo simulation cross-checks the closed form in the test suite. The
independence assumption on acceptance is stated wherever results appear.

### Quantization as memory arithmetic plus labelled assumptions

Weight memory and KV bytes per token are exact given model geometry:
`2 * layers * kv_heads * head_dim * kv_bytes`. Relative decode throughput
and quality deltas per scheme are **planning assumptions in a table**, not
kernel measurements, and every plan object carries them so they can be
audited or replaced. `recommend()` returns the highest-throughput scheme
meeting concurrency and quality-loss constraints, or `None` — it never
silently degrades quality to make something fit.

## Design trade-offs

| Decision | Chosen | Alternative | Why |
| --- | --- | --- | --- |
| Scope | Scheduling/memory simulator | Real serving engine | Honest and testable without a GPU; kernels are a different project |
| KV reservation | Prompt + max output up front | Incremental allocation | No mid-decode deadlock; costs some peak utilisation |
| Step order | Decode before prefill | Prefill before decode | Protects TPOT, the latency users feel while streaming |
| Block identity | Chained prefix hash | Per-block content hash | Prevents false sharing when prefixes differ |
| Preemption | Recompute | Swap to CPU | Simpler accounting; models the common default |
| Cost model | Explicit parameters | Fitted/black-box | Every assumption is visible and replaceable |
| Dependencies | Stdlib only | NumPy/PyTorch | Demo and tests run anywhere with zero installs |

## Production mapping (honest)

| Batchline component | Production counterpart | What changes |
| --- | --- | --- |
| Scheduler | vLLM / SGLang / TensorRT-LLM scheduler | Same policies, driven by real kernel timings |
| KV block manager | PagedAttention block table | Blocks become GPU memory; hashes computed on real token ids |
| Cost model | Profiled kernel timings per shape | Replace parameters with measurements on target hardware |
| Speculative model | Draft/target model pair with measured acceptance | `alpha` measured per workload, not assumed |
| Quantization planner | AWQ/GPTQ/FP8 kernels + eval harness | Throughput/quality assumptions replaced by benchmarks |
| Admission control | API gateway rate limits + engine queue | Same token-bucket logic at the edge |

Nothing in this repository imports or wraps those systems; they are named
only to show where each simulated component would be replaced.

## Local benchmark (real run, labelled)

Measured on the development machine (shared vCPU) with the commands in the
repository; treat as order-of-magnitude, not a performance claim.

| Measurement | Result |
| --- | --- |
| Simulate 64 requests, batch 32, shared 512-token prefix (mean of 5 runs) | 83.8 ms wall-clock |
| Simulated throughput for that workload | 1,129.8 tok/s (simulated time) |
| Full test suite | 29 tests, about 1 s |

## Configuration

The core needs no environment variables. `.env.example` documents optional
settings for a hypothetical real-provider integration; nothing reads them by
default, and no API key is required for the demo, tests or web page.

## Security

- No network calls, no credentials, no user data: inputs are synthetic
  workloads generated from seeds.
- Admission control is the abuse boundary in a deployment: rate limits and
  per-tenant caps stop one tenant consuming the whole batch.
- Request/token inputs are validated (positive sizes, non-negative token
  ids, duplicate-id rejection); allocation failure is atomic, never partial.

## Roadmap

- Calibrated cost model import: fit step-cost parameters from a real
  engine's logs and report fit error.
- Swap-style preemption and its bandwidth cost, compared against recompute.
- Disaggregated prefill/decode simulation with KV transfer cost.
- Multi-LoRA adapter switching cost in the scheduler.
- Trace-driven workloads (import arrival/prompt/output distributions).

## Interview Q&A

**Why does continuous batching beat static batching?**
Static batches pad to the longest sequence and cannot admit new work until
the whole batch finishes, wasting both compute and slots. Continuous
batching re-forms the batch every step: finished sequences leave, waiting
ones join, and chunked prefill keeps long prompts from stalling decode. In
the demo, under identical cost assumptions, that is roughly a 2x makespan
difference on the seeded workload.

**How does prefix caching avoid false sharing?**
A block's KV values depend on everything before it, so block identity must
include the prefix. Batchline chains hashes: each block's key includes its
parent's key. Two sequences with the same tokens in block 3 but different
blocks 1-2 get different keys and never share — a test pins exactly this.

**Why reserve KV for prompt + max output instead of allocating as you go?**
Incremental allocation can deadlock: every running sequence needs one more
block, none is free, and you must preempt someone mid-decode. Reserving the
worst case at admission makes decode progress unconditional. The cost is
lower peak utilisation, which the simulator lets you measure.

**When does speculative decoding stop helping?**
When acceptance is low or the draft model is not cheap enough. Speedup is
E[tokens/step] divided by (1 + gamma * draft_cost_ratio); Batchline solves
for the breakeven alpha and optimal gamma instead of assuming bigger gamma
is better. At alpha 0.5 and draft cost 0.1x, gamma 2 is optimal; at alpha
0.9, gamma 10 is.

**What would you measure before trusting this for capacity planning?**
Real prefill/decode step times as a function of batch size and sequence
length on the target GPU, measured acceptance rates for the draft pair, and
quality deltas for the quantization scheme on the actual eval set. Those
three replace the labelled assumptions; the scheduling and memory logic
carries over unchanged.

## Repository layout

```text
batchline/            core library (scheduler, kvcache, speculative, quantization, simulator)
tests/                29 unittests incl. property and edge cases
demo.py               deterministic demo with computed output
web/index.html        self-contained interactive demo
docs/ARCHITECTURE.md  component and invariant reference
docs/DECISIONS.md     architecture decision records
```

## License

MIT. See `LICENSE`.
