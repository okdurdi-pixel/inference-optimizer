# Architecture decision records

## ADR-001: Simulator, not a serving engine

**Status:** accepted. **Context:** a credible inference engine needs GPU
kernels; pretending otherwise would be dishonest. **Decision:** model the
scheduling/memory layer exactly and label the cost model as assumptions.
**Consequences:** results are comparative (which configuration is better
under stated assumptions), never absolute hardware claims. Production mapping
in the README names where each component would be replaced.

## ADR-002: Reserve full KV (prompt + max output) at admission

**Status:** accepted. **Context:** allocating KV incrementally can deadlock
when every running sequence needs one more block and none is free.
**Decision:** reserve the worst case up front. **Consequences:** lower peak
utilisation than incremental allocation with preemption, but no mid-decode
OOM and simpler reasoning. The preemption path still exists for the case
where a high-priority arrival cannot fit.

## ADR-003: Decode before prefill, chunked prefill with leftovers

**Status:** accepted. **Context:** a long prompt processed in one step stalls
every decoding sequence (head-of-line blocking), inflating TPOT.
**Decision:** schedule all decodes first; prefill consumes only the remaining
per-step token budget. **Consequences:** TTFT for very long prompts is spread
over several steps; TPOT stays stable under mixed load.

## ADR-004: Chained prefix hashing for block identity

**Status:** accepted. **Context:** identical token blocks at different
positions have different KV values because attention depends on the prefix.
**Decision:** a block's cache key hashes its parent block's key plus its
tokens. **Consequences:** prefix sharing is exact (no false hits), at the
cost of hashing per block; a test pins the different-prefix case.

## ADR-005: Closed-form speculative model with Monte-Carlo cross-check

**Status:** accepted. **Context:** acceptance behaviour is often quoted
without the draft-cost term. **Decision:** implement the standard
expected-tokens formula, charge draft cost in speedup, and verify the closed
form against a seeded simulation in tests. **Consequences:** the independence
assumption on per-token acceptance is explicit wherever results are shown.
