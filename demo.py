"""Batchline demo: real computed numbers from the simulator. No GPU, no API key."""
from batchline import EngineConfig, InferenceSimulator, synthetic_workload
from batchline.quantization import compare, recommend
from batchline.simulator import static_batching_baseline
from batchline.speculative import breakeven_alpha, optimal_gamma, simulate, speedup


def main() -> None:
    print("Batchline - LLM inference optimization simulator (CPU model, not a GPU kernel)\n")

    print("== Continuous batching vs static batching (same cost assumptions) ==")
    workload = synthetic_workload(n=64, seed=11)
    report = InferenceSimulator(EngineConfig(), shared_prefix_tokens=512).run(workload)
    for line in report.summary_lines():
        print("  continuous:", line)
    base = static_batching_baseline(synthetic_workload(n=64, seed=11), batch_size=8)
    print(f"  static    : makespan={base['makespan_ms']:,.1f} ms "
          f"throughput={base['throughput_tokens_per_s']:,.1f} tok/s e2e_p50={base['e2e_p50_ms']:,.1f} ms")

    print("\n== Batch-size sweep (same workload, fresh copies) ==")
    for batch in (4, 8, 16, 32, 64):
        r = InferenceSimulator(EngineConfig(max_batch_size=batch),
                               shared_prefix_tokens=512).run(synthetic_workload(n=64, seed=11))
        print(f"  max_batch={batch:<3} throughput={r.throughput_tokens_per_s:>8,.1f} tok/s "
              f"TTFT p95={r.ttft_p95_ms:>8,.1f} ms TPOT p50={r.tpot_p50_ms} ms goodput={r.goodput_fraction:.1%}")

    print("\n== Quantization memory plan: 8B GQA-class on 24 GiB, 4k context ==")
    for p in compare("8B-GQA", gpu_memory_gib=24):
        print(f"  {p.scheme:<32} weights={p.weights_gib:>6.2f} GiB kv/token={p.kv_bytes_per_token:>7,} B "
              f"max_kv_tokens={p.max_kv_tokens:>9,} concurrent@4k={p.max_concurrent(4096):>4} "
              f"rel.decode={p.relative_decode_throughput:.2f}x (assumption)")
    rec = recommend("8B-GQA", 24, context_tokens=4096, min_concurrent=16, max_quality_loss_pp=1.0)
    print("  recommendation (>=16 concurrent, <=1.0pp assumed quality loss):",
          rec.scheme if rec else "none fits")

    print("\n== Speculative decoding ==")
    for alpha in (0.5, 0.7, 0.9):
        gamma, best = optimal_gamma(alpha, draft_cost_ratio=0.1)
        sim = simulate(alpha, gamma, steps=20000, seed=7)
        print(f"  alpha={alpha} optimal_gamma={gamma} modelled_speedup={best:.2f}x "
              f"E[tokens/step]={sim.theoretical_mean:.3f} simulated={sim.mean_tokens_per_step:.3f}")
    print(f"  breakeven alpha at gamma=4, draft cost 0.1x: {breakeven_alpha(4, 0.1)}")
    print(f"  speedup(alpha=0.8, gamma=4, draft=0.1x) = {speedup(0.8, 4, 0.1):.2f}x")


if __name__ == "__main__":
    main()
