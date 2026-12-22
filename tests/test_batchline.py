import random
import unittest

from batchline.kvcache import CacheExhausted, KVCacheManager
from batchline.quantization import MODELS, SCHEMES, compare, kv_bytes_per_token, plan, recommend
from batchline.scheduler import (
    AdmissionController,
    ContinuousBatchingScheduler,
    Request,
    SchedulerConfig,
)
from batchline.simulator import EngineConfig, InferenceSimulator, synthetic_workload
from batchline.speculative import (
    acceptance_distribution,
    breakeven_alpha,
    expected_tokens_per_step,
    optimal_gamma,
    simulate,
    speedup,
)


class TestKVCache(unittest.TestCase):
    def test_allocate_and_stats(self):
        cache = KVCacheManager(total_blocks=10, block_size=4)
        alloc = cache.allocate("a", list(range(10)))
        self.assertEqual(len(alloc.block_ids), 3)
        stats = cache.stats()
        self.assertEqual(stats.used_blocks, 3)
        self.assertEqual(stats.internal_fragmentation_tokens, 2)

    def test_prefix_sharing_reuses_blocks(self):
        cache = KVCacheManager(total_blocks=20, block_size=4)
        cache.allocate("a", [1, 2, 3, 4, 5, 6, 7, 8, 9])
        second = cache.allocate("b", [1, 2, 3, 4, 5, 6, 7, 8, 42])
        self.assertEqual(second.cache_hits, 2)
        self.assertEqual(second.cache_misses, 1)

    def test_different_prefix_no_false_sharing(self):
        cache = KVCacheManager(total_blocks=20, block_size=4)
        cache.allocate("a", [1, 2, 3, 4, 5, 6, 7, 8])
        # Same second block content, different first block: chained hash differs.
        second = cache.allocate("b", [9, 9, 9, 9, 5, 6, 7, 8])
        self.assertEqual(second.cache_hits, 0)

    def test_free_keeps_cached_blocks_for_reuse(self):
        cache = KVCacheManager(total_blocks=4, block_size=4)
        cache.allocate("a", [1, 2, 3, 4])
        cache.free("a")
        self.assertEqual(cache.stats().cached_blocks, 1)
        again = cache.allocate("b", [1, 2, 3, 4])
        self.assertEqual(again.cache_hits, 1)

    def test_eviction_lru_unreferenced(self):
        cache = KVCacheManager(total_blocks=2, block_size=2)
        cache.allocate("a", [1, 2])
        cache.allocate("b", [3, 4])
        cache.free("a")
        cache.free("b")
        # Touch a's block via reuse so b becomes LRU, then force eviction.
        cache.allocate("c", [1, 2])
        cache.free("c")
        cache.allocate("d", [7, 8])  # needs 1 block: evicts LRU (b), keeps a
        self.assertEqual(cache.stats().evictions, 1)
        self.assertTrue(cache.can_allocate([1, 2]))  # a still cached (prefix hit)
        # b was evicted, so re-allocating it is a miss (and evicts a in turn).
        self.assertEqual(cache.allocate("e", [3, 4]).cache_misses, 1)

    def test_exhaustion_is_atomic(self):
        cache = KVCacheManager(total_blocks=2, block_size=2)
        cache.allocate("a", [1, 2, 3, 4])
        with self.assertRaises(CacheExhausted):
            cache.allocate("b", [5, 6, 7, 8, 9, 10])
        self.assertIsNone(cache.allocation("b"))
        self.assertEqual(cache.stats().used_blocks, 2)

    def test_append_token_copy_on_write(self):
        cache = KVCacheManager(total_blocks=10, block_size=4)
        cache.allocate("a", [1, 2, 3])  # partial tail block, not cacheable
        cache.allocate("b", [1, 2, 3, 4])  # full block, cacheable
        cache.append_token("a", 99)
        self.assertEqual(cache.allocation("a").token_count, 4)

    def test_can_allocate_accounts_for_prefix(self):
        cache = KVCacheManager(total_blocks=1, block_size=4)
        cache.allocate("a", [1, 2, 3, 4])
        self.assertTrue(cache.can_allocate([1, 2, 3, 4]))
        self.assertFalse(cache.can_allocate([5, 6, 7, 8]))

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            KVCacheManager(total_blocks=0)
        cache = KVCacheManager(total_blocks=2, block_size=2)
        with self.assertRaises(ValueError):
            cache.allocate("a", [-1, 2])
        cache.allocate("a", [1, 2])
        with self.assertRaises(ValueError):
            cache.allocate("a", [1, 2])
        with self.assertRaises(KeyError):
            cache.free("nope")

    def test_property_random_alloc_free_never_overcommits(self):
        rng = random.Random(3)
        cache = KVCacheManager(total_blocks=16, block_size=4)
        live = []
        for i in range(300):
            if live and rng.random() < 0.4:
                cache.free(live.pop(rng.randrange(len(live))))
            else:
                tokens = [rng.randrange(8) for _ in range(rng.randrange(1, 24))]
                try:
                    cache.allocate(f"r{i}", tokens)
                    live.append(f"r{i}")
                except CacheExhausted:
                    pass
            stats = cache.stats()
            self.assertLessEqual(stats.used_blocks + stats.cached_blocks, 16)
            self.assertGreaterEqual(stats.free_blocks, 0)


class TestScheduler(unittest.TestCase):
    def test_continuous_batching_admits_after_finish(self):
        sched = ContinuousBatchingScheduler(SchedulerConfig(max_batch_size=1, max_tokens_per_step=100))
        sched.submit(Request("a", prompt_tokens=10, max_output_tokens=2))
        sched.submit(Request("b", prompt_tokens=10, max_output_tokens=2))
        now = 0.0
        finished = []
        for _ in range(20):
            plan = sched.plan_step(now)
            finished += sched.apply_step(plan, now, 10.0)
            now += 10.0
            if len(finished) == 2:
                break
        self.assertEqual([r.request_id for r in finished], ["a", "b"])
        self.assertIsNotNone(finished[0].ttft_ms)

    def test_chunked_prefill_respects_token_budget(self):
        sched = ContinuousBatchingScheduler(SchedulerConfig(max_batch_size=4, max_tokens_per_step=100))
        sched.submit(Request("big", prompt_tokens=1000, max_output_tokens=5))
        plan = sched.plan_step(0.0)
        self.assertEqual(plan.prefill_chunks, [("big", 100)])
        self.assertLessEqual(plan.scheduled_tokens, 100)

    def test_priority_then_aging(self):
        sched = ContinuousBatchingScheduler(
            SchedulerConfig(max_batch_size=1, max_tokens_per_step=1000, aging_boost_per_second=1.0)
        )
        sched.submit(Request("low", 10, 5, arrival_ms=0, priority=0))
        sched.submit(Request("high", 10, 5, arrival_ms=0, priority=2))
        self.assertEqual(sched.plan_step(0).admitted_ids, ["high"])
        # Aging bounds starvation vs *newly arriving* high-priority work:
        # low has waited 3s (effective priority 3) when high2 arrives at t=3s.
        sched2 = ContinuousBatchingScheduler(
            SchedulerConfig(max_batch_size=1, max_tokens_per_step=1000, aging_boost_per_second=1.0)
        )
        sched2.submit(Request("low", 10, 5, arrival_ms=0, priority=0))
        sched2.submit(Request("high2", 10, 5, arrival_ms=3000, priority=2))
        self.assertEqual(sched2.plan_step(3000).admitted_ids, ["low"])

    def test_preemption_resets_progress(self):
        sched = ContinuousBatchingScheduler(SchedulerConfig(max_batch_size=2, max_tokens_per_step=1000))
        req = Request("a", prompt_tokens=10, max_output_tokens=50)
        sched.submit(req)
        plan = sched.plan_step(0)
        sched.apply_step(plan, 0, 10.0)
        sched.preempt("a")
        self.assertEqual(req.preemptions, 1)
        self.assertEqual(req.generated_tokens, 0)
        self.assertEqual(sched.waiting_count, 1)

    def test_duplicate_submit_rejected(self):
        sched = ContinuousBatchingScheduler()
        sched.submit(Request("a", 10, 5))
        with self.assertRaises(ValueError):
            sched.submit(Request("a", 10, 5))


class TestAdmission(unittest.TestCase):
    def test_rate_limit_and_retry_hint(self):
        ctl = AdmissionController(max_concurrent=100, rate_per_second=10, burst=2)
        self.assertTrue(ctl.try_admit(Request("a", 10, 5), 0).admitted)
        self.assertTrue(ctl.try_admit(Request("b", 10, 5), 0).admitted)
        denied = ctl.try_admit(Request("c", 10, 5), 0)
        self.assertFalse(denied.admitted)
        self.assertIsNotNone(denied.retry_after_ms)
        self.assertTrue(ctl.try_admit(Request("c", 10, 5), 200).admitted)

    def test_per_tenant_cap(self):
        ctl = AdmissionController(max_concurrent=100, rate_per_second=1000, burst=1000,
                                  per_tenant_concurrent=1)
        self.assertTrue(ctl.try_admit(Request("a", 10, 5, tenant="x"), 0).admitted)
        self.assertFalse(ctl.try_admit(Request("b", 10, 5, tenant="x"), 0).admitted)
        self.assertTrue(ctl.try_admit(Request("c", 10, 5, tenant="y"), 0).admitted)
        ctl.release("a")
        self.assertTrue(ctl.try_admit(Request("b", 10, 5, tenant="x"), 0).admitted)


class TestQuantization(unittest.TestCase):
    def test_kv_bytes_formula(self):
        model = MODELS["8B-GQA"]
        # 2 * 32 layers * 8 kv heads * 128 dim * 2 bytes
        self.assertEqual(kv_bytes_per_token(model, SCHEMES["FP16"]), 2 * 32 * 8 * 128 * 2)
        self.assertEqual(kv_bytes_per_token(model, SCHEMES["INT8-KV8"]),
                         kv_bytes_per_token(model, SCHEMES["FP16"]) // 2)

    def test_int4_weights_smaller_and_more_concurrency(self):
        plans = {p.scheme: p for p in compare("8B-GQA", 24)}
        fp16 = plans["FP16"]
        int4 = plans["INT4 weights (g128) / INT8 KV"]
        self.assertLess(int4.weights_gib, fp16.weights_gib / 3)
        self.assertGreater(int4.max_concurrent(4096), fp16.max_concurrent(4096))

    def test_does_not_fit(self):
        p = plan(MODELS["70B-GQA"], SCHEMES["FP16"], gpu_memory_gib=24)
        self.assertFalse(p.fits)
        self.assertEqual(p.max_kv_tokens, 0)

    def test_recommend_respects_constraints(self):
        rec = recommend("8B-GQA", 24, context_tokens=4096, min_concurrent=16,
                        max_quality_loss_pp=0.5)
        self.assertIsNotNone(rec)
        self.assertLessEqual(abs(rec.quality_delta_pp), 0.5)
        self.assertIsNone(recommend("70B-GQA", 8, 4096, min_concurrent=64))


class TestSpeculative(unittest.TestCase):
    def test_expected_tokens_closed_form(self):
        self.assertAlmostEqual(expected_tokens_per_step(0.0, 4), 1.0)
        self.assertAlmostEqual(expected_tokens_per_step(1.0, 4), 5.0)
        self.assertAlmostEqual(expected_tokens_per_step(0.5, 1), 1.5)

    def test_distribution_sums_to_one_and_mean_matches(self):
        for alpha, gamma in [(0.3, 3), (0.8, 5), (1.0, 4), (0.0, 2)]:
            dist = acceptance_distribution(alpha, gamma)
            self.assertAlmostEqual(sum(dist), 1.0, places=9)
            mean = sum((k + 1) * p for k, p in enumerate(dist))
            self.assertAlmostEqual(mean, expected_tokens_per_step(alpha, gamma), places=9)

    def test_simulation_matches_theory(self):
        result = simulate(0.7, 4, steps=40000, seed=1)
        self.assertAlmostEqual(result.mean_tokens_per_step, result.theoretical_mean, delta=0.05)

    def test_optimal_gamma_and_breakeven(self):
        gamma, best = optimal_gamma(0.9, draft_cost_ratio=0.05)
        self.assertGreater(gamma, 0)
        self.assertGreater(best, 1.0)
        self.assertEqual(optimal_gamma(0.1, draft_cost_ratio=0.9)[0], 0)
        alpha = breakeven_alpha(4, 0.1)
        self.assertIsNotNone(alpha)
        self.assertGreater(speedup(alpha + 0.01, 4, 0.1), 1.0)


class TestSimulator(unittest.TestCase):
    def test_end_to_end_completes_all(self):
        report = InferenceSimulator(EngineConfig(max_batch_size=8),
                                    shared_prefix_tokens=256).run(synthetic_workload(n=24, seed=5))
        self.assertEqual(report.completed, 24)
        self.assertGreater(report.throughput_tokens_per_s, 0)
        self.assertGreater(report.kv_hit_ratio, 0)
        self.assertIsNotNone(report.ttft_p95_ms)

    def test_larger_batch_improves_throughput(self):
        small = InferenceSimulator(EngineConfig(max_batch_size=2)).run(synthetic_workload(n=32, seed=5))
        large = InferenceSimulator(EngineConfig(max_batch_size=32)).run(synthetic_workload(n=32, seed=5))
        self.assertGreater(large.throughput_tokens_per_s, small.throughput_tokens_per_s)

    def test_admission_rejections_counted(self):
        ctl = AdmissionController(max_concurrent=2, rate_per_second=1, burst=2,
                                  per_tenant_concurrent=2)
        report = InferenceSimulator(EngineConfig(), admission=ctl).run(
            synthetic_workload(n=10, seed=5, arrival_rate_per_s=1000)
        )
        self.assertGreater(report.rejected, 0)
        self.assertEqual(report.completed + report.rejected, 10)

    def test_tiny_kv_cache_still_terminates(self):
        report = InferenceSimulator(
            EngineConfig(max_batch_size=4, kv_blocks=64, block_size=16)
        ).run(synthetic_workload(n=8, seed=5, prompt_range=(128, 256), output_range=(8, 32)))
        self.assertEqual(report.completed + report.rejected, 8)


if __name__ == "__main__":
    unittest.main()
