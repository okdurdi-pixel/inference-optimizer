"""Batchline: LLM inference optimization simulator (not a GPU kernel)."""
from .kvcache import CacheExhausted, KVCacheManager
from .quantization import MODELS, SCHEMES, compare, plan, recommend
from .scheduler import AdmissionController, ContinuousBatchingScheduler, Request
from .simulator import EngineConfig, InferenceSimulator, synthetic_workload
from .speculative import expected_tokens_per_step, optimal_gamma, simulate, speedup

__all__ = [
    "AdmissionController", "CacheExhausted", "ContinuousBatchingScheduler",
    "EngineConfig", "InferenceSimulator", "KVCacheManager", "MODELS",
    "Request", "SCHEMES", "compare", "expected_tokens_per_step",
    "optimal_gamma", "plan", "recommend", "simulate", "speedup",
    "synthetic_workload",
]
__version__ = "0.1.0"
