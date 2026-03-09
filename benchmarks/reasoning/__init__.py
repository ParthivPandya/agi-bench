"""AGI-Bench reasoning benchmarks."""
from .causal import run_all_causal_tests
from .counterfactual import run_all_counterfactual_tests
from .multihop import run_all_multihop_tests
from .consistency import run_all_consistency_tests

__all__ = [
    "run_all_causal_tests",
    "run_all_counterfactual_tests",
    "run_all_multihop_tests",
    "run_all_consistency_tests",
]
