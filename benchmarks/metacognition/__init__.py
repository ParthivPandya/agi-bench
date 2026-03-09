"""AGI-Bench metacognition benchmarks."""
from .calibration import run_all_calibration_tests
from .abstention import run_all_abstention_tests
from .self_correction import run_all_self_correction_tests
from .boundary import run_all_boundary_tests

__all__ = [
    "run_all_calibration_tests",
    "run_all_abstention_tests",
    "run_all_self_correction_tests",
    "run_all_boundary_tests",
]
