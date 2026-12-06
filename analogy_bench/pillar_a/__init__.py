"""Pillar A: Independent Graph Core Benchmark (non-circular synthetic typed graphs)."""

from .generator import generate_problem, strip_ground_truth
from .verifier import verify_solution
from .solvers import SOLVERS, run_solver
from .runner import run_pillar_a_suite
from .adversarial import run_adversarial_curriculum

__all__ = [
    "generate_problem",
    "strip_ground_truth",
    "verify_solution",
    "SOLVERS",
    "run_solver",
    "run_pillar_a_suite",
    "run_adversarial_curriculum",
]
