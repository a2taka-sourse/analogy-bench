"""SLAY HACKS 2026: Analogy Engine v3.0 — Stateful Memory Compiler, KL-UOT Pruner & 3-Pillar Benchmark."""

from .math_core import (
    bipartite_mechanism_similarity,
    cross_domain_analogy_score,
    personalized_pagerank,
    unbalanced_sinkhorn_kl,
)
from .memory import (
    STATEFUL_PRESETS,
    MemFSMFrontierStore,
    compile_memory_graph,
    parse_utterance,
    resolve_doctor_question,
    stateful_prune,
)
from .pillar_a import run_adversarial_curriculum
from .pillar_c import run_pillar_c_suite
from .pruner import (
    PLAYGROUND_PRESETS,
    evaluate_contamination,
    match_structural_analogy,
    prune_rag_context,
)
from .report_and_run import (
    adaptive_shortest_path_router,
    benchmark_adaptive_router,
    benchmark_rr_vs_dijkstra,
    dijkstra_apsp_baseline,
    report_and_run_apsp,
)
from .transfer_gate import check_precedent_transfer, run_transfer_gate_benchmark
from .vault_lint import PersistentVaultManager, explain_vault_query, lint_markdown_dir

__version__ = "3.0.0"

__all__ = [
    "__version__",
    "PLAYGROUND_PRESETS",
    "STATEFUL_PRESETS",
    "MemFSMFrontierStore",
    "parse_utterance",
    "compile_memory_graph",
    "resolve_doctor_question",
    "stateful_prune",
    "prune_rag_context",
    "match_structural_analogy",
    "evaluate_contamination",
    "unbalanced_sinkhorn_kl",
    "bipartite_mechanism_similarity",
    "cross_domain_analogy_score",
    "personalized_pagerank",
    "report_and_run_apsp",
    "dijkstra_apsp_baseline",
    "benchmark_rr_vs_dijkstra",
    "adaptive_shortest_path_router",
    "benchmark_adaptive_router",
    "run_adversarial_curriculum",
    "run_pillar_c_suite",
    "lint_markdown_dir",
    "PersistentVaultManager",
    "explain_vault_query",
    "check_precedent_transfer",
    "run_transfer_gate_benchmark",
]
