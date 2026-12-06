"""Pillar B: Infinite Monkey Benchmark (structure-guided reconstruction vs baselines)."""

from .corpus import CORPUS, CORPUS_BY_ID, get_corpus_item
from .pool import build_word_pool, strip_pool_secrets
from .metrics import compute_text_metrics
from .reconstructor import CONDITIONS, reconstruct_from_pool, run_pillar_b_density_sweep, verify_forgetting_probes

__all__ = [
    "CORPUS",
    "CORPUS_BY_ID",
    "get_corpus_item",
    "build_word_pool",
    "strip_pool_secrets",
    "compute_text_metrics",
    "CONDITIONS",
    "reconstruct_from_pool",
    "run_pillar_b_density_sweep",
    "verify_forgetting_probes",
]
