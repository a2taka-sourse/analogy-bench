"""3-line OSS API for KL-UOT RAG context pruning, cross-domain analogy matching, and contamination auditing."""

from __future__ import annotations

import re
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .math_core import (
    bipartite_mechanism_similarity,
    cross_domain_analogy_score,
    unbalanced_sinkhorn_kl,
)
from .pillar_b.corpus import get_corpus_item
from .pillar_b.metrics import compute_text_metrics
from .pillar_b.pool import build_word_pool, strip_pool_secrets
from .pillar_b.reconstructor import reconstruct_from_pool

MECHANISM_GROUPS: list[set[str]] = [
    {"feedback", "loop", "regulate", "control", "damp", "damping", "stabilize", "counterweight", "oscillation"},
    {"buffer", "queue", "bucket", "reservoir", "sluice", "cache", "throttle", "backpressure", "rate", "capacity"},
    {"threshold", "trigger", "gate", "latch", "circuit", "breaker", "limit", "cutoff", "overflow", "surge"},
    {"route", "routing", "split", "merge", "divert", "bypass", "reroute", "multipath", "pipeline", "stage"},
    {"failure", "cascade", "drop", "reject", "prune", "isolate", "fault", "recovery", "preheat", "reuse"},
    {"measure", "probe", "signal", "sensor", "blind", "holdout", "baseline", "variance", "memorization", "unseen"},
    {"lifecycle", "filter", "delta", "mechanism", "tension", "inverse", "intermediate", "representation", "hard", "stratified", "preference", "outlet", "parasite", "seed"},
]


def _mechanism_vector(text: str) -> np.ndarray:
    toks = set(re.findall(r"[a-z0-9_]+", text.lower()))
    vec = np.zeros(len(MECHANISM_GROUPS), dtype=np.float64)
    for idx, grp in enumerate(MECHANISM_GROUPS):
        hits = len(toks & grp)
        vec[idx] = float(hits)
    return vec


def _split_query_facets(query: str) -> list[str]:
    parts = [p.strip() for p in re.split(r"[?,.;:]+|\band\b|\bvia\b|\bunder\b", query) if len(p.strip()) >= 4]
    if not parts:
        return [query.strip() or "query"]
    if len(parts) == 1:
        words = query.split()
        if len(words) >= 6:
            mid = len(words) // 2
            return [" ".join(words[:mid]), " ".join(words[mid:])]
    return parts[:6]


def prune_rag_context(
    query: str,
    chunks: list[str],
    rho: float = 0.18,
    eps: float = 0.06,
    min_retention: float = 0.24,
    structural_weight: float = 0.55,
) -> dict[str, Any]:
    """Prune noisy or false-analogy RAG chunks via KL-Relaxed Unbalanced Optimal Transport."""
    if not chunks:
        return {
            "query": query,
            "rho": rho,
            "eps": eps,
            "min_retention": min_retention,
            "tokens_before": 0,
            "tokens_after": 0,
            "tokens_saved_pct": 0.0,
            "dual_confidence": 0.0,
            "kept_chunks": [],
            "pruned_chunks": [],
            "items": [],
            "transport_plan": [],
        }

    facets = _split_query_facets(query)
    nf = len(facets)
    all_texts = facets + list(chunks)
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), stop_words="english")
    try:
        Xw = vec_w.fit_transform(all_texts)
        sim_w = (Xw[:nf] @ Xw[nf:].T).toarray()
    except ValueError:
        sim_w = np.zeros((nf, len(chunks)), dtype=np.float64)

    vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
    Xc = vec_c.fit_transform(all_texts)
    sim_c = (Xc[:nf] @ Xc[nf:].T).toarray()
    surf_sim = np.clip(0.55 * sim_w + 0.45 * sim_c, 0.0, 1.0)

    q_mech = np.vstack([_mechanism_vector(f) for f in facets])
    c_mech = np.vstack([_mechanism_vector(c) for c in chunks])
    mech_sim = bipartite_mechanism_similarity(q_mech, c_mech)

    # Combine structural mechanism alignment with lexical/subword similarity
    combined_sim = np.clip((1.0 - structural_weight) * surf_sim + structural_weight * mech_sim, 0.0, 1.0)
    cost_mat = np.clip(1.0 - combined_sim, 0.0, 1.0)

    # Transpose so rows = chunks, cols = query facets -> retentions[i] is chunk i's OT retention
    P_chunk_facet, retentions, _, info = unbalanced_sinkhorn_kl(
        cost_mat.T,
        eps=float(eps),
        rho_a=float(rho),
        rho_b=max(0.25, float(rho) * 1.35),
    )

    items = []
    kept_chunks = []
    pruned_chunks = []
    tokens_before = 0
    tokens_after = 0

    flags = [float(retentions[i]) >= float(min_retention) for i in range(len(chunks))]
    if not any(flags) and len(retentions) > 0 and float(np.max(retentions)) > 0.05:
        rel_thr = max(0.08, 0.55 * float(np.max(retentions)))
        flags = [float(retentions[i]) >= rel_thr for i in range(len(chunks))]

    for i, ch in enumerate(chunks):
        tok_len = max(1, len(ch.split()))
        tokens_before += tok_len
        ret = float(retentions[i])
        kept = flags[i]
        if kept:
            kept_chunks.append(ch)
            tokens_after += tok_len
        else:
            pruned_chunks.append(ch)
        items.append({
            "index": i,
            "text": ch,
            "tokens": tok_len,
            "ot_retention": round(ret, 4),
            "mech_sim": round(float(np.max(mech_sim[:, i])), 4),
            "surface_sim": round(float(np.max(surf_sim[:, i])), 4),
            "kept": kept,
        })

    saved_pct = round(100.0 * (tokens_before - tokens_after) / max(1, tokens_before), 1)
    return {
        "query": query,
        "facets": facets,
        "rho": round(float(rho), 4),
        "eps": round(float(eps), 4),
        "min_retention": round(float(min_retention), 4),
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved_pct": saved_pct,
        "dual_confidence": info["dual_confidence"],
        "kept_chunks": kept_chunks,
        "pruned_chunks": pruned_chunks,
        "items": items,
        "cost_matrix": np.round(cost_mat.T, 4).tolist(),
        "transport_plan": np.round(P_chunk_facet, 4).tolist(),
    }


def match_structural_analogy(
    source_text: str,
    candidates: list[dict[str, Any]],
    rho: float = 0.18,
    eps: float = 0.06,
    min_retention: float = 0.42,
) -> dict[str, Any]:
    """Rank cross-domain structural analogies while pruning surface-similar decoys."""
    if not candidates:
        return {"source_text": source_text, "results": [], "kept_ids": [], "pruned_ids": []}

    cand_texts = [f"{c.get('title', '')} {c.get('text', '')} {' '.join(c.get('mechanisms', []))}" for c in candidates]
    vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), stop_words="english")
    try:
        X = vec.fit_transform([source_text] + cand_texts).toarray()
        w_surf = np.clip((X[0:1] @ X[1:].T)[0], 0.0, 1.0)
    except ValueError:
        w_surf = np.zeros(len(candidates), dtype=np.float64)

    s_mech = _mechanism_vector(source_text)[None, :]
    c_mech = np.vstack([_mechanism_vector(t) for t in cand_texts])
    w_mech = bipartite_mechanism_similarity(s_mech, c_mech)[0]
    analogy_scores = cross_domain_analogy_score(w_mech, w_surf)

    cost_mat = np.clip(1.0 - w_mech[:, None], 0.0, 1.0)
    _, retentions, _, info = unbalanced_sinkhorn_kl(cost_mat, eps=float(eps), rho_a=float(rho), rho_b=max(0.25, float(rho) * 1.35))

    results = []
    kept_ids = []
    pruned_ids = []
    for i, c in enumerate(candidates):
        ret = float(retentions[i])
        kept = ret >= float(min_retention) and float(w_mech[i]) >= 0.35
        cid = c.get("id", f"cand_{i}")
        (kept_ids if kept else pruned_ids).append(cid)
        results.append({
            "id": cid,
            "title": c.get("title", cid),
            "domain": c.get("domain", "unknown"),
            "text": c.get("text", ""),
            "mechanism_sim": round(float(w_mech[i]), 4),
            "surface_sim": round(float(w_surf[i]), 4),
            "analogy_score": round(float(analogy_scores[i]), 4),
            "ot_retention": round(ret, 4),
            "kept": kept,
        })
    results.sort(key=lambda r: (-int(r["kept"]), -r["analogy_score"], -r["ot_retention"]))
    return {
        "source_text": source_text,
        "dual_confidence": info["dual_confidence"],
        "kept_ids": kept_ids,
        "pruned_ids": pruned_ids,
        "results": results,
    }


def evaluate_contamination(
    provider: str = "offline_structural",
    density: float = 0.45,
    coverage: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare Known Literary (memorization confound) vs Unseen Control (0% pretraining)."""
    out: dict[str, Any] = {}
    for tid in ("shakespeare_sonnet18", "unseen_tidal_clock"):
        item = get_corpus_item(tid)
        pkg = build_word_pool(item, density=density, coverage=coverage, noise_mode="semantic_decoy", seed=seed)
        stripped = strip_pool_secrets(pkg)
        rec = reconstruct_from_pool(stripped, condition="analogy_graph", llm_mode=provider, seed=seed)
        m = compute_text_metrics(rec["reconstructed_text"], pkg["original_text"], pkg["pool_tokens"], pkg["gold_tokens"])
        out[tid] = {"memorization_confound": item["memorization_confound"], "metrics": m, "text": rec["reconstructed_text"]}
    gap = round(out["shakespeare_sonnet18"]["metrics"]["f1"] - out["unseen_tidal_clock"]["metrics"]["f1"], 4)
    return {"provider": provider, "density": density, "memorization_f1_gap": gap, "passages": out}


PLAYGROUND_PRESETS: dict[str, dict[str, Any]] = {
    "rag_backpressure": {
        "id": "rag_backpressure",
        "title": "Distributed Backpressure RAG",
        "mode": "prune",
        "query": "How does distributed backpressure prevent cascade failures under burst traffic?",
        "chunks": [
            "Token-bucket queues and circuit-breaker thresholds propagate backpressure upstream, shedding excess burst load before downstream worker pools exhaust memory and trigger cascade failures.",
            "Harbor lock-keepers use a hydraulic counterweight inside a stone tower to sense winter surge pressure against the outer sluice gate and ring a warning bell before overflow.",
            "Our enterprise cloud platform delivers blazing-fast distributed traffic analytics with seamless AI-powered dashboards for modern DevOps teams.",
            "Distributed teams often hold weekly standup meetings to coordinate sprint backlog priorities and review deployment calendars.",
            "When a phase-locked feedback loop detects queue saturation, adaptive rate-limiting buffers incoming requests and routes non-critical jobs to a secondary batch queue.",
        ],
    },
    "rd_thermal_pipeline": {
        "id": "rd_thermal_pipeline",
        "title": "Kiln -> CPU Pipeline R&D",
        "mode": "prune",
        "query": "Staggered heat recovery across three linked clay kilns sharing one chimney via phase-shifted buffer stages",
        "chunks": [
            "A 5-stage CPU instruction pipeline overlaps fetch, decode, execute, and writeback across clock phases so idle functional units pre-warm the next instruction without stalling the shared bus.",
            "Regenerative braking buffers kinetic energy during deceleration into a capacitor bank and feeds it back to accelerate the next phase, reducing peak thermal load.",
            "Traditional stoneware pottery glazes require lead-free silica mixtures fired at cone 10 for glossy ceramic tableware finishes.",
            "Artisan clay kilns in rural studios are often built from red brick and mortar with arched doorways for loading ceramic bowls.",
            "Staggered batch scheduling vents exhaust from an active chamber to preheat the adjacent stage while the first cools behind a sealed damper.",
        ],
    },
    "physarum_routing": {
        "id": "physarum_routing",
        "title": "Physarum -> BGP Routing",
        "mode": "prune",
        "query": "Fault-tolerant decentralized transport network adapting link capacity after node failure via feedback",
        "chunks": [
            "Physarum polycephalum slime mold reinforces high-flow tubes and prunes zero-flow veins via local pressure feedback, converging on fault-tolerant Steiner networks without a central controller.",
            "BGP multipath routing with BFD failure detection reroutes traffic around severed fiber links within milliseconds by updating local forwarding tables.",
            "Culinary portobello mushrooms grow best on composted substrate kept at high humidity in dark indoor cellars.",
            "The history of transcontinental telegraph cables began in the 1850s with gutta-percha insulated copper wires laid across the Atlantic.",
            "Adaptive feedback control loops continuously measure link latency and shift flow mass away from congested bottlenecks.",
        ],
    },
    "rag_contamination_audit": {
        "id": "rag_contamination_audit",
        "title": "Contamination Audit Eval",
        "mode": "prune",
        "query": "Why do standard benchmarks fail to separate pretraining memorization from structural reasoning?",
        "chunks": [
            "Known literary benchmarks like Shakespeare Sonnet 18 suffer from pretraining memorization, yielding F1=1.00 across all baselines unless paired with unseen synthetic controls and blind holdouts.",
            "Task Vector Negation subtracts target-text fine-tuning weights to measure how much external structure recovery remains when internal memorization is suppressed.",
            "Our next-generation AI benchmark leaderboard celebrates state-of-the-art scores across popular public datasets every quarter.",
            "William Shakespeare wrote 154 sonnets in Elizabethan London, many exploring themes of time, beauty, and mortality.",
            "Non-circular evaluation strips ground-truth labels and tests transfer on held-out relation vocabularies under strict step budgets.",
        ],
    },
    "seed_anti_parasite_gate": {
        "id": "seed_anti_parasite_gate",
        "title": "3-Layer Anti-Parasite Gate",
        "mode": "prune",
        "query": "Extract unconsumed engineering seeds with concrete mechanism, unresolved tension, and structural delta over source material",
        "chunks": [
            "Hard-gate lifecycle filter drops completed projects, university class notes, and passive web bookmarks before KL-UOT routing.",
            "Anti-parasite structural delta requires adding a concrete mechanism, inverse-problem twist, or intermediate representation rather than rephrasing the source.",
            "Trending viral AI slop compilation celebrating effortless one-click prompt generation without human craft.",
            "General shopping comparison table for consumer electronics accessories during seasonal sales.",
            "5-fold stratified CV preference model combined with KL-UOT outlet routing separates real dev breakthroughs from noise.",
        ],
    },
}
