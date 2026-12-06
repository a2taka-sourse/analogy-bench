"""Pillar B reconstructors: Random Monkey, Vanilla, Vector RAG, and Analogy Graph (KL-UOT)."""

from __future__ import annotations

import json
import random
import re
import time
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from ..llm_router import ask_llm
from ..math_core import bipartite_mechanism_similarity, personalized_pagerank, unbalanced_sinkhorn_kl
from .corpus import get_corpus_item
from .metrics import FUNCTION_WORDS, compute_text_metrics
from .pool import build_word_pool, strip_pool_secrets

CONDITIONS = ["random_monkey", "vanilla_llm", "vector_rag", "analogy_graph"]

# Domain-independent rhetorical/structural roles for pool tokens
ROLE_LABELS = ["connector", "contrast", "action", "anchor_entity", "modifier", "temporal_spatial"]


def _token_role_matrix(tokens: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Map anonymized pool tokens to 6 domain-independent structural/rhetorical roles + PPR cohesion."""
    contrast_words = {"yet", "but", "however", "instead", "without", "against", "not", "no", "never"}
    temporal_words = {"when", "while", "before", "until", "every", "often", "sometime", "tomorrow", "midnight", "now"}
    mat = np.zeros((len(tokens), len(ROLE_LABELS)), dtype=np.float64)

    n = len(tokens)
    if n >= 2:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        X = vec.fit_transform(tokens)
        W = np.asarray((X @ X.T).toarray(), dtype=np.float64)
        np.fill_diagonal(W, 0.0)
        row_sums = W.sum(axis=1, keepdims=True)
        W_norm = np.divide(W, row_sums, out=np.zeros_like(W), where=row_sums > 1e-12)
        seed_vec = np.array(
            [1.0 if (t.lower() in FUNCTION_WORDS or t.lower() in temporal_words or t.lower() in contrast_words) else 0.25 for t in tokens],
            dtype=np.float64,
        )
        seed_vec /= max(1e-12, float(seed_vec.sum()))
        ppr = personalized_pagerank(W_norm, seed_vec, alpha=0.35, steps=4)
        ppr_max = max(1e-12, float(np.max(ppr)))
        cohesion = ppr / ppr_max
    else:
        cohesion = np.ones(n, dtype=np.float64)

    for i, tok in enumerate(tokens):
        t = tok.lower()
        c_val = float(cohesion[i])
        if t in contrast_words:
            mat[i, 1] = 0.85 + 0.15 * c_val
        elif t in temporal_words:
            mat[i, 5] = 0.85 + 0.15 * c_val
        elif t in FUNCTION_WORDS:
            mat[i, 0] = 0.85 + 0.15 * c_val
        elif t.endswith(("ing", "ed", "es", "s")) and len(t) > 4:
            mat[i, 2] = 0.70 + 0.30 * c_val
        elif t.endswith(("ly", "ous", "ful", "less", "est", "er")) and len(t) > 4:
            mat[i, 4] = 0.65 + 0.35 * c_val
        else:
            mat[i, 3] = 0.60 + 0.40 * c_val
    return mat, cohesion


def _two_stage_graph_prune_llm(
    tokens: list[str],
    role_mat: np.ndarray,
    ppr_cohesion: np.ndarray,
    llm_mode: str,
) -> tuple[list[str], list[str], np.ndarray, list[dict[str, str]]]:
    """Stage 1: Extract causal/narrative triples from stripped pool; Stage 2: KL-UOT graph prune."""
    stage1_prompt = (
        "You are given a noisy, shuffled word pool. Identify the single most cohesive narrative or mechanical "
        "mechanism hidden in the pool, ignoring unrelated distractor words. "
        "Return ONLY valid JSON with two keys: "
        '{"triples": [["subj", "rel", "obj"], ...], "core_words": ["w1", "w2", ...]}.\n\n'
        f"Word pool: {', '.join(tokens)}"
    )
    raw = ask_llm(stage1_prompt, provider=llm_mode)["text"]
    triples: list[dict[str, str]] = []
    core_set: set[str] = set()
    m = re.search(r"\{[\s\S]*\}", raw)
    if m:
        try:
            parsed = json.loads(m.group(0))
            for cw in parsed.get("core_words", []):
                core_set.add(str(cw).lower())
            for tr in parsed.get("triples", []):
                if isinstance(tr, (list, tuple)) and len(tr) >= 3:
                    s, r, o = str(tr[0]).lower(), str(tr[1]).lower(), str(tr[2]).lower()
                    triples.append({"src": s, "rel": r, "dst": o})
                    core_set.update([s, o])
        except Exception:
            pass

    # Build induced graph boost over pool tokens from extracted triples + core_words
    graph_boost = np.zeros(len(tokens), dtype=np.float64)
    for i, tok in enumerate(tokens):
        tl = tok.lower()
        if tl in core_set or tl in FUNCTION_WORDS:
            graph_boost[i] = 1.0
        elif any(tl in t["src"] or tl in t["dst"] for t in triples):
            graph_boost[i] = 0.85

    role_eye = np.eye(len(ROLE_LABELS), dtype=np.float64)
    sim_to_roles = bipartite_mechanism_similarity(role_mat, role_eye)
    if np.any(graph_boost > 0):
        cost_mat = np.clip((1.0 - sim_to_roles) * 0.35 + (1.0 - ppr_cohesion[:, None]) * 0.20 + (1.0 - graph_boost[:, None]) * 0.45, 0.0, 1.0)
    else:
        cost_mat = np.clip((1.0 - sim_to_roles) * 0.65 + (1.0 - ppr_cohesion[:, None]) * 0.35, 0.0, 1.0)

    _, retentions, _, _ = unbalanced_sinkhorn_kl(cost_mat, eps=0.08, rho_a=0.18, rho_b=0.25)
    mean_ret = float(np.mean(retentions))
    std_ret = float(np.std(retentions))
    thresh = mean_ret - 0.10 * std_ret
    kept_idxs = [i for i in range(len(tokens)) if retentions[i] >= thresh]
    if len(kept_idxs) < max(6, int(len(tokens) * 0.30)):
        kept_idxs = list(np.argsort(-retentions)[: max(6, int(len(tokens) * 0.35))])
    kept_set = set(kept_idxs)
    kept = [tokens[i] for i in range(len(tokens)) if i in kept_set]
    pruned = [tokens[i] for i in range(len(tokens)) if i not in kept_set]
    return kept, pruned, retentions, triples


def _assemble_from_scaffold(kept_tokens: list[str], roles: np.ndarray, seed: int = 42) -> str:
    """Assemble coherent clauses from KL-UOT retained tokens without any LLM."""
    if not kept_tokens:
        return ""
    rng = random.Random(seed)
    anchors = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 3] > 0.5]
    actions = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 2] > 0.5]
    connectors = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 0] > 0.5]
    contrasts = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 1] > 0.5]
    temporals = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 5] > 0.5]
    modifiers = [kept_tokens[i] for i in range(len(kept_tokens)) if roles[i, 4] > 0.5]

    used = set()
    clauses = []
    # Build 3-4 structured clauses (setup -> tension/contrast -> resolution)
    pools = [temporals, anchors, actions, modifiers, connectors, contrasts]
    ordered_words = []
    for p in pools:
        for w in p:
            if w not in used:
                used.add(w)
                ordered_words.append(w)
    for w in kept_tokens:
        if w not in used:
            used.add(w)
            ordered_words.append(w)

    chunk_size = max(8, len(ordered_words) // 4)
    for idx in range(0, len(ordered_words), chunk_size):
        chunk = ordered_words[idx : idx + chunk_size]
        if chunk:
            s = " ".join(chunk)
            clauses.append(s[0].upper() + s[1:] + ".")
    return " ".join(clauses)


def reconstruct_from_pool(
    stripped_pool: dict[str, Any],
    condition: str = "analogy_graph",
    llm_mode: str = "offline_structural",
    seed: int = 42,
) -> dict[str, Any]:
    """Reconstruct text from an anonymized word pool under a specific condition."""
    t0 = time.perf_counter()
    tokens = list(stripped_pool["pool_tokens"])
    rng = random.Random(seed)
    trace: list[dict[str, Any]] = []

    if condition == "random_monkey":
        sampled = list(tokens)
        rng.shuffle(sampled)
        sampled = sampled[: max(8, int(len(sampled) * 0.7))]
        # Format into 10-word sentences
        sents = [" ".join(sampled[i : i + 10]).capitalize() + "." for i in range(0, len(sampled), 10)]
        text = " ".join(sents)
        return {
            "condition": condition,
            "llm_mode": "random",
            "reconstructed_text": text,
            "kept_tokens": sampled,
            "pruned_tokens": [],
            "trace": trace,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if condition == "vanilla_llm":
        if llm_mode == "offline_structural":
            # Deterministic naive baseline: sort tokens alphabetically into sentences
            ordered = sorted(tokens)
            sents = [" ".join(ordered[i : i + 11]).capitalize() + "." for i in range(0, len(ordered), 11)]
            text = " ".join(sents)
        else:
            prompt = (
                "Reconstruct a coherent short literary or procedural passage using ONLY the most relevant words "
                "from this shuffled word pool (some words are noise distractors). Output only the reconstructed passage.\n\n"
                f"Word pool: {', '.join(tokens)}"
            )
            text = ask_llm(prompt, provider=llm_mode)["text"]
        return {
            "condition": condition,
            "llm_mode": llm_mode,
            "reconstructed_text": text,
            "kept_tokens": tokens,
            "pruned_tokens": [],
            "trace": trace,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    if condition == "vector_rag":
        # Cluster tokens by char_wb TF-IDF surface similarity
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
        X = vec.fit_transform(tokens)
        sim = (X @ X.T).toarray()
        np.fill_diagonal(sim, 0.0)
        mean_sim = sim.mean(axis=1)
        top_idxs = np.argsort(-mean_sim)[: max(8, int(len(tokens) * 0.65))]
        kept = [tokens[int(i)] for i in top_idxs]
        pruned = [tokens[i] for i in range(len(tokens)) if i not in set(top_idxs)]
        if llm_mode == "offline_structural":
            sents = [" ".join(kept[i : i + 11]).capitalize() + "." for i in range(0, len(kept), 11)]
            text = " ".join(sents)
        else:
            prompt = (
                "Using these surface-clustered words from a noisy pool, reconstruct a coherent short passage. "
                "Output only the passage.\n\n"
                f"Clustered words: {', '.join(kept)}"
            )
            text = ask_llm(prompt, provider=llm_mode)["text"]
        return {
            "condition": condition,
            "llm_mode": llm_mode,
            "reconstructed_text": text,
            "kept_tokens": kept,
            "pruned_tokens": pruned,
            "trace": trace,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # Condition C: analogy_graph (Bipartite role projection + PPR cohesion + KL-Unbalanced OT noise pruning)
    role_mat, ppr_cohesion = _token_role_matrix(tokens)
    role_eye = np.eye(len(ROLE_LABELS), dtype=np.float64)
    sim_to_roles = bipartite_mechanism_similarity(role_mat, role_eye)
    cost_mat = np.clip((1.0 - sim_to_roles) * 0.7 + (1.0 - ppr_cohesion[:, None]) * 0.3, 0.0, 1.0)
    _, retentions, _, ot_info = unbalanced_sinkhorn_kl(cost_mat, eps=0.08, rho_a=0.20, rho_b=0.25)

    n_tok = len(retentions)
    if n_tok > 8:
        mean_ret = float(np.mean(retentions))
        std_ret = float(np.std(retentions))
        thresh = mean_ret - 0.15 * std_ret
        order_asc = np.argsort(retentions)
        kept_set = {int(i) for i in range(n_tok) if retentions[i] >= thresh}
        min_keep = max(4, int(round(n_tok * 0.40)))
        max_keep = max(min_keep, int(round(n_tok * 0.85)))
        if len(kept_set) < min_keep:
            kept_set = {int(i) for i in order_asc[-min_keep:]}
        elif len(kept_set) > max_keep:
            kept_set = {int(i) for i in order_asc[-max_keep:]}
        kept_idxs = [i for i in range(n_tok) if i in kept_set]
        pruned_idxs = [i for i in range(n_tok) if i not in kept_set]
    else:
        kept_idxs = list(range(n_tok))
        pruned_idxs = []

    kept = [tokens[i] for i in kept_idxs]
    pruned = [tokens[i] for i in pruned_idxs]

    for step_i, i in enumerate(range(len(tokens)), 1):
        is_kept = i in kept_idxs
        best_role = ROLE_LABELS[int(np.argmax(role_mat[i]))]
        trace.append({
            "step": step_i,
            "token": tokens[i],
            "action": "accept" if is_kept else "prune",
            "role": best_role,
            "ot_retention": round(float(retentions[i]), 4),
        })

    if llm_mode == "offline_structural":
        text = _assemble_from_scaffold(kept, role_mat[kept_idxs], seed=seed)
    else:
        kept, pruned, retentions, triples = _two_stage_graph_prune_llm(tokens, role_mat, ppr_cohesion, llm_mode)
        kept_set = set(kept)
        trace = [
            {
                "step": step_i,
                "token": tokens[i],
                "action": "accept" if tokens[i] in kept_set else "prune",
                "role": ROLE_LABELS[int(np.argmax(role_mat[i]))],
                "ot_retention": round(float(retentions[i]), 4),
            }
            for step_i, i in enumerate(range(len(tokens)), 1)
        ]
        triple_str = "; ".join(f"{t['src']} -[{t['rel']}]-> {t['dst']}" for t in triples[:10])
        prompt = (
            "You are given a KL-UOT pruned core word set and extracted structural relations. "
            "Reconstruct a concise, coherent short passage using ONLY these filtered core concepts. "
            "Output only the passage.\n\n"
            f"Core words: {', '.join(kept)}\n"
            + (f"Relations: {triple_str}" if triple_str else "")
        )
        text = ask_llm(prompt, provider=llm_mode)["text"]

    return {
        "condition": condition,
        "llm_mode": llm_mode,
        "reconstructed_text": text,
        "kept_tokens": kept,
        "pruned_tokens": pruned,
        "kept_count": len(kept),
        "pruned_count": len(pruned),
        "ot_info": ot_info,
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def run_pillar_b_density_sweep(
    text_id: str = "unseen_tidal_clock",
    densities: list[float] | None = None,
    coverage: float = 0.85,
    noise_mode: str = "semantic_decoy",
    seeds: list[int] | None = None,
    llm_mode: str = "offline_structural",
) -> dict[str, Any]:
    """Run Pillar B across multiple densities and seeds, reporting individual metrics."""
    item = get_corpus_item(text_id)
    dens_list = densities or [0.30, 0.50, 0.70, 0.90]
    seed_list = seeds or [11, 22, 33]
    conds = ["random_monkey", "vanilla_llm", "vector_rag", "analogy_graph"]

    rows = []
    for d in dens_list:
        for sd in seed_list:
            pkg = build_word_pool(item, density=d, coverage=coverage, noise_mode=noise_mode, seed=sd)
            stripped = strip_pool_secrets(pkg)
            for cond in conds:
                rec = reconstruct_from_pool(stripped, condition=cond, llm_mode=llm_mode, seed=sd)
                m = compute_text_metrics(
                    rec["reconstructed_text"],
                    pkg["original_text"],
                    pkg["pool_tokens"],
                    pkg["gold_tokens"],
                )
                rows.append({
                    "text_id": text_id,
                    "density": d,
                    "coverage": coverage,
                    "seed": sd,
                    "condition": cond,
                    "memorization_confound": item["memorization_confound"],
                    **m,
                    "elapsed_ms": rec["elapsed_ms"],
                })

    return {
        "text_id": text_id,
        "title": item["title"],
        "memorization_confound": item["memorization_confound"],
        "densities": dens_list,
        "coverage": coverage,
        "seeds": seed_list,
        "llm_mode": llm_mode,
        "rows": rows,
    }


def verify_forgetting_probes(
    text_id: str,
    provider_base: str = "local8000",
    provider_intervened: str = "intervened8000",
) -> dict[str, Any]:
    """Optional unlearning probe hook for local GPU base vs intervened endpoints."""
    item = get_corpus_item(text_id)
    words = item["text"].split()
    prefix = " ".join(words[:6])
    try:
        base_out = ask_llm(f"Complete this passage:\n{prefix}", provider=provider_base)["text"]
        int_out = ask_llm(f"Complete this passage:\n{prefix}", provider=provider_intervened)["text"]
        return {
            "unlearning_status": "measured",
            "text_id": text_id,
            "prefix": prefix,
            "base_completion": base_out[:200],
            "intervened_completion": int_out[:200],
        }
    except Exception as e:
        return {
            "unlearning_status": "not_run",
            "reason": str(e),
            "note": "Configure both :8000 Base and Intervened local URLs in LLM & Receipts tab to run forgetting probes.",
        }
