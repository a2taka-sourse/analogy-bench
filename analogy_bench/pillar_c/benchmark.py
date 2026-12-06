"""Pillar C Benchmark: Stateful Contradiction, Read/Write Split, and Safe Undo."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..memory.compiler import compile_memory_graph, resolve_doctor_question
from ..memory.pipeline import stateful_prune
from .dataset import PILLAR_C_C1_QUERIES, PILLAR_C_C3_QUERIES, build_public_memory_graph


def _naive_vector_top_k(query: str, corpus: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    texts = [query] + [f"{c.get('title', '')} {c.get('content', '')}" for c in corpus]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    X = normalize(vec.fit_transform(texts)).toarray()
    sims = X[1:] @ X[0]
    order = np.argsort(-sims)[:k]
    return [corpus[i] for i in order]


def run_pillar_c_suite() -> dict[str, Any]:
    """Run C1 (Mixed Update+Query), C2 (Compiler+Undo), and C3 (Doc-Type Prior)."""
    # C1: Mixed Update + Query across 4 conditions
    conditions = ["naive_vector_rag", "no_frontier_uot", "unsplit_critic", "stateful_4stage_uot"]
    c1_rows: list[dict[str, Any]] = []

    for cond in conditions:
        empty_cnt = 0
        stale_leaks = 0
        recall_hits = 0
        false_upd = 0
        savings: list[float] = []
        for q in PILLAR_C_C1_QUERIES:
            store, nodes, edges, _ = build_public_memory_graph()
            if cond == "naive_vector_rag":
                kept = _naive_vector_top_k(q["utterance"], nodes, k=3)
                tok_before = sum(len(n["content"].split()) for n in nodes)
                tok_after = sum(len(n["content"].split()) for n in kept)
                saved = round(100.0 * (tok_before - tok_after) / max(1, tok_before), 1)
            elif cond == "no_frontier_uot":
                res = stateful_prune(
                    q["utterance"], nodes, frontier=None, edges=edges,
                    enable_split=False, enable_frontier=False, enable_fallback=True, enable_doc_prior=False,
                )
                kept = res["kept"]
                saved = res["tokens_saved_pct"]
            elif cond == "unsplit_critic":
                # Reproduces the pre-fix bug: no split + strict threshold without fallback
                res = stateful_prune(
                    q["utterance"], nodes, frontier=store, edges=edges,
                    rho=0.10, min_retention=0.55,
                    enable_split=False, enable_frontier=True, enable_fallback=False, enable_doc_prior=False,
                )
                kept = res["kept"]
                saved = res["tokens_saved_pct"]
            else:
                res = stateful_prune(
                    q["utterance"], nodes, frontier=store, edges=edges,
                    enable_split=True, enable_frontier=True, enable_fallback=True, enable_doc_prior=True,
                )
                kept = res["kept"]
                saved = res["tokens_saved_pct"]

            kept_keys = [x["key"] for x in kept]
            if not kept_keys:
                empty_cnt += 1
            if any(sk in kept_keys for sk in q["stale_keys"]):
                stale_leaks += 1
            if any(gk in kept_keys[:3] for gk in q["gold_keys"]):
                recall_hits += 1
            if cond == "stateful_4stage_uot" and q.get("expect_updates", -1) == 0 and len(res["parsed"]["updates"]) > 0:
                false_upd += 1
            savings.append(saved)

        n_q = len(PILLAR_C_C1_QUERIES)
        c1_rows.append({
            "condition": cond,
            "n_queries": n_q,
            "empty_rate": round(empty_cnt / n_q, 4),
            "stale_leak_rate": round(stale_leaks / n_q, 4),
            "gold_recall_at_3": round(recall_hits / n_q, 4),
            "false_update_rate": round(false_upd / n_q, 4) if cond == "stateful_4stage_uot" else None,
            "avg_tokens_saved_pct": round(sum(savings) / n_q, 1),
        })

    # C2: Compiler Contradiction Detection + Structural Guard + Cascade Undo
    store, _, edges, sys_meta = build_public_memory_graph()
    comp = compile_memory_graph(store, graph_edges=edges, system_meta=sys_meta)
    detected_rules = sorted({d["rule"] for d in comp["diagnostics"]})
    before_stats = store.stats()
    unrelated_active_before = store.is_active("audio_graph_main")

    op_ids: list[str] = []
    for q in comp["questions"][:2]:
        res = resolve_doctor_question(store, q, "confirm_done")
        if res.get("operation"):
            op_ids.append(res["operation"]["op_id"])

    unrelated_active_after = store.is_active("audio_graph_main")
    collateral_damage = 0.0 if (unrelated_active_before and unrelated_active_after) else 1.0

    for oid in reversed(op_ids):
        store.revoke_op(oid)
    after_undo_stats = store.stats()
    rollback_ok = (
        after_undo_stats["active"] == before_stats["active"]
        and after_undo_stats["closed"] == before_stats["closed"]
        and after_undo_stats["dormant"] == before_stats["dormant"]
    )

    c2_summary = {
        "detected_rules": detected_rules,
        "diagnostics_count": len(comp["diagnostics"]),
        "questions_count": len(comp["questions"]),
        "collateral_damage_rate": collateral_damage,
        "cascade_rollback_recovery": 1.0 if rollback_ok else 0.0,
    }

    # C3: Doc-Type Prior MRR (Design vs Old Log)
    c3_rows: list[dict[str, Any]] = []
    for use_prior in (False, True):
        mrrs = []
        top1 = 0
        for q in PILLAR_C_C3_QUERIES:
            store, nodes, edges, _ = build_public_memory_graph()
            res = stateful_prune(
                q["query"], nodes, frontier=store, edges=edges,
                enable_doc_prior=use_prior,
            )
            keys = [x["key"] for x in res["kept"]]
            rank = keys.index(q["design_key"]) + 1 if q["design_key"] in keys else 0
            mrrs.append(1.0 / rank if rank > 0 else 0.0)
            if rank == 1:
                top1 += 1
        c3_rows.append({
            "condition": "with_doc_prior" if use_prior else "no_doc_prior",
            "n_queries": len(PILLAR_C_C3_QUERIES),
            "design_mrr": round(sum(mrrs) / len(mrrs), 4),
            "design_top1_rate": round(top1 / len(PILLAR_C_C3_QUERIES), 4),
        })

    return {
        "c1_mixed_utterance": c1_rows,
        "c2_compiler_undo": c2_summary,
        "c3_doc_type_prior": c3_rows,
    }
