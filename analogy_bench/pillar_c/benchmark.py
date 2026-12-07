"""Pillar C Benchmark: Stateful Contradiction, Read/Write Split, Safe Undo, and Multi-Turn Persistence."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..memory.compiler import compile_memory_graph, resolve_doctor_question
from ..memory.frontier import MemFSMFrontierStore
from ..memory.pipeline import stateful_prune
from .dataset import PILLAR_C_C1_QUERIES, PILLAR_C_C3_QUERIES, build_public_memory_graph


def _naive_vector_top_k(query: str, corpus: list[dict[str, Any]], k: int = 3) -> list[dict[str, Any]]:
    texts = [query] + [f"{c.get('title', '')} {c.get('content', '')}" for c in corpus]
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
    X = normalize(vec.fit_transform(texts)).toarray()
    sims = X[1:] @ X[0]
    order = np.argsort(-sims)[:k]
    return [corpus[i] for i in order]


def _effective_state_map(store: MemFSMFrontierStore) -> dict[str, tuple[str, bool, bool]]:
    """Return {key: (aspect, dormant, is_valid_now)} for every key in the store."""
    return {
        key: (
            str(entry.get("aspect", "WIP")),
            bool(entry.get("dormant", False)),
            entry.get("invalid_at") is None and not bool(entry.get("revoked", False)),
        )
        for key, entry in store.latest_by_key().items()
    }


def run_pillar_c_suite() -> dict[str, Any]:
    """Run C1 (Mixed Update+Query), C2 (Key-Level Compiler+Undo), C3 (Doc-Type Prior), and C4 (Multi-Turn)."""
    conditions = ["naive_vector_rag", "no_frontier_uot", "unsplit_critic", "stateful_4stage_uot"]
    c1_rows: list[dict[str, Any]] = []
    n_no_update = sum(1 for q in PILLAR_C_C1_QUERIES if q.get("expect_updates", -1) == 0)

    for cond in conditions:
        empty_cnt = 0
        stale_leaks = 0
        hit_cnt = 0
        recall_sum = 0.0
        false_upd = 0
        savings: list[float] = []
        missed_cases: list[dict[str, Any]] = []

        for q in PILLAR_C_C1_QUERIES:
            store, nodes, edges, _ = build_public_memory_graph()
            res: dict[str, Any] = {}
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
            top3 = kept_keys[:3]
            if not kept_keys:
                empty_cnt += 1
            if any(sk in kept_keys for sk in q["stale_keys"]):
                stale_leaks += 1
            gold = list(q["gold_keys"])
            if any(gk in top3 for gk in gold):
                hit_cnt += 1
            else:
                missed_cases.append({
                    "utterance": q["utterance"],
                    "gold_keys": gold,
                    "kept_top3": top3,
                })
            if gold:
                recall_sum += sum(1 for gk in gold if gk in top3) / len(gold)
            if cond == "stateful_4stage_uot" and q.get("expect_updates", -1) == 0 and len(res.get("parsed", {}).get("updates", [])) > 0:
                false_upd += 1
            savings.append(saved)

        n_q = len(PILLAR_C_C1_QUERIES)
        c1_rows.append({
            "condition": cond,
            "baseline_method": "char TF-IDF (2-4gram) top-3" if cond == "naive_vector_rag" else cond,
            "n_queries": n_q,
            "empty_rate": round(empty_cnt / n_q, 4),
            "stale_leak_rate": round(stale_leaks / n_q, 4),
            "stale_leak_count": f"{stale_leaks}/{n_q}",
            "hit_at_3": round(hit_cnt / n_q, 4),
            "hit_at_3_count": f"{hit_cnt}/{n_q}",
            "recall_at_3": round(recall_sum / n_q, 4),
            "gold_recall_at_3": round(hit_cnt / n_q, 4),
            "false_update_rate": round(false_upd / n_q, 4) if cond == "stateful_4stage_uot" else None,
            "false_update_on_no_update": round(false_upd / max(1, n_no_update), 4) if cond == "stateful_4stage_uot" else None,
            "false_update_count": f"{false_upd}/{n_no_update}" if cond == "stateful_4stage_uot" else None,
            "avg_tokens_saved_pct": round(sum(savings) / n_q, 1),
            "missed_cases": missed_cases,
        })

    # C2: Key-by-Key Compiler Contradiction Detection + Structural Guard + Exact Cascade Undo
    store, _, edges, sys_meta = build_public_memory_graph()
    comp = compile_memory_graph(store, graph_edges=edges, system_meta=sys_meta)
    detected_rules = sorted({d["rule"] for d in comp["diagnostics"]})
    before_map = _effective_state_map(store)

    op_ids: list[str] = []
    expected_target_keys: set[str] = set()
    for q in comp["questions"][:2]:
        expected_target_keys.update(q.get("keys") or [])
        res = resolve_doctor_question(store, q, "confirm_done")
        if res.get("operation"):
            op_ids.append(res["operation"]["op_id"])

    after_apply_map = _effective_state_map(store)
    non_empty_ops = len(op_ids) > 0
    changed_keys = {k for k in before_map if after_apply_map.get(k) != before_map[k]}
    targets_changed = len(expected_target_keys) > 0 and expected_target_keys.issubset(changed_keys)
    collateral_keys = sorted(k for k in changed_keys if k not in expected_target_keys)
    non_target_total = max(1, len(before_map) - len(expected_target_keys))
    collateral_damage = round(len(collateral_keys) / non_target_total, 4)

    for oid in reversed(op_ids):
        store.revoke_op(oid)
    after_undo_map = _effective_state_map(store)
    exact_key_rollback = (after_undo_map == before_map) and non_empty_ops and targets_changed

    c2_summary = {
        "detected_rules": detected_rules,
        "diagnostics_count": len(comp["diagnostics"]),
        "questions_count": len(comp["questions"]),
        "op_count": len(op_ids),
        "changed_keys_count": len(changed_keys),
        "targets_changed": targets_changed,
        "collateral_keys": collateral_keys,
        "collateral_damage_rate": collateral_damage,
        "exact_key_rollback": exact_key_rollback,
        "cascade_rollback_recovery": 1.0 if exact_key_rollback else 0.0,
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

    # C4: Same-Store Multi-Turn Persistence (Update -> Query -> Undo -> Re-Query)
    p_store, p_nodes, p_edges, _ = build_public_memory_graph()
    target_query = "What active Borealis thermal fluid or AudioPipeline projects are still WIP?"
    t1 = stateful_prune("Project Borealis is finished.", p_nodes, frontier=p_store, edges=p_edges, enable_split=True, enable_frontier=True)
    c4_op_id = t1["applied_ops"][-1]["op_id"] if t1.get("applied_ops") else ""
    t2 = stateful_prune(target_query, p_nodes, frontier=p_store, edges=p_edges, enable_split=True, enable_frontier=True)
    t2_keys = [x["key"] for x in t2["kept"]]
    turn2_excluded_borealis = "borealis_sim" not in t2_keys
    turn2_kept_audio = "audio_graph_main" in t2_keys

    if c4_op_id:
        p_store.revoke_op(c4_op_id)
    t4 = stateful_prune(target_query, p_nodes, frontier=p_store, edges=p_edges, enable_split=True, enable_frontier=True)
    t4_keys = [x["key"] for x in t4["kept"]]
    turn4_restored_borealis = "borealis_sim" in t4_keys
    turn4_kept_audio = "audio_graph_main" in t4_keys

    c4_summary = {
        "passed": bool(c4_op_id and turn2_excluded_borealis and turn2_kept_audio and turn4_restored_borealis and turn4_kept_audio),
        "op_id": c4_op_id,
        "turn2_excluded_borealis": turn2_excluded_borealis,
        "turn2_kept_audio": turn2_kept_audio,
        "turn4_restored_borealis": turn4_restored_borealis,
        "turn4_kept_audio": turn4_kept_audio,
    }

    return {
        "c1_mixed_utterance": c1_rows,
        "c2_compiler_undo": c2_summary,
        "c3_doc_type_prior": c3_rows,
        "c4_multiturn_persistence": c4_summary,
    }
