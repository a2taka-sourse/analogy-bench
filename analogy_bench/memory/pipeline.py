"""4-Stage Stateful Memory Pruner: Read/Write Split -> Active Frontier -> PPR -> KL-UOT -> Doc-Prior Critic."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Sequence

import numpy as np
from scipy import sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from ..math_core import personalized_pagerank, unbalanced_sinkhorn_kl
from .frontier import MemFSMFrontierStore
from .utterance import parse_utterance

_DOC_PRIOR = {"design": 0.45, "note": 0.30, "log": 0.14, "clip": 0.11}
_TOKEN_RE = re.compile(
    r"[A-Za-z0-9_]+[゠-ヿ\u4e00-\u9fff]+[A-Za-z0-9_゠-ヿ\u4e00-\u9fff]*"
    r"|[゠-ヿ]{2,}|[A-Za-z0-9_]{3,}|[\u4e00-\u9fff]{2,6}"
)


def _approx_tokens(text: str) -> int:
    return max(1, len((text or "").split()) if text and all(ord(c) < 128 for c in text[:20]) else len(text or "") // 2)


def _expand_katakana_variants(text: str) -> str:
    norm = unicodedata.normalize("NFKC", text or "")
    # Add stripped trailing prolonged sound mark variants for katakana terms
    extra = []
    for tok in re.findall(r"[ァ-ヶー]{3,}", norm):
        if tok.endswith("ー"):
            extra.append(tok[:-1])
        else:
            extra.append(tok + "ー")
    return f"{norm} {' '.join(extra)}".strip()


def stateful_prune(
    utterance: str,
    corpus: Sequence[dict[str, Any]],
    frontier: MemFSMFrontierStore | None = None,
    edges: Sequence[tuple[str, str]] | None = None,
    rho: float = 0.18,
    eps: float = 0.06,
    min_retention: float = 0.24,
    rel_retention: float = 0.30,
    k_min: int = 3,
    top_final: int = 5,
    max_hops: int = 2,
    apply_updates: bool = True,
    enable_split: bool = True,
    enable_frontier: bool = True,
    enable_fallback: bool = True,
    enable_doc_prior: bool = True,
) -> dict[str, Any]:
    """Run the 4-stage stateful memory pruning pipeline."""
    known_entities: list[str] = []
    for c in corpus:
        for field in (c.get("key", ""), c.get("title", "")):
            if field and field not in known_entities:
                known_entities.append(field)
        for t in c.get("tags", []):
            if t.startswith("proj:") or t.startswith("tech:"):
                ent = t.split(":", 1)[1]
                if ent not in known_entities:
                    known_entities.append(ent)

    if enable_split:
        parsed = parse_utterance(utterance, known_entities=known_entities)
    else:
        parsed = {"raw": utterance, "updates": [], "query": utterance, "query_intent": "CURRENT", "exclude_entities": [], "clauses": []}

    applied_op_id = None
    if apply_updates and frontier is not None and parsed["updates"]:
        actions = []
        for u in parsed["updates"]:
            if u["action"] == "close":
                actions.append({"op": "close", "key": u["entity"], "aspect": "DONE", "reason": "utterance_sync"})
            elif u["action"] == "dormant":
                actions.append({"op": "dormant", "key": u["entity"], "dormant": True, "reason": "utterance_sync"})
        if actions:
            op_rec = frontier.apply_operation(actions, reason="utterance_sync")
            applied_op_id = op_rec["op_id"]

    # Stage 1: Active Frontier Filter
    excl_low = {e.lower() for e in parsed["exclude_entities"]}
    active_pool: list[dict[str, Any]] = []
    frontier_dropped = 0
    for c in corpus:
        key = str(c.get("key", ""))
        title = str(c.get("title", key))
        tags_low = {t.lower() for t in c.get("tags", [])}
        if enable_frontier and parsed["query_intent"] != "HISTORICAL":
            if frontier is not None and not frontier.is_active(key):
                frontier_dropped += 1
                continue
            if any(ex in key.lower() or ex in title.lower() or f"proj:{ex}" in tags_low or f"tech:{ex}" in tags_low for ex in excl_low):
                frontier_dropped += 1
                continue
        active_pool.append(dict(c))

    tokens_before = sum(_approx_tokens(f"{c.get('title', '')} {c.get('content', '')}") for c in corpus)
    if not active_pool:
        return {
            "parsed": parsed,
            "applied_op_id": applied_op_id,
            "kept": [],
            "pruned": [],
            "tokens_before": tokens_before,
            "tokens_after": 0,
            "tokens_saved_pct": 100.0 if tokens_before else 0.0,
            "mode": "abstain",
            "abstain_reason": "no_candidates",
            "dual_confidence": 0.0,
            "hops_trace": [],
            "stage_counts": {"total": len(corpus), "after_frontier": 0, "after_ppr": 0, "kept": 0},
            "cost_matrix": [],
            "transport_plan": [],
        }

    # Build sparse graph adjacency over active_pool for Stage 2 PPR
    n = len(active_pool)
    idx_by_key = {str(c.get("key", "")): i for i, c in enumerate(active_pool)}
    rows = list(range(n))
    cols = list(range(n))
    vals = [0.1] * n
    for u, v in (edges or []):
        if u in idx_by_key and v in idx_by_key:
            iu, iv = idx_by_key[u], idx_by_key[v]
            rows.extend((iu, iv))
            cols.extend((iv, iu))
            vals.extend((1.0, 1.0))
    W = sp.coo_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64).tocsr()
    col_sums = np.asarray(W.sum(axis=0)).ravel()
    inv_cols = np.divide(1.0, col_sums, out=np.zeros_like(col_sums), where=col_sums > 1e-12)
    W_norm = W @ sp.diags(inv_cols)

    cur_query = parsed["query"]
    hops_trace: list[dict[str, Any]] = []
    final_items: list[dict[str, Any]] = []
    final_mode = "normal"
    final_abstain = ""
    final_dual = 0.0
    final_C: list[list[float]] = []
    final_P: list[list[float]] = []

    for hop in range(1, max_hops + 1):
        q_exp = _expand_katakana_variants(cur_query)
        doc_texts = [_expand_katakana_variants(f"{c.get('title', '')} {c.get('content', '')}") for c in active_pool]
        vec_c = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=1)
        Xc = normalize(vec_c.fit_transform([q_exp] + doc_texts))
        sim_c = np.clip(np.asarray((Xc[1:] @ Xc[0].T).toarray()).ravel(), 0.0, 1.0)

        # Stage 2: PPR with HippoRAG-2 weak floor (0.05) across all passages
        seed_vec = np.maximum(sim_c, 0.05)
        seed_vec /= max(1e-12, float(seed_vec.sum()))
        ppr_scores = personalized_pagerank(W_norm, seed_vec, alpha=0.5, steps=3)
        ppr_norm = ppr_scores / max(1e-12, float(np.max(ppr_scores)))

        # Stage 3: KL-UOT Pruning
        C = np.column_stack([1.0 - sim_c, 1.0 - 0.5 * (sim_c + ppr_norm)])
        P, retentions, _, info = unbalanced_sinkhorn_kl(C, eps=float(eps), rho_a=float(rho), rho_b=max(0.25, float(rho) * 1.35))
        rets = [float(r) for r in retentions]

        if enable_fallback:
            rel_thr = rel_retention * max(rets) if rets else 0.0
            flags = [r >= min_retention or r >= rel_thr for r in rets]
            mode = "normal" if all(r >= min_retention for r, f in zip(rets, flags) if f) else "relative"
            low_conf_idx: set[int] = set()
            if not any(flags):
                order = sorted(range(n), key=lambda i: -float(ppr_norm[i]))
                for i in order[:k_min]:
                    flags[i] = True
                    low_conf_idx.add(i)
                mode = "topk_floor"
        else:
            flags = [r >= min_retention for r in rets]
            mode = "strict" if any(flags) else "abstain"
            low_conf_idx = set()

        kept_rets = [r for r, f in zip(rets, flags) if f]
        pruned_rets = [r for r, f in zip(rets, flags) if not f]
        dual_conf = round(
            (sum(kept_rets) / len(kept_rets) if kept_rets else 0.0)
            - (sum(pruned_rets) / len(pruned_rets) if pruned_rets else 0.0),
            4,
        )

        items = []
        max_ret = max(rets) if rets else 1.0
        for i, c in enumerate(active_pool):
            dt = str(c.get("doc_type", "note"))
            prior = _DOC_PRIOR.get(dt, 0.30)
            ret = rets[i]
            ot_norm = ret / max(1e-9, max_ret)
            fscore = ot_norm + (0.65 * math.log(prior) if enable_doc_prior else 0.0)
            items.append({
                **c,
                "ot_retention": round(ret, 4),
                "ppr_score": round(float(ppr_norm[i]), 4),
                "surface_sim": round(float(sim_c[i]), 4),
                "doc_prior": prior,
                "final_score": round(fscore, 4),
                "kl_kept": bool(flags[i]),
                "low_confidence": i in low_conf_idx,
            })

        # Stage 4: Post-Retrieval Critic ranking
        items.sort(key=lambda x: (-int(x["kl_kept"]), -x["final_score"], -x["ot_retention"]))
        kept_cnt = sum(1 for x in items if x["kl_kept"])

        stop_reason = ""
        next_query = ""
        if hop >= max_hops:
            stop_reason = "max_hops"
        elif dual_conf >= 0.25 and kept_cnt >= 2:
            stop_reason = "confident"
        else:
            kept_items = [x for x in items if x["kl_kept"]] or items[:2]
            seen_txt = unicodedata.normalize("NFKC", " ".join(f"{x.get('title', '')} {x.get('content', '')}" for x in kept_items)).lower()
            q_toks = list(dict.fromkeys(_TOKEN_RE.findall(unicodedata.normalize("NFKC", cur_query))))
            missing = [t for t in q_toks if t.lower() not in seen_txt]
            q_set = {t.lower() for t in q_toks}
            bridge: list[str] = []
            for x in kept_items:
                for t in _TOKEN_RE.findall(unicodedata.normalize("NFKC", x.get("content", ""))):
                    if t.lower() not in q_set and t not in bridge:
                        bridge.append(t)
                    if len(bridge) >= 2:
                        break
                if len(bridge) >= 2:
                    break
            if bridge:
                next_query = " ".join(missing + bridge).strip()
            else:
                stop_reason = "no_new_terms"

        hops_trace.append({
            "hop": hop,
            "query": cur_query,
            "kept_count": kept_cnt,
            "mode": mode,
            "dual_confidence": dual_conf,
            "next_query": next_query,
            "stop_reason": stop_reason,
        })
        final_items = items
        final_mode = mode
        final_abstain = "" if kept_cnt > 0 else "pruned_all"
        final_dual = dual_conf
        final_C = np.round(C, 4).tolist()
        final_P = np.round(P, 4).tolist()

        if not next_query or stop_reason:
            break
        cur_query = next_query

    kept_final = [x for x in final_items if x["kl_kept"]][:top_final]
    pruned_final = [x for x in final_items if not x["kl_kept"] or x not in kept_final]
    tokens_after = sum(_approx_tokens(f"{x.get('title', '')} {x.get('content', '')}") for x in kept_final)
    saved_pct = round(100.0 * (tokens_before - tokens_after) / max(1, tokens_before), 1)

    return {
        "parsed": parsed,
        "applied_op_id": applied_op_id,
        "kept": kept_final,
        "pruned": pruned_final,
        "tokens_before": tokens_before,
        "tokens_after": tokens_after,
        "tokens_saved_pct": saved_pct,
        "mode": final_mode,
        "abstain_reason": final_abstain,
        "dual_confidence": final_dual,
        "hops_trace": hops_trace,
        "stage_counts": {
            "total": len(corpus),
            "after_frontier": len(active_pool),
            "frontier_dropped": frontier_dropped,
            "kept": len(kept_final),
        },
        "cost_matrix": final_C,
        "transport_plan": final_P,
    }


STATEFUL_PRESETS: dict[str, dict[str, Any]] = {
    "mixed_en_helios": {
        "id": "mixed_en_helios",
        "title": "EN: Mixed Update + Query",
        "utterance": "Project Helios is finished. What real-time audio pipeline should I build next?",
        "rho": 0.18,
    },
    "mixed_ja_renderer": {
        "id": "mixed_ja_renderer",
        "title": "JA: 状態更新 + カタカナ2-hop",
        "utterance": "Project Heliosはもう終わった。次に組む映像レンダラーとパイプラインは？",
        "rho": 0.18,
    },
    "design_vs_log": {
        "id": "design_vs_log",
        "title": "Doc-Type Prior: Design vs Old Log",
        "utterance": "How should we design the SkiaRender compositor buffer?",
        "rho": 0.18,
    },
}
