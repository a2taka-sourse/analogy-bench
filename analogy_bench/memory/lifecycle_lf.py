"""Abstaining Labeling Functions, ACT-R Decay, and ExpeL Skill Promotion."""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

ABSTAIN = None

_DONE_EVENT_RE = re.compile(r"\b(?:done|finished|completed|shipped|resolved)\b|完了|実装済み|解決済み|終了", re.I)
_CLIP_MARK_RE = re.compile(r"\b(?:bookmark|clip|reference)\b|【原文】|出典[:：]|調査結果", re.I)
_CLASS_ADMIN_RE = re.compile(r"\b(?:syllabus|homework|assignment|invoice|admin)\b|授業|課題|事務|手続き", re.I)
_WIP_CUE_RE = re.compile(r"\b(?:wip|todo|next|in progress|prototype)\b|進行中|実装中|次は|予定", re.I)
_PROC_CUE_RE = re.compile(r"(?:^|\n)\s*(?:1\.|2\.|- \[|\*\*Step|```)", re.M)
_VERIFIED_CUE_RE = re.compile(r"\b(?:verified|tested|pass|passing|benchmark|measured)\b|確認済み|実測|合格", re.I)


def lf_override(record: dict[str, Any], override: str | None = None) -> str | None:
    return override if override else ABSTAIN


def lf_done_event(record: dict[str, Any]) -> str | None:
    txt = f"{record.get('title', '')} {record.get('content', '')}"
    return "DONE" if _DONE_EVENT_RE.search(txt) else ABSTAIN


def lf_clip_mark(record: dict[str, Any]) -> str | None:
    if record.get("doc_type") == "clip":
        return "PASSIVE_CLIP"
    txt = record.get("content", "")
    return "PASSIVE_CLIP" if _CLIP_MARK_RE.search(txt) else ABSTAIN


def lf_class_admin(record: dict[str, Any]) -> str | None:
    txt = f"{record.get('title', '')} {record.get('content', '')}"
    return "CLASS_OR_ADMIN" if _CLASS_ADMIN_RE.search(txt) else ABSTAIN


def lf_duplicate_hash(record: dict[str, Any]) -> str | None:
    return "DUPLICATE" if "duplicate" in record.get("tags", []) else ABSTAIN


def lf_wip_active(record: dict[str, Any]) -> str | None:
    txt = f"{record.get('title', '')} {record.get('content', '')}"
    return "WIP_PROJECT" if _WIP_CUE_RE.search(txt) else ABSTAIN


def classify_with_lfs(record: dict[str, Any], override: str | None = None) -> dict[str, Any]:
    """Aggregate abstaining LFs into a lifecycle label + dormant hint."""
    votes: dict[str, float] = {}
    lfs = [
        ("lf_override", lf_override(record, override), 5.0),
        ("lf_class_admin", lf_class_admin(record), 1.4),
        ("lf_clip_mark", lf_clip_mark(record), 1.3),
        ("lf_duplicate_hash", lf_duplicate_hash(record), 1.5),
        ("lf_done_event", lf_done_event(record), 1.2),
        ("lf_wip_active", lf_wip_active(record), 1.1),
    ]
    fired: dict[str, str] = {}
    for name, lbl, w in lfs:
        if lbl is not None:
            fired[name] = lbl
            votes[lbl] = votes.get(lbl, 0.0) + w
    if not votes:
        return {"status": "UNTOUCHED_SEED", "votes": fired, "confidence": 0.4, "dormant_hint": False}
    best = max(votes.items(), key=lambda kv: kv[1])
    total_w = sum(votes.values())
    conf = round(best[1] / max(1e-9, total_w), 4)
    dormant_hint = best[0] == "WIP_PROJECT" and int(record.get("last_changed_days", 0)) >= 30
    return {"status": best[0], "votes": fired, "confidence": conf, "dormant_hint": dormant_hint}


def compute_actr_activation(event_ages_days: Sequence[float]) -> float:
    """ACT-R base-level activation B = ln(sum(t_j^-0.5))."""
    if not event_ages_days:
        return -5.0
    s = sum(max(0.5, float(t)) ** -0.5 for t in event_ages_days)
    return round(math.log(max(1e-9, s)), 4)


def update_expel_counter(counters: dict[str, int], skill_id: str, helpful: bool) -> dict[str, Any]:
    """ExpeL counter: init=2, +1 if helpful, -1 if unhelpful, archive at <= 0."""
    cur = int(counters.get(skill_id, 2))
    nxt = cur + (1 if helpful else -1)
    counters[skill_id] = nxt
    status = "archived" if nxt <= 0 else "active"
    return {"skill_id": skill_id, "prev": cur, "next": nxt, "status": status}


def score_promotion_candidates(
    nodes: Sequence[dict[str, Any]],
    edges: Sequence[tuple[str, str]] | None = None,
    expel_counters: dict[str, int] | None = None,
    top_k: int = 5,
) -> dict[str, Any]:
    """Rank promotion candidates (procedurality + multi-project + verification) and MOC clusters."""
    deg: dict[str, int] = {}
    for u, v in (edges or []):
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1

    counters = expel_counters or {}
    cands: list[dict[str, Any]] = []
    by_tag: dict[str, list[dict[str, Any]]] = {}

    for nd in nodes:
        if nd.get("aspect") in ("DONE", "CLIP", "CLASS") or nd.get("dormant"):
            continue
        key = nd.get("key", "")
        content = nd.get("content", "")
        tags = nd.get("tags", [])
        for t in tags:
            if t.startswith("proj:") or t.startswith("topic:"):
                by_tag.setdefault(t, []).append(nd)

        proc_score = 1.0 if _PROC_CUE_RE.search(content) else 0.0
        ver_score = 1.0 if _VERIFIED_CUE_RE.search(content) else 0.0
        proj_cnt = len([t for t in tags if t.startswith("proj:")])
        link_deg = deg.get(key, 0) + len(nd.get("links", []))
        expel_val = int(counters.get(key, 2))
        if expel_val <= 0:
            continue

        score = round(0.35 * proc_score + 0.30 * ver_score + 0.20 * min(1.0, link_deg / 3.0) + 0.15 * min(1.0, proj_cnt / 2.0), 4)
        if score > 0.0:
            cands.append({
                "key": key,
                "title": nd.get("title", key),
                "score": score,
                "expel_counter": expel_val,
                "procedural": bool(proc_score),
                "verified": bool(ver_score),
                "degree": link_deg,
            })

    cands.sort(key=lambda x: (-x["score"], -x["expel_counter"]))

    moc_candidates: list[dict[str, Any]] = []
    for tag, items in by_tag.items():
        if len(items) >= 2 and not any("permanent" in x.get("tags", []) for x in items):
            moc_candidates.append({"cluster": tag, "size": len(items), "keys": [x["key"] for x in items]})

    return {
        "candidates": cands[:top_k],
        "moc_candidates": moc_candidates[:top_k],
    }
