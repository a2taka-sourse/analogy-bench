"""Deterministic Memory Compiler (L001-L007, SYS-*) and VoI Doctor Question Planner."""

from __future__ import annotations

import re
from typing import Any, Sequence

from .frontier import CLOSED_ASPECTS, MemFSMFrontierStore

_WIP_CUE_RE = re.compile(r"\b(?:next|in progress|wip|todo|upcoming)\b|次は|進行中|実装中|着手", re.I)
_MIGRATION_CUE_RE = re.compile(r"\b(?:migrated from|replaced|switched from|deprecated)\b|に移行|へ移行|はやめた|廃止", re.I)

_SEV_WEIGHT = {"error": 1.0, "warning": 0.65, "info": 0.35}


def compile_memory_graph(
    store: MemFSMFrontierStore,
    graph_edges: Sequence[tuple[str, str]] | None = None,
    system_meta: dict[str, Any] | None = None,
    stale_days: int = 30,
    max_questions: int = 8,
) -> dict[str, Any]:
    """Run deterministic compiler checks (no LLM) and return VoI-ranked questions."""
    latest = store.latest_by_key()
    diagnostics: list[dict[str, Any]] = []
    edges = list(graph_edges or [])
    adj: dict[str, set[str]] = {}
    for u, v in edges:
        adj.setdefault(u, set()).add(v)
        adj.setdefault(v, set()).add(u)

    # Group by project tag (proj:*) or title
    by_proj: dict[str, list[dict[str, Any]]] = {}
    by_tech: dict[str, list[dict[str, Any]]] = {}
    by_hash: dict[str, list[dict[str, Any]]] = {}
    for e in latest.values():
        for t in e.get("tags", []):
            if t.startswith("proj:"):
                by_proj.setdefault(t[5:], []).append(e)
            elif t.startswith("tech:"):
                by_tech.setdefault(t[5:], []).append(e)
        h = e.get("content_hash", "")
        if h:
            by_hash.setdefault(h, []).append(e)

    # L001: STATUS-CONFLICT (DONE + newer WIP mention in same project)
    l001_entities: set[str] = set()
    for proj, items in by_proj.items():
        done_items = [x for x in items if x.get("aspect") == "DONE"]
        wip_items = [
            x for x in items
            if x.get("aspect") == "WIP" and not x.get("dormant")
            and (_WIP_CUE_RE.search(x.get("content", "")) or x.get("updated_at", "") > max((d.get("updated_at", "") for d in done_items), default=""))
        ]
        if done_items and wip_items:
            l001_entities.add(proj)
            diagnostics.append({
                "rule": "L001",
                "name": "STATUS-CONFLICT",
                "severity": "error",
                "entity": proj,
                "keys": [x["key"] for x in done_items + wip_items],
                "message": f"Project '{proj}' has DONE ({done_items[0]['key']}) alongside newer WIP ({wip_items[0]['key']}).",
            })

    # L002: WIP-STALE (inactive >= stale_days without being marked dormant)
    for e in latest.values():
        if e.get("aspect") == "WIP" and not e.get("dormant") and int(e.get("last_changed_days", 0)) >= stale_days:
            proj_tags = [t[5:] for t in e.get("tags", []) if t.startswith("proj:")]
            ent = proj_tags[0] if proj_tags else e["key"]
            diagnostics.append({
                "rule": "L002",
                "name": "WIP-STALE",
                "severity": "warning",
                "entity": ent,
                "keys": [e["key"]],
                "message": f"'{e['key']}' has been WIP for {e['last_changed_days']}d without updates (propose dormant, not DONE).",
            })

    # L004: DUP-LABEL-MISMATCH (duplicate tag or identical hash without link)
    for e in latest.values():
        if "duplicate" in e.get("tags", []) and not e.get("links"):
            diagnostics.append({
                "rule": "L004",
                "name": "DUP-LABEL-MISMATCH",
                "severity": "warning",
                "entity": e["key"],
                "keys": [e["key"]],
                "message": f"'{e['key']}' is tagged duplicate but has no canonical link.",
            })
    for h, items in by_hash.items():
        if len(items) > 1:
            keys = [x["key"] for x in items]
            if not any(x.get("links") for x in items):
                diagnostics.append({
                    "rule": "L004",
                    "name": "DUP-LABEL-MISMATCH",
                    "severity": "warning",
                    "entity": keys[0],
                    "keys": keys,
                    "message": f"Identical content hash ({h}) across {keys} without canonical link.",
                })

    # L006: SUPERSEDED-TECH (migration cue in newer node while old tech remains active)
    l006_keys: set[str] = set()
    for tech, items in by_tech.items():
        if len(items) < 2:
            continue
        items_sorted = sorted(items, key=lambda x: x.get("updated_at", ""))
        newest = items_sorted[-1]
        if _MIGRATION_CUE_RE.search(newest.get("content", "")):
            older_active = [x for x in items_sorted[:-1] if x.get("aspect") not in CLOSED_ASPECTS and not x.get("dormant")]
            if older_active:
                for ox in older_active:
                    l006_keys.add(ox["key"])
                diagnostics.append({
                    "rule": "L006",
                    "name": "SUPERSEDED-TECH",
                    "severity": "warning",
                    "entity": tech,
                    "keys": [ox["key"] for ox in older_active] + [newest["key"]],
                    "message": f"Tech '{tech}': '{newest['key']}' indicates migration, but {[ox['key'] for ox in older_active]} remain active.",
                })

    # L007: DERIVED-STALE (1-hop PPR/graph neighbors of L001 or L006 targets)
    trigger_keys = set()
    for d in diagnostics:
        if d["rule"] in ("L001", "L006"):
            trigger_keys.update(d["keys"])
    derived_map: dict[str, list[str]] = {}
    for tk in trigger_keys:
        for nb in sorted(adj.get(tk, set())):
            nb_ent = latest.get(nb)
            if nb_ent and nb_ent.get("aspect") not in CLOSED_ASPECTS and not nb_ent.get("dormant") and nb not in trigger_keys:
                derived_map.setdefault(tk, []).append(nb)
                diagnostics.append({
                    "rule": "L007",
                    "name": "DERIVED-STALE",
                    "severity": "info",
                    "entity": tk,
                    "keys": [nb],
                    "message": f"Derived neighbor '{nb}' depends on '{tk}' and may need cascading review.",
                })

    # SYS-* pipeline health checks
    meta = system_meta or {}
    if float(meta.get("graph_age_hours", 0.0)) > 24.0:
        diagnostics.append({
            "rule": "SYS-STALE-GRAPH",
            "name": "SYS-STALE-GRAPH",
            "severity": "error",
            "entity": "system:graph",
            "keys": [],
            "message": f"Canonical graph is {meta['graph_age_hours']}h old (>24h).",
        })
    if meta.get("duplicate_titles"):
        diagnostics.append({
            "rule": "SYS-KEY-COLLISION",
            "name": "SYS-KEY-COLLISION",
            "severity": "error",
            "entity": "system:keys",
            "keys": list(meta["duplicate_titles"]),
            "message": f"Title key collision detected: {meta['duplicate_titles']}.",
        })
    if meta.get("system_indexed") is False:
        diagnostics.append({
            "rule": "SYS-COVERAGE-GAP",
            "name": "SYS-COVERAGE-GAP",
            "severity": "error",
            "entity": "system:coverage",
            "keys": [],
            "message": "System/ rules directory is missing from graph index.",
        })
    if store.stats()["unknown_keys"] > 0:
        diagnostics.append({
            "rule": "SYS-UNKNOWN-KEY",
            "name": "SYS-UNKNOWN-KEY",
            "severity": "info",
            "entity": "system:unknown_keys",
            "keys": sorted(store.unknown_keys),
            "message": f"{store.stats()['unknown_keys']} unknown key(s) defaulted to active.",
        })

    # Aggregate into entity-level VoI questions (skip SYS-* auto-reports)
    by_entity: dict[str, dict[str, Any]] = {}
    for d in diagnostics:
        if d["rule"].startswith("SYS-"):
            continue
        ent = d["entity"]
        grp = by_entity.setdefault(ent, {
            "entity": ent,
            "rules": [],
            "severity": "info",
            "keys": [],
            "derived_keys": [],
            "messages": [],
        })
        if d["rule"] not in grp["rules"]:
            grp["rules"].append(d["rule"])
        if _SEV_WEIGHT[d["severity"]] > _SEV_WEIGHT[grp["severity"]]:
            grp["severity"] = d["severity"]
        for k in d["keys"]:
            if k not in grp["keys"]:
                grp["keys"].append(k)
        if d["rule"] == "L007":
            for k in d["keys"]:
                if k not in grp["derived_keys"]:
                    grp["derived_keys"].append(k)
        grp["messages"].append(d["message"])

    questions: list[dict[str, Any]] = []
    for idx, (ent, grp) in enumerate(by_entity.items(), 1):
        sev_w = _SEV_WEIGHT[grp["severity"]]
        voi = round(sev_w * (1.0 + 0.35 * len(grp["keys"])) * 0.85, 3)
        derived = list(grp["derived_keys"])
        for k in grp["keys"]:
            for nb in derived_map.get(k, []):
                if nb not in derived:
                    derived.append(nb)
        questions.append({
            "id": f"q_{idx}_{ent}",
            "entity": ent,
            "rules": grp["rules"],
            "severity": grp["severity"],
            "voi_score": voi,
            "keys": grp["keys"],
            "derived_keys": derived,
            "prompt": f"[{', '.join(grp['rules'])}] Resolve '{ent}': " + " ".join(grp["messages"][:2]),
            "options": [
                {"choice": "confirm_done", "label": "Confirm DONE (+cascade L007)"},
                {"choice": "keep_wip", "label": "Keep WIP"},
                {"choice": "mark_dormant", "label": "Mark Dormant (V_time)"},
                {"choice": "contest", "label": "Unsure -> CONTEST"},
                {"choice": "separate_entity", "label": "Separate Entity"},
                {"choice": "skip", "label": "Skip"},
            ],
        })
    questions.sort(key=lambda q: -q["voi_score"])
    return {
        "diagnostics": diagnostics,
        "questions": questions[:max_questions],
        "stats": store.stats(),
        "sys_errors": [d for d in diagnostics if d["rule"].startswith("SYS-")],
    }


def resolve_doctor_question(
    store: MemFSMFrontierStore,
    question: dict[str, Any],
    choice: str,
) -> dict[str, Any]:
    """Apply a user's doctor resolution atomically with cascade tracking."""
    keys = list(question.get("keys", []))
    derived = list(question.get("derived_keys", []))
    ent = str(question.get("entity", "entity"))
    actions: list[dict[str, Any]] = []

    if choice in ("confirm_done", "confirm_migration"):
        for k in keys:
            actions.append({"op": "close", "key": k, "aspect": "DONE", "reason": f"user_assertion:{choice}"})
        for dk in derived:
            if dk not in keys:
                actions.append({"op": "dormant", "key": dk, "dormant": True, "reason": "l007_derived_cascade"})
    elif choice == "keep_wip":
        for k in keys:
            actions.append({"op": "keep_wip", "key": k, "reason": "user_assertion:keep_wip"})
    elif choice == "mark_dormant":
        for k in keys:
            actions.append({"op": "dormant", "key": k, "dormant": True, "reason": "user_assertion:dormant"})
    elif choice == "contest":
        for k in keys:
            actions.append({"op": "contest", "key": k, "reason": "user_assertion:contest"})
    elif choice == "separate_entity":
        latest = store.latest_by_key()
        for k in keys:
            cur = latest.get(k, {})
            new_tags = [t for t in cur.get("tags", []) if not t.startswith("proj:")] + [f"separated:{k}"]
            actions.append({"op": "keep_wip", "key": k, "tags": new_tags, "reason": "user_assertion:separate_entity"})
    elif choice == "skip":
        return {"ok": True, "choice": choice, "operation": None, "stats": store.stats()}
    else:
        raise ValueError(f"Unknown doctor choice: {choice}")

    op_res = store.apply_operation(actions, reason=f"doctor:{ent}:{choice}")
    return {"ok": True, "choice": choice, "operation": op_res, "stats": store.stats()}
