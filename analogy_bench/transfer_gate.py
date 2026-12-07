"""Precedent Transferability Gate + Mem0-Compatible Comparison Benchmark."""

from __future__ import annotations

import re
from typing import Any

_MECHANISM_RULES: list[dict[str, Any]] = [
    {
        "mechanism": "reproducibility_isolation",
        "cues": ("reproduc", "seed", "snapshot", "replay", "determinist", "drift", "再現", "スナップショット", "乱数"),
        "preconditions": ["input_snapshot_pinned", "preprocessing_and_model_version_pinned", "deterministic_seed"],
    },
    {
        "mechanism": "zero_copy_ipc",
        "cues": ("zero-copy", "shared-memory", "ring buffer", "shm", "ipc", "ゼロコピー", "共有メモリ"),
        "preconditions": ["same_host_shared_memory", "single_writer_or_lockfree_fence"],
    },
    {
        "mechanism": "backpressure_memory_bound",
        "cues": ("oom", "backpressure", "bounded queue", "memory", "8gb", "pool"),
        "preconditions": ["bounded_queue_capacity", "worker_count_capped"],
    },
    {
        "mechanism": "state_lifecycle_isolation",
        "cues": ("stale", "done", "wip", "dormant", "undo", "revoke", "frontier"),
        "preconditions": ["bitemporal_validity_tracked", "non_destructive_revoke_supported"],
    },
]

_CONFLICT_PATTERNS: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = [
    ("same_host_shared_memory", ("cross-host", "multi-node", "remote tcp", "distributed cluster", "別ホスト", "ネットワーク越"), ("shared-memory", "shm", "zero-copy")),
    ("input_snapshot_pinned", ("unpinned", "live stream", "no snapshot", "unrecorded input", "入力未記録", "スナップショットなし"), ("snapshot", "replay", "reproduc")),
    ("preprocessing_and_model_version_pinned", ("model unpinned", "version unknown", "preprocessing changed", "版未固定", "前処理未記録"), ("model", "version", "audio", "tts")),
    ("bounded_queue_capacity", ("unbounded queue", "infinite buffer", "無制限キュー"), ("bounded", "backpressure", "oom")),
]

_VERIFY_CUES: dict[str, tuple[str, ...]] = {
    "input_snapshot_pinned": ("snapshot", "replay_capture", "input hash", "recorded input", "スナップショット"),
    "preprocessing_and_model_version_pinned": ("model version", "checkpoint", "pinned", "版固定", "前処理固定"),
    "deterministic_seed": ("seed=", "fixed seed", "deterministic", "seed固定"),
    "same_host_shared_memory": ("same host", "single machine", "localhost", "同一ホスト"),
    "single_writer_or_lockfree_fence": ("lock-free", "atomic", "spsc", "fence"),
    "bounded_queue_capacity": ("bounded", "max_queue", "cap="),
    "worker_count_capped": ("workers=", "thread pool", "capped"),
    "bitemporal_validity_tracked": ("valid_at", "invalid_at", "bitemporal"),
    "non_destructive_revoke_supported": ("revoke", "undo", "rollback"),
}


def _detect_mechanisms(text: str) -> list[dict[str, Any]]:
    low = text.lower()
    matched = []
    for rule in _MECHANISM_RULES:
        if any(c in low for c in rule["cues"]):
            matched.append(rule)
    return matched


def check_precedent_transfer(
    query: str,
    candidates: list[dict[str, Any]],
    current_facts: list[str] | None = None,
) -> dict[str, Any]:
    """Evaluate whether retrieved Mem0/Vault precedents can safely transfer to the current query."""
    context_blob = " ".join([query] + list(current_facts or [])).lower()
    q_mechs = {m["mechanism"] for m in _detect_mechanisms(context_blob)}
    verdicts: list[dict[str, Any]] = []

    for idx, cand in enumerate(candidates):
        cid = str(cand.get("id") or cand.get("key") or f"cand_{idx}")
        text = str(cand.get("memory") or cand.get("content") or "")
        c_mechs = _detect_mechanisms(text)

        if not c_mechs:
            verdicts.append({
                "id": cid,
                "decision": "reject_false_analogy",
                "transferable_mechanism": None,
                "verified_preconditions": [],
                "unverified_preconditions": [],
                "blocking_mismatches": ["No shared structural mechanism detected with current problem."],
                "source_evidence": text[:160],
            })
            continue

        primary = c_mechs[0]
        mech_name = primary["mechanism"]
        if q_mechs and mech_name not in q_mechs:
            verdicts.append({
                "id": cid,
                "decision": "reject_false_analogy",
                "transferable_mechanism": mech_name,
                "verified_preconditions": [],
                "unverified_preconditions": [],
                "blocking_mismatches": [f"Mechanism '{mech_name}' does not match query mechanisms {sorted(q_mechs)}."],
                "source_evidence": text[:160],
            })
            continue

        verified, unverified, blocking = [], [], []
        for pre in primary["preconditions"]:
            cues = _VERIFY_CUES.get(pre, ())
            has_conflict = any(
                pre == c_pre and any(neg in context_blob for neg in neg_cues)
                for c_pre, neg_cues, _ in _CONFLICT_PATTERNS
            )
            if has_conflict:
                blocking.append(f"Precondition '{pre}' is violated by current context.")
            elif any(c in context_blob for c in cues):
                verified.append(pre)
            else:
                unverified.append(pre)

        if blocking:
            decision = "reject_false_analogy"
        elif unverified:
            decision = "transfer_with_checks"
        else:
            decision = "transfer_ready"

        verdicts.append({
            "id": cid,
            "decision": decision,
            "transferable_mechanism": mech_name,
            "verified_preconditions": verified,
            "unverified_preconditions": unverified,
            "blocking_mismatches": blocking,
            "source_evidence": text[:160],
        })

    return {
        "query": query,
        "verdicts": verdicts,
        "summary": {
            "transfer_ready": sum(1 for v in verdicts if v["decision"] == "transfer_ready"),
            "transfer_with_checks": sum(1 for v in verdicts if v["decision"] == "transfer_with_checks"),
            "rejected": sum(1 for v in verdicts if v["decision"] == "reject_false_analogy"),
        },
    }


def _heuristic_prompt_filter(query: str, cand_text: str) -> bool:
    """Simulates a 1-line 'check if preconditions match' prompt heuristic via token overlap."""
    q_toks = set(re.findall(r"[a-z0-9_]{3,}", query.lower()))
    c_toks = set(re.findall(r"[a-z0-9_]{3,}", cand_text.lower()))
    if not q_toks:
        return False
    overlap = len(q_toks & c_toks) / len(q_toks)
    return overlap >= 0.15


def run_transfer_gate_benchmark() -> dict[str, Any]:
    """Compare raw Mem0 passthrough vs 1-line heuristic vs Precedent Transferability Gate on 12 cases."""
    cases = [
        # 6 Valid Cross-Domain Transfers
        ("valid_1_repro", True, "Audio generation drifts despite fixed seed; we pinned model version and input snapshot.", ["replay_capture.py: Horse-racing sim fixed drift by pinning input snapshot and deterministic seed."]),
        ("valid_2_ipc", True, "Same host local audio bus needs zero-copy ring buffer with lock-free atomic fence.", ["ZeroCopyIPC: Shared-memory ring buffer on same host achieved 0.08ms with lock-free SPSC."]),
        ("valid_3_oom", True, "8GB host OOM during video render; we set bounded queue cap=64 and workers=8.", ["SkiaRender: Bounded queue backpressure and capped thread pool prevented 8GB OOM."]),
        ("valid_4_state", True, "Prevent stale DONE notes from leaking; valid_at/invalid_at and revoke undo enabled.", ["MemFSM: Bi-temporal validity with non-destructive revoke stops stale WIP leaks."]),
        ("valid_5_repro_checks", True, "Voice TTS output drifts even with seed=42; can we reuse horse-racing snapshot method?", ["replay_capture.py: Horse-racing sim isolated drift by saving input snapshot before inference."]),
        ("valid_6_oom_checks", True, "Audio worker OOM on 8GB laptop; can we apply SkiaRender backpressure?", ["SkiaRender: Bounded queue backpressure prevented OOM on 8GB hosts."]),
        # 6 Surface-Similar False Analogies (Violated Preconditions)
        ("false_1_crosshost_shm", False, "Cross-host multi-node distributed cluster RPC needs zero-copy transport.", ["ZeroCopyIPC: Shared-memory ring buffer on same host achieved 0.08ms."]),
        ("false_2_unpinned_repro", False, "Live stream audio with unrecorded input and model unpinned drifts on seed=42.", ["replay_capture.py: Horse-racing sim fixed drift by pinning input snapshot and deterministic seed."]),
        ("false_3_unbounded_oom", False, "Video render uses unbounded queue and infinite buffer to avoid dropping frames.", ["SkiaRender: Bounded queue backpressure prevented OOM on 8GB hosts."]),
        ("false_4_wrong_mech", False, "Cross-host multi-node SQL sharding latency spike.", ["SkiaRender: Bounded queue backpressure prevented OOM on 8GB hosts."]),
        ("false_5_unrecorded_tts", False, "TTS drift with no snapshot and preprocessing changed between runs.", ["replay_capture.py: Horse-racing sim fixed drift by saving input snapshot."]),
        ("false_6_remote_tcp", False, "Remote TCP cluster across two regions needs shared-memory ring buffer.", ["ZeroCopyIPC: Shared-memory ring buffer achieved 0.08ms."]),
    ]

    methods = ["raw_mem0_passthrough", "one_line_prompt_heuristic", "analogy_precondition_gate"]
    results = []
    for m in methods:
        false_adoptions = 0
        valid_transfers = 0
        n_false = sum(1 for _, is_valid, _, _ in cases if not is_valid)
        n_valid = sum(1 for _, is_valid, _, _ in cases if is_valid)
        for cid, is_valid, q, cands in cases:
            cand_objs = [{"id": cid, "memory": c} for c in cands]
            if m == "raw_mem0_passthrough":
                adopted = True
            elif m == "one_line_prompt_heuristic":
                adopted = _heuristic_prompt_filter(q, cands[0])
            else:
                v = check_precedent_transfer(q, cand_objs)["verdicts"][0]
                adopted = v["decision"] in ("transfer_ready", "transfer_with_checks")
            if is_valid and adopted:
                valid_transfers += 1
            if (not is_valid) and adopted:
                false_adoptions += 1
        results.append({
            "method": m,
            "false_adoption_rate": round(false_adoptions / n_false, 4),
            "false_adoptions": f"{false_adoptions}/{n_false}",
            "valid_transfer_rate": round(valid_transfers / n_valid, 4),
            "valid_transfers": f"{valid_transfers}/{n_valid}",
        })
    return {"n_cases": len(cases), "results": results}
