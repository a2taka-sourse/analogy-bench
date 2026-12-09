"""Zero-GPU, deterministic Markdown / Obsidian directory linter, Persistent Vault Manager, and Explain CLI."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory.compiler import compile_memory_graph
from .memory.frontier import CLOSED_ASPECTS, MemFSMFrontierStore
from .memory.pipeline import stateful_prune
from .pillar_c.benchmark import _naive_vector_top_k

_SKIP_DIRS = {".git", ".obsidian", "node_modules", "__pycache__", ".venv", "venv", ".analogy-bench"}
_TAG_RE = re.compile(r"(?:^|\s)#([A-Za-z0-9_:/-]+)")
_LINK_RE = re.compile(r"\[\[([^\]|#]+)")
_STATUS_LINE_RE = re.compile(r"^(?:status|state)\s*:\s*(DONE|WIP|CLIP|DORMANT)\b", re.I | re.M)


def _infer_aspect(text: str, tags: list[str]) -> str:
    m = _STATUS_LINE_RE.search(text)
    if m:
        val = m.group(1).upper()
        if val in ("DONE", "WIP", "CLIP"):
            return val
    low_tags = {t.lower() for t in tags}
    if "done" in low_tags or "status:done" in low_tags or "completed" in low_tags:
        return "DONE"
    if "clip" in low_tags or "archive" in low_tags:
        return "CLIP"
    return "WIP"


def _infer_doc_type(text: str, tags: list[str], rel: str) -> str:
    low = (rel + " " + " ".join(tags)).lower()
    if "log" in low or "chat" in low:
        return "log"
    if "clip" in low:
        return "clip"
    return "design" if ("design" in low or "spec" in low or "permanent" in low) else "note"


def _find_evidence_line(text: str, query_tokens: set[str], aspect: str, dormant: bool) -> dict[str, Any]:
    lines = text.splitlines()
    if aspect in CLOSED_ASPECTS or dormant:
        for i, ln in enumerate(lines, 1):
            if _STATUS_LINE_RE.search(ln) or any(t in ln.lower() for t in ("#done", "#status:done", "#clip", "dormant")):
                return {"line": i, "snippet": ln.strip()[:140]}
    best_i, best_hits = 1, -1
    for i, ln in enumerate(lines, 1):
        low = ln.lower()
        hits = sum(1 for tok in query_tokens if tok in low)
        if hits > best_hits and ln.strip():
            best_hits = hits
            best_i = i
    snippet = lines[best_i - 1].strip()[:140] if lines else ""
    return {"line": best_i, "snippet": snippet}


class PersistentVaultManager:
    """Persistent MemFSM frontier + incremental mtime-cached Markdown vault."""

    def __init__(self, directory: str | Path, exclude_dirs: set[str] | list[str] | None = None, state_dir: str | Path | None = None) -> None:
        self.root = Path(directory).expanduser().resolve()
        if not self.root.exists() or not self.root.is_dir():
            raise FileNotFoundError(f"Directory not found: {self.root}")
        self.skip_dirs = set(_SKIP_DIRS)
        env_excl = os.environ.get("ANALOGY_EXCLUDE_DIRS", "")
        for part in env_excl.split(","):
            p = part.strip()
            if p:
                self.skip_dirs.add(p)
        if exclude_dirs:
            for part in exclude_dirs:
                p = str(part).strip()
                if p:
                    self.skip_dirs.add(p)

        state_dir_val = str(state_dir).strip() if state_dir is not None else os.environ.get("ANALOGY_STATE_DIR", "").strip()
        if state_dir_val:
            root_hash = hashlib.sha256(str(self.root).lower().encode("utf-8")).hexdigest()[:12]
            self.state_dir = Path(state_dir_val).expanduser().resolve() / root_hash
        else:
            self.state_dir = self.root / ".analogy-bench"
        self.frontier_path = self.state_dir / "frontier.json"
        self.cache_path = self.state_dir / "mtime_cache.json"
        self.store = MemFSMFrontierStore(self.frontier_path)
        self.mtime_cache: dict[str, list[int]] = {}
        if self.cache_path.exists():
            try:
                self.mtime_cache = json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                self.mtime_cache = {}
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[tuple[str, str]] = []

    def sync(self) -> dict[str, Any]:
        now = time.time()
        reloaded = 0
        scanned = 0
        nodes: list[dict[str, Any]] = []
        edges: list[tuple[str, str]] = []

        for md in sorted(self.root.rglob("*.md")):
            if any(part in self.skip_dirs for part in md.parts):
                continue
            scanned += 1
            rel = md.relative_to(self.root).as_posix()
            key = rel[:-3] if rel.endswith(".md") else rel
            stat = md.stat()
            sig = [int(stat.st_mtime_ns), int(stat.st_size)]
            age_days = max(0, int((now - stat.st_mtime) // 86400))
            updated_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")

            latest = self.store._latest_for_key(key)
            if self.mtime_cache.get(rel) == sig and latest is not None:
                links = list(latest.get("links") or [])
                for lk in links:
                    edges.append((key, lk))
                nodes.append({
                    "key": key,
                    "path": str(md),
                    "rel_path": rel,
                    "title": md.stem,
                    "content": latest.get("content", ""),
                    "raw_text": "",
                    "aspect": latest.get("aspect", "WIP"),
                    "dormant": bool(latest.get("dormant", False)),
                    "doc_type": latest.get("doc_type", "note"),
                    "tags": list(latest.get("tags") or []),
                    "links": links,
                    "updated_at": updated_at,
                    "last_changed_days": age_days,
                })
                continue

            reloaded += 1
            text = md.read_text(encoding="utf-8", errors="ignore")
            tags = _TAG_RE.findall(text)
            links = [x.strip() for x in _LINK_RE.findall(text) if x.strip()]
            for lk in links:
                edges.append((key, lk))

            aspect = _infer_aspect(text, tags)
            doc_type = _infer_doc_type(text, tags, rel)
            indexed_content = text if len(text) <= 2400 else (text[:1200] + "\n...\n" + text[-1200:])

            self.store.upsert_active(
                key=key,
                title=md.stem,
                content=indexed_content,
                aspect=aspect,
                doc_type=doc_type,
                tags=tags,
                links=links,
                updated_at=updated_at,
                last_changed_days=age_days,
            )
            self.mtime_cache[rel] = sig

            latest = self.store._latest_for_key(key) or {}
            nodes.append({
                "key": key,
                "path": str(md),
                "rel_path": rel,
                "title": md.stem,
                "content": indexed_content,
                "raw_text": text,
                "aspect": latest.get("aspect", aspect),
                "dormant": bool(latest.get("dormant", False)),
                "doc_type": latest.get("doc_type", doc_type),
                "tags": tags,
                "links": links,
                "updated_at": updated_at,
                "last_changed_days": age_days,
            })

        self.nodes = nodes
        self.edges = edges
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.store.save()
        self.cache_path.write_text(json.dumps(self.mtime_cache, indent=2), encoding="utf-8")
        return {"directory": str(self.root), "files_scanned": scanned, "files_reloaded": reloaded, "stats": self.store.stats()}

    def query(self, utterance: str, top_k: int = 5) -> dict[str, Any]:
        if not self.nodes:
            self.sync()
        res = stateful_prune(utterance, self.nodes, frontier=self.store, edges=self.edges)
        res["kept"] = res["kept"][:top_k]
        self.store.save()
        return res

    def undo(self, op_id: str | None = None) -> dict[str, Any]:
        target_op = op_id
        if not target_op and self.store.ops_log:
            for op in reversed(self.store.ops_log):
                if not op.get("revoked"):
                    target_op = op["op_id"]
                    break
        if not target_op:
            return {"ok": False, "error": "No active operation to undo."}
        rev = self.store.revoke_op(target_op)
        self.store.save()
        return {"ok": True, "op_id": target_op, "revoked": rev, "stats": self.store.stats()}


def lint_markdown_dir(directory: str | Path, stale_days: int = 30) -> dict[str, Any]:
    """Scan a local Markdown / Obsidian directory and run deterministic L001-L007 & SYS-* checks."""
    mgr = PersistentVaultManager(directory)
    sync_info = mgr.sync()
    compiled = compile_memory_graph(mgr.store, graph_edges=mgr.edges, stale_days=stale_days)
    return {
        "directory": sync_info["directory"],
        "files_scanned": sync_info["files_scanned"],
        "stale_days": stale_days,
        **compiled,
    }


def explain_vault_query(directory: str | Path, query: str, top_k: int = 5, exclude_dirs: set[str] | list[str] | None = None, state_dir: str | Path | None = None) -> dict[str, Any]:
    """Compare naive char TF-IDF vs Stateful Frontier + KL-UOT on a real query with file:line evidence."""
    mgr = PersistentVaultManager(directory, exclude_dirs=exclude_dirs, state_dir=state_dir)
    mgr.sync()
    q_tokens = {w.lower() for w in re.findall(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u4e00-\u9fff]{2,}", query) if len(w) >= 2}

    naive_top = _naive_vector_top_k(query, mgr.nodes, k=top_k)
    naive_keys = {n["key"] for n in naive_top}
    res = stateful_prune(query, mgr.nodes, frontier=mgr.store, edges=mgr.edges, enable_split=False)
    res["kept"] = res["kept"][:top_k]
    kept_keys = {x["key"] for x in res["kept"]}
    score_map = {x["key"]: x.get("score", 0.0) for x in res["kept"]}

    kept_items, dropped_state, dropped_pruned = [], [], []
    for nd in mgr.nodes:
        k = nd["key"]
        raw_text = nd["raw_text"]
        if not raw_text and (k in kept_keys or k in naive_keys):
            try:
                raw_text = Path(nd["path"]).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                raw_text = nd["content"]
        ev = _find_evidence_line(raw_text or nd["content"], q_tokens, nd["aspect"], nd["dormant"])
        rec = {
            "key": k,
            "rel_path": nd["rel_path"],
            "aspect": nd["aspect"],
            "dormant": nd["dormant"],
            "line": ev["line"],
            "snippet": ev["snippet"],
        }
        if k in kept_keys:
            rec["score"] = round(float(score_map.get(k, 0.0)), 4)
            kept_items.append(rec)
        elif not mgr.store.is_active(k):
            rec["reason"] = f"Excluded by MemFSM state (aspect={nd['aspect']}, dormant={nd['dormant']})"
            dropped_state.append(rec)
        elif any(n["key"] == k for n in naive_top) or len(dropped_pruned) < 5:
            rec["reason"] = "Active note dropped by KL-UOT mass pruning"
            dropped_pruned.append(rec)

    kept_items.sort(key=lambda x: x["score"], reverse=True)
    return {
        "directory": str(mgr.root),
        "query": query,
        "naive_tfidf_top_k": [{"key": n["key"], "rel_path": n["rel_path"], "aspect": n["aspect"]} for n in naive_top],
        "kept": kept_items,
        "dropped_state": dropped_state,
        "dropped_pruned": dropped_pruned,
    }
