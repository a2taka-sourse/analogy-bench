"""Zero-GPU, deterministic Markdown / Obsidian directory linter using MemFSM + Memory Compiler."""

from __future__ import annotations

import hashlib
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .memory.compiler import compile_memory_graph
from .memory.frontier import MemFSMFrontierStore

_SKIP_DIRS = {".git", ".obsidian", "node_modules", "__pycache__", ".venv", "venv"}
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


def lint_markdown_dir(directory: str | Path, stale_days: int = 30) -> dict[str, Any]:
    """Scan a local Markdown / Obsidian directory and run deterministic L001-L007 & SYS-* checks."""
    root = Path(directory).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        raise FileNotFoundError(f"Directory not found: {root}")

    store = MemFSMFrontierStore()
    edges: list[tuple[str, str]] = []
    now = time.time()
    scanned = 0

    for md in sorted(root.rglob("*.md")):
        if any(part in _SKIP_DIRS for part in md.parts):
            continue
        scanned += 1
        rel = md.relative_to(root).as_posix()
        key = rel[:-3] if rel.endswith(".md") else rel
        text = md.read_text(encoding="utf-8", errors="ignore")
        stat = md.stat()
        age_days = max(0, int((now - stat.st_mtime) // 86400))
        updated_at = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d")

        tags = _TAG_RE.findall(text)
        links = [x.strip() for x in _LINK_RE.findall(text) if x.strip()]
        for lk in links:
            edges.append((key, lk))

        aspect = _infer_aspect(text, tags)
        store.upsert_active(
            key=key,
            title=md.stem,
            content=text[:2000],
            aspect=aspect,
            tags=tags,
            links=links,
            updated_at=updated_at,
            last_changed_days=age_days,
        )

    compiled = compile_memory_graph(store, graph_edges=edges, stale_days=stale_days)
    return {
        "directory": str(root),
        "files_scanned": scanned,
        "stale_days": stale_days,
        **compiled,
    }
