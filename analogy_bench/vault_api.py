"""Local HTTP helpers for /api/vault/flash and /api/vault/clip."""
from __future__ import annotations
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote
from .memory import stateful_prune
from .vault_lint import PersistentVaultManager, _find_evidence_line


def handle_vault_flash(mgr: PersistentVaultManager, body: dict[str, Any]) -> dict[str, Any]:
    t0 = time.perf_counter()
    title = str(body.get("title") or "").strip()
    excerpt = str(body.get("excerpt") or "").strip()[:2000]
    top_k = max(1, min(8, int(body.get("top_k", 4))))
    query = f"{title} {excerpt[:400]}".strip() or "recent project"
    res = stateful_prune(query, mgr.nodes, frontier=mgr.store, edges=mgr.edges, enable_split=False, apply_updates=False)
    kept = sorted(res.get("kept", []), key=lambda x: float(x.get("score", 0.0)), reverse=True)[:top_k]
    node_by_key = {nd["key"]: nd for nd in mgr.nodes}
    q_tok = {w.lower() for w in re.findall(r"[A-Za-z0-9_]+|[\u3040-\u30ff\u4e00-\u9fff]{2,}", query) if len(w) >= 2}
    vname = mgr.root.name
    matches = []
    for item in kept:
        nd = node_by_key.get(item.get("key", ""))
        if not nd:
            continue
        raw = nd.get("raw_text") or ""
        if not raw:
            try:
                raw = Path(nd["path"]).read_text(encoding="utf-8", errors="ignore")
            except Exception:
                raw = nd.get("content", "")
        ev = _find_evidence_line(raw, q_tok, nd.get("aspect", "WIP"), bool(nd.get("dormant", False)))
        rel_no_ext = nd["rel_path"][:-3] if nd["rel_path"].endswith(".md") else nd["rel_path"]
        matches.append({
            "title": nd["title"], "rel_path": nd["rel_path"], "aspect": nd.get("aspect", "WIP"),
            "score": round(float(item.get("score", 0.0)), 4), "line": ev["line"], "snippet": ev["snippet"],
            "obsidian_uri": f"obsidian://open?vault={quote(vname)}&file={quote(rel_no_ext)}",
        })
    dropped_state = sum(1 for nd in mgr.nodes if not mgr.store.is_active(nd["key"]))
    return {"ok": True, "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1), "vault": vname, "total_notes": len(mgr.nodes), "dropped_state_count": dropped_state, "matches": matches}


def handle_vault_clip(mgr: PersistentVaultManager, body: dict[str, Any]) -> dict[str, Any]:
    url = str(body.get("url") or "").strip()
    title = str(body.get("title") or "untitled_clip").strip()
    sel = str(body.get("selection") or "").strip()
    pbody = str(body.get("body") or "").strip()[:30000]
    note = str(body.get("note") or "").strip()
    tags = ["web-clip", "imozuru"] + [str(t).strip() for t in (body.get("tags") or []) if str(t).strip()]
    now_dt = datetime.now()
    safe_t = re.sub(r'[\\/:*?"<>|\s]+', "_", title).strip("_")[:50] or "clip"
    rel_dir = Path("inbox") / "web_clips"
    out_dir = mgr.root / rel_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    fname = f"{now_dt.strftime('%Y%m%d_%H%M%S')}_{safe_t}.md"
    out_path = out_dir / fname
    lines = ["---", f"title: \"{title.replace('\"', '\\\"')}\"", f"source_url: \"{url}\"", f"captured_at: \"{now_dt.astimezone().isoformat(timespec='seconds')}\"", f"tags: [{', '.join(tags)}]", "---", "", f"# {title}", "", f"- 出典: {url}"]
    if note:
        lines.extend(["", "## メモ", "", note])
    if sel:
        lines.extend(["", "## 抜粋（原文）", "", sel])
    if pbody:
        lines.extend(["", "## 本文（原文保存）", "", pbody])
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    rel_posix = (rel_dir / fname).as_posix()
    return {"ok": True, "rel_path": rel_posix, "full_path": str(out_path), "obsidian_uri": f"obsidian://open?vault={quote(mgr.root.name)}&file={quote(rel_posix[:-3])}"}
