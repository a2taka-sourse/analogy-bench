"""MemFSM 2-bit Bi-Temporal Frontier Store with Cascade Undo."""

from __future__ import annotations

import datetime
import hashlib
import json
import uuid
from pathlib import Path
from typing import Any

CLOSED_ASPECTS = {"DONE", "CLIP", "CLASS"}
VALID_ASPECTS = {"WIP", "DONE", "FACT", "TEMP", "CLIP", "CLASS", "CONTEST"}


def _now_iso() -> str:
    return datetime.datetime.now(tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha1_short(text: str) -> str:
    return hashlib.sha1((text or "").encode("utf-8", errors="ignore")).hexdigest()[:12]


class MemFSMFrontierStore:
    """Non-destructive bi-temporal store separating V_event (aspect) and V_time (dormant)."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.entries: list[dict[str, Any]] = []
        self.ops_log: list[dict[str, Any]] = []
        self.unknown_keys: set[str] = set()
        self._title_index: dict[str, set[str]] = {}
        if self.path is not None and self.path.exists():
            self._load()

    def _load(self) -> None:
        if self.path is None or not self.path.exists():
            return
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self.entries = list(raw.get("entries", []))
                self.ops_log = list(raw.get("ops_log", []))
            elif isinstance(raw, list):
                self.entries = list(raw)
        except Exception:
            self.entries = []
            self.ops_log = []
        self._rebuild_title_index()

    def save(self) -> Path | None:
        if self.path is None:
            return None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 2, "entries": self.entries, "ops_log": self.ops_log}
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.path

    def _rebuild_title_index(self) -> None:
        index: dict[str, set[str]] = {}
        for e in self.entries:
            if e.get("revoked"):
                continue
            key = e.get("key", "")
            if not key:
                continue
            aliases = {key, e.get("title", ""), Path(key).stem}
            for alias in aliases:
                norm = (alias or "").strip().lower()
                if norm:
                    index.setdefault(norm, set()).add(key)
        self._title_index = index

    def _active_for_key(self, key: str) -> dict[str, Any] | None:
        for e in reversed(self.entries):
            if e.get("key") == key and not e.get("revoked") and e.get("invalid_at") is None:
                return e
        return None

    def _latest_for_key(self, key: str) -> dict[str, Any] | None:
        for e in reversed(self.entries):
            if e.get("key") == key and not e.get("revoked"):
                return e
        return None

    def upsert_active(
        self,
        key: str,
        content: str,
        aspect: str = "WIP",
        title: str = "",
        doc_type: str = "note",
        dormant: bool = False,
        tags: list[str] | None = None,
        links: list[str] | None = None,
        reason: str = "ingest",
        caused_by_op: str | None = None,
        updated_at: str | None = None,
        last_changed_days: int = 0,
    ) -> dict[str, Any]:
        if aspect not in VALID_ASPECTS:
            aspect = "WIP"
        now = _now_iso()
        upd = updated_at or now
        cur = self._active_for_key(key)
        latest = self._latest_for_key(key)
        prev = cur or latest

        if (
            cur is not None
            and cur["content"] == content
            and cur["aspect"] == aspect
            and bool(cur.get("dormant", False)) == bool(dormant)
            and (tags is None or cur.get("tags") == list(tags))
        ):
            if title and not cur.get("title"):
                cur["title"] = title
                self._rebuild_title_index()
            return cur

        new_id = f"fr_{uuid.uuid4().hex[:10]}"
        supersedes_id = None
        if cur is not None:
            cur["invalid_at"] = now
            cur["superseded_by_id"] = new_id
            supersedes_id = cur["id"]
        elif prev is not None and prev.get("invalid_at") is None:
            prev["invalid_at"] = now
            prev["superseded_by_id"] = new_id
            supersedes_id = prev["id"]

        entry = {
            "id": new_id,
            "key": key,
            "title": title or (prev.get("title", "") if prev else key),
            "content": content,
            "doc_type": doc_type or (prev.get("doc_type", "note") if prev else "note"),
            "aspect": aspect,
            "dormant": bool(dormant),
            "valid_at": now,
            "invalid_at": None if aspect not in CLOSED_ASPECTS else now,
            "created_at": now,
            "updated_at": upd,
            "supersedes_id": supersedes_id,
            "superseded_by_id": None,
            "caused_by_op": caused_by_op,
            "reason": reason,
            "tags": list(tags) if tags is not None else list(prev.get("tags", []) if prev else []),
            "links": list(links) if links is not None else list(prev.get("links", []) if prev else []),
            "last_changed_days": int(last_changed_days),
            "content_hash": _sha1_short(content),
            "revoked": False,
        }
        self.entries.append(entry)
        self._rebuild_title_index()
        return entry

    def close_entry(
        self,
        key: str,
        new_aspect: str = "DONE",
        reason: str = "closed",
        caused_by_op: str | None = None,
    ) -> dict[str, Any]:
        if new_aspect not in CLOSED_ASPECTS:
            new_aspect = "DONE"
        now = _now_iso()
        cur = self._active_for_key(key) or self._latest_for_key(key)
        if cur is None:
            return self.upsert_active(
                key=key,
                content=key,
                aspect=new_aspect,
                reason=reason,
                caused_by_op=caused_by_op,
            )
        new_id = f"fr_{uuid.uuid4().hex[:10]}"
        if cur.get("invalid_at") is None:
            cur["invalid_at"] = now
        cur["superseded_by_id"] = new_id
        closed = {
            "id": new_id,
            "key": key,
            "title": cur.get("title", key),
            "content": cur["content"],
            "doc_type": cur.get("doc_type", "note"),
            "aspect": new_aspect,
            "dormant": False,
            "valid_at": now,
            "invalid_at": now,
            "created_at": now,
            "updated_at": cur.get("updated_at", now),
            "supersedes_id": cur["id"],
            "superseded_by_id": None,
            "caused_by_op": caused_by_op,
            "reason": reason,
            "tags": list(cur.get("tags", [])),
            "links": list(cur.get("links", [])),
            "last_changed_days": int(cur.get("last_changed_days", 0)),
            "content_hash": cur.get("content_hash", _sha1_short(cur["content"])),
            "revoked": False,
        }
        self.entries.append(closed)
        self._rebuild_title_index()
        return closed

    def mark_dormant(
        self,
        key: str,
        dormant: bool = True,
        reason: str = "stale_timeout",
        caused_by_op: str | None = None,
    ) -> dict[str, Any]:
        """Toggle V_time (dormant) without marking the entry DONE."""
        cur = self._latest_for_key(key)
        if cur is None:
            return self.upsert_active(
                key=key,
                content=key,
                aspect="WIP",
                dormant=dormant,
                reason=reason,
                caused_by_op=caused_by_op,
            )
        aspect = cur["aspect"] if cur["aspect"] not in CLOSED_ASPECTS else "WIP"
        return self.upsert_active(
            key=key,
            content=cur["content"],
            aspect=aspect,
            title=cur.get("title", key),
            doc_type=cur.get("doc_type", "note"),
            dormant=dormant,
            tags=list(cur.get("tags", [])),
            links=list(cur.get("links", [])),
            reason=reason,
            caused_by_op=caused_by_op,
            updated_at=cur.get("updated_at"),
            last_changed_days=int(cur.get("last_changed_days", 0)),
        )

    def mark_contest(
        self,
        key: str,
        reason: str = "user_unsure",
        caused_by_op: str | None = None,
    ) -> dict[str, Any]:
        cur = self._latest_for_key(key)
        if cur is None:
            return self.upsert_active(
                key=key,
                content=key,
                aspect="CONTEST",
                reason=reason,
                caused_by_op=caused_by_op,
            )
        return self.upsert_active(
            key=key,
            content=cur["content"],
            aspect="CONTEST",
            title=cur.get("title", key),
            doc_type=cur.get("doc_type", "note"),
            dormant=False,
            tags=list(cur.get("tags", [])),
            links=list(cur.get("links", [])),
            reason=reason,
            caused_by_op=caused_by_op,
            updated_at=cur.get("updated_at"),
            last_changed_days=int(cur.get("last_changed_days", 0)),
        )

    def apply_operation(
        self,
        actions: list[dict[str, Any]],
        reason: str = "doctor",
        op_id: str | None = None,
    ) -> dict[str, Any]:
        """Apply a batch of state transitions atomically under one caused_by_op ID."""
        oid = op_id or f"op_{uuid.uuid4().hex[:8]}"
        affected: list[dict[str, Any]] = []
        for act in actions:
            op = act.get("op", "close")
            key = str(act.get("key", ""))
            if not key:
                continue
            r = str(act.get("reason", reason))
            if op == "close":
                ent = self.close_entry(key, new_aspect=str(act.get("aspect", "DONE")), reason=r, caused_by_op=oid)
            elif op == "dormant":
                ent = self.mark_dormant(key, dormant=bool(act.get("dormant", True)), reason=r, caused_by_op=oid)
            elif op == "contest":
                ent = self.mark_contest(key, reason=r, caused_by_op=oid)
            elif op == "keep_wip":
                cur = self._latest_for_key(key)
                ent = self.upsert_active(
                    key=key,
                    content=cur["content"] if cur else key,
                    aspect="WIP",
                    title=cur.get("title", key) if cur else key,
                    doc_type=cur.get("doc_type", "note") if cur else "note",
                    dormant=False,
                    tags=act.get("tags", cur.get("tags", []) if cur else []),
                    links=cur.get("links", []) if cur else [],
                    reason=r,
                    caused_by_op=oid,
                    updated_at=cur.get("updated_at") if cur else None,
                    last_changed_days=int(cur.get("last_changed_days", 0)) if cur else 0,
                )
            elif op == "upsert":
                cur = self._latest_for_key(key)
                ent = self.upsert_active(
                    key=key,
                    content=str(act.get("content", cur["content"] if cur else key)),
                    aspect=str(act.get("aspect", "WIP")),
                    title=str(act.get("title", cur.get("title", key) if cur else key)),
                    doc_type=str(act.get("doc_type", cur.get("doc_type", "note") if cur else "note")),
                    dormant=bool(act.get("dormant", False)),
                    tags=act.get("tags", cur.get("tags", []) if cur else []),
                    links=act.get("links", cur.get("links", []) if cur else []),
                    reason=r,
                    caused_by_op=oid,
                )
            else:
                continue
            affected.append({"key": key, "op": op, "entry_id": ent["id"], "aspect": ent["aspect"], "dormant": ent["dormant"]})

        op_record = {
            "op_id": oid,
            "timestamp": _now_iso(),
            "reason": reason,
            "affected": affected,
            "revoked": False,
        }
        self.ops_log.append(op_record)
        self.save()
        return op_record

    def revoke_op(self, op_id: str, reason: str = "user_undo") -> dict[str, Any]:
        """Cascade rollback all entries created by op_id (including L007 derived changes)."""
        now = _now_iso()
        by_id = {e["id"]: e for e in self.entries}
        reverted = 0
        restored_keys: list[str] = []

        for e in reversed(self.entries):
            if e.get("caused_by_op") == op_id and not e.get("revoked"):
                e["revoked"] = True
                e["invalid_at"] = now
                e["reason"] = f"{e.get('reason', '')}|revoked:{reason}".strip("|")
                prev_id = e.get("supersedes_id")
                if prev_id and prev_id in by_id:
                    prev = by_id[prev_id]
                    if prev.get("aspect") not in CLOSED_ASPECTS:
                        prev["invalid_at"] = None
                    prev["superseded_by_id"] = None
                reverted += 1
                if e["key"] not in restored_keys:
                    restored_keys.append(e["key"])

        for op_rec in self.ops_log:
            if op_rec.get("op_id") == op_id:
                op_rec["revoked"] = True
                op_rec["revoked_at"] = now

        self._rebuild_title_index()
        self.save()
        return {"op_id": op_id, "reverted_count": reverted, "restored_keys": list(reversed(restored_keys))}

    def latest_by_key(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for e in self.entries:
            if e.get("revoked"):
                continue
            out[e["key"]] = e
        return out

    def active_frontier(self, include_dormant: bool = False) -> list[dict[str, Any]]:
        latest = self.latest_by_key()
        out: list[dict[str, Any]] = []
        for e in latest.values():
            if e.get("aspect") in CLOSED_ASPECTS:
                continue
            if e.get("invalid_at") is not None:
                continue
            if not include_dormant and e.get("dormant"):
                continue
            out.append(e)
        return out

    def is_active(self, key: str, include_dormant: bool = False) -> bool:
        latest = self.latest_by_key()
        matched: set[str] = set()
        if key in latest:
            matched.add(key)
        matched |= self._title_index.get(key.strip().lower(), set())
        if not matched:
            self.unknown_keys.add(key)
            return True
        for k in matched:
            e = latest.get(k)
            if e is None:
                continue
            if e.get("aspect") in CLOSED_ASPECTS or e.get("invalid_at") is not None:
                continue
            if not include_dormant and e.get("dormant"):
                continue
            return True
        return False

    def stats(self) -> dict[str, int]:
        latest = self.latest_by_key()
        active = 0
        closed = 0
        dormant = 0
        contest = 0
        for e in latest.values():
            if e.get("aspect") in CLOSED_ASPECTS or e.get("invalid_at") is not None:
                closed += 1
            elif e.get("dormant"):
                dormant += 1
            elif e.get("aspect") == "CONTEST":
                contest += 1
                active += 1
            else:
                active += 1
        return {
            "total": len(latest),
            "active": active,
            "closed": closed,
            "dormant": dormant,
            "contest": contest,
            "unknown_keys": len(self.unknown_keys),
            "ops_count": len(self.ops_log),
        }

    def to_dict(self) -> dict[str, Any]:
        latest = self.latest_by_key()
        return {
            "nodes": list(latest.values()),
            "stats": self.stats(),
            "ops_log": list(reversed(self.ops_log[-20:])),
        }
