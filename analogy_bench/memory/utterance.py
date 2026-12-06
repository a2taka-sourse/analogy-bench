"""Cross-lingual (EN/JA) Read/Write Utterance Splitter with structural entity guard."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Sequence

_SENT_SPLIT_RE = re.compile(r"[。！？!?\n]+")
_CLAUSE_SPLIT_RE = re.compile(r"[、,;]|けど|だけど|ので|が(?=[^\s])|\bbut\b|\bso\b|\band now\b", re.I)

_CLOSE_EN_RE = re.compile(
    r"(?P<ent>[A-Za-z0-9_\-\s]{2,40}?)\s+(?:is|was|has been|are)?\s*(?:already\s+)?(?:done|finished|completed|wrapped up|dropped|deprecated|archived|shipped)\b",
    re.I,
)
_CLOSE_JA_RE = re.compile(
    r"(?P<ent>[A-Za-z0-9_\-\u3040-\u30ff\u4e00-\u9fff]{2,32}?)(?:は|を|が)?(?:もう|すでに)?(?:終わった|完了した|完了|終了|ボツ|廃止|リリース済み)"
)
_DORMANT_EN_RE = re.compile(
    r"(?P<ent>[A-Za-z0-9_\-\s]{2,40}?)\s+(?:is|was)?\s*(?:paused|on hold|shelved|frozen)\b",
    re.I,
)
_DORMANT_JA_RE = re.compile(
    r"(?P<ent>[A-Za-z0-9_\-\u3040-\u30ff\u4e00-\u9fff]{2,32}?)(?:は|を|が)?(?:保留|中断|凍結|休眠)"
)
_MIGRATE_EN_RE = re.compile(
    r"(?:migrated|switched|moved)\s+from\s+(?P<old>[A-Za-z0-9_\-\s]{2,32}?)\s+to\s+(?P<new>[A-Za-z0-9_\-\s]{2,32})",
    re.I,
)
_MIGRATE_JA_RE = re.compile(
    r"(?P<old>[A-Za-z0-9_\-\u3040-\u30ff\u4e00-\u9fff]{2,24}?)(?:から)(?P<new>[A-Za-z0-9_\-\u3040-\u30ff\u4e00-\u9fff]{2,24}?)(?:に移行|へ移行|に切り替え)"
)

_QUESTION_CUE_RE = re.compile(
    r"[?？]$|^(?:what|which|how|why|where|when|should|can|could|is|are|do|does)\b|何|どれ|どう|なぜ|次|教えて|かな$|っけ$",
    re.I,
)
_HISTORICAL_RE = re.compile(r"\b(?:previously|before|history|old|earlier|archive)\b|以前|過去|履歴|昔", re.I)
_STRIP_UPDATE_WORDS_RE = re.compile(
    r"(?:is|was|has been|already)?\s*(?:done|finished|completed|dropped|deprecated|paused|on hold)|(?:は|を|が)?(?:もう|すでに)?(?:終わった|完了した|完了|終了|ボツ|廃止|保留|中断)",
    re.I,
)


def _resolve_entity(raw_ent: str, known_entities: Sequence[str] | None) -> str | None:
    cand = unicodedata.normalize("NFKC", raw_ent or "").strip(" 　\"'`")
    if len(cand) < 2:
        return None
    if not known_entities:
        return cand
    cand_low = cand.lower()
    # Exact match first
    for k in known_entities:
        if unicodedata.normalize("NFKC", k).strip().lower() == cand_low:
            return k
    # Substring / containment match (structural guard against hallucinated entities)
    for k in known_entities:
        k_low = unicodedata.normalize("NFKC", k).strip().lower()
        if len(k_low) >= 3 and (k_low in cand_low or cand_low in k_low):
            return k
    return None


def parse_utterance(
    text: str,
    known_entities: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Split an utterance into synchronous state UPDATEs and a clean search QUESTION."""
    raw = text or ""
    norm = unicodedata.normalize("NFKC", raw).strip()
    updates: list[dict[str, str]] = []
    questions: list[str] = []
    clauses_log: list[dict[str, str]] = []

    for sent in _SENT_SPLIT_RE.split(norm):
        sent = sent.strip()
        if not sent:
            continue
        for clause in _CLAUSE_SPLIT_RE.split(sent):
            clause = clause.strip()
            if not clause:
                continue
            is_q = bool(_QUESTION_CUE_RE.search(clause))

            m_mig = _MIGRATE_EN_RE.search(clause) or _MIGRATE_JA_RE.search(clause)
            if m_mig and not is_q:
                old_ent = _resolve_entity(m_mig.group("old"), known_entities)
                new_ent = _resolve_entity(m_mig.group("new"), known_entities)
                if old_ent:
                    updates.append({"action": "close", "entity": old_ent, "aspect": "DONE", "span": m_mig.group(0)})
                    clauses_log.append({"clause": clause, "kind": "UPDATE", "entity": old_ent})
                    if new_ent:
                        clauses_log[-1]["migrated_to"] = new_ent
                    continue

            m_close = _CLOSE_EN_RE.search(clause) or _CLOSE_JA_RE.search(clause)
            if m_close and not is_q:
                ent = _resolve_entity(m_close.group("ent"), known_entities)
                if ent:
                    updates.append({"action": "close", "entity": ent, "aspect": "DONE", "span": m_close.group(0)})
                    clauses_log.append({"clause": clause, "kind": "UPDATE", "entity": ent})
                    continue

            m_dorm = _DORMANT_EN_RE.search(clause) or _DORMANT_JA_RE.search(clause)
            if m_dorm and not is_q:
                ent = _resolve_entity(m_dorm.group("ent"), known_entities)
                if ent:
                    updates.append({"action": "dormant", "entity": ent, "aspect": "WIP", "span": m_dorm.group(0)})
                    clauses_log.append({"clause": clause, "kind": "UPDATE", "entity": ent})
                    continue

            questions.append(clause)
            clauses_log.append({"clause": clause, "kind": "QUESTION"})

    query = " ".join(questions).strip()
    if not query:
        cleaned = _STRIP_UPDATE_WORDS_RE.sub(" ", norm)
        for u in updates:
            cleaned = re.sub(re.escape(u["entity"]), " ", cleaned, flags=re.I)
        query = " ".join(cleaned.split()).strip() or norm

    exclude_entities = list(dict.fromkeys(u["entity"] for u in updates))
    intent = "HISTORICAL" if _HISTORICAL_RE.search(query) else "CURRENT"
    return {
        "raw": raw,
        "updates": updates,
        "query": query,
        "query_intent": intent,
        "exclude_entities": exclude_entities,
        "clauses": clauses_log,
    }
