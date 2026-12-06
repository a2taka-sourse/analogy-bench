"""Individual quantitative metrics for Pillar B (never collapsed into a weighted sum)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .pool import tokenize_words

FUNCTION_WORDS = {
    "the", "a", "an", "and", "or", "but", "if", "when", "while", "because", "thus", "yet",
    "to", "of", "in", "on", "at", "by", "for", "from", "with", "into", "against", "under",
    "is", "are", "was", "were", "be", "been", "being", "have", "hath", "has", "do", "does",
    "shall", "will", "can", "may", "not", "no", "all", "every", "each", "this", "that",
    "these", "those", "i", "thou", "thee", "his", "her", "its", "our", "we", "you", "they",
}


def _lcs_length(a: list[str], b: list[str]) -> int:
    if not a or not b:
        return 0
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            if x == y:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def _word_levenshtein(a: list[str], b: list[str]) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    dp = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev = dp[0]
        dp[0] = i
        for j, y in enumerate(b, 1):
            cur = dp[j]
            cost = 0 if x == y else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return dp[-1]


def _js_divergence(toks_a: list[str], toks_b: list[str]) -> float:
    if not toks_a or not toks_b:
        return 1.0
    ca, cb = Counter(toks_a), Counter(toks_b)
    vocab = set(ca.keys()) | set(cb.keys())
    na, nb = sum(ca.values()), sum(cb.values())
    p = np.array([ca[w] / na for w in vocab], dtype=np.float64)
    q = np.array([cb[w] / nb for w in vocab], dtype=np.float64)
    m = 0.5 * (p + q)
    kl_pm = float(np.sum(np.where(p > 0, p * np.log2(np.maximum(p, 1e-12) / np.maximum(m, 1e-12)), 0.0)))
    kl_qm = float(np.sum(np.where(q > 0, q * np.log2(np.maximum(q, 1e-12) / np.maximum(m, 1e-12)), 0.0)))
    return round(min(1.0, max(0.0, 0.5 * (kl_pm + kl_qm))), 4)


def _avg_sentence_len(text: str) -> float:
    sents = [s.strip() for s in re.split(r"[.!?;:]+", text) if s.strip()]
    if not sents:
        return float(len(tokenize_words(text)))
    return round(sum(len(tokenize_words(s)) for s in sents) / len(sents), 2)


def compute_text_metrics(
    reconstructed_text: str,
    original_text: str,
    pool_tokens: list[str],
    gold_tokens: list[str] | None = None,
) -> dict[str, Any]:
    """Compute individual quantitative metrics without any arbitrary weighted aggregate."""
    orig_toks = gold_tokens if gold_tokens is not None else tokenize_words(original_text)
    recon_toks = tokenize_words(reconstructed_text)

    orig_set = set(orig_toks)
    recon_set = set(recon_toks)
    pool_set = set(pool_tokens)
    noise_set = pool_set - orig_set

    inter = len(orig_set & recon_set)
    union = len(orig_set | recon_set)
    jaccard = inter / max(1, union)
    precision = inter / max(1, len(recon_set))
    recall = inter / max(1, len(orig_set))
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    lcs = _lcs_length(recon_toks, orig_toks)
    r_prec = lcs / max(1, len(recon_toks))
    r_rec = lcs / max(1, len(orig_toks))
    rouge_l = (2 * r_prec * r_rec / (r_prec + r_rec)) if (r_prec + r_rec) > 0 else 0.0

    edit_dist = _word_levenshtein(recon_toks, orig_toks)
    norm_edit_sim = 1.0 - (edit_dist / max(1, len(recon_toks), len(orig_toks)))

    jsd = _js_divergence(recon_toks, orig_toks)

    if recon_toks and orig_toks:
        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4))
        mat = vec.fit_transform([" ".join(orig_toks), " ".join(recon_toks)])
        tfidf_cos = float((mat[0] @ mat[1].T).toarray()[0, 0])
    else:
        tfidf_cos = 0.0

    orig_func = sum(1 for w in orig_toks if w in FUNCTION_WORDS) / max(1, len(orig_toks))
    recon_func = sum(1 for w in recon_toks if w in FUNCTION_WORDS) / max(1, len(recon_toks))
    orig_slen = _avg_sentence_len(original_text)
    recon_slen = _avg_sentence_len(reconstructed_text)
    style_l1_delta = abs(orig_func - recon_func) + abs(orig_slen - recon_slen) / max(1.0, orig_slen)

    pool_copy_ratio = sum(1 for w in recon_toks if w in pool_set) / max(1, len(recon_toks))
    noise_leak_rate = sum(1 for w in recon_toks if w in noise_set) / max(1, len(recon_toks))

    return {
        "jaccard": round(jaccard, 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "rouge_l": round(rouge_l, 4),
        "norm_edit_similarity": round(max(0.0, norm_edit_sim), 4),
        "js_divergence": jsd,
        "tfidf_cosine": round(tfidf_cos, 4),
        "pool_copy_ratio": round(pool_copy_ratio, 4),
        "noise_leak_rate": round(noise_leak_rate, 4),
        "output_word_ratio": round(len(recon_toks) / max(1, len(orig_toks)), 3),
        "style_metrics": {
            "orig_avg_sent_len": orig_slen,
            "recon_avg_sent_len": recon_slen,
            "orig_func_ratio": round(orig_func, 3),
            "recon_func_ratio": round(recon_func, 3),
            "style_l1_delta": round(style_l1_delta, 3),
        },
    }
