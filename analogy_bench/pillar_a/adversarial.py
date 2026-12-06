"""Adversarial Discriminator vs Generator Curriculum for Cross-Domain Analogies."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from ..math_core import bipartite_mechanism_similarity

_MECH_AXES = ["feedback", "buffer", "threshold", "routing", "isolation", "measurement"]

_CORPUS_NODES: list[dict[str, Any]] = [
    {"id": "hyd_sluice", "title": "Harbor Counterweight Sluice", "domain": "hydraulics", "mech": [1, 1, 1, 0, 0, 1], "surf": [1, 0, 0, 0, 0, 0]},
    {"id": "dist_backpressure", "title": "Token-Bucket Backpressure", "domain": "distributed", "mech": [1, 1, 1, 1, 0, 1], "surf": [0, 1, 0, 0, 0, 0]},
    {"id": "bio_slime", "title": "Physarum Vein Pruning", "domain": "biology", "mech": [1, 0, 0, 1, 1, 1], "surf": [0, 0, 1, 0, 0, 0]},
    {"id": "net_bgp", "title": "BGP Multipath Rerouting", "domain": "networking", "mech": [1, 0, 0, 1, 1, 1], "surf": [0, 1, 0, 0, 0, 0]},
    {"id": "comp_pipeline", "title": "5-Stage CPU Pipeline", "domain": "architecture", "mech": [0, 1, 0, 1, 0, 0], "surf": [0, 1, 0, 0, 0, 0]},
    {"id": "therm_kiln", "title": "Staggered Heat-Recovery Kiln", "domain": "thermodynamics", "mech": [0, 1, 0, 1, 0, 0], "surf": [1, 0, 0, 0, 0, 0]},
    {"id": "acoust_damp", "title": "Helmholtz Acoustic Damper", "domain": "acoustics", "mech": [1, 1, 1, 0, 1, 0], "surf": [0, 0, 0, 1, 0, 0]},
    {"id": "log_crossdock", "title": "Cross-Docking Buffer Hub", "domain": "logistics", "mech": [0, 1, 1, 1, 0, 0], "surf": [0, 0, 0, 0, 1, 0]},
    {"id": "decoy_cloud", "title": "Enterprise Cloud Dashboard", "domain": "distributed", "mech": [0, 0, 0, 0, 0, 1], "surf": [0, 1, 0, 0, 0, 0]},
    {"id": "decoy_pottery", "title": "Artisan Ceramic Glaze", "domain": "thermodynamics", "mech": [0, 0, 0, 0, 0, 0], "surf": [1, 0, 0, 0, 0, 0]},
    {"id": "decoy_mushroom", "title": "Culinary Portobello Cellar", "domain": "biology", "mech": [0, 0, 0, 0, 0, 0], "surf": [0, 0, 1, 0, 0, 0]},
    {"id": "comp_gc", "title": "Generational Write Barrier", "domain": "compilers", "mech": [0, 1, 1, 1, 1, 0], "surf": [0, 1, 0, 0, 0, 0]},
]


def run_adversarial_curriculum(
    seed: int = 42,
    feedback: list[dict[str, Any]] | None = None,
    top_k: int = 8,
) -> dict[str, Any]:
    """Train Discriminator D(realism + 5x human feedback) vs Generator G(novelty + farness)."""
    n = len(_CORPUS_NODES)
    M = np.array([nd["mech"] for nd in _CORPUS_NODES], dtype=np.float64)
    S = np.array([nd["surf"] for nd in _CORPUS_NODES], dtype=np.float64)
    W_mech = bipartite_mechanism_similarity(M, M)
    W_surf = bipartite_mechanism_similarity(S, S)

    fire_rate = M.mean(axis=0)
    fb_map: dict[tuple[str, str], int] = {}
    for fb in (feedback or []):
        a, b = str(fb.get("a", "")), str(fb.get("b", ""))
        rating = str(fb.get("rating", ""))
        if a and b and rating in ("good", "bad"):
            pair = tuple(sorted((a, b)))
            fb_map[pair] = 1 if rating == "good" else 0

    feats: list[np.ndarray] = []
    meta: list[tuple[int, int, bool, float]] = []
    X_tr: list[np.ndarray] = []
    y_tr: list[int] = []
    sw: list[float] = []

    for i in range(n):
        for j in range(i + 1, n):
            w_m = float(W_mech[i, j])
            w_s = float(W_surf[i, j])
            far = 1.0 - w_s
            contrib = M[i] * M[j]
            novelty = float(np.sum((1.0 - fire_rate) * contrib))
            feat = np.concatenate([[w_m, w_s, far, novelty], contrib])
            feats.append(feat)
            same_dom = _CORPUS_NODES[i]["domain"] == _CORPUS_NODES[j]["domain"]
            meta.append((i, j, same_dom, novelty))

            pair_key = tuple(sorted((_CORPUS_NODES[i]["id"], _CORPUS_NODES[j]["id"])))
            if pair_key in fb_map:
                X_tr.append(feat)
                y_tr.append(fb_map[pair_key])
                sw.append(5.0)
            elif not same_dom and w_m >= 0.60 and w_s <= 0.25:
                X_tr.append(feat)
                y_tr.append(1)
                sw.append(1.0)
            elif (same_dom and w_s >= 0.50 and w_m < 0.40) or w_m < 0.20:
                X_tr.append(feat)
                y_tr.append(0)
                sw.append(1.0)

    X_all = np.vstack(feats)
    clf = LogisticRegression(C=1.0, max_iter=300, random_state=seed)
    clf.fit(np.vstack(X_tr), np.asarray(y_tr, dtype=int), sample_weight=np.asarray(sw, dtype=np.float64))
    d_probs = clf.predict_proba(X_all)[:, 1]
    train_acc = float(clf.score(np.vstack(X_tr), np.asarray(y_tr, dtype=int), sample_weight=np.asarray(sw, dtype=np.float64)))

    candidates: list[dict[str, Any]] = []
    hard_decoys: list[dict[str, Any]] = []
    for idx_p, (i, j, same_dom, novelty) in enumerate(meta):
        w_m = float(W_mech[i, j])
        w_s = float(W_surf[i, j])
        d_p = float(d_probs[idx_p])
        far = 1.0 - w_s
        g_score = 0.50 * d_p + 0.30 * far + 0.20 * min(1.0, novelty)
        pair_key = tuple(sorted((_CORPUS_NODES[i]["id"], _CORPUS_NODES[j]["id"])))
        row = {
            "a": _CORPUS_NODES[i]["id"],
            "a_title": _CORPUS_NODES[i]["title"],
            "a_domain": _CORPUS_NODES[i]["domain"],
            "b": _CORPUS_NODES[j]["id"],
            "b_title": _CORPUS_NODES[j]["title"],
            "b_domain": _CORPUS_NODES[j]["domain"],
            "gan_score": round(g_score, 4),
            "discriminator_p": round(d_p, 4),
            "mech_sim": round(w_m, 4),
            "surface_sim": round(w_s, 4),
            "novelty": round(novelty, 4),
            "human_rated": fb_map.get(pair_key),
        }
        if not same_dom and w_m > 0.35:
            candidates.append(row)
        if w_s >= 0.50 and w_m < 0.40:
            hard_decoys.append(row)

    candidates.sort(key=lambda x: -x["gan_score"])
    hard_decoys.sort(key=lambda x: -x["surface_sim"])
    blindspots = [{"mechanism": _MECH_AXES[k], "fire_rate": round(float(fire_rate[k]), 3)} for k in np.argsort(fire_rate)[:3]]

    return {
        "discriminator": {
            "n_feedback_used": len(fb_map),
            "train_acc": round(train_acc, 4),
            "n_pairs": len(meta),
        },
        "candidates": candidates[:top_k],
        "hard_decoys": hard_decoys[:4],
        "blindspot_mechanisms": blindspots,
    }
