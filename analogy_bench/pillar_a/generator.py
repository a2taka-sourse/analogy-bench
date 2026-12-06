"""Independent typed directed relational graph generator for Pillar A.

Zero dependency on TRIZ 60 axes or obsidian-analogy-graph internal scores.
Supports:
- A1 (structural_mapping): cross-domain isomorphic motif discovery
- A2 (false_analogy): high-surface-similarity decoys vs low-surface true twins
- A3 (mechanism_synthesis): cross-domain multi-mechanism operator composition
- A5 (heldout_transfer): blind_test split with disjoint relation vocabulary
"""

from __future__ import annotations

import copy
import random
from typing import Any

import numpy as np

STANDARD_RELATIONS = ["flow", "gate", "inhibit", "buffer", "split", "merge", "feedback"]
HELDOUT_RELATIONS = ["pulse", "damp", "divert", "latch", "invert", "sync"]

OPERATOR_RULES: list[dict[str, Any]] = [
    {
        "op": "filter",
        "requires": "raw",
        "produces": "filtered",
        "signature_relations": ["split", "inhibit"],
        "description": "Separates signal from noise via split + inhibit",
    },
    {
        "op": "buffer",
        "requires": "filtered",
        "produces": "buffered",
        "signature_relations": ["flow", "buffer", "gate"],
        "description": "Stabilizes throughput via flow + buffer + gate",
    },
    {
        "op": "invert",
        "requires": "buffered",
        "produces": "inverted",
        "signature_relations": ["feedback", "inhibit"],
        "description": "Applies negative feedback phase inversion",
    },
    {
        "op": "route",
        "requires": "inverted",
        "produces": "routed",
        "signature_relations": ["split", "merge"],
        "description": "Recombines branched paths into target sink",
    },
]


def _make_domain_centroids(rng: np.random.Generator, n_domains: int, dim: int = 16) -> list[np.ndarray]:
    """Create nearly-orthogonal domain surface centroids."""
    centroids = []
    for d in range(n_domains):
        v = rng.normal(0.0, 0.25, size=dim)
        v[d % dim] += 2.5
        if d + 1 < dim:
            v[(d * 3 + 1) % dim] += 1.2
        v /= max(1e-12, float(np.linalg.norm(v)))
        centroids.append(v)
    return centroids


def _surface_vec(rng: np.random.Generator, centroid: np.ndarray, noise: float = 0.14) -> list[float]:
    v = centroid + rng.normal(0.0, noise, size=centroid.shape[0])
    v /= max(1e-12, float(np.linalg.norm(v)))
    return [round(float(x), 4) for x in v]


def _build_motif_edges(
    node_ids: list[str],
    relations: list[str],
    rng: random.Random,
    heldout: bool = False,
) -> list[dict[str, str]]:
    """Build a rich typed directed motif with branching, feedback, and sink/source roles."""
    k = len(node_ids)
    r0, r1, r2, r3, r4 = relations[0], relations[1], relations[2], relations[3], relations[4 % len(relations)]
    edges: list[dict[str, str]] = []
    if heldout:
        # Diamond + latch + 2-cycle motif for blind_test A5
        edges.append({"src": node_ids[0], "dst": node_ids[1], "rel": r0})
        edges.append({"src": node_ids[0], "dst": node_ids[2], "rel": r2})
        edges.append({"src": node_ids[1], "dst": node_ids[3], "rel": r3})
        edges.append({"src": node_ids[2], "dst": node_ids[3], "rel": r1})
        edges.append({"src": node_ids[3], "dst": node_ids[1], "rel": r4})  # feedback cycle
        if k >= 5:
            edges.append({"src": node_ids[3], "dst": node_ids[4], "rel": r0})
        if k >= 6:
            edges.append({"src": node_ids[4], "dst": node_ids[5], "rel": r2})
            edges.append({"src": node_ids[5], "dst": node_ids[2], "rel": r1})
    else:
        edges.append({"src": node_ids[0], "dst": node_ids[1], "rel": r0})
        edges.append({"src": node_ids[1], "dst": node_ids[2], "rel": r1})
        edges.append({"src": node_ids[1], "dst": node_ids[3], "rel": r2})
        edges.append({"src": node_ids[2], "dst": node_ids[4], "rel": r3})
        edges.append({"src": node_ids[3], "dst": node_ids[4], "rel": r4})
        edges.append({"src": node_ids[4], "dst": node_ids[1], "rel": relations[6 % len(relations)]})
        if k >= 6:
            edges.append({"src": node_ids[4], "dst": node_ids[5], "rel": r0})
    return edges


def _corrupt_to_decoy(
    edges: list[dict[str, str]],
    relations: list[str],
    rng: random.Random,
    decoy_type: str = "rewire",
) -> list[dict[str, str]]:
    """Create a false analogy: preserves local structure, but breaks global constraints.

    - rewire: 1-hop degree/relation-histogram preserving swap that breaks 2-hop paths & cycles.
    - flip_mutate: direction flip + relation mutation.
    """
    decoy = [dict(e) for e in edges]
    if decoy_type == "rewire" and len(decoy) >= 4:
        # Swap destinations of two edges with distinct src/dst to preserve 1-hop out-degree & relation histogram
        # while breaking 2-hop paths and cycle participation.
        e_a, e_b = decoy[1], decoy[-1]
        if e_a["dst"] != e_b["dst"]:
            decoy[1] = {"src": e_a["src"], "dst": e_b["dst"], "rel": e_a["rel"]}
            decoy[-1] = {"src": e_b["src"], "dst": e_a["dst"], "rel": e_b["rel"]}
            return decoy
    if len(decoy) >= 3:
        # Flip direction of a feedback/critical edge
        idx = len(decoy) - 1
        decoy[idx] = {"src": decoy[idx]["dst"], "dst": decoy[idx]["src"], "rel": decoy[idx]["rel"]}
    if len(decoy) >= 4:
        # Mutate a relation type to a conflicting one
        old_rel = decoy[2]["rel"]
        alts = [r for r in relations if r != old_rel]
        decoy[2]["rel"] = rng.choice(alts)
    return decoy


def generate_problem(
    family: str = "A1",
    seed: int = 42,
    split: str = "dev",
    difficulty: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate an independent synthetic graph benchmark instance."""
    diff = difficulty or {}
    n_domains = int(diff.get("n_domains", 5))
    n_decoys = int(diff.get("n_decoys", 3 if family in ("A2", "A5") else 2))
    motif_size = int(diff.get("motif_size", 5))
    missing_rate = float(diff.get("missing_rate", 0.0))

    if family == "A5":
        split = "blind_test"

    heldout = split == "blind_test" and family == "A5"
    relations = HELDOUT_RELATIONS if heldout else STANDARD_RELATIONS

    py_rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    centroids = _make_domain_centroids(np_rng, max(n_domains, 5), dim=16)

    raw_nodes: list[dict[str, Any]] = []
    raw_edges: list[dict[str, str]] = []
    candidate_subgraphs: list[dict[str, Any]] = []

    counter = 0

    def new_nid() -> str:
        nonlocal counter
        nid = f"n_{counter:03d}"
        counter += 1
        return nid

    if family in ("A1", "A2", "A5"):
        # Query motif in Domain D0
        q_nids = [new_nid() for _ in range(motif_size)]
        for nid in q_nids:
            raw_nodes.append({
                "id": nid,
                "domain": "D0",
                "surface_vec": _surface_vec(np_rng, centroids[0]),
            })
        q_edges = _build_motif_edges(q_nids, relations, py_rng, heldout=heldout)
        raw_edges.extend(q_edges)

        # True isomorphic twin in distant domain D_target (low surface similarity to D0!)
        t_dom_idx = n_domains - 1
        t_dom = f"D{t_dom_idx}"
        t_nids = [new_nid() for _ in range(motif_size)]
        for nid in t_nids:
            raw_nodes.append({
                "id": nid,
                "domain": t_dom,
                "surface_vec": _surface_vec(np_rng, centroids[t_dom_idx]),
            })
        t_edges = _build_motif_edges(t_nids, relations, py_rng, heldout=heldout)
        if missing_rate > 0.0 and len(t_edges) > 3:
            keep = max(3, int(round(len(t_edges) * (1.0 - missing_rate))))
            t_edges = t_edges[:keep]
        raw_edges.extend(t_edges)
        true_mapping = {q_nids[i]: t_nids[i] for i in range(motif_size)}
        true_cand_id = "cand_true_0"
        candidate_subgraphs.append({
            "candidate_id": true_cand_id,
            "domain": t_dom,
            "node_ids": list(t_nids),
            "edges": [dict(e) for e in t_edges],
            "_is_true": True,
        })

        # Decoy false analogies: HIGH surface similarity to D0, but broken global structure
        decoy_ids = []
        for d_idx in range(n_decoys):
            # Place decoys near D0 surface centroid so vector_sim is fooled!
            d_dom = "D0_near" if d_idx % 2 == 0 else f"D{1 + (d_idx % max(1, n_domains - 2))}"
            c_vec = centroids[0] if d_idx % 2 == 0 else (0.75 * centroids[0] + 0.25 * centroids[1 + (d_idx % max(1, n_domains - 2))])
            c_vec = c_vec / max(1e-12, float(np.linalg.norm(c_vec)))
            d_nids = [new_nid() for _ in range(motif_size)]
            for nid in d_nids:
                raw_nodes.append({
                    "id": nid,
                    "domain": d_dom,
                    "surface_vec": _surface_vec(np_rng, c_vec, noise=0.08),
                })
            d_type = "rewire" if d_idx % 2 == 0 else "flip_mutate"
            d_edges = _corrupt_to_decoy(
                _build_motif_edges(d_nids, relations, py_rng, heldout=heldout),
                relations,
                py_rng,
                decoy_type=d_type,
            )
            raw_edges.extend(d_edges)
            cid = f"cand_decoy_{d_idx}"
            decoy_ids.append(cid)
            candidate_subgraphs.append({
                "candidate_id": cid,
                "domain": d_dom,
                "node_ids": list(d_nids),
                "edges": [dict(e) for e in d_edges],
                "_is_true": False,
            })

        # Unrelated background noise domains
        for b_idx in range(1, max(2, n_domains - 1)):
            b_dom = f"D{b_idx}"
            b_nids = [new_nid() for _ in range(motif_size)]
            for nid in b_nids:
                raw_nodes.append({
                    "id": nid,
                    "domain": b_dom,
                    "surface_vec": _surface_vec(np_rng, centroids[b_idx]),
                })
            b_edges = [
                {"src": b_nids[i], "dst": b_nids[(i + 1) % motif_size], "rel": py_rng.choice(relations)}
                for i in range(motif_size - 1)
            ]
            raw_edges.extend(b_edges)
            candidate_subgraphs.append({
                "candidate_id": f"cand_bg_{b_idx}",
                "domain": b_dom,
                "node_ids": list(b_nids),
                "edges": [dict(e) for e in b_edges],
                "_is_true": False,
            })

        py_rng.shuffle(candidate_subgraphs)
        py_rng.shuffle(raw_nodes)

        return {
            "problem_id": f"{family}_{split}_{seed}",
            "family": family,
            "split": split,
            "seed": seed,
            "relations": list(relations),
            "difficulty_params": {
                "n_domains": n_domains,
                "n_decoys": n_decoys,
                "motif_size": motif_size,
                "missing_rate": missing_rate,
            },
            "query_subgraph": {
                "domain": "D0",
                "node_ids": list(q_nids),
                "edges": [dict(e) for e in q_edges],
            },
            "nodes": raw_nodes,
            "edges": raw_edges,
            "candidate_subgraphs": [
                {k: v for k, v in c.items() if k != "_is_true"} for c in candidate_subgraphs
            ],
            "goal_spec": None,
            "operator_rules": None,
            "ground_truth": {
                "true_candidate_ids": [true_cand_id],
                "decoy_candidate_ids": decoy_ids,
                "true_mapping": true_mapping,
                "valid_mappings": [true_mapping],
            },
        }

    # A3: Cross-domain multi-mechanism synthesis
    chain_len = int(diff.get("chain_len", 3))
    chain_ops = OPERATOR_RULES[:chain_len]
    true_chain_ids = []
    for step_idx, op_rule in enumerate(chain_ops):
        dom_idx = (step_idx + 1) % n_domains
        dom = f"D{dom_idx}"
        m_nids = [new_nid() for _ in range(4)]
        for nid in m_nids:
            raw_nodes.append({
                "id": nid,
                "domain": dom,
                "surface_vec": _surface_vec(np_rng, centroids[dom_idx]),
            })
        sig_rels = op_rule["signature_relations"]
        m_edges = []
        for e_i, rel in enumerate(sig_rels):
            m_edges.append({"src": m_nids[e_i % 3], "dst": m_nids[(e_i + 1) % 4], "rel": rel})
        raw_edges.extend(m_edges)
        cid = f"cand_op_{op_rule['op']}_{step_idx}"
        true_chain_ids.append(cid)
        candidate_subgraphs.append({
            "candidate_id": cid,
            "domain": dom,
            "node_ids": list(m_nids),
            "edges": [dict(e) for e in m_edges],
        })

    # Add decoy/incomplete mechanisms in D0 (high surface proximity, wrong operator signatures)
    for d_idx in range(n_decoys + 2):
        d_nids = [new_nid() for _ in range(4)]
        for nid in d_nids:
            raw_nodes.append({
                "id": nid,
                "domain": "D0",
                "surface_vec": _surface_vec(np_rng, centroids[0], noise=0.09),
            })
        d_edges = [
            {"src": d_nids[0], "dst": d_nids[1], "rel": "flow"},
            {"src": d_nids[1], "dst": d_nids[2], "rel": "flow"},
        ]
        raw_edges.extend(d_edges)
        candidate_subgraphs.append({
            "candidate_id": f"cand_noise_{d_idx}",
            "domain": "D0",
            "node_ids": list(d_nids),
            "edges": [dict(e) for e in d_edges],
        })

    py_rng.shuffle(candidate_subgraphs)
    py_rng.shuffle(raw_nodes)

    return {
        "problem_id": f"A3_{split}_{seed}",
        "family": "A3",
        "split": split,
        "seed": seed,
        "relations": list(STANDARD_RELATIONS),
        "difficulty_params": {
            "n_domains": n_domains,
            "n_decoys": n_decoys,
            "chain_len": chain_len,
        },
        "query_subgraph": None,
        "nodes": raw_nodes,
        "edges": raw_edges,
        "candidate_subgraphs": candidate_subgraphs,
        "goal_spec": {
            "input_state": chain_ops[0]["requires"],
            "target_state": chain_ops[-1]["produces"],
        },
        "operator_rules": copy.deepcopy(OPERATOR_RULES),
        "ground_truth": {
            "reference_chain": true_chain_ids,
        },
    }


def strip_ground_truth(problem: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy with all ground-truth labels removed before passing to any solver."""
    public_keys = [
        "problem_id",
        "family",
        "split",
        "seed",
        "relations",
        "difficulty_params",
        "query_subgraph",
        "nodes",
        "edges",
        "candidate_subgraphs",
        "goal_spec",
        "operator_rules",
    ]
    return {k: copy.deepcopy(problem[k]) for k in public_keys if k in problem}
