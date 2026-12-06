"""Solvers and baselines for Pillar A (strictly operating on stripped public problems)."""

from __future__ import annotations

import itertools
import random
import time
from collections import defaultdict
from typing import Any

import numpy as np

from ..math_core import (
    bipartite_mechanism_similarity,
    cross_domain_analogy_score,
    unbalanced_sinkhorn_kl,
)


def _node_surface_map(public_problem: dict[str, Any]) -> dict[str, np.ndarray]:
    return {nd["id"]: np.asarray(nd["surface_vec"], dtype=np.float64) for nd in public_problem["nodes"]}


def _subgraph_centroid(node_ids: list[str], surf_map: dict[str, np.ndarray]) -> np.ndarray:
    vecs = [surf_map[nid] for nid in node_ids if nid in surf_map]
    if not vecs:
        return np.zeros(16, dtype=np.float64)
    c = np.mean(vecs, axis=0)
    n = float(np.linalg.norm(c))
    return c / n if n > 1e-12 else c


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _extract_node_structural_roles(
    node_ids: list[str],
    edges: list[dict[str, str]],
    relations: list[str],
    use_hubs: bool = True,
) -> np.ndarray:
    """Domain-stripped structural role vector per node.

    Encodes typed in/out degree profiles + (when use_hubs=True) 2-hop typed path hubs
    and cycle participation. Completely invariant to node IDs and surface vectors.
    """
    rel_idx = {r: i for i, r in enumerate(relations)}
    n_rel = len(relations)
    # 1-hop: in_deg[r], out_deg[r], total_in, total_out
    # 2-hop hubs (if use_hubs): (r1 -> r2) pair counts + cycle_flag
    hub_dim = (n_rel * n_rel + 1) if use_hubs else 0
    dim = 2 * n_rel + 2 + hub_dim
    nid_to_pos = {nid: i for i, nid in enumerate(node_ids)}
    feats = np.zeros((len(node_ids), dim), dtype=np.float64)

    out_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
    in_adj: dict[str, list[tuple[str, str]]] = defaultdict(list)

    for e in edges:
        s, d, r = e["src"], e["dst"], e["rel"]
        ri = rel_idx.get(r)
        if ri is None:
            continue
        if s in nid_to_pos:
            feats[nid_to_pos[s], ri] += 1.0
            feats[nid_to_pos[s], 2 * n_rel] += 1.0
            out_adj[s].append((d, r))
        if d in nid_to_pos:
            feats[nid_to_pos[d], n_rel + ri] += 1.0
            feats[nid_to_pos[d], 2 * n_rel + 1] += 1.0
            in_adj[d].append((s, r))

    if use_hubs:
        offset = 2 * n_rel + 2
        for nid, pos in nid_to_pos.items():
            # 2-hop typed paths passing through or starting at nid
            for mid, r1 in out_adj.get(nid, []):
                r1_i = rel_idx[r1]
                for dst2, r2 in out_adj.get(mid, []):
                    r2_i = rel_idx[r2]
                    feats[pos, offset + r1_i * n_rel + r2_i] += 1.0
                    if dst2 == nid:
                        feats[pos, offset + n_rel * n_rel] += 1.0
                # Also check 3-node cycle back to nid
                for dst2, _ in out_adj.get(mid, []):
                    for dst3, _ in out_adj.get(dst2, []):
                        if dst3 == nid:
                            feats[pos, offset + n_rel * n_rel] += 1.0
    return feats


def _subgraph_mechanism_vector(
    node_ids: list[str],
    edges: list[dict[str, str]],
    relations: list[str],
    use_hubs: bool = True,
) -> np.ndarray:
    """Aggregate node structural roles into a single subgraph mechanism signature."""
    roles = _extract_node_structural_roles(node_ids, edges, relations, use_hubs=use_hubs)
    if roles.shape[0] == 0:
        return np.zeros(1, dtype=np.float64)
    return roles.sum(axis=0)


def _extract_edge_structural_signatures(
    node_ids: list[str],
    edges: list[dict[str, str]],
    relations: list[str],
    use_hubs: bool = True,
) -> np.ndarray:
    """Represent each directed edge (u, v, rel) by [role(u), one_hot(rel), role(v)]."""
    roles = _extract_node_structural_roles(node_ids, edges, relations, use_hubs=use_hubs)
    nid_to_pos = {nid: i for i, nid in enumerate(node_ids)}
    rel_idx = {r: i for i, r in enumerate(relations)}
    n_rel = len(relations)
    role_dim = roles.shape[1] if roles.ndim == 2 else 1
    if not edges:
        return np.zeros((1, 2 * role_dim + n_rel), dtype=np.float64)

    sigs = []
    for e in edges:
        u_pos = nid_to_pos.get(e["src"])
        v_pos = nid_to_pos.get(e["dst"])
        r_vec = np.zeros(n_rel, dtype=np.float64)
        if e["rel"] in rel_idx:
            r_vec[rel_idx[e["rel"]]] = 2.0
        u_vec = roles[u_pos] if u_pos is not None else np.zeros(role_dim, dtype=np.float64)
        v_vec = roles[v_pos] if v_pos is not None else np.zeros(role_dim, dtype=np.float64)
        sigs.append(np.concatenate([u_vec, r_vec, v_vec]))
    return np.vstack(sigs)


def _edge_conservation(
    q_edges: list[dict[str, str]],
    t_edges: list[dict[str, str]],
    mapping: dict[str, str],
) -> float:
    if not q_edges:
        return 0.0
    t_set = {(e["src"], e["dst"], e["rel"]) for e in t_edges}
    hits = sum(1 for e in q_edges if (mapping.get(e["src"]), mapping.get(e["dst"]), e["rel"]) in t_set)
    return hits / len(q_edges)


def _greedy_one_to_one(score_mat: np.ndarray, src_ids: list[str], tgt_ids: list[str]) -> dict[str, str]:
    """Greedy 1-to-1 assignment from a score matrix (higher is better)."""
    pairs = []
    for i in range(len(src_ids)):
        for j in range(len(tgt_ids)):
            pairs.append((float(score_mat[i, j]), i, j))
    pairs.sort(reverse=True)
    used_s, used_t = set(), set()
    mapping: dict[str, str] = {}
    for _, i, j in pairs:
        if i not in used_s and j not in used_t:
            used_s.add(i)
            used_t.add(j)
            mapping[src_ids[i]] = tgt_ids[j]
    return mapping


def _solve_a3_chain(
    public_problem: dict[str, Any],
    budget: int,
    mode: str,
    seed: int = 42,
) -> dict[str, Any]:
    """Solve A3 mechanism synthesis under budget."""
    t0 = time.perf_counter()
    cands = public_problem["candidate_subgraphs"]
    rules = public_problem["operator_rules"]
    goal = public_problem["goal_spec"]
    surf_map = _node_surface_map(public_problem)
    d0_cands = [c for c in cands if c["domain"] == "D0"]
    d0_centroid = _subgraph_centroid(d0_cands[0]["node_ids"], surf_map) if d0_cands else np.zeros(16)

    trace = []
    budget_used = 0
    accepted = []
    rejected = []
    rng = random.Random(seed)

    # Order candidates by solver strategy (no hardcoded domain names)
    relations = public_problem.get("relations") or []
    rel_idx = {r: i for i, r in enumerate(relations)}
    n_rel = max(1, len(relations))

    def _rel_vec(rels_iter: Any) -> np.ndarray:
        v = np.zeros(n_rel, dtype=np.float64)
        for r in rels_iter:
            if r in rel_idx:
                v[rel_idx[r]] += 1.0
        return v

    ordered = list(cands)
    if mode == "random_bfs":
        rng.shuffle(ordered)
    elif mode == "exact_solver":
        pass  # Sequential permutation/check order without heuristics
    elif mode == "vector_sim":
        ordered.sort(key=lambda c: -_cosine(d0_centroid, _subgraph_centroid(c["node_ids"], surf_map)))
    elif mode == "ablation_no_hubs":
        # Degree/edge-count only, ignoring typed relation signatures
        ordered.sort(key=lambda c: -len(c["edges"]))
    elif mode in ("analogy_graph", "ablation_no_uot"):
        c_mat = np.vstack([_rel_vec(e["rel"] for e in c["edges"]) for c in cands])
        r_mat = np.vstack([_rel_vec(rule["signature_relations"]) for rule in rules])
        sim_mat = bipartite_mechanism_similarity(c_mat, r_mat)
        if mode == "analogy_graph":
            cost_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
            _, retentions, _, _ = unbalanced_sinkhorn_kl(cost_mat, eps=0.06, rho_a=0.18, rho_b=0.25)
            scores = retentions * np.max(sim_mat, axis=1)
        else:
            scores = np.max(sim_mat, axis=1)
        order_idxs = np.argsort(-scores)
        ordered = [cands[int(i)] for i in order_idxs]

    # Probe candidates to identify observable operators
    discovered: list[tuple[dict[str, Any], dict[str, Any] | None]] = []
    for step_idx, cand in enumerate(ordered, 1):
        if budget_used >= budget:
            break
        budget_used += 1
        rels = {e["rel"] for e in cand["edges"]}
        matched_rule = None
        for rule in rules:
            if all(req in rels for req in rule["signature_relations"]):
                matched_rule = rule
                break
        action = "branch" if matched_rule else "prune"
        if matched_rule is None:
            rejected.append(cand["candidate_id"])
        trace.append({
            "step": step_idx,
            "action": action,
            "candidate_id": cand["candidate_id"],
            "domain": cand["domain"],
            "node_ids": cand["node_ids"],
            "score": round(float(len(rels)) / 3.0, 4),
            "ot_retention": 1.0 if matched_rule else 0.15,
            "reason": f"op={matched_rule['op']}" if matched_rule else "no_operator_signature",
            "budget_used": budget_used,
        })
        if matched_rule:
            discovered.append((cand, matched_rule))
            # Early stop probing once discovered operators can reach target_state from input_state
            cur_s = goal["input_state"]
            seen_ops = set()
            progressed = True
            while cur_s != goal["target_state"] and progressed:
                progressed = False
                for _, r_op in discovered:
                    if r_op["op"] not in seen_ops and r_op["requires"] == cur_s:
                        cur_s = r_op["produces"]
                        seen_ops.add(r_op["op"])
                        progressed = True
                        break
            if cur_s == goal["target_state"]:
                break

    # Compose chain from input_state -> target_state
    state = goal["input_state"]
    target = goal["target_state"]
    chain: list[str] = []
    used_cids = set()
    while state != target and budget_used < budget:
        budget_used += 1
        next_step = None
        for cand, rule in discovered:
            if cand["candidate_id"] not in used_cids and rule["requires"] == state:
                next_step = (cand, rule)
                break
        if next_step is None:
            break
        cand, rule = next_step
        used_cids.add(cand["candidate_id"])
        chain.append(cand["candidate_id"])
        accepted.append(cand["candidate_id"])
        state = rule["produces"]
        trace.append({
            "step": len(trace) + 1,
            "action": "accept",
            "candidate_id": cand["candidate_id"],
            "domain": cand["domain"],
            "node_ids": cand["node_ids"],
            "score": 1.0,
            "ot_retention": 1.0,
            "reason": f"compose {rule['requires']}->{rule['produces']}",
            "budget_used": budget_used,
        })

    return {
        "solver": mode,
        "budget": budget,
        "budget_used": budget_used,
        "accepted_candidates": accepted,
        "rejected_candidates": rejected,
        "best_mapping": {},
        "best_chain": chain,
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


def run_solver(public_problem: dict[str, Any], solver_name: str = "analogy_graph", budget: int = 32) -> dict[str, Any]:
    """Run a named solver on a stripped public Pillar A problem."""
    family = public_problem["family"]
    if family == "A3":
        return _solve_a3_chain(public_problem, budget=budget, mode=solver_name, seed=public_problem.get("seed", 42))

    t0 = time.perf_counter()
    q_sub = public_problem["query_subgraph"]
    q_nids = q_sub["node_ids"]
    q_edges = q_sub["edges"]
    relations = public_problem["relations"]
    cands = public_problem["candidate_subgraphs"]
    surf_map = _node_surface_map(public_problem)
    q_centroid = _subgraph_centroid(q_nids, surf_map)

    trace: list[dict[str, Any]] = []
    accepted: list[str] = []
    rejected: list[str] = []
    best_mapping: dict[str, str] = {}
    best_score = -1.0
    budget_used = 0
    rng = random.Random(public_problem.get("seed", 42))

    if solver_name == "random_bfs":
        shuffled = list(cands)
        rng.shuffle(shuffled)
        for cand in shuffled:
            if budget_used >= budget:
                break
            budget_used += 1
            t_nids = list(cand["node_ids"])
            rng.shuffle(t_nids)
            mapping = {q_nids[i]: t_nids[i] for i in range(min(len(q_nids), len(t_nids)))}
            cons = _edge_conservation(q_edges, cand["edges"], mapping)
            action = "accept" if cons >= 0.85 else "prune"
            if action == "accept":
                accepted.append(cand["candidate_id"])
                if cons > best_score:
                    best_score = cons
                    best_mapping = mapping
            else:
                rejected.append(cand["candidate_id"])
            trace.append({
                "step": len(trace) + 1,
                "action": action,
                "candidate_id": cand["candidate_id"],
                "domain": cand["domain"],
                "node_ids": cand["node_ids"],
                "score": round(cons, 4),
                "ot_retention": None,
                "reason": f"random_edge_cons={cons:.2f}",
                "budget_used": budget_used,
            })

    elif solver_name == "vector_sim":
        # Ranks by surface similarity — fooled by A2 decoys & blind to cross-domain twins
        scored = []
        for cand in cands:
            sim = _cosine(q_centroid, _subgraph_centroid(cand["node_ids"], surf_map))
            scored.append((sim, cand))
        scored.sort(key=lambda x: -x[0])

        for sim, cand in scored:
            if budget_used >= budget:
                break
            budget_used += 1
            t_nids = cand["node_ids"]
            cos_mat = np.array([[_cosine(surf_map[qn], surf_map[tn]) for tn in t_nids] for qn in q_nids])
            mapping = _greedy_one_to_one(cos_mat, q_nids, t_nids)
            # Vector sim accepts top surface-similar candidates without global isomorphism check
            action = "accept" if sim >= 0.35 and len(accepted) < 2 else "prune"
            if action == "accept":
                accepted.append(cand["candidate_id"])
                if sim > best_score:
                    best_score = sim
                    best_mapping = mapping
            else:
                rejected.append(cand["candidate_id"])
            trace.append({
                "step": len(trace) + 1,
                "action": action,
                "candidate_id": cand["candidate_id"],
                "domain": cand["domain"],
                "node_ids": cand["node_ids"],
                "score": round(sim, 4),
                "ot_retention": None,
                "reason": f"surface_cos={sim:.2f}",
                "budget_used": budget_used,
            })

    elif solver_name == "exact_solver":
        # Backtracking / permutation search under the exact same budget cap
        for cand in cands:
            if budget_used >= budget:
                break
            t_nids = cand["node_ids"]
            t_set = {(e["src"], e["dst"], e["rel"]) for e in cand["edges"]}
            found = False
            for perm in itertools.permutations(t_nids, len(q_nids)):
                if budget_used >= budget:
                    break
                budget_used += 1
                mapping = {q_nids[i]: perm[i] for i in range(len(q_nids))}
                if all((mapping[e["src"]], mapping[e["dst"]], e["rel"]) in t_set for e in q_edges):
                    accepted.append(cand["candidate_id"])
                    best_mapping = mapping
                    best_score = 1.0
                    found = True
                    trace.append({
                        "step": len(trace) + 1,
                        "action": "accept",
                        "candidate_id": cand["candidate_id"],
                        "domain": cand["domain"],
                        "node_ids": cand["node_ids"],
                        "score": 1.0,
                        "ot_retention": None,
                        "reason": "exact_isomorphism_found",
                        "budget_used": budget_used,
                    })
                    break
            if not found and budget_used < budget:
                rejected.append(cand["candidate_id"])
                trace.append({
                    "step": len(trace) + 1,
                    "action": "prune",
                    "candidate_id": cand["candidate_id"],
                    "domain": cand["domain"],
                    "node_ids": cand["node_ids"],
                    "score": 0.0,
                    "ot_retention": None,
                    "reason": "no_exact_perm_within_budget",
                    "budget_used": budget_used,
                })

    else:
        # analogy_graph, ablation_no_uot, ablation_no_hubs
        use_hubs = solver_name != "ablation_no_hubs"
        use_uot = solver_name != "ablation_no_uot"

        q_mech = _subgraph_mechanism_vector(q_nids, q_edges, relations, use_hubs=use_hubs)[None, :]
        c_mechs = np.vstack([
            _subgraph_mechanism_vector(c["node_ids"], c["edges"], relations, use_hubs=use_hubs)
            for c in cands
        ])
        w_mech = bipartite_mechanism_similarity(q_mech, c_mechs)[0]
        w_surf = np.array([max(0.0, _cosine(q_centroid, _subgraph_centroid(c["node_ids"], surf_map))) for c in cands])
        analogy_scores = cross_domain_analogy_score(w_mech, w_surf)

        order = np.argsort(-analogy_scores)
        q_roles = _extract_node_structural_roles(q_nids, q_edges, relations, use_hubs=use_hubs)
        q_edge_sigs = _extract_edge_structural_signatures(q_nids, q_edges, relations, use_hubs=use_hubs)

        for idx in order:
            if budget_used >= budget:
                break
            cand = cands[int(idx)]
            budget_used += 1
            t_nids = cand["node_ids"]
            t_roles = _extract_node_structural_roles(t_nids, cand["edges"], relations, use_hubs=use_hubs)
            sim_mat = bipartite_mechanism_similarity(q_roles, t_roles)

            if use_uot:
                cost_mat = np.clip(1.0 - sim_mat, 0.0, 1.0)
                P_ot, retentions, _, _ = unbalanced_sinkhorn_kl(cost_mat, eps=0.06, rho_a=0.18, rho_b=0.25)
                mean_node_ret = float(np.mean(retentions))
                mapping = _greedy_one_to_one(P_ot, q_nids, t_nids)

                t_edge_sigs = _extract_edge_structural_signatures(t_nids, cand["edges"], relations, use_hubs=use_hubs)
                edge_sim = bipartite_mechanism_similarity(q_edge_sigs, t_edge_sigs)
                edge_cost = np.clip(1.0 - edge_sim, 0.0, 1.0)
                _, edge_ret, _, _ = unbalanced_sinkhorn_kl(edge_cost, eps=0.06, rho_a=0.18, rho_b=0.25)
                mean_edge_ret = float(np.mean(edge_ret))
                cons = _edge_conservation(q_edges, cand["edges"], mapping)
                mean_ret = min(mean_node_ret, mean_edge_ret) * (0.25 + 0.75 * cons)
                is_valid = (mean_ret >= 0.45) and (cons >= 0.70)
            else:
                mean_ret = float(np.mean(np.max(sim_mat, axis=1)))
                mapping = _greedy_one_to_one(sim_mat, q_nids, t_nids)
                cons = _edge_conservation(q_edges, cand["edges"], mapping)
                is_valid = cons >= 0.50

            action = "accept" if is_valid else "prune"
            if is_valid:
                accepted.append(cand["candidate_id"])
                if cons > best_score:
                    best_score = cons
                    best_mapping = mapping
            else:
                rejected.append(cand["candidate_id"])

            trace.append({
                "step": len(trace) + 1,
                "action": action,
                "candidate_id": cand["candidate_id"],
                "domain": cand["domain"],
                "node_ids": cand["node_ids"],
                "score": round(float(analogy_scores[int(idx)]), 4),
                "ot_retention": round(mean_ret, 4),
                "reason": f"cons={cons:.2f}, ret={mean_ret:.2f}",
                "budget_used": budget_used,
            })

    return {
        "solver": solver_name,
        "budget": budget,
        "budget_used": budget_used,
        "accepted_candidates": accepted,
        "rejected_candidates": rejected,
        "best_mapping": best_mapping,
        "best_chain": [],
        "trace": trace,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }


SOLVERS = [
    "analogy_graph",
    "ablation_no_uot",
    "ablation_no_hubs",
    "vector_sim",
    "random_bfs",
    "exact_solver",
]
