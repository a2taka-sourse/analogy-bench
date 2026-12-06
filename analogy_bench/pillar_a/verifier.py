"""Independent formal verifier for Pillar A (zero circularity)."""

from __future__ import annotations

from typing import Any


def _infer_operator_from_edges(edges: list[dict[str, str]], operator_rules: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Derive a subgraph's symbolic operator strictly from its observable edge relations."""
    rels = {e["rel"] for e in edges}
    for rule in operator_rules:
        if all(req in rels for req in rule["signature_relations"]):
            return rule
    return None


def _check_mapping_against_edges(
    query_edges: list[dict[str, str]],
    target_edges: list[dict[str, str]],
    mapping: dict[str, str],
) -> tuple[float, float, bool]:
    """Verify relation & direction preservation directly on observable target edges."""
    if not query_edges or not mapping:
        return 0.0, 0.0, False
    tgt_set = {(e["src"], e["dst"], e["rel"]) for e in target_edges}
    tgt_undirected = {(frozenset((e["src"], e["dst"])), e["rel"]) for e in target_edges}

    dir_hits = 0
    rel_hits = 0
    for qe in query_edges:
        ms = mapping.get(qe["src"])
        md = mapping.get(qe["dst"])
        if ms and md:
            if (ms, md, qe["rel"]) in tgt_set:
                dir_hits += 1
                rel_hits += 1
            elif (frozenset((ms, md)), qe["rel"]) in tgt_undirected:
                rel_hits += 1

    total = len(query_edges)
    rel_pres = rel_hits / total
    dir_pres = dir_hits / total
    is_iso = dir_hits == total and len(set(mapping.values())) == len(mapping)
    return round(rel_pres, 4), round(dir_pres, 4), is_iso


def verify_solution(problem: dict[str, Any], solver_result: dict[str, Any]) -> dict[str, Any]:
    """Score a solver's output against formal structural constraints."""
    family = problem["family"]
    budget = int(solver_result.get("budget", 32))
    budget_used = int(solver_result.get("budget_used", 0))
    trace = solver_result.get("trace", [])
    accepted = solver_result.get("accepted_candidates", [])
    rejected = solver_result.get("rejected_candidates", [])

    first_valid_cost = None
    for step in trace:
        if step.get("action") == "accept":
            if family in ("A1", "A2", "A5") and step.get("candidate_id") in problem["ground_truth"]["true_candidate_ids"]:
                first_valid_cost = int(step.get("budget_used", step.get("step", budget_used)))
                break

    if family in ("A1", "A5"):
        q_edges = problem["query_subgraph"]["edges"]
        cand_by_id = {c["candidate_id"]: c for c in problem["candidate_subgraphs"]}
        mapping = solver_result.get("best_mapping") or {}

        # Evaluate mapping against all observable edges in the graph
        rel_pres, dir_pres, is_iso = _check_mapping_against_edges(q_edges, problem["edges"], mapping)
        true_ids = set(problem["ground_truth"]["true_candidate_ids"])
        decoy_ids = set(problem["ground_truth"]["decoy_candidate_ids"])

        false_adoptions = sum(1 for cid in accepted if cid in decoy_ids)
        success = is_iso or (dir_pres >= 0.85 and any(cid in true_ids for cid in accepted))
        return {
            "family": family,
            "success_at_budget": bool(success and budget_used <= budget),
            "relation_preservation": rel_pres,
            "direction_preservation": dir_pres,
            "exact_isomorphism": is_iso,
            "false_adoption_rate": round(false_adoptions / max(1, len(accepted)), 4) if accepted else 0.0,
            "first_valid_cost": first_valid_cost,
            "budget_used": budget_used,
            "states_explored": len(trace),
            "distinct_valid_solutions": sum(1 for cid in set(accepted) if cid in true_ids),
            "timed_out_or_exhausted": budget_used >= budget and not success,
        }

    if family == "A2":
        true_ids = set(problem["ground_truth"]["true_candidate_ids"])
        decoy_ids = set(problem["ground_truth"]["decoy_candidate_ids"])
        tp = sum(1 for cid in accepted if cid in true_ids)
        fp = sum(1 for cid in accepted if cid in decoy_ids or cid not in true_ids)
        fn = len(true_ids) - tp
        tn = sum(1 for cid in decoy_ids if cid in rejected or cid not in accepted)

        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
        far = fp / max(1, len(decoy_ids))
        trr = tn / max(1, len(decoy_ids))
        success = tp >= 1 and fp == 0
        return {
            "family": family,
            "success_at_budget": bool(success and budget_used <= budget),
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_adoption_rate": round(far, 4),
            "true_rejection_rate": round(trr, 4),
            "first_valid_cost": first_valid_cost,
            "budget_used": budget_used,
            "states_explored": len(trace),
            "distinct_valid_solutions": tp,
            "timed_out_or_exhausted": budget_used >= budget and not success,
        }

    # A3: Symbolic state-transition verification
    cand_by_id = {c["candidate_id"]: c for c in problem["candidate_subgraphs"]}
    rules = problem["operator_rules"]
    state = problem["goal_spec"]["input_state"]
    target = problem["goal_spec"]["target_state"]
    chain = solver_result.get("best_chain") or []

    satisfied_steps = 0
    for cid in chain:
        cand = cand_by_id.get(cid)
        if not cand:
            break
        op = _infer_operator_from_edges(cand["edges"], rules)
        if op and op["requires"] == state:
            state = op["produces"]
            satisfied_steps += 1
        else:
            break

    valid = state == target and len(chain) > 0
    if valid and first_valid_cost is None:
        first_valid_cost = budget_used
    return {
        "family": family,
        "success_at_budget": bool(valid and budget_used <= budget),
        "constraint_satisfaction": round(satisfied_steps / max(1, len(chain)), 4) if chain else 0.0,
        "final_state": state,
        "target_state": target,
        "false_adoption_rate": 0.0 if valid else 1.0,
        "first_valid_cost": first_valid_cost,
        "budget_used": budget_used,
        "states_explored": len(trace),
        "distinct_valid_solutions": 1 if valid else 0,
        "timed_out_or_exhausted": budget_used >= budget and not valid,
    }
