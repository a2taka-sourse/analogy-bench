"""Multi-seed, multi-budget benchmark runner for Pillar A."""

from __future__ import annotations

from typing import Any

import numpy as np

from .generator import generate_problem, strip_ground_truth
from .solvers import SOLVERS, run_solver
from .verifier import verify_solution


def run_pillar_a_suite(
    families: list[str] | None = None,
    solvers: list[str] | None = None,
    seeds: list[int] | None = None,
    budgets: list[int] | None = None,
    split: str = "blind_test",
    difficulty: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run reproducible Pillar A evaluation across families, solvers, seeds, and budgets."""
    fams = families or ["A1", "A2", "A3", "A5"]
    slvs = solvers or ["analogy_graph", "ablation_no_uot", "ablation_no_hubs", "vector_sim", "random_bfs", "exact_solver"]
    sds = seeds or [101, 102, 103, 104, 105]
    bdgs = budgets or [4, 8, 16, 32]

    rows = []
    for fam in fams:
        for bdg in bdgs:
            for sd in sds:
                prob = generate_problem(family=fam, seed=sd, split=split, difficulty=difficulty)
                pub = strip_ground_truth(prob)
                for slv in slvs:
                    res = run_solver(pub, solver_name=slv, budget=bdg)
                    ver = verify_solution(prob, res)
                    rows.append({
                        "family": fam,
                        "split": prob["split"],
                        "seed": sd,
                        "budget": bdg,
                        "solver": slv,
                        **ver,
                        "elapsed_ms": res["elapsed_ms"],
                    })

    # Aggregate summary by (family, solver, budget)
    summary = []
    for fam in fams:
        for slv in slvs:
            for bdg in bdgs:
                sub = [r for r in rows if r["family"] == fam and r["solver"] == slv and r["budget"] == bdg]
                if not sub:
                    continue
                succ = [1.0 if r["success_at_budget"] else 0.0 for r in sub]
                far = [float(r.get("false_adoption_rate", 0.0)) for r in sub]
                costs = [float(r["first_valid_cost"]) for r in sub if r["first_valid_cost"] is not None]
                summary.append({
                    "family": fam,
                    "solver": slv,
                    "budget": bdg,
                    "n_runs": len(sub),
                    "success_rate": round(float(np.mean(succ)), 4),
                    "success_std": round(float(np.std(succ)), 4),
                    "false_adoption_mean": round(float(np.mean(far)), 4),
                    "first_valid_cost_mean": round(float(np.mean(costs)), 2) if costs else None,
                    "exhausted_rate": round(float(np.mean([1.0 if r["timed_out_or_exhausted"] else 0.0 for r in sub])), 4),
                })

    return {
        "split": split,
        "families": fams,
        "solvers": slvs,
        "seeds": sds,
        "budgets": bdgs,
        "summary": summary,
        "rows": rows,
    }
