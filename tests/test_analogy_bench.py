"""Automated unit and integration tests for analogy-bench."""

from __future__ import annotations

import json
import threading
import unittest
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from analogy_bench import (
    PLAYGROUND_PRESETS,
    benchmark_adaptive_router,
    benchmark_rr_vs_dijkstra,
    match_structural_analogy,
    prune_rag_context,
    run_adversarial_curriculum,
    run_pillar_c_suite,
)
from analogy_bench.math_core import (
    bipartite_mechanism_similarity,
    cross_domain_analogy_score,
    personalized_pagerank,
    unbalanced_sinkhorn_kl,
)
from analogy_bench.pillar_a import (
    generate_problem,
    run_pillar_a_suite,
    run_solver,
    strip_ground_truth,
    verify_solution,
)
from analogy_bench.pillar_b import (
    CORPUS,
    build_word_pool,
    compute_text_metrics,
    reconstruct_from_pool,
    strip_pool_secrets,
)
from analogy_bench.server import create_server


class TestMathCore(unittest.TestCase):
    def test_unbalanced_sinkhorn_prunes_high_cost(self) -> None:
        C = np.array([
            [0.05, 0.90, 0.90],  # low-cost match
            [0.95, 0.95, 0.95],  # high-cost distractor
        ])
        P, ret, loads, info = unbalanced_sinkhorn_kl(C, eps=0.06, rho_a=0.18, rho_b=0.25)
        self.assertEqual(P.shape, (2, 3))
        self.assertGreater(ret[0], ret[1])
        self.assertGreater(info["total_mass"], 0.0)

    def test_bipartite_similarity_and_cross_domain(self) -> None:
        S = np.array([[1.0, 0.0], [0.0, 1.0]])
        T = np.array([[1.0, 0.0], [0.5, 0.5]])
        W = bipartite_mechanism_similarity(S, T)
        self.assertTrue(np.all((W >= 0.0) & (W <= 1.0)))
        self.assertAlmostEqual(W[0, 0], 1.0, places=4)
        score = cross_domain_analogy_score(np.array([0.9, 0.9]), np.array([0.8, 0.1]))
        self.assertGreater(score[1], score[0])

    def test_personalized_pagerank(self) -> None:
        W = np.array([[0.0, 1.0], [1.0, 0.0]])
        s = np.array([1.0, 0.0])
        r = personalized_pagerank(W, s, alpha=0.3, steps=4)
        self.assertAlmostEqual(float(r.sum()), 1.0, places=5)
        self.assertGreater(r[0], r[1])


class TestPillarA(unittest.TestCase):
    def test_strip_ground_truth_and_determinism(self) -> None:
        p1 = generate_problem("A2", seed=101, split="blind_test")
        p2 = generate_problem("A2", seed=101, split="blind_test")
        self.assertEqual(p1["edges"], p2["edges"])
        pub = strip_ground_truth(p1)
        self.assertNotIn("ground_truth", pub)

    def test_analogy_graph_beats_baselines(self) -> None:
        res = run_pillar_a_suite(
            families=["A1", "A2", "A3", "A5"],
            solvers=["analogy_graph", "ablation_no_uot", "ablation_no_hubs", "vector_sim"],
            seeds=[101, 102],
            budgets=[8],
            split="blind_test",
        )
        by_key = {(r["family"], r["solver"]): r for r in res["summary"]}
        for fam in ("A1", "A2", "A3", "A5"):
            ag = by_key[(fam, "analogy_graph")]
            self.assertGreaterEqual(ag["success_rate"], 0.95)
            self.assertEqual(ag["false_adoption_mean"], 0.0)
        self.assertEqual(by_key[("A2", "vector_sim")]["success_rate"], 0.0)
        self.assertGreater(by_key[("A2", "ablation_no_uot")]["false_adoption_mean"], 0.3)

    def test_a3_chain_verifier(self) -> None:
        prob = generate_problem("A3", seed=77, split="blind_test")
        pub = strip_ground_truth(prob)
        res = run_solver(pub, solver_name="analogy_graph", budget=12)
        ver = verify_solution(prob, res)
        self.assertTrue(ver["success_at_budget"])
        self.assertEqual(ver["final_state"], prob["goal_spec"]["target_state"])


class TestPillarB(unittest.TestCase):
    def test_noise_bank_uniqueness_and_secret_stripping(self) -> None:
        for item in CORPUS:
            pkg = build_word_pool(item, density=0.25, coverage=0.85, noise_mode="semantic_decoy", pool_mode="set", seed=42)
            noise = [x["token"] for x in pkg["tagged_pool"] if not x["is_gold"]]
            self.assertEqual(len(set(noise)), len(noise))
            stripped = strip_pool_secrets(pkg)
            self.assertNotIn("original_text", stripped)
            self.assertNotIn("tagged_pool", stripped)
            self.assertNotIn("title", stripped)

    def test_kl_uot_prunes_across_densities(self) -> None:
        item = CORPUS[4]  # unseen_tidal_clock
        for dens in (0.30, 0.50, 0.70):
            pkg = build_word_pool(item, density=dens, coverage=0.85, noise_mode="semantic_decoy", seed=11)
            stripped = strip_pool_secrets(pkg)
            rec = reconstruct_from_pool(stripped, condition="analogy_graph", llm_mode="offline_structural", seed=11)
            self.assertGreater(len(rec["pruned_tokens"]), 0)
            self.assertGreater(len(rec["kept_tokens"]), 0)
            m = compute_text_metrics(rec["reconstructed_text"], pkg["original_text"], pkg["pool_tokens"], pkg["gold_tokens"])
            self.assertIn("f1", m)
            self.assertIn("rouge_l", m)
            self.assertIn("noise_leak_rate", m)
            self.assertNotIn("weighted_score", m)


class TestServerAPI(unittest.TestCase):
    def test_endpoints(self) -> None:
        srv = create_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(base + "/healthz", timeout=3) as r:
                self.assertEqual(r.status, 200)
                self.assertTrue(json.loads(r.read().decode())["ok"])
            with urllib.request.urlopen(base + "/api/status", timeout=3) as r:
                st = json.loads(r.read().decode())
                self.assertTrue(st["ok"])
                self.assertIn("llm", st)

            req_a = urllib.request.Request(
                base + "/api/pillar-a/run",
                data=json.dumps({"family": "A2", "seed": 42, "budget": 16}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_a, timeout=5) as r:
                out_a = json.loads(r.read().decode())
                self.assertIn("analogy_graph", out_a["runs"])
                self.assertIn("exact_solver", out_a["runs"])

            req_b = urllib.request.Request(
                base + "/api/pillar-b/run",
                data=json.dumps({"text_id": "unseen_tidal_clock", "density": 0.50}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_b, timeout=5) as r:
                out_b = json.loads(r.read().decode())
                self.assertIn("analogy_graph", out_b["runs"])
                self.assertGreater(len(out_b["runs"]["analogy_graph"]["pruned_tokens"]), 0)

            with urllib.request.urlopen(base + "/api/playground/presets", timeout=3) as r:
                presets = json.loads(r.read().decode())["presets"]
                self.assertIn("rag_backpressure", presets)
                self.assertIn("seed_anti_parasite_gate", presets)

            req_rr = urllib.request.Request(
                base + "/api/rr/benchmark",
                data=json.dumps({"n": 40, "out_degree": 3, "k_nearest": 8, "seed": 42}).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_rr, timeout=5) as r:
                out_rr = json.loads(r.read().decode())
                self.assertIn("rr_benchmark", out_rr)

            req_p = urllib.request.Request(
                base + "/api/playground/prune",
                data=json.dumps({
                    "query": PLAYGROUND_PRESETS["rag_backpressure"]["query"],
                    "chunks": PLAYGROUND_PRESETS["rag_backpressure"]["chunks"],
                    "rho": 0.18,
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req_p, timeout=5) as r:
                out_p = json.loads(r.read().decode())
                self.assertGreater(out_p["tokens_saved_pct"], 0.0)
                self.assertGreater(len(out_p["pruned_chunks"]), 0)

            with urllib.request.urlopen(base + "/canvas_viz.js", timeout=3) as r:
                self.assertEqual(r.status, 200)
                self.assertIn("TransportCanvas", r.read().decode("utf-8"))

            # v3.0 endpoints
            with urllib.request.urlopen(base + "/api/memory/state", timeout=3) as r:
                ms = json.loads(r.read().decode())
                self.assertIn("nodes", ms)
                self.assertIn("promotion", ms)

            req_comp = urllib.request.Request(base + "/api/memory/compile", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_comp, timeout=5) as r:
                comp = json.loads(r.read().decode())
                self.assertGreater(len(comp["questions"]), 0)
                qid = comp["questions"][0]["id"]

            req_res = urllib.request.Request(base + "/api/memory/resolve", data=json.dumps({"question_id": qid, "choice": "confirm_done"}).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_res, timeout=5) as r:
                res_out = json.loads(r.read().decode())
                op_id = res_out["resolution"]["operation"]["op_id"]

            req_undo = urllib.request.Request(base + "/api/memory/undo", data=json.dumps({"op_id": op_id}).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_undo, timeout=5) as r:
                self.assertGreater(json.loads(r.read().decode())["undo"]["reverted_count"], 0)

            req_rst = urllib.request.Request(base + "/api/memory/reset", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_rst, timeout=5) as r:
                self.assertIn("nodes", json.loads(r.read().decode()))

            req_sp = urllib.request.Request(base + "/api/playground/stateful-prune", data=json.dumps({"preset_id": "mixed_en_helios", "rho": 0.18}).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_sp, timeout=5) as r:
                self.assertGreater(len(json.loads(r.read().decode())["kept"]), 0)

            req_adv = urllib.request.Request(base + "/api/pillar-a/adversarial", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_adv, timeout=5) as r:
                self.assertGreater(len(json.loads(r.read().decode())["candidates"]), 0)

            req_cont = urllib.request.Request(base + "/api/pillar-b/contamination", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_cont, timeout=5) as r:
                self.assertIn("memorization_f1_gap", json.loads(r.read().decode()))

            req_pc = urllib.request.Request(base + "/api/pillar-c/run", data=b"{}", headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_pc, timeout=8) as r:
                self.assertIn("c1_mixed_utterance", json.loads(r.read().decode()))

            req_adp = urllib.request.Request(base + "/api/rr/adaptive", data=json.dumps({"n": 40, "k_nearest": 8}).encode(), headers={"Content-Type": "application/json"}, method="POST")
            with urllib.request.urlopen(req_adp, timeout=8) as r:
                self.assertIn("adaptive_benchmark", json.loads(r.read().decode()))
        finally:
            srv.shutdown()
            srv.server_close()


class TestPrunerSDK(unittest.TestCase):
    def test_prune_rag_context_phase_transition(self) -> None:
        preset = PLAYGROUND_PRESETS["rag_backpressure"]
        strict = prune_rag_context(preset["query"], preset["chunks"], rho=0.14, min_retention=0.24)
        loose = prune_rag_context(preset["query"], preset["chunks"], rho=8.0, min_retention=0.24)
        self.assertGreater(strict["tokens_saved_pct"], 0.0)
        self.assertGreater(len(strict["pruned_chunks"]), 0)
        self.assertGreaterEqual(len(loose["kept_chunks"]), len(strict["kept_chunks"]))

    def test_match_structural_analogy(self) -> None:
        res = match_structural_analogy(
            "Distributed backpressure feedback loop with buffer queue and circuit breaker threshold",
            [
                {"id": "twin", "title": "Harbor Sluice", "domain": "hydraulics", "text": "Counterweight feedback loop with surge buffer and gate threshold"},
                {"id": "decoy", "title": "Cloud Marketing", "domain": "software", "text": "Distributed cloud platform with modern dashboards"},
            ],
        )
        self.assertIn("twin", res["kept_ids"])
        self.assertIn("decoy", res["pruned_ids"])

    def test_pillar_a_honest_ot_retention(self) -> None:
        prob = generate_problem("A2", seed=42, split="blind_test")
        res = run_solver(strip_ground_truth(prob), solver_name="analogy_graph", budget=16)
        acc = [st["ot_retention"] for st in res["trace"] if st["action"] == "accept"]
        pru = [st["ot_retention"] for st in res["trace"] if st["action"] == "prune"]
        self.assertTrue(acc and pru)
        self.assertGreater(min(acc), max(pru))


class TestReportAndRunAndQuantum(unittest.TestCase):
    def test_rr_exact_parity_with_dijkstra(self) -> None:
        exact = benchmark_rr_vs_dijkstra(n=30, out_degree=3, k_nearest=None, seed=7)
        self.assertEqual(exact["max_distance_diff"], 0.0)
        self.assertGreater(exact["rr"]["operations"], 0)
        knn = benchmark_rr_vs_dijkstra(n=60, out_degree=3, k_nearest=8, seed=7)
        self.assertGreater(knn["op_reduction_pct"], 0.0)

    def test_anti_parasite_preset_and_rr_api(self) -> None:
        for pid, preset in PLAYGROUND_PRESETS.items():
            res = prune_rag_context(preset["query"], preset["chunks"], rho=0.18, min_retention=0.24)
            self.assertGreater(res["tokens_saved_pct"], 0.0, msg=f"{pid} saved_pct")
            self.assertGreater(len(res["kept_chunks"]), 0, msg=f"{pid} kept")
            self.assertGreater(len(res["pruned_chunks"]), 0, msg=f"{pid} pruned")

    def test_adaptive_router_switches_on_hub_heavy(self) -> None:
        res = benchmark_adaptive_router(n=40, k_nearest=8, seed=42)
        self.assertEqual(res["sparse"]["selected"], "report_and_run")
        self.assertEqual(res["hub_heavy"]["selected"], "dijkstra")

    def test_adversarial_and_pillar_c(self) -> None:
        adv = run_adversarial_curriculum(feedback=[{"a": "hyd_sluice", "b": "dist_backpressure", "rating": "good"}])
        self.assertEqual(adv["discriminator"]["n_feedback_used"], 1)
        self.assertGreater(len(adv["candidates"]), 0)

        pc = run_pillar_c_suite()
        c1_best = next(r for r in pc["c1_mixed_utterance"] if r["condition"] == "stateful_4stage_uot")
        self.assertEqual(c1_best["empty_rate"], 0.0)
        self.assertEqual(c1_best["stale_leak_rate"], 0.0)
        self.assertEqual(pc["c2_compiler_undo"]["collateral_damage_rate"], 0.0)
        self.assertEqual(pc["c2_compiler_undo"]["cascade_rollback_recovery"], 1.0)


if __name__ == "__main__":
    unittest.main()
