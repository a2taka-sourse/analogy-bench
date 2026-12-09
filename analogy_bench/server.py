"""ThreadingHTTPServer for analogy-bench Web UI and JSON API."""

from __future__ import annotations

import json
import mimetypes
import os
import re
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlparse

from .llm_router import ask_llm, get_config, get_logs, probe_all, save_config
from .memory import (
    STATEFUL_PRESETS,
    compile_memory_graph,
    resolve_doctor_question,
    score_promotion_candidates,
    stateful_prune,
)
from .pruner import PLAYGROUND_PRESETS, evaluate_contamination, match_structural_analogy, prune_rag_context
from .pillar_a import (
    SOLVERS,
    generate_problem,
    run_adversarial_curriculum,
    run_pillar_a_suite,
    run_solver,
    strip_ground_truth,
    verify_solution,
)
from .pillar_b import (
    CONDITIONS,
    CORPUS,
    build_word_pool,
    compute_text_metrics,
    get_corpus_item,
    reconstruct_from_pool,
    run_pillar_b_density_sweep,
    strip_pool_secrets,
    verify_forgetting_probes,
)
from .pillar_c import build_public_memory_graph, run_pillar_c_suite
from .vault_lint import PersistentVaultManager, _find_evidence_line

WEB_DIR = Path(__file__).resolve().parent / "web"
RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

_DEMO_LOCK = threading.Lock()
_DEMO_CTX: dict[str, Any] = {}
_VAULT_LOCK = threading.Lock()
_VAULT_MGR: PersistentVaultManager | None = None
_VAULT_LAST_SYNC: float = 0.0


def _get_vault_mgr(force_refresh: bool = False) -> PersistentVaultManager:
    global _VAULT_MGR, _VAULT_LAST_SYNC
    with _VAULT_LOCK:
        now = time.time()
        if _VAULT_MGR is None:
            vault_dir = os.environ.get("ANALOGY_VAULT_DIR", "").strip() or r"G:\マイドライブ\obsidian"
            excl = {x.strip() for x in os.environ.get("ANALOGY_EXCLUDE_DIRS", "競馬ML").split(",") if x.strip()}
            state_dir = os.environ.get("ANALOGY_STATE_DIR", "").strip() or r"C:\Users\odeod\.claude\cache\analogy_bench_state"
            _VAULT_MGR = PersistentVaultManager(vault_dir, exclude_dirs=excl, state_dir=state_dir)
            _VAULT_MGR.sync()
            _VAULT_LAST_SYNC = now
        elif force_refresh or (now - _VAULT_LAST_SYNC > 30.0):
            _VAULT_MGR.sync()
            _VAULT_LAST_SYNC = now
        return _VAULT_MGR


def _get_demo_ctx(reset: bool = False) -> dict[str, Any]:
    with _DEMO_LOCK:
        if reset or not _DEMO_CTX:
            store, nodes, edges, sys_meta = build_public_memory_graph()
            _DEMO_CTX.clear()
            _DEMO_CTX.update({
                "store": store,
                "nodes": nodes,
                "edges": edges,
                "system_meta": sys_meta,
                "expel_counters": {},
            })
        return _DEMO_CTX


class AnalogyBenchHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, data: Any, status: int = 200) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.end_headers()

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length).decode("utf-8", errors="ignore")
        return json.loads(raw) if raw.strip() else {}

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/healthz":
            self._send_json({"ok": True})
            return

        if path == "/api/status":
            saved = sorted([p.name for p in RESULTS_DIR.glob("*.json")]) if RESULTS_DIR.exists() else []
            self._send_json({
                "ok": True,
                "version": "3.0.0",
                "pillar_a_families": ["A1", "A2", "A3", "A5"],
                "pillar_a_solvers": SOLVERS,
                "stateful_presets": list(STATEFUL_PRESETS.keys()),
                "pillar_c_ready": True,
                "pillar_b_corpus": [
                    {
                        "id": c["id"],
                        "title": c["title"],
                        "category": c["category"],
                        "split": c["split"],
                        "memorization_confound": c["memorization_confound"],
                    }
                    for c in CORPUS
                ],
                "pillar_b_conditions": CONDITIONS,
                "saved_results": saved,
                "llm": probe_all(),
            })
            return

        if path == "/api/results":
            out = {}
            if RESULTS_DIR.exists():
                for p in sorted(RESULTS_DIR.glob("*.json")):
                    try:
                        out[p.name] = json.loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        pass
            self._send_json({"results": out})
            return

        if path == "/api/llm/config":
            self._send_json(get_config(masked=True))
            return

        if path == "/api/llm/probe":
            self._send_json(probe_all())
            return

        if path == "/api/llm/logs":
            self._send_json({"logs": get_logs()})
            return

        if path == "/api/playground/presets":
            self._send_json({"presets": PLAYGROUND_PRESETS, "stateful_presets": STATEFUL_PRESETS})
            return

        if path == "/api/monkey-rmu":
            m_dir = RESULTS_DIR / "monkey_ablation"
            sanity_3b = {}
            sp = m_dir / "sanity_check_3b.json"
            if sp.is_file():
                try:
                    sanity_3b = json.loads(sp.read_text(encoding="utf-8"))
                except Exception:
                    pass
            rows: list[dict[str, Any]] = []
            for fn in ("local_gpu_3b_results.jsonl", "local_gpu_1_5b_results.jsonl", "frontier_monkey_results.jsonl"):
                fp = m_dir / fn
                if fp.is_file():
                    for line in fp.read_text(encoding="utf-8").splitlines():
                        if line.strip():
                            try:
                                rows.append(json.loads(line))
                            except Exception:
                                pass
            densities = sorted({float(r["density"]) for r in rows})
            modes = sorted({str(r["mode"]) for r in rows})
            self._send_json({
                "sanity_3b": sanity_3b,
                "rows": rows,
                "densities": densities,
                "modes": modes,
                "rust_turboquant": {
                    "compression_ratio": 7.876,
                    "recall_at_10": 0.9380,
                    "recall_at_20": 0.9410,
                    "cpu_latency_us": "290-510",
                    "notes_benchmarked": 964,
                },
            })
            return

        if path.startswith("/docs/screenshots/"):
            fname = path[len("/docs/screenshots/"):]
            shots_dir = (RESULTS_DIR.parent / "docs" / "screenshots").resolve()
            target = (shots_dir / fname).resolve()
            if "/" in fname or "\\" in fname or not str(target).startswith(str(shots_dir)) or not target.is_file():
                self._send_json({"error": "Not found"}, status=404)
                return
            mime, _ = mimetypes.guess_type(str(target))
            data = target.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", mime or "image/png")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return

        if path == "/api/memory/state":
            ctx = _get_demo_ctx()
            st = ctx["store"].to_dict()
            promo = score_promotion_candidates(st["nodes"], edges=ctx["edges"], expel_counters=ctx["expel_counters"])
            self._send_json({**st, "promotion": promo, "edges": ctx["edges"]})
            return

        # Static web files
        rel = "index.html" if path in ("/", "") else path.lstrip("/")
        target = (WEB_DIR / rel).resolve()
        if not str(target).startswith(str(WEB_DIR.resolve())) or not target.is_file():
            if path == "/api/vault/flash":
                from .vault_api import handle_vault_flash
                mgr = _get_vault_mgr(force_refresh=bool(body.get("refresh", False)))
                self._send_json(handle_vault_flash(mgr, body))
                return

            if path == "/api/vault/clip":
                from .vault_api import handle_vault_clip
                mgr = _get_vault_mgr(force_refresh=False)
                self._send_json(handle_vault_clip(mgr, body))
                return

            self._send_json({"error": "Not found"}, status=404)
            return
        mime, _ = mimetypes.guess_type(str(target))
        ctype = mime or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype = f"{ctype}; charset=utf-8"
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            body = self._read_json()
        except Exception as e:
            self._send_json({"error": f"Invalid JSON: {e}"}, status=400)
            return

        try:
            if path == "/api/pillar-a/run":
                fam = str(body.get("family", "A2"))
                seed = int(body.get("seed", 42))
                split = str(body.get("split", "blind_test" if fam == "A5" else "showcase"))
                budget = int(body.get("budget", 16))
                n_decoys = int(body.get("n_decoys", 3))
                solvers = body.get("solvers") or [
                    "analogy_graph",
                    "ablation_no_uot",
                    "ablation_no_hubs",
                    "vector_sim",
                    "random_bfs",
                    "exact_solver",
                ]

                prob = generate_problem(family=fam, seed=seed, split=split, difficulty={"n_decoys": n_decoys})
                pub = strip_ground_truth(prob)
                runs = {}
                for slv in solvers:
                    res = run_solver(pub, solver_name=slv, budget=budget)
                    ver = verify_solution(prob, res)
                    runs[slv] = {**res, "verification": ver}

                self._send_json({
                    "problem_id": prob["problem_id"],
                    "family": prob["family"],
                    "split": prob["split"],
                    "seed": prob["seed"],
                    "budget": budget,
                    "query_subgraph": prob["query_subgraph"],
                    "candidate_subgraphs": prob["candidate_subgraphs"],
                    "goal_spec": prob["goal_spec"],
                    "runs": runs,
                })
                return

            if path == "/api/pillar-a/sweep":
                families = body.get("families") or ["A1", "A2", "A3", "A5"]
                solvers = body.get("solvers") or [
                    "analogy_graph",
                    "ablation_no_uot",
                    "ablation_no_hubs",
                    "vector_sim",
                    "random_bfs",
                    "exact_solver",
                ]
                seeds = body.get("seeds") or [101, 102, 103]
                budgets = body.get("budgets") or [4, 8, 16, 32]
                split = str(body.get("split", "blind_test"))
                res = run_pillar_a_suite(families=families, solvers=solvers, seeds=seeds, budgets=budgets, split=split)
                self._send_json(res)
                return

            if path == "/api/pillar-b/run":
                text_id = str(body.get("text_id", "unseen_tidal_clock"))
                density = float(body.get("density", 0.55))
                coverage = float(body.get("coverage", 0.85))
                noise_mode = str(body.get("noise_mode", "semantic_decoy"))
                seed = int(body.get("seed", 42))
                llm_mode = str(body.get("llm_mode", "offline_structural"))
                conditions = body.get("conditions") or CONDITIONS

                item = get_corpus_item(text_id)
                pkg = build_word_pool(item, density=density, coverage=coverage, noise_mode=noise_mode, seed=seed)
                stripped = strip_pool_secrets(pkg)

                runs = {}
                for cond in conditions:
                    rec = reconstruct_from_pool(stripped, condition=cond, llm_mode=llm_mode, seed=seed)
                    metrics = compute_text_metrics(
                        rec["reconstructed_text"],
                        pkg["original_text"],
                        pkg["pool_tokens"],
                        pkg["gold_tokens"],
                    )
                    runs[cond] = {**rec, "metrics": metrics}

                unlearning = verify_forgetting_probes(text_id) if body.get("check_unlearning") else {"unlearning_status": "not_run"}
                self._send_json({
                    "text_id": text_id,
                    "title": item["title"],
                    "category": item["category"],
                    "split": item["split"],
                    "memorization_confound": item["memorization_confound"],
                    "params": pkg["params"],
                    "pool_tokens": pkg["pool_tokens"],
                    "original_text": pkg["original_text"],
                    "runs": runs,
                    "unlearning": unlearning,
                })
                return

            if path == "/api/pillar-b/sweep":
                text_id = str(body.get("text_id", "unseen_tidal_clock"))
                densities = body.get("densities") or [0.30, 0.50, 0.70, 0.90]
                coverage = float(body.get("coverage", 0.85))
                noise_mode = str(body.get("noise_mode", "semantic_decoy"))
                seeds = body.get("seeds") or [11, 22, 33]
                llm_mode = str(body.get("llm_mode", "offline_structural"))
                res = run_pillar_b_density_sweep(
                    text_id=text_id,
                    densities=densities,
                    coverage=coverage,
                    noise_mode=noise_mode,
                    seeds=seeds,
                    llm_mode=llm_mode,
                )
                self._send_json(res)
                return

            if path == "/api/rr/benchmark":
                from .report_and_run import benchmark_rr_vs_dijkstra

                n = int(body.get("n", 80))
                out_degree = int(body.get("out_degree", 3))
                k_nearest = body.get("k_nearest", 16)
                k_nearest = int(k_nearest) if k_nearest is not None else None
                seed = int(body.get("seed", 42))
                rr_res = benchmark_rr_vs_dijkstra(n=n, out_degree=out_degree, k_nearest=k_nearest, seed=seed)
                self._send_json({"rr_benchmark": rr_res})
                return

            if path == "/api/playground/prune":
                mode = str(body.get("mode", "prune"))
                rho = float(body.get("rho", 0.18))
                eps = float(body.get("eps", 0.06))
                min_ret = float(body.get("min_retention", 0.42))
                if mode == "analogy":
                    out = match_structural_analogy(
                        source_text=str(body.get("query", "")),
                        candidates=body.get("candidates") or [],
                        rho=rho,
                        eps=eps,
                        min_retention=min_ret,
                    )
                else:
                    out = prune_rag_context(
                        query=str(body.get("query", "")),
                        chunks=body.get("chunks") or [],
                        rho=rho,
                        eps=eps,
                        min_retention=min_ret,
                    )
                self._send_json(out)
                return

            if path == "/api/llm/config":
                self._send_json(save_config(body))
                return

            if path == "/api/llm/test":
                prompt = str(body.get("prompt", "Reply with OK and your model name."))
                provider = body.get("provider")
                self._send_json(ask_llm(prompt, provider=provider))
                return

            if path == "/api/memory/compile":
                ctx = _get_demo_ctx()
                comp = compile_memory_graph(ctx["store"], graph_edges=ctx["edges"], system_meta=ctx["system_meta"])
                self._send_json(comp)
                return

            if path == "/api/memory/resolve":
                ctx = _get_demo_ctx()
                qid = str(body.get("question_id", ""))
                choice = str(body.get("choice", "skip"))
                comp = compile_memory_graph(ctx["store"], graph_edges=ctx["edges"], system_meta=ctx["system_meta"])
                q_obj = next((q for q in comp["questions"] if q["id"] == qid), None)
                if q_obj is None:
                    self._send_json({"error": f"Question not found: {qid}"}, status=404)
                    return
                res = resolve_doctor_question(ctx["store"], q_obj, choice)
                after_comp = compile_memory_graph(ctx["store"], graph_edges=ctx["edges"], system_meta=ctx["system_meta"])
                self._send_json({"resolution": res, "compiled": after_comp, "state": ctx["store"].to_dict()})
                return

            if path == "/api/memory/undo":
                ctx = _get_demo_ctx()
                op_id = str(body.get("op_id", ""))
                undo_res = ctx["store"].revoke_op(op_id)
                after_comp = compile_memory_graph(ctx["store"], graph_edges=ctx["edges"], system_meta=ctx["system_meta"])
                self._send_json({"undo": undo_res, "compiled": after_comp, "state": ctx["store"].to_dict()})
                return

            if path == "/api/memory/reset":
                ctx = _get_demo_ctx(reset=True)
                st = ctx["store"].to_dict()
                promo = score_promotion_candidates(st["nodes"], edges=ctx["edges"], expel_counters=ctx["expel_counters"])
                self._send_json({**st, "promotion": promo, "edges": ctx["edges"]})
                return

            if path == "/api/playground/stateful-prune":
                ctx = _get_demo_ctx()
                preset_id = body.get("preset_id")
                utt = str(body.get("utterance") or (STATEFUL_PRESETS.get(preset_id, {}) or {}).get("utterance") or "")
                rho = float(body.get("rho", 0.18))
                apply_upd = bool(body.get("apply_updates", False))
                corpus = list(ctx["store"].latest_by_key().values())
                out = stateful_prune(utt, corpus, frontier=ctx["store"], edges=ctx["edges"], rho=rho, apply_updates=apply_upd)
                self._send_json(out)
                return

            if path == "/api/pillar-a/adversarial":
                seed = int(body.get("seed", 42))
                fb = body.get("feedback") or []
                top_k = int(body.get("top_k", 8))
                self._send_json(run_adversarial_curriculum(seed=seed, feedback=fb, top_k=top_k))
                return

            if path == "/api/pillar-b/contamination":
                provider = str(body.get("provider", "offline_structural"))
                density = float(body.get("density", 0.45))
                seed = int(body.get("seed", 42))
                self._send_json(evaluate_contamination(provider=provider, density=density, seed=seed))
                return

            if path == "/api/pillar-c/run":
                self._send_json(run_pillar_c_suite())
                return

            if path == "/api/rr/adaptive":
                from .report_and_run import benchmark_adaptive_router

                n = int(body.get("n", 120))
                k_nearest = int(body.get("k_nearest", 16))
                seed = int(body.get("seed", 42))
                self._send_json({"adaptive_benchmark": benchmark_adaptive_router(n=n, k_nearest=k_nearest, seed=seed)})
                return

            if path == "/api/vault/flash":
                from .vault_api import handle_vault_flash
                mgr = _get_vault_mgr(force_refresh=bool(body.get("refresh", False)))
                self._send_json(handle_vault_flash(mgr, body))
                return

            if path == "/api/vault/clip":
                from .vault_api import handle_vault_clip
                mgr = _get_vault_mgr(force_refresh=False)
                self._send_json(handle_vault_clip(mgr, body))
                return

            self._send_json({"error": "Not found"}, status=404)
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)


def create_server(host: str = "127.0.0.1", port: int = 3810) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), AnalogyBenchHandler)


def serve(host: str | None = None, port: int = 3810) -> None:
    env_port = os.environ.get("PORT")
    resolved_port = int(env_port) if env_port else int(port)
    resolved_host = host or ("0.0.0.0" if env_port else "127.0.0.1")
    srv = create_server(host=resolved_host, port=resolved_port)
    print(f"AnalogyBench Web UI listening on http://{resolved_host}:{resolved_port}/")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
