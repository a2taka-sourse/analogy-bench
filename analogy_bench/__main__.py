"""CLI entry point for analogy-bench (serve, bench-a, bench-b, bench-llm)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .llm_router import probe_all
from .mcp_server import run_mcp_stdio
from .pillar_a import run_pillar_a_suite
from .pillar_c import run_pillar_c_suite
from .transfer_gate import run_transfer_gate_benchmark
from .vault_lint import explain_vault_query, lint_markdown_dir
from .pillar_b import (
    build_word_pool,
    compute_text_metrics,
    get_corpus_item,
    reconstruct_from_pool,
    run_pillar_b_density_sweep,
    strip_pool_secrets,
)
from .server import serve


def main() -> int:
    parser = argparse.ArgumentParser(prog="analogy_bench", description="SLAY HACKS 2026 Two-Pillar Analogy Engine")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start the Analogy Engine Web UI server")
    p_srv.add_argument("--host", default=None)
    p_srv.add_argument("--port", type=int, default=3810)

    p_a = sub.add_parser("bench-a", help="Run reproducible Pillar A Graph Core Benchmark")
    p_a.add_argument("--seeds", type=int, default=5)
    p_a.add_argument("--split", default="blind_test")
    p_a.add_argument("--out", default="results/pillar_a_blind_test.json")

    p_b = sub.add_parser("bench-b", help="Run reproducible Pillar B Infinite Monkey Benchmark")
    p_b.add_argument("--text-id", default="unseen_tidal_clock")
    p_b.add_argument("--seeds", type=int, default=3)
    p_b.add_argument("--mode", default="offline_structural")
    p_b.add_argument("--out", default="results/pillar_b_offline.json")

    p_llm = sub.add_parser("bench-llm", help="Run live LLM Pillar B comparison (Known Literary vs Unseen Control)")
    p_llm.add_argument("--provider", default="opencode")
    p_llm.add_argument("--density", type=float, default=0.45)
    p_llm.add_argument("--coverage", type=float, default=0.85)
    p_llm.add_argument("--seed", type=int, default=42)
    p_llm.add_argument("--out", default="results/pillar_b_llm_live.json")

    p_c = sub.add_parser("bench-c", help="Run reproducible Pillar C Stateful Memory & Compiler Benchmark")
    p_c.add_argument("--out", default="results/pillar_c_stateful_bench.json")

    p_lint = sub.add_parser("lint-dir", help="Lint a local Markdown / Obsidian directory for memory contradictions")
    p_lint.add_argument("directory", help="Path to Markdown directory")
    p_lint.add_argument("--stale-days", type=int, default=30)
    p_lint.add_argument("--json", action="store_true", dest="as_json")

    p_exp = sub.add_parser("explain", help="Compare naive TF-IDF vs Stateful Frontier + KL-UOT on a vault query")
    p_exp.add_argument("directory", help="Path to Markdown directory")
    p_exp.add_argument("query", help="Search query")
    p_exp.add_argument("--top-k", type=int, default=5)
    p_exp.add_argument("--json", action="store_true", dest="as_json")

    p_tr = sub.add_parser("bench-transfer", help="Run Precedent Transferability Gate vs Mem0 passthrough benchmark")
    p_tr.add_argument("--out", default="results/transfer_gate_bench.json")

    sub.add_parser("mcp", help="Run zero-dependency stdio MCP server")

    args = parser.parse_args()

    if args.cmd == "serve":
        serve(host=args.host, port=args.port)
        return 0

    if args.cmd == "bench-a":
        seeds = [101 + i for i in range(args.seeds)]
        res = run_pillar_a_suite(seeds=seeds, split=args.split)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Pillar A benchmark ({len(res['rows'])} runs) to {out_path}")
        return 0

    if args.cmd == "bench-b":
        seeds = [11 + i * 11 for i in range(args.seeds)]
        res = run_pillar_b_density_sweep(text_id=args.text_id, seeds=seeds, llm_mode=args.mode)
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Pillar B benchmark ({len(res['rows'])} runs) to {out_path}")
        return 0

    if args.cmd == "bench-llm":
        probe = probe_all()
        text_ids = ["shakespeare_sonnet18", "unseen_tidal_clock"]
        conds = ["random_monkey", "vanilla_llm", "vector_rag", "analogy_graph"]
        entries = []
        for tid in text_ids:
            item = get_corpus_item(tid)
            pkg = build_word_pool(item, density=args.density, coverage=args.coverage, noise_mode="semantic_decoy", seed=args.seed)
            stripped = strip_pool_secrets(pkg)
            runs = {}
            for cond in conds:
                rec = reconstruct_from_pool(stripped, condition=cond, llm_mode=args.provider, seed=args.seed)
                metrics = compute_text_metrics(
                    rec["reconstructed_text"],
                    pkg["original_text"],
                    pkg["pool_tokens"],
                    pkg["gold_tokens"],
                )
                runs[cond] = {
                    "condition": cond,
                    "llm_mode": rec["llm_mode"],
                    "reconstructed_text": rec["reconstructed_text"],
                    "kept_count": len(rec.get("kept_tokens", [])),
                    "pruned_count": len(rec.get("pruned_tokens", [])),
                    "elapsed_ms": rec["elapsed_ms"],
                    "metrics": metrics,
                }
            entries.append({
                "text_id": tid,
                "title": item["title"],
                "memorization_confound": item["memorization_confound"],
                "params": pkg["params"],
                "runs": runs,
            })
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"provider": args.provider, "probe": probe.get(args.provider, {}), "entries": entries}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved live LLM Pillar B benchmark ({len(entries)} passages) to {out_path}")
        return 0

    if args.cmd == "bench-c":
        res = run_pillar_c_suite()
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Pillar C stateful benchmark to {out_path}")
        return 0

    if args.cmd == "lint-dir":
        res = lint_markdown_dir(args.directory, stale_days=args.stale_days)
        if args.as_json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"Scanned {res['files_scanned']} markdown files in {res['directory']}")
            print(f"Diagnostics: {len(res['diagnostics'])} | VoI Questions: {len(res['questions'])}")
            for d in res["diagnostics"][:10]:
                print(f"  [{d['severity'].upper()}] {d['rule']} {d['name']}: {d['message']}")
        return 0

    if args.cmd == "explain":
        res = explain_vault_query(args.directory, args.query, top_k=args.top_k)
        if args.as_json:
            print(json.dumps(res, indent=2, ensure_ascii=False))
        else:
            print(f"Query: {res['query']} (Vault: {res['directory']})")
            print("KEPT (Stateful Frontier + KL-UOT):")
            for r in res["kept"]:
                print(f"  + {r['rel_path']}:{r['line']} (score={r['score']}) -> {r['snippet']}")
            print("DROPPED (State DONE/CLIP/DORMANT):")
            for r in res["dropped_state"][:5]:
                print(f"  - {r['rel_path']}:{r['line']} [{r['reason']}] -> {r['snippet']}")
            print("DROPPED (Active but KL-UOT Pruned):")
            for r in res["dropped_pruned"][:5]:
                print(f"  ~ {r['rel_path']}:{r['line']} -> {r['snippet']}")
        return 0

    if args.cmd == "bench-transfer":
        res = run_transfer_gate_benchmark()
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved Transfer Gate benchmark ({res['n_cases']} cases) to {out_path}")
        return 0

    if args.cmd == "mcp":
        return run_mcp_stdio()

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
