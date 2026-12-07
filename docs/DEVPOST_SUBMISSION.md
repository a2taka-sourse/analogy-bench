<!--
=== SLAY HACKS 2026 MANUAL SUBMISSION CHECKLIST ===
Deadline: 2026-12-08 07:00 JST (2026-12-07 17:00 EST) [or Dec 26 07:00 JST if extended — submit before Dec 8 07:00 JST!]
1. Public GitHub repo: https://github.com/a2taka-sourse/analogy-bench (MIT License)
2. Deploy on Render via `render.yaml` (`healthCheckPath: /healthz`) for a live public URL.
3. Upload `docs/demo/analogy_bench_demo.mp4` (2m 39s) to YouTube (Unlisted or Public).
4. Submit on https://slayy-hacks.devpost.com/ using the copy-paste fields below.
-->

# Devpost Submission — SLAY HACKS 2026

## 1. Project Name & Overview
**Analogy Engine v3.0 — Stateful Memory Compiler, KL-UOT Pruner & 3-Pillar Benchmark**

> *"The problem with AI memory isn't context size — it's order of operations: Compile State -> Split Read/Write -> Route Active Frontier -> Prune by KL-UOT -> Verify Non-Circularly."*

`analogy-bench` is a **zero-GPU, training-free Python + Rust OSS library**, **zero-dependency stdio MCP Server**, and **3-View Light Editorial Web UI (`Focus` / `Workbench` / `Evidence`)** that stops AI coding agents and RAG pipelines from retrieving stale/closed notes and blindly reusing incompatible precedents.

## 2. Problem, Solution & Target Users
- **Target Users**: Developers using AI coding agents (Claude Code, Cursor, Antigravity) with evolving Markdown/Obsidian engineering vaults or Mem0-style agent memory, plus AI researchers evaluating structural reasoning vs. pretraining memorization.
- **Problem 1 (Stale-State Pollution)**: Naive `char TF-IDF (2-4gram) top-3` retrieval leaks closed/completed project notes alongside active ones (`16/24 = 66.7%` stale leak rate on mixed update+query prompts).
- **Problem 2 (False-Analogy Precedent Reuse)**: Retrieving a surface-similar past fix (e.g., shared-memory IPC or horse-racing replay snapshots) without checking preconditions causes agents to apply solutions to incompatible environments.
- **Problem 3 (Memorization Illusion)**: Standard LLM benchmarks conflate pretraining memorization with genuine structural reconstruction.
- **Solution**: Compile bi-temporal MemFSM state (`L001–L007`, `SYS-*`) before retrieval, split mixed EN/JA read/write utterances, prune distractors with **KL-Unbalanced Optimal Transport (KL-UOT)**, gate precedents with explicit precondition checks, and verify structural recovery even after erasing memorized knowledge from model weights.

## 3. AI Implementation (Models, Algorithms & Frameworks)
- **Zero-GPU Runtime & MCP Core (Python, NumPy, SciPy, scikit-learn)**:
  - `unbalanced_sinkhorn_kl` & `personalized_pagerank` (`analogy_bench/math_core.py`) for KL-UOT context pruning and structural graph routing.
  - `MemFSMFrontierStore` & `compile_memory_graph` (`analogy_bench/memory/`) for deterministic contradiction linting, `exact_key_rollback` cascade `/undo`, and multi-turn persistence (`Update -> Query -> Undo -> Re-Query`).
  - `check_precedent_transfer` (`analogy_bench/transfer_gate.py`) for gating Mem0/Vault precedents by mechanism and precondition compatibility.
- **Zero-Dependency Rust TurboQuant 4-Bit (`rust_turboquant/`)**: Pure `std` Rust (`SplitMix64` ±1 signs + FWHT + 16-level Gaussian Lloyd-Max 4-bit + LUT search) achieving **`7.876×` compression** (`1.97 MB -> 250.7 KB` on 964 notes, 512d), **`Recall@10 = 0.9380`**, **`Recall@20 = 0.9410`**, and **`290–510 µs`** CPU search.
- **Offline GPU Unlearning & Phase-Transition Harness (PyTorch, Transformers, `RTX 5060 Ti 16GB`)**:
  - **RMU Weight-Edited `Qwen2.5-3B-Instruct`**: Layers 5–7 MLP updated for 80 steps (`steering_mult=1.2, retain_weight=40.0`). `Hamlet` verbatim & `Claudius` recall drop to **0%** while BST explanation & non-Shakespeare court-drama prose stay **100% intact** (`retain MSE = 0.0696`). On this exact same unlearned 3B model, adding the Story Compiler lifts `p=0.4` semantic similarity by **`+0.1519`** (`0.4049 -> 0.5568`), also surpassing unablated `Claude Sonnet` (`0.5300`) and `DeepSeek-V4.1` (`0.4849`).
  - **`google/gemma-4-E2B-it` Task Vector Negation**: At $\lambda = 2.0$, Shakespeare verbatim ROUGE-L drops `0.4183 -> 0.0754` while general capability controls stay **`1.00` (4/4)**.

## 4. Working Demo & Repository Access
- **Source Code**: `https://github.com/a2taka-sourse/analogy-bench` (MIT License)
- **Demo Video**: `https://www.youtube.com/watch?v=Kz05jxiPIyQ` *(Note: binary `.mp4` files are excluded from git via `.gitignore` and hosted externally.)*
- **Run Locally (Zero GPU, No API Key Required)**:
  ```bash
  pip install -r requirements.txt
  python -m unittest discover -s tests -v   # 35/35 passing
  python -m analogy_bench serve             # 3-View Web UI (Focus / Workbench / Evidence) on port 3810
  python -m analogy_bench explain ./my-vault "What audio pipeline should we use next?"
  python -m analogy_bench mcp               # Zero-dep stdio MCP server
  ```
- **Live Demo**: https://analogy-bench.onrender.com/ (Render, verified: /healthz returns {"ok": true})- **Cloud Deploy**: `render.yaml` (`healthCheckPath: /healthz`, Python `3.11.11`).
- 

## 5. Screenshots (`docs/screenshots/`)
*(Note: UI was upgraded to the 3-View Light Editorial layout — `Focus` / `Workbench` / `Evidence`; benchmark & RMU plots below are current, and fresh 3-View UI captures will replace legacy `01`–`04` captures before final Devpost upload.)*
1. `01_playground_canvas.png` — 60fps KL-UOT Transport & Mass Pruning (`57.7%` token savings on default preset)
2. `02_pillar_a_slime.png` — Pillar A Slime-Mold Graph Search (`1.00` Success@Budget, `0.00` FAR across 480 runs)
3. `03_pillar_b_monkey_diff.png` — Pillar B Infinite Monkey Structural Recovery
4. `04_llm_receipts_scope.png` — Pillar C & Honest Scope of Claims Ledger
5. `05_monkey_phase_transition.png` — RMU-Unlearned 3B + Story Compiler vs Frontier LLMs
6. `06_rmu_paired_seed_delta.png` — Per-Seed Paired Gain (`Compiler - Direct`) across Seeds 42, 101, 2026

## 6. Responsible AI, Privacy, External Dependencies & Honest Limitations
- **Privacy & Hygiene**: Automated `test_doc_consistency.py` scans `README.md` and `docs/DEVPOST_SUBMISSION.md` for 3 known local hostnames/usernames and localhost loopback URLs (complemented by a manual git history review).
- **External Dependencies**: Core runtime (`serve`, `mcp`, `explain`, `lint-dir`, `bench-a`, `bench-c`, `bench-transfer`) runs 100% offline with zero external APIs. Optional live LLM providers (`OpenAI`, `Gemini`, `OpenCode`) require user-supplied keys/CLIs.
- **Honest Limitations & Negative Results**:
  - **60-Axis Contrastive MLP Projector (Deprecated)**: Degraded `5×` noise leak to `0.7500`; honestly deprecated in favor of raw `Qwen3-Embedding` + Rust TurboQuant + `doc_type` prior (**`0.0000` noise leak**, `Recall@3 = 0.9167`).
  - **Pillar C1 Trade-offs & Missed Case (`1/24`)**: `stateful_4stage_uot` achieved `23/24` Hit@3 (`0/24` stale leak, **`1/24 = 4.17%` false updates overall / `1/8` on no-update queries**, `84.4%` context pruning vs `87.1%` for `char TF-IDF top-3` which leaks `16/24 = 66.7%` stale notes). Missed 1/24 query (`"LegacyBusからZeroCopyIPCに移行した。共有メモリリングバッファの仕様は？"`).
  - **Adaptive Report-and-Run (`arXiv:2612.03886`)**: The reported `22.88%` reduction (`36,244` vs `46,999` at `n=200`) measures relaxation operation counts, not Python wall-clock time (`16.68 ms` vs Dijkstra `5.89 ms`), and `n=60–200` is below the paper's `n=1024–4096` evaluation regime.
  - **Transfer Gate (`1/6` false adoption)**: Cuts false adoption from `100%` (`6/6` raw Mem0) and `50%` (`3/6` 1-line heuristic) down to `16.7%` (`1/6`) with `100%` (`6/6`) valid transfer, while not claiming full theorem-proving over unannotated prose.

## 7. Team & Built With
- **Team**: Solo developer (`a2taka-sourse`, University student)
- **Built With**: `python`, `rust`, `numpy`, `scipy`, `scikit-learn`, `pytorch`, `javascript`, `html5-canvas`, `css3`, `optimal-transport`, `memfsm`, `mcp`
