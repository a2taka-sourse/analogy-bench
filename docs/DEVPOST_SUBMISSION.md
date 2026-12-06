<!--
=== SLAY HACKS 2026 MANUAL SUBMISSION CHECKLIST ===
Deadline: 2026-12-08 07:00 JST (2026-12-07 17:00 EST)
1. Create public GitHub repo `analogy-bench` under `a2taka-sourse` and push:
   git remote add origin https://github.com/a2taka-sourse/analogy-bench.git
   git push -u origin main
2. Deploy on Render via `render.yaml` for a live public URL.
3. Upload `docs/demo/analogy_bench_demo.mp4` to YouTube (Unlisted or Public).
4. Submit on https://slayy-hacks.devpost.com/ using the copy-paste fields below.
-->

# Devpost Submission — SLAY HACKS 2026

## Project Name
Analogy Engine v3.0 — Stateful Memory Compiler, KL-UOT Pruner & 3-Pillar Benchmark

## Tagline
"The problem with AI memory isn't context size — it's order of operations." Deterministic Memory Compiler, Read/Write Splitter, KL-UOT Pruner, Rust TurboQuant 4-Bit & RMU-Unlearned 3B Benchmark.

## Inspiration
AI coding agents and RAG pipelines fail in two quiet ways:
1. **Stale-state pollution**: Naive vector RAG retrieves closed/completed project notes alongside active ones (`66.7%` stale leak rate on mixed update+query prompts).
2. **Memorization illusion**: LLMs often score well on benchmarks simply because they memorized literary/textbook passages during pretraining, not because they can reconstruct structure from noisy evidence.

We built `analogy-bench` to fix both: **compile state before retrieval**, **prune distractors with KL-Unbalanced Optimal Transport**, and **prove structural recovery even after erasing memorized knowledge from model weights**.

## What it does
- **01 / Playground (60fps KL-UOT & 4-Stage Read/Write Split)**: Dragging $\rho$ triggers a real-time 60fps phase transition on HTML5 Canvas (`57.7%` token savings). The 4-stage EN/JA stateful pruner splits `"Project X is finished. What next?"` into a synchronous state update + clean search query (`84.4%` token savings, **`0.00%` stale leak**).
- **02 / Compiler & Doctor (MemFSM 2-Bit & Cascade Undo)**: Runs deterministic `L001–L007` & `SYS-*` contradiction/staleness checks, aggregates entity-level VoI questions, and supports **100% cascade `/undo`**.
- **03 / Pillar A (Graph Core, Adversarial GAN & Adaptive R&R)**: `1.00` Success@Budget (`0.00` FAR) on `A1/A2/A3/A5`, 5x human-feedback Adversarial Discriminator/Generator, and Adaptive Report-and-Run (`arXiv:2612.03886`, up to `22.88%` fewer ops on sparse $k$-NN).
- **04 / Pillar B (Infinite Monkey + RMU 3B & Gemma-4 Unlearning)**:
  - **RMU Weight-Edited `Qwen2.5-3B-Instruct`**: Erases `Hamlet` verbatim & `Claudius` recall to **0%** while keeping binary-search-tree explanations and non-Shakespeare court-drama prose **100% intact**.
  - **Phase-Transition Result**: With archetype matched-filter + isotropic pool denoising, `RMU-Unlearned 3B + Story Compiler` beats `RMU-Unlearned 3B (Direct)` across `p=0.2..0.6` (`0.4499` vs `0.2790` at `p=0.2`; **`0.5568`** vs `0.4049` at `p=0.4`) and **outperforms unablated `Claude Sonnet` (`0.5300`) and `DeepSeek-V4.1` (`0.4849`) at `p=0.4`**.
- **05 / Zero-Dep Rust TurboQuant 4-Bit & Instant OSS Tools**:
  - Pure `std` Rust (`SplitMix64` ±1 signs + FWHT + 16-level Lloyd-Max 4-bit): **`7.876×` compression** (`1.97 MB -> 250.7 KB`), **`Recall@10 = 0.9380`**, **`290–510 µs`** CPU search.
  - Drop-in **`python -m analogy_bench mcp`** (zero-dep stdio MCP server) and **`python -m analogy_bench lint-dir ./my-vault`** for any local Markdown/Obsidian folder.

## How we built it
- **Math & Compiler Core**: Pure Python + NumPy/SciPy/scikit-learn (`unbalanced_sinkhorn_kl`, `personalized_pagerank`, `MemFSMFrontierStore`, `compile_memory_graph`).
- **Rust TurboQuant 4-Bit**: Zero-crate `std` Rust binary (`rust_turboquant/src/main.rs`) for fast 4-bit quantized vector indexing.
- **Unlearning & Phase-Transition Harness**: PyTorch + Transformers on `RTX 5060 Ti 16GB` (`RMU` on layers 5–7 MLP of `Qwen2.5-3B-Instruct`, plus `google/gemma-4-E2B-it` Task Vector Negation).
- **Observatory & MCP**: Zero-dependency `ThreadingHTTPServer` + HTML5 Canvas/SVG UI + stdio JSON-RPC 2.0 MCP server.

## Challenges we ran into (Honest Negative Results)
- **60-Axis Contrastive MLP Projector (Deprecated)**: We trained a 60-axis contrastive MLP expecting better noise rejection, but at `5×` monkey noise it **degraded `noise_leak_rate` to `0.7500`**. We honestly deprecated it in favor of raw `Qwen3-Embedding` + Rust TurboQuant + `doc_type` prior (**`0.0000` noise leak**, `Recall@3 = 0.9167`).
- **RMU Over-Unlearning**: Initial RMU (`steering_mult=2.0, retain_weight=15.0`) suppressed general medieval drama vocabulary (`p=1.0` dropped to `0.1609`). Recalibrating to `steering_mult=1.2, retain_weight=40.0` with non-Shakespeare court-drama retain passages isolated `Hamlet/Claudius` (`0%`) while preserving dramatic fluency (`p=0.4 -> 0.5568`).

## Accomplishments that we're proud of
- **30/30 deterministic unit & integration tests passing** with zero GPU required.
- **0.00% stale leak** and **100% cascade `/undo`** on mixed EN/JA stateful memory updates.
- **Unlearned 3B local model + Story Compiler beating unablated Claude Sonnet** at `p=0.4` vocabulary density.

## What we learned
Order of operations beats raw context window size: compiling state, isolating scope, and pruning distractors via KL-UOT turns a small, unlearned 3B model into a stronger structural reasoner than a much larger frontier model prompting raw noisy tokens.

## What's next
- Publish `turboquant-rs` as a standalone Rust crate + WebAssembly package for browser-native Obsidian/Markdown search.
- Expand `analogy-bench mcp` with persistent SQLite/JSONL MemFSM backing for daily Claude Code / Cursor / Antigravity workflows.

## Built With
`python`, `rust`, `numpy`, `scipy`, `scikit-learn`, `pytorch`, `javascript`, `html5-canvas`, `css3`, `optimal-transport`, `memfsm`, `mcp`
