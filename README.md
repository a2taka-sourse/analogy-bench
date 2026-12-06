# Analogy Engine v3.0 // Stateful Memory Compiler, KL-UOT Pruner & 3-Pillar Benchmark

> **"The problem with AI memory isn't context size — it's order of operations: Compile State -> Split Read/Write -> Route Active Frontier -> Prune by KL-UOT -> Verify Non-Circularly."**

![RMU 3B vs Frontier Phase Transition](docs/screenshots/05_monkey_phase_transition.png)

Built for **SLAY HACKS 2026**, `analogy-bench` is a **zero-GPU, training-free Python + Rust OSS library**, **stdio MCP Server**, and **5-Tab Dark Scientific Observatory** unifying:
1. **Stateful Memory Compiler & MemFSM (`analogy_bench/memory/`, `vault_lint.py`)**: Deterministic `L001–L007` & `SYS-*` contradiction/staleness linting, entity-grouped VoI Doctor questions, cross-lingual (EN/JA) Read/Write utterance splitting, **100% cascade `/undo`**, and `analogy-bench lint-dir ./my-vault` for any local Markdown/Obsidian folder.
2. **KL-UOT RAG Context Pruner & Zero-Dep MCP Server (`prune_rag_context`, `mcp_server.py`)**: Drop surface-similar fluff and false-analogy distractors before LLM generation (`57.7%–84.4%` prompt token savings), or plug directly into Claude Code / Cursor / Antigravity via `python -m analogy_bench mcp`.
3. **Zero-Dependency Rust TurboQuant 4-Bit (`rust_turboquant/`)**: Pure `std` Rust (`SplitMix64` ±1 signs + FWHT + 16-level Gaussian Lloyd-Max 4-bit + LUT search): **`7.876×` compression**, **`Recall@10 = 0.9380`**, **`290–510 µs`** CPU search.
4. **Non-Circular 3-Pillar Benchmark**:
   - **Pillar A (Graph Core + Adversarial GAN)**: Independent typed graph discovery (`A1/A2/A3/A5`) + 5x human-feedback Discriminator/Generator + Adaptive Report-and-Run (`arXiv:2612.03886`).
   - **Pillar B (Infinite Monkey + RMU 3B & Gemma-4 Unlearning)**: Word-pool reconstruction separating pretraining memorization from structural recovery (`RMU-Unlearned Qwen2.5-3B + Story Compiler` beats unablated `Claude Sonnet` at `p=0.4`: `0.5568` vs `0.5300`).
   - **Pillar C (Stateful Contradiction & Safe Undo)**: Mixed update+query utterances (`0%` empty rate, `0%` stale leak, `84.4%` token savings, `100%` cascade rollback).

---

## 3-Line Python, CLI & MCP Quickstart (Zero GPU, No API Key Required)

```python
from analogy_bench import prune_rag_context, stateful_prune, lint_markdown_dir

# 1. Stateless KL-UOT RAG pruning (57.7% token savings on default preset)
res = prune_rag_context(query, chunks, rho=0.18)
clean_context = res["kept_chunks"]

# 2. Stateful 4-stage EN/JA Read/Write Split -> Frontier -> PPR -> KL-UOT -> Critic
out = stateful_prune("Project Helios is finished. What audio pipeline next?", corpus, frontier=store)

# 3. Deterministic Markdown / Obsidian Vault Linter (L001-L007 & SYS-*)
report = lint_markdown_dir("./my-vault", stale_days=30)
```

```bash
python -m analogy_bench lint-dir ./my-vault   # Lint any Markdown/Obsidian folder
python -m analogy_bench mcp                 # Start zero-dep stdio MCP server
python -m analogy_bench serve               # Launch 5-Tab Web Observatory
```

---

## Measured Benchmark Results (Reproducible in `results/`)

### 1. Pillar C — Stateful Memory & Compiler (`results/pillar_c_stateful_bench.json`)
- **C1 (24 Mixed Update+Query, EN/JA + Boundary Guards)**:
  - `naive_vector_rag`: `stale_leak_rate = 0.6667`, `gold_recall@3 = 1.00`
  - `unsplit_critic` (pre-fix baseline): `empty_rate = 0.0417`, `stale_leak_rate = 0.4583`
  - **`stateful_4stage_uot`**: **`empty_rate = 0.00`**, **`stale_leak_rate = 0.00`**, `gold_recall@3 = 0.9583`, **`avg_tokens_saved = 84.4%`**
- **C2 (Compiler & Safe Undo)**:
  - Detected all 7 planted rules (`L001, L002, L004, L006, L007, SYS-KEY-COLLISION, SYS-STALE-GRAPH`)
  - **`collateral_damage_rate = 0.00`**, **`cascade_rollback_recovery = 1.00`**
- **C3 (10 Doc-Type Prior Queries, Design vs Old Log)**:
  - `no_doc_prior`: `design_mrr = 0.60`, `design_top1_rate = 0.20`
  - **`with_doc_prior`**: **`design_mrr = 0.90`**, **`design_top1_rate = 0.80`**

### 2. Pillar A — Blind Test (480 runs, `budget = 8`) & Adaptive Report-and-Run
- **`analogy_graph` (KL-UOT)**: **`1.00` Success@Budget** with **`0.00` False Adoption Rate** across `A1/A2/A3/A5` (vs `vector_sim = 0.00` on `A1/A2/A5`).
- **Adaptive Report-and-Run (`arXiv:2612.03886`)**: `0.0` max distance diff vs Dijkstra, up to **22.88% fewer operations** on sparse $k$-NN (`n=200`), and automatic fallback to Dijkstra on hub-heavy graphs.

### 3. Pillar B — Infinite Monkey & Gemma-4-E2B Task Vector Negation
- **Unseen Control (`unseen_tidal_clock`, `opencode/hy4-flash-free`)**: `analogy_graph` achieves `0.6444` F1 / `0.1373` noise leak vs `vector_rag` `0.3611` F1 / `0.2636` leak.
- **Local `google/gemma-4-E2B-it` Task Vector Negation (`RTX 5060 Ti 16GB`)**: At $\lambda = 2.0$, Shakespeare verbatim ROUGE-L drops `0.4183 -> 0.0754` while general capability controls stay **`1.00` (4/4)**.

### 4. Rust TurboQuant 4-Bit & RMU-Unlearned 3B Phase-Transition (`rust_turboquant/`, `results/monkey_ablation/`)
- **Zero-Dependency Rust TurboQuant 4-Bit (`rust_turboquant/`)**: Pure `std` Rust (`SplitMix64` ±1 signs + FWHT + 16-level Gaussian Lloyd-Max 4-bit + LUT search). Benchmarked on 964 clean notes (512d): **`7.876×` compression** (`1.97 MB -> 250.7 KB`), **`Recall@10 = 0.9380`**, **`Recall@20 = 0.9410`**, **`290–510 µs`** CPU search.
- **RMU-Unlearned `Qwen2.5-3B-Instruct` + Story Compiler vs Frontier (`results/monkey_ablation/`)**:
  - **RMU Sanity Gate (`sanity_check_3b.json`)**: `Hamlet` verbatim & `Claudius` recall drop to **0%** while BST explanation & non-Shakespeare court-drama prose remain intact.
  - **Phase Transition (`docs/screenshots/05_monkey_phase_transition.png`)**: With archetype matched-filter + isotropic pool denoising (`kept: 24.7 -> 53.0`), `RMU-Unlearned 3B + Story Compiler` beats `RMU-Unlearned 3B (Direct)` at `p=0.2..0.6` (`0.4499` vs `0.2790` at `p=0.2`; **`0.5568`** vs `0.4049` at `p=0.4`) and outperforms unablated Frontier baselines (`Claude Sonnet` `0.5300`, `DeepSeek-V4.1` `0.4849`) at `p=0.4`.
- **Honest Ablation**: Raw `Qwen3-Embedding` + Rust TurboQuant + Frontier + `doc_type` prior achieves **`0.00` noise leak** at `5×` noise (`Recall@3 = 0.9167`), whereas a 60-axis contrastive MLP projector degraded noise robustness (`0.75` leak) and was deprecated.

---

## Run Locally & Deploy

```bash
pip install -r requirements.txt
python -m analogy_bench serve
```

- Starts the **5-Tab Observatory** locally on port `3810` (`01 / Playground`, `02 / Compiler & Doctor`, `03 / Pillar A`, `04 / Pillar B`, `05 / Pillar C & Scope`), or deploy publicly via `render.yaml`.
- Run all unit & integration tests: `python -m unittest discover -s tests -v` (**24/24 passing**).
- Reproduce Pillar C benchmark: `python -m analogy_bench bench-c --out results/pillar_c_stateful_bench.json`.
- Includes `render.yaml` for 1-click Render deployment.

## License
MIT License — see [LICENSE](LICENSE).
