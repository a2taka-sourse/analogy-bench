---
name: analogy-bench
description: Zero-GPU Stateful Memory Compiler, KL-UOT RAG Pruner, and Markdown/Obsidian Linter via CLI or stdio MCP.
---

# Analogy Engine v3.0 — Agent & MCP Skill

Use `analogy-bench` to prevent stale WIP leaks, prune false-analogy RAG chunks, and lint local Markdown/Obsidian vaults deterministically with zero GPU or API keys.

## 1. Connect as a Zero-Dependency Stdio MCP Server

Add to Claude Code, Cursor, or Antigravity MCP config:

```json
{
  "mcpServers": {
    "analogy-bench": {
      "command": "python",
      "args": ["-m", "analogy_bench", "mcp"]
    }
  }
}
```

### Exposed MCP Tools
- `prune_rag_context(query, chunks, rho=0.18)`: Drops noisy/distractor chunks via KL-Unbalanced Optimal Transport.
- `stateful_prune(utterance, corpus)`: Splits mixed EN/JA update+query utterances, updates MemFSM frontier, and prunes stale context.
- `lint_markdown_dir(directory, stale_days=30)`: Runs deterministic `L001–L007` & `SYS-*` contradiction/staleness checks on a local Markdown folder.
- `memory_doctor_status()`: Returns current MemFSM active/closed/dormant counts.

## 2. CLI Quickstart

```bash
python -m analogy_bench lint-dir ./my-notes --stale-days 30
python -m analogy_bench serve
```
