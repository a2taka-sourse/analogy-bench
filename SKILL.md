---
name: analogy-bench
description: Zero-GPU Stateful Memory Compiler, Persistent Vault MCP, Explain CLI, and Precedent Transferability Gate.
---

# Analogy Engine v3.0 — Agent & MCP Skill

Use `analogy-bench` to keep state updates persistent across conversations, explain why notes were kept or dropped, and gate Mem0/Vault precedents before reusing them.

## 1. Persistent Vault Stdio MCP Server

Add to Claude Code, Cursor, or Antigravity MCP config:

```json
{
  "mcpServers": {
    "analogy-bench": {
      "command": "python",
      "args": ["-m", "analogy_bench", "mcp"],
      "env": {
        "ANALOGY_VAULT_DIR": "./my-vault"
      }
    }
  }
}
```

### Exposed MCP Tools
- `register_vault(directory)` / `vault_query(utterance)` / `vault_undo(op_id?)`: Persistent MemFSM frontier + incremental mtime cache (`.analogy-bench/frontier.json`).
- `explain_query(directory, query)`: Compares naive `char TF-IDF` vs Stateful Frontier + KL-UOT with `file:line` evidence.
- `check_precedent_transfer(query, candidates, current_facts?)`: Checks whether retrieved Mem0/Vault precedents satisfy preconditions or have blocking mismatches.
- `prune_rag_context(query, chunks, rho=0.18)` / `stateful_prune(utterance, corpus)` / `lint_markdown_dir(directory)` / `memory_doctor_status()`.

## 2. CLI Quickstart

```bash
python -m analogy_bench explain ./my-vault "What audio pipeline should we use next?"
python -m analogy_bench lint-dir ./my-vault --stale-days 30
python -m analogy_bench bench-transfer --out results/transfer_gate_bench.json
python -m analogy_bench serve
```
