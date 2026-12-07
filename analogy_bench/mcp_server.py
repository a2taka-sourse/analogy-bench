"""Zero-dependency stdio JSON-RPC 2.0 MCP Server with Persistent Vault support."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

from .memory.pipeline import stateful_prune
from .pillar_c import build_public_memory_graph
from .pruner import prune_rag_context
from .transfer_gate import check_precedent_transfer
from .vault_lint import PersistentVaultManager, explain_vault_query, lint_markdown_dir

SERVER_INFO = {"name": "analogy-bench", "version": "3.0.0"}
PROTOCOL_VERSION = "2024-11-05"

_ACTIVE_VAULT: PersistentVaultManager | None = None


def _get_active_vault() -> PersistentVaultManager | None:
    global _ACTIVE_VAULT
    if _ACTIVE_VAULT is None:
        env_dir = os.environ.get("ANALOGY_VAULT_DIR", "").strip()
        if env_dir:
            _ACTIVE_VAULT = PersistentVaultManager(env_dir)
            _ACTIVE_VAULT.sync()
    return _ACTIVE_VAULT


TOOLS = [
    {
        "name": "register_vault",
        "description": "Register and incrementally sync a persistent Markdown/Obsidian vault directory.",
        "inputSchema": {
            "type": "object",
            "properties": {"directory": {"type": "string"}},
            "required": ["directory"],
        },
    },
    {
        "name": "vault_query",
        "description": "Query (and persist state updates in) the registered Markdown/Obsidian vault.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "utterance": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["utterance"],
        },
    },
    {
        "name": "vault_undo",
        "description": "Revoke the latest (or specified) persistent vault state operation and restore prior state.",
        "inputSchema": {
            "type": "object",
            "properties": {"op_id": {"type": "string"}},
        },
    },
    {
        "name": "explain_query",
        "description": "Compare naive TF-IDF vs Stateful Frontier + KL-UOT on a vault query with file:line evidence.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string"},
                "query": {"type": "string"},
                "top_k": {"type": "integer", "default": 5},
            },
            "required": ["directory", "query"],
        },
    },
    {
        "name": "check_precedent_transfer",
        "description": "Check whether retrieved Mem0/Vault precedents can safely transfer to a target problem.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "candidates": {"type": "array", "items": {"type": "object"}},
                "current_facts": {"type": "array", "items": {"type": "string"}},
            },
            "required": ["query", "candidates"],
        },
    },
    {
        "name": "prune_rag_context",
        "description": "Prune noisy or false-analogy RAG chunks using KL-Unbalanced Optimal Transport (KL-UOT).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "chunks": {"type": "array", "items": {"type": "string"}},
                "rho": {"type": "number", "default": 0.18},
            },
            "required": ["query", "chunks"],
        },
    },
    {
        "name": "stateful_prune",
        "description": "Split mixed EN/JA update+query utterances, update MemFSM frontier, and prune stale context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "utterance": {"type": "string"},
                "corpus": {"type": "array", "items": {"type": "object"}},
            },
            "required": ["utterance", "corpus"],
        },
    },
    {
        "name": "lint_markdown_dir",
        "description": "Deterministically lint a local Markdown or Obsidian directory for L001-L007 & SYS-* contradictions.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "directory": {"type": "string"},
                "stale_days": {"type": "integer", "default": 30},
            },
            "required": ["directory"],
        },
    },
    {
        "name": "memory_doctor_status",
        "description": "Return the active persistent vault status (if registered) or demo MemFSM frontier summary.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    global _ACTIVE_VAULT
    if name == "register_vault":
        _ACTIVE_VAULT = PersistentVaultManager(str(args["directory"]))
        return _ACTIVE_VAULT.sync()
    if name == "vault_query":
        mgr = _get_active_vault()
        if mgr is None:
            raise ValueError("No vault registered. Call register_vault(directory) or set ANALOGY_VAULT_DIR.")
        return mgr.query(str(args["utterance"]), top_k=int(args.get("top_k", 5)))
    if name == "vault_undo":
        mgr = _get_active_vault()
        if mgr is None:
            raise ValueError("No vault registered. Call register_vault(directory) or set ANALOGY_VAULT_DIR.")
        return mgr.undo(op_id=args.get("op_id"))
    if name == "explain_query":
        return explain_vault_query(str(args["directory"]), str(args["query"]), top_k=int(args.get("top_k", 5)))
    if name == "check_precedent_transfer":
        return check_precedent_transfer(
            query=str(args["query"]),
            candidates=list(args["candidates"]),
            current_facts=list(args.get("current_facts") or []),
        )
    if name == "prune_rag_context":
        return prune_rag_context(
            query=str(args["query"]),
            chunks=[str(c) for c in args["chunks"]],
            rho=float(args.get("rho", 0.18)),
        )
    if name == "stateful_prune":
        return stateful_prune(
            utterance=str(args["utterance"]),
            corpus=list(args["corpus"]),
        )
    if name == "lint_markdown_dir":
        return lint_markdown_dir(
            directory=str(args["directory"]),
            stale_days=int(args.get("stale_days", 30)),
        )
    if name == "memory_doctor_status":
        mgr = _get_active_vault()
        if mgr is not None:
            return {"mode": "persistent_vault", "directory": str(mgr.root), **mgr.store.to_dict()}
        store, _nodes, _edges, _meta = build_public_memory_graph()
        return {"mode": "demo", **store.to_dict()}
    raise ValueError(f"Unknown tool: {name}")


def handle_jsonrpc_request(req: dict[str, Any]) -> dict[str, Any] | None:
    """Process a single JSON-RPC 2.0 request dict; return None for notifications."""
    req_id = req.get("id")
    method = str(req.get("method", ""))
    params = req.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            }
        elif method == "tools/list":
            result = {"tools": TOOLS}
        elif method == "tools/call":
            tool_name = str(params.get("name", ""))
            tool_args = dict(params.get("arguments") or {})
            out = _call_tool(tool_name, tool_args)
            result = {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}]}
        elif method == "ping":
            result = {}
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32000, "message": str(exc)},
        }


def run_mcp_stdio() -> int:
    """Run newline-delimited JSON-RPC 2.0 MCP server over stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as exc:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": str(exc)}}
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
            continue
        resp = handle_jsonrpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
            sys.stdout.flush()
    return 0
