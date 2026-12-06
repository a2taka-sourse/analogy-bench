"""Zero-dependency stdio JSON-RPC 2.0 MCP Server for analogy-bench."""

from __future__ import annotations

import json
import sys
from typing import Any

from .memory.pipeline import stateful_prune
from .pillar_c import build_public_memory_graph
from .pruner import prune_rag_context
from .vault_lint import lint_markdown_dir

SERVER_INFO = {"name": "analogy-bench", "version": "3.0.0"}
PROTOCOL_VERSION = "2024-11-05"

TOOLS = [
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
        "description": "Return the current MemFSM demo frontier summary and active/closed/dormant counts.",
        "inputSchema": {"type": "object", "properties": {}},
    },
]


def _call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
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
        store, _nodes, _edges, _meta = build_public_memory_graph()
        return store.to_dict()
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
