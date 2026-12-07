"""Unit tests for MCP stdio server, Markdown directory linter, and /api/monkey-rmu endpoint."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.request import urlopen

from analogy_bench.mcp_server import handle_jsonrpc_request
from analogy_bench.server import AnalogyBenchHandler
from analogy_bench.vault_lint import lint_markdown_dir


class TestMCPAndVaultLint(unittest.TestCase):
    def test_lint_markdown_dir_detects_l001_and_l002(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "done.md").write_text("status: DONE\n#proj:apollo\nApollo shipped.\n", encoding="utf-8")
            (root / "wip.md").write_text("status: WIP\n#proj:apollo\nNext: deploy apollo.\n", encoding="utf-8")
            res = lint_markdown_dir(root, stale_days=0)
            self.assertEqual(res["files_scanned"], 2)
            rules = {d["rule"] for d in res["diagnostics"]}
            self.assertIn("L001", rules)
            self.assertIn("L002", rules)

    def test_mcp_jsonrpc_initialize_list_and_call(self) -> None:
        init = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        self.assertIsNotNone(init)
        self.assertIn("serverInfo", init["result"])

        listed = handle_jsonrpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        names = {t["name"] for t in listed["result"]["tools"]}
        self.assertTrue({"prune_rag_context", "stateful_prune", "lint_markdown_dir", "memory_doctor_status", "register_vault", "explain_query", "check_precedent_transfer"}.issubset(names))

        called = handle_jsonrpc_request({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "prune_rag_context",
                "arguments": {
                    "query": "How does unbalanced optimal transport drop noise?",
                    "chunks": [
                        "Unbalanced Sinkhorn relaxes marginal constraints via KL divergence.",
                        "Sourdough starter needs warm water and flour.",
                    ],
                    "rho": 0.18,
                },
            },
        })
        payload = json.loads(called["result"]["content"][0]["text"])
        self.assertIn("kept_chunks", payload)
        self.assertGreaterEqual(len(payload["kept_chunks"]), 1)

    def test_server_monkey_rmu_endpoint(self) -> None:
        srv = ThreadingHTTPServer(("127.0.0.1", 0), AnalogyBenchHandler)
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            port = srv.server_address[1]
            with urlopen(f"http://127.0.0.1:{port}/api/monkey-rmu", timeout=5) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertIn("rust_turboquant", data)
                self.assertIn("rows", data)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
