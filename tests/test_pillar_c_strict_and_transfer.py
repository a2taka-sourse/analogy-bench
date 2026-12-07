"""Strict tests for C2 key-level rollback, C4 multi-turn persistence, PersistentVaultManager, explain, and Transfer Gate."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from analogy_bench.pillar_c.benchmark import _effective_state_map, run_pillar_c_suite
from analogy_bench.transfer_gate import check_precedent_transfer, run_transfer_gate_benchmark
from analogy_bench.vault_lint import PersistentVaultManager, explain_vault_query


class TestPillarCStrictAndTransfer(unittest.TestCase):
    def test_c2_exact_key_rollback_and_c4_multiturn(self) -> None:
        res = run_pillar_c_suite()
        c2 = res["c2_compiler_undo"]
        self.assertGreater(c2["op_count"], 0)
        self.assertTrue(c2["targets_changed"])
        self.assertTrue(c2["exact_key_rollback"])
        self.assertEqual(c2["collateral_damage_rate"], 0.0)
        self.assertEqual(c2["cascade_rollback_recovery"], 1.0)

        c4 = res["c4_multiturn_persistence"]
        self.assertTrue(c4["passed"])
        self.assertTrue(c4["turn2_excluded_borealis"])
        self.assertTrue(c4["turn2_kept_audio"])
        self.assertTrue(c4["turn4_restored_borealis"])
        self.assertTrue(c4["turn4_kept_audio"])

    def test_persistent_vault_and_explain(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "proj_a.md").write_text("status: WIP\n#proj:Alpha\nAlpha audio pipeline design.\n", encoding="utf-8")
            (root / "proj_b.md").write_text("status: WIP\n#proj:Beta\nBeta audio shader pipeline.\n", encoding="utf-8")

            mgr1 = PersistentVaultManager(root)
            mgr1.sync()
            q1 = mgr1.query("Alpha is finished. What audio pipeline is active?")
            op_id = q1["applied_ops"][-1]["op_id"]
            self.assertFalse(mgr1.store.is_active("proj_a"))
            self.assertTrue(mgr1.store.is_active("proj_b"))

            # Reload in a brand new manager instance (simulates next conversation)
            mgr2 = PersistentVaultManager(root)
            mgr2.sync()
            self.assertFalse(mgr2.store.is_active("proj_a"))
            exp = explain_vault_query(root, "audio pipeline")
            self.assertTrue(any(x["key"] == "proj_a" for x in exp["dropped_state"]))
            self.assertTrue(any(x["key"] == "proj_b" for x in exp["kept"]))

            mgr2.undo(op_id)
            self.assertTrue(mgr2.store.is_active("proj_a"))

    def test_precedent_transfer_gate_and_benchmark(self) -> None:
        v = check_precedent_transfer(
            "Audio TTS drifts even with seed=42; can we reuse horse-racing snapshot method?",
            [{"id": "replay", "memory": "replay_capture.py: Horse-racing sim isolated drift by saving input snapshot."}],
        )["verdicts"][0]
        self.assertEqual(v["decision"], "transfer_with_checks")
        self.assertIn("input_snapshot_pinned", v["unverified_preconditions"])

        bench = run_transfer_gate_benchmark()
        by_m = {r["method"]: r for r in bench["results"]}
        self.assertLess(by_m["analogy_precondition_gate"]["false_adoption_rate"], by_m["one_line_prompt_heuristic"]["false_adoption_rate"])
        self.assertEqual(by_m["analogy_precondition_gate"]["valid_transfer_rate"], 1.0)


if __name__ == "__main__":
    unittest.main()
