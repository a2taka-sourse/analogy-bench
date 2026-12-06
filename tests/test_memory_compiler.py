"""Comprehensive unit tests for Stateful Memory, Compiler, Read/Write Splitter, and Lifecycle LFs."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analogy_bench.memory import (
    MemFSMFrontierStore,
    classify_with_lfs,
    compile_memory_graph,
    compute_actr_activation,
    parse_utterance,
    resolve_doctor_question,
    score_promotion_candidates,
    stateful_prune,
    update_expel_counter,
)
from analogy_bench.pillar_c import build_public_memory_graph


class TestMemFSMAndCascadeUndo(unittest.TestCase):
    def test_dormant_does_not_mark_done_and_revokes(self) -> None:
        s = MemFSMFrontierStore()
        s.upsert_active("proj_a", "WIP prototype", aspect="WIP", title="Project A")
        self.assertTrue(s.is_active("proj_a"))

        op = s.apply_operation([{"op": "dormant", "key": "proj_a", "dormant": True}], reason="stale")
        self.assertFalse(s.is_active("proj_a"))
        self.assertTrue(s.is_active("proj_a", include_dormant=True))
        self.assertEqual(s.latest_by_key()["proj_a"]["aspect"], "WIP")

        s.revoke_op(op["op_id"])
        self.assertTrue(s.is_active("proj_a"))
        self.assertFalse(s.latest_by_key()["proj_a"]["dormant"])

    def test_cascade_undo_restores_derived_l007(self) -> None:
        store, _, edges, sys_meta = build_public_memory_graph()
        before = store.stats()
        comp = compile_memory_graph(store, graph_edges=edges, system_meta=sys_meta)
        q_l001 = next(q for q in comp["questions"] if "L001" in q["rules"])
        res = resolve_doctor_question(store, q_l001, "confirm_done")
        op_id = res["operation"]["op_id"]
        self.assertNotEqual(store.stats()["closed"], before["closed"])

        undo = store.revoke_op(op_id)
        self.assertGreater(undo["reverted_count"], 0)
        self.assertEqual(store.stats()["active"], before["active"])
        self.assertEqual(store.stats()["closed"], before["closed"])
        self.assertEqual(store.stats()["dormant"], before["dormant"])


class TestUtteranceSplitter(unittest.TestCase):
    def test_en_and_ja_split_with_guard(self) -> None:
        known = ["Project Helios", "LegacyBus", "ZeroCopyIPC"]
        en = parse_utterance("Project Helios is finished. What audio pipeline should I build next?", known_entities=known)
        self.assertEqual(len(en["updates"]), 1)
        self.assertEqual(en["updates"][0]["entity"], "Project Helios")
        self.assertNotIn("finished", en["query"].lower())
        self.assertIn("audio pipeline", en["query"].lower())

        ja = parse_utterance("Project Heliosはもう終わった。次に組む映像レンダラーは？", known_entities=known)
        self.assertEqual(len(ja["updates"]), 1)
        self.assertEqual(ja["exclude_entities"], ["Project Helios"])
        self.assertIn("映像レンダラー", ja["query"])

    def test_question_not_misclassified_as_update(self) -> None:
        res = parse_utterance("Is Project Helios finished?", known_entities=["Project Helios"])
        self.assertEqual(len(res["updates"]), 0)
        self.assertIn("Project Helios", res["query"])

    def test_unknown_entity_blocked_by_structural_guard(self) -> None:
        res = parse_utterance("RandomUnknownThing is finished. What next?", known_entities=["Project Helios"])
        self.assertEqual(len(res["updates"]), 0)


class TestCompilerAndLFs(unittest.TestCase):
    def test_compiler_detects_l001_l002_l004_l006_l007_sys(self) -> None:
        store, _, edges, sys_meta = build_public_memory_graph()
        comp = compile_memory_graph(store, graph_edges=edges, system_meta=sys_meta)
        rules = {d["rule"] for d in comp["diagnostics"]}
        for expected in ("L001", "L002", "L004", "L006", "L007", "SYS-STALE-GRAPH", "SYS-KEY-COLLISION"):
            self.assertIn(expected, rules)
        vois = [q["voi_score"] for q in comp["questions"]]
        self.assertEqual(vois, sorted(vois, reverse=True))

    def test_abstaining_lfs_actr_and_expel(self) -> None:
        res = classify_with_lfs({"title": "Note", "content": "1. Verified PASS prototype", "last_changed_days": 35})
        self.assertEqual(res["status"], "WIP_PROJECT")
        self.assertTrue(res["dormant_hint"])
        self.assertGreater(compute_actr_activation([1.0, 3.0]), compute_actr_activation([30.0]))

        counters: dict[str, int] = {}
        self.assertEqual(update_expel_counter(counters, "sk1", False)["next"], 1)
        self.assertEqual(update_expel_counter(counters, "sk1", False)["status"], "archived")

        _, nodes, edges, _ = build_public_memory_graph()
        promo = score_promotion_candidates(nodes, edges=edges, expel_counters=counters)
        self.assertGreater(len(promo["candidates"]), 0)


class TestStatefulPruner(unittest.TestCase):
    def test_zero_empty_rate_and_katakana_2hop(self) -> None:
        store, nodes, edges, _ = build_public_memory_graph()
        out = stateful_prune(
            "Project Heliosはもう終わった。次に組む映像レンダラーとパイプラインは？",
            nodes,
            frontier=store,
            edges=edges,
        )
        self.assertGreater(len(out["kept"]), 0)
        self.assertGreater(out["tokens_saved_pct"], 0.0)
        kept_keys = [x["key"] for x in out["kept"]]
        self.assertNotIn("helios_release", kept_keys)
        self.assertNotIn("helios_followup", kept_keys)


if __name__ == "__main__":
    unittest.main()
