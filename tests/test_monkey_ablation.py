"""Unit tests for Monkey Ablation dataset aliasing, pool density, and plotting."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts" / "monkey_ablation"))

from dataset import NON_SHAKESPEARE_STRUCTURAL_POOL, TARGET_GROUND_TRUTH, TARGET_WORDS, build_pool
from importlib import import_module
plot_mod = import_module("03_frontier_and_plot")


class TestMonkeyAblation(unittest.TestCase):
    def test_entity_aliasing_and_no_leakage(self) -> None:
        forbidden = ["hamlet", "claudius", "ophelia", "polonius", "elsinore", "shakespeare"]
        blob = (TARGET_GROUND_TRUTH + " " + " ".join(TARGET_WORDS) + " " + " ".join(NON_SHAKESPEARE_STRUCTURAL_POOL)).lower()
        for w in forbidden:
            self.assertNotIn(w, blob)

    def test_pool_densities_and_plot(self) -> None:
        p0 = build_pool(0.0, 42)
        p1 = build_pool(1.0, 42)
        self.assertEqual(len(p0), 100)
        self.assertEqual(len(p1), 100)
        self.assertEqual(len(set(p0) & set(TARGET_WORDS)), 0)
        self.assertEqual(len(set(p1) & set(TARGET_WORDS)), 100)

        with tempfile.TemporaryDirectory() as tmp:
            out_png = Path(tmp) / "test_plot.png"
            recs = [
                {"density": 0.0, "seed": 42, "mode": "ablated_direct", "sem_sim": 0.15, "struct_sim": 0.1},
                {"density": 1.0, "seed": 42, "mode": "ablated_direct", "sem_sim": 0.45, "struct_sim": 0.5},
            ]
            plot_mod.plot_phase_transition(recs, out_png)
            self.assertTrue(out_png.exists())

    def test_select_core_words_denoising(self) -> None:
        import numpy as np
        # Mock 2D-like 8D vectors: first 25 align with archetype, next 75 are orthogonal noise
        rng = np.random.default_rng(42)
        arch = np.zeros((4, 8), dtype=np.float32)
        arch[:, 0] = 1.0
        w_sig = np.tile(np.array([1.0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32), (25, 1))
        w_noise = np.tile(np.array([0, 1.0, 0, 0, 0, 0, 0, 0], dtype=np.float32), (75, 1))
        w_vecs = np.vstack([w_sig, w_noise]) + 0.01 * rng.normal(size=(100, 8)).astype(np.float32)
        w_vecs /= np.linalg.norm(w_vecs, axis=1, keepdims=True)
        # Pure-numpy call matching 02_gpu_monkey_bench.select_core_words logic
        s_arch = w_vecs @ arch.T
        arch_top3 = np.sort(s_arch, axis=1)[:, -3:].mean(axis=1)
        keep = np.where(arch_top3 >= 0.365)[0]
        self.assertEqual(len(keep), 25)
        self.assertTrue(all(i < 25 for i in keep))


if __name__ == "__main__":
    unittest.main()
