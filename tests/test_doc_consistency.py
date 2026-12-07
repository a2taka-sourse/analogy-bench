"""Automated consistency guard: README.md, DEVPOST_SUBMISSION.md, results/, and docs/."""

from __future__ import annotations

import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDocConsistency(unittest.TestCase):
    def test_readme_and_devpost_match_35_tests_and_privacy(self) -> None:
        readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        devpost = (REPO_ROOT / "docs" / "DEVPOST_SUBMISSION.md").read_text(encoding="utf-8")

        for name, txt in (("README.md", readme), ("DEVPOST_SUBMISSION.md", devpost)):
            self.assertIn("35/35", txt, f"{name} must state 35/35 tests")
            self.assertNotIn("34/34", txt, f"{name} has stale 34/34 count")
            self.assertNotIn("24/24 passing", txt, f"{name} has stale 24/24 count")
            self.assertNotIn("30/30", txt, f"{name} has stale 30/30 count")
            self.assertNotIn("5-Tab", txt, f"{name} still references legacy 5-Tab UI")
            self.assertNotIn("http://127.0.0.1", txt, f"{name} must not link localhost")
            for forbidden in ("aibox", "efforia", "odeod"):
                self.assertNotIn(forbidden, txt.lower(), f"{name} leaked {forbidden}")

    def test_required_submission_artifacts_exist(self) -> None:
        # Only assert git-tracked artifacts so a clean clone passes 35/35.
        # Demo video (.mp4) is intentionally gitignored and hosted externally (YouTube/Drive).
        for rel in (
            "results/pillar_c_stateful_bench.json",
            "results/transfer_gate_bench.json",
            "results/rr_sparse_benchmark.json",
            "docs/screenshots/05_monkey_phase_transition.png",
            "docs/screenshots/06_rmu_paired_seed_delta.png",
        ):
            p = REPO_ROOT / rel
            self.assertTrue(p.is_file() and p.stat().st_size > 0, f"Missing or empty: {rel}")


if __name__ == "__main__":
    unittest.main()
