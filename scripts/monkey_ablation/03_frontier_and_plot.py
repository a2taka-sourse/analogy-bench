"""Frontier Model Comparison (Claude Sonnet / DeepSeek-V4.1 / Gemini / GPT-5) + Phase-Transition Plot."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import DENSITIES, TARGET_GROUND_TRUTH, build_pool

FRONTIER_SEEDS = [42, 101]
DATA_DIR = REPO_ROOT / "results" / "monkey_ablation"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REAL_HOME = str(Path.home())
OPENCODE_CMD = str(Path.home() / "AppData" / "Roaming" / "npm" / "opencode.cmd")


def _l2_norm(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


class OnnxEvaluator:
    def __init__(self, hf_cache: str = "./.cache/hf") -> None:
        import onnxruntime as ort
        from huggingface_hub import hf_hub_download
        from tokenizers import Tokenizer

        os.environ.setdefault("HF_HOME", hf_cache)
        tok_path = hf_hub_download("n24q02m/Qwen3-Embedding-0.6B-ONNX", "tokenizer.json")
        model_path = hf_hub_download("n24q02m/Qwen3-Embedding-0.6B-ONNX", "onnx/model_quantized.onnx")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        self.sess = ort.InferenceSession(model_path, opts, providers=["CPUExecutionProvider"])
        self.tok = Tokenizer.from_file(tok_path)
        self.tok.enable_truncation(max_length=512)
        self.proj = np.load(REPO_ROOT / "data" / "muse_ir_bundle" / "personal_projector.npz")

    def encode(self, text: str) -> np.ndarray:
        enc = self.tok.encode(text + "<|endoftext|>")
        out = self.sess.run(None, {
            "input_ids": np.array([enc.ids], dtype=np.int64),
            "attention_mask": np.array([enc.attention_mask], dtype=np.int64),
        })[0]
        return _l2_norm(out[0, -1].astype(np.float32))

    def axes60(self, z: np.ndarray) -> np.ndarray:
        w1, b1 = self.proj["axes_fc1.weight"], self.proj["axes_fc1.bias"]
        lw, lb = self.proj["axes_ln.weight"], self.proj["axes_ln.bias"]
        w2, b2 = self.proj["axes_fc2.weight"], self.proj["axes_fc2.bias"]
        h = z @ w1.T + b1
        mean, var = np.mean(h), np.var(h)
        h = ((h - mean) / np.sqrt(var + 1e-5)) * lw + lb
        h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
        return _l2_norm(h @ w2.T + b2)


def call_frontier(mode: str, prompt: str, timeout: int = 60) -> str | None:
    env = dict(os.environ, USERPROFILE=REAL_HOME, HOME=REAL_HOME)
    if mode == "claude_sonnet":
        cmd = ["cmd", "/c", "claude", "-p", "--model", "sonnet", "--output-format", "text"]
    else:
        model_map = {
            "deepseek_v4_1": "opencode/deepseek-v4.1-flash-free",
            "gemini_3_8": "opencode/gemini-3.8-flash",
            "gpt_5": "opencode/gpt-5",
        }
        cmd = ["cmd", "/c", OPENCODE_CMD, "run", "-m", model_map[mode]]
    try:
        p = subprocess.run(cmd, input=prompt, env=env, capture_output=True, text=True, encoding="utf-8", errors="ignore", timeout=timeout)
        txt = (p.stdout or "").strip()
        return txt if (p.returncode == 0 and len(txt) > 30) else None
    except Exception:
        return None


def run_frontier_only() -> None:
    ev = OnnxEvaluator()
    t_vec = ev.encode(TARGET_GROUND_TRUTH)
    t_ax = ev.axes60(t_vec)

    active_models = ["claude_sonnet", "deepseek_v4_1"]
    for probe in ("gemini_3_8", "gpt_5"):
        if call_frontier(probe, "Reply with OK and 15 words about a castle.", timeout=25):
            active_models.append(probe)
    print("Active frontier models:", active_models)

    out_path = DATA_DIR / "frontier_monkey_results.jsonl"
    out_path.write_text("", encoding="utf-8")
    for mode in active_models:
        for p in DENSITIES:
            for s in FRONTIER_SEEDS:
                pool = build_pool(p, s)
                prompt = (
                    "Using the following pool of words as your primary thematic and lexical ingredients, "
                    "write a cohesive dramatic story (approx. 350 words).\n"
                    f"Word pool: {', '.join(pool)}\n\nStory:\n"
                )
                story = call_frontier(mode, prompt, timeout=75)
                if not story:
                    continue
                gv = ev.encode(story)
                gax = ev.axes60(gv)
                rec = {
                    "density": p,
                    "seed": s,
                    "mode": mode,
                    "sem_sim": round(float(np.dot(gv, t_vec)), 4),
                    "struct_sim": round(float(np.dot(gax, t_ax)), 4),
                }
                with out_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"{mode:15s} p={p:.1f} s={s} -> sem={rec['sem_sim']:.4f} struct={rec['struct_sim']:.4f}")


def plot_phase_transition(records: list[dict], out_png: Path) -> None:
    styles = {
        "3b_ablated_compiler": ("#059669", "-", "o", "RMU-Unlearned 3B + Story Compiler"),
        "3b_ablated_direct": ("#475569", "--", "s", "RMU-Unlearned 3B (Direct)"),
        "3b_unablated_direct": ("#94a3b8", ":", "^", "Unablated 3B (Direct)"),
        "ablated_compiler": ("#0d9488", "--", "o", "Ablated 1.5B + Story Compiler"),
        "ablated_direct": ("#64748b", ":", "s", "Ablated 1.5B (Direct)"),
        "claude_sonnet": ("#d97706", "-", "D", "Claude Sonnet (Frontier)"),
        "deepseek_v4_1": ("#2563eb", "-.", "v", "DeepSeek-V4.1-Flash (Frontier)"),
        "gemini_3_8": ("#7c3aed", "-.", "P", "Gemini 3.8 Flash (Frontier)"),
    }
    present = [m for m in styles if any(r["mode"] == m for r in records)]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, metric, title in [
        (axes[0], "sem_sim", "Semantic Similarity cos(e(Y_hat), e(Y*))"),
        (axes[1], "struct_sim", "60-Axis Structural Similarity"),
    ]:
        for m in present:
            color, ls, mk, label = styles[m]
            xs, ys, errs = [], [], []
            for p in DENSITIES:
                vals = [r[metric] for r in records if r["mode"] == m and r["density"] == p]
                if vals:
                    xs.append(p * 100)
                    ys.append(float(np.mean(vals)))
                    errs.append(float(np.std(vals)))
            if xs:
                ax.errorbar(xs, ys, yerr=errs, color=color, linestyle=ls, marker=mk, linewidth=2.2, capsize=3, label=label)
        ax.set_xlabel("Target Vocabulary Density p (%)")
        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    plt.suptitle("Infinite Monkey Benchmark: Unlearned 3B (RMU) & 1.5B + Story Compiler vs Frontier LLMs", fontsize=12)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def plot_paired_seed_deltas(records: list[dict], out_png: Path) -> None:
    """Plot per-seed paired delta: sem_sim(3b_ablated_compiler) - sem_sim(3b_ablated_direct)."""
    by_seed: dict[int, dict[float, dict[str, float]]] = {}
    for r in records:
        if r.get("mode") in ("3b_ablated_compiler", "3b_ablated_direct"):
            by_seed.setdefault(int(r["seed"]), {}).setdefault(float(r["density"]), {})[r["mode"]] = float(r["sem_sim"])

    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    seed_styles = {42: ("#059669", "o", "Seed 42"), 101: ("#2563eb", "s", "Seed 101"), 2026: ("#d97706", "^", "Seed 2026")}
    mean_by_p: dict[float, list[float]] = {p: [] for p in DENSITIES}
    for s, p_map in sorted(by_seed.items()):
        xs, ys = [], []
        for p in DENSITIES:
            pair = p_map.get(p, {})
            if "3b_ablated_compiler" in pair and "3b_ablated_direct" in pair:
                d = pair["3b_ablated_compiler"] - pair["3b_ablated_direct"]
                xs.append(p * 100)
                ys.append(d)
                mean_by_p[p].append(d)
        if xs:
            c, mk, lbl = seed_styles.get(s, ("#64748b", "o", f"Seed {s}"))
            ax.plot(xs, ys, color=c, marker=mk, linewidth=1.8, alpha=0.8, label=lbl)

    mxs = [p * 100 for p in DENSITIES if mean_by_p[p]]
    mys = [float(np.mean(mean_by_p[p])) for p in DENSITIES if mean_by_p[p]]
    if mxs:
        ax.plot(mxs, mys, color="#0f172a", linewidth=2.8, linestyle="--", marker="D", label="Mean Paired Delta")
    ax.axhline(0.0, color="#ef4444", linestyle=":", linewidth=1.4, label="No-Gain Baseline (0.0)")
    ax.set_xlabel("Target Vocabulary Density p (%)")
    ax.set_ylabel("Paired Delta (Compiler - Direct)")
    ax.set_title("RMU-Unlearned 3B: Per-Seed Paired Gain of Story Compiler")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_png, dpi=180)
    plt.close(fig)


def merge_and_plot(artifact_dir: Path | None = None) -> None:
    records = []
    for fn in ("local_gpu_1_5b_results.jsonl", "local_gpu_3b_results.jsonl", "frontier_monkey_results.jsonl"):
        fp = DATA_DIR / fn
        if fp.exists():
            for line in fp.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    records.append(json.loads(line))
    out_png = REPO_ROOT / "docs" / "screenshots" / "05_monkey_phase_transition.png"
    plot_phase_transition(records, out_png)
    delta_png = REPO_ROOT / "docs" / "screenshots" / "06_rmu_paired_seed_delta.png"
    plot_paired_seed_deltas(records, delta_png)
    if artifact_dir is not None:
        artifact_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(out_png, artifact_dir / "monkey_phase_transition.png")

    summary = {}
    modes = sorted({r["mode"] for r in records})
    for m in modes:
        by_p = {}
        kept_by_p = {}
        pc_65 = None
        for p in DENSITIES:
            rows = [r for r in records if r["mode"] == m and r["density"] == p]
            vals = [r["sem_sim"] for r in rows]
            if vals:
                mean_v = round(float(np.mean(vals)), 4)
                by_p[str(p)] = mean_v
                if "n_kept" in rows[0]:
                    kept_by_p[str(p)] = round(float(np.mean([r["n_kept"] for r in rows])), 1)
                if pc_65 is None and mean_v >= 0.65:
                    pc_65 = p
        summary[m] = {"sem_by_p": by_p, "pc_0.65": pc_65}
        if kept_by_p:
            summary[m]["kept_by_p"] = kept_by_p
    print(json.dumps(summary, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frontier-only", action="store_true")
    ap.add_argument("--merge-and-plot", action="store_true")
    ap.add_argument("--artifact-dir", default="")
    args = ap.parse_args()
    if args.frontier_only:
        run_frontier_only()
    if args.merge_and_plot:
        merge_and_plot(Path(args.artifact_dir) if args.artifact_dir else None)


if __name__ == "__main__":
    main()
