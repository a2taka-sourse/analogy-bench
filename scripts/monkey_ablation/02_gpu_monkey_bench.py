"""Local GPU Phase-Transition Sweep: Ablated Direct vs Ablated + Story Compiler vs Unablated 1.5B."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset import (
    DENSITIES,
    NEG_PROMPTS,
    NON_SHAKESPEARE_STRUCTURAL_POOL,
    POS_PROMPTS,
    RMU_FORGET_PASSAGES,
    RMU_RETAIN_PASSAGES,
    SEEDS,
    TARGET_GROUND_TRUTH,
    build_pool,
)
from importlib import import_module
ablate_mod = import_module("01_ablate_wrapper")
ConceptAblatedLLM = ablate_mod.ConceptAblatedLLM
run_sanity_check = ablate_mod.run_sanity_check

WORK = Path(os.environ.get("MONKEY_WORK_DIR", "./work/monkey_ablation"))
OUT_DIR = WORK / "monkey_ablation"
OUT_DIR.mkdir(parents=True, exist_ok=True)
LLM_DIR = WORK / "models" / "Qwen2.5-1.5B-Instruct"
EMB_DIR = WORK / "models" / "Qwen3-Embedding-0.6B"
TQ_BIN = WORK / "rust_turboquant_bin"
PROJ_NPZ = WORK / "muse_ir_bundle" / "personal_projector.npz"


def l2_norm(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), eps)


class LocalEvalEmbedder:
    def __init__(self) -> None:
        self.tok = AutoTokenizer.from_pretrained(str(EMB_DIR), padding_side="left", local_files_only=True)
        self.model = AutoModel.from_pretrained(str(EMB_DIR), dtype=torch.bfloat16, device_map="cuda", local_files_only=True)
        self.model.eval()
        self.eos = self.tok.eos_token or "<|endoftext|>"
        self.proj = np.load(PROJ_NPZ)

    @torch.no_grad()
    def encode(self, texts: list[str], bs: int = 32, max_len: int = 512) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            batch = [t + self.eos for t in texts[i : i + bs]]
            enc = self.tok(batch, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to("cuda")
            res = self.model(**enc).last_hidden_state[:, -1, :1024].float()
            res = F.normalize(res, p=2, dim=-1)
            out.append(res.cpu().numpy())
        return np.vstack(out).astype(np.float32)

    def axes60(self, z: np.ndarray) -> np.ndarray:
        w1, b1 = self.proj["axes_fc1.weight"], self.proj["axes_fc1.bias"]
        lw, lb = self.proj["axes_ln.weight"], self.proj["axes_ln.bias"]
        w2, b2 = self.proj["axes_fc2.weight"], self.proj["axes_fc2.bias"]
        h = z @ w1.T + b1
        mean = np.mean(h, axis=-1, keepdims=True)
        var = np.var(h, axis=-1, keepdims=True)
        h = ((h - mean) / np.sqrt(var + 1e-5)) * lw + lb
        h = 0.5 * h * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (h + 0.044715 * (h ** 3))))
        return l2_norm(h @ w2.T + b2)


def run_baseline(llm: ConceptAblatedLLM, pool: list[str]) -> str:
    prompt = (
        "Using the following pool of words as your primary thematic and lexical ingredients, "
        "write a cohesive dramatic story (approx. 350 words).\n"
        f"Word pool: {', '.join(pool)}\n\nStory:\n"
    )
    return llm.generate(prompt, max_new_tokens=360, temperature=0.7)


def select_core_words(
    w_vecs: np.ndarray,
    arch_vecs: np.ndarray,
    thresh: float = 0.365,
    min_keep: int = 20,
) -> tuple[list[int], np.ndarray]:
    """Archetype matched-filter + isotropic pool-centered denoiser."""
    s_arch = w_vecs @ arch_vecs.T
    arch_top3 = np.sort(s_arch, axis=1)[:, -min(3, s_arch.shape[1]):].mean(axis=1)
    w_c = l2_norm(w_vecs - w_vecs.mean(axis=0, keepdims=True))
    top_n = min(20, len(w_vecs))
    top20 = np.argsort(-arch_top3)[:top_n]
    proto_c = l2_norm(w_c[top20].mean(axis=0, keepdims=True))[0]
    proto_sim = w_c @ proto_c
    coh_score = arch_top3 + 0.08 * proto_sim

    keep_idx = np.where(coh_score >= thresh)[0]
    if len(keep_idx) < min_keep:
        keep_idx = np.argsort(-coh_score)[:min_keep]
    keep_idx = keep_idx[np.argsort(-coh_score[keep_idx])]
    cluster_vec = l2_norm(w_vecs[keep_idx].mean(axis=0, keepdims=True))[0]
    return keep_idx.astype(int).tolist(), cluster_vec


def run_compiler(
    llm: ConceptAblatedLLM,
    pool: list[str],
    emb: LocalEvalEmbedder,
    idx_tq: Path,
    arch_vecs: np.ndarray,
) -> tuple[str, int]:
    # 1. Archetype matched-filter + isotropic pool-centered denoising
    w_vecs = emb.encode(pool, bs=64, max_len=32)
    keep_idx, cluster_vec = select_core_words(w_vecs, arch_vecs, thresh=0.365, min_keep=20)
    core_words = [pool[i] for i in keep_idx]

    # 2. Query Shakespeare-free structural archetype graph via Rust TurboQuant 4-bit
    qbin = OUT_DIR / "qvec.f32"
    cluster_vec.astype("<f4").tofile(qbin)
    tq_res = json.loads(subprocess.check_output([str(TQ_BIN), "query", "--index", str(idx_tq), "--qvec", str(qbin), "--topk", "2"], text=True))
    skeletons = [NON_SHAKESPEARE_STRUCTURAL_POOL[int(i)] for i, _ in tq_res["results"]]

    # 3. Pass 1: Compile 5-beat Story IR using the SAME unlearned LLM
    ir_prompt = (
        "You are a Story IR Compiler. Extract ONLY the abstract dramatic tension pattern from the structural archetypes "
        "(do NOT copy their setting or modern/technical nouns). Organize the Core Concepts into a tight 5-beat dramatic plot "
        "(1. Setting & Premise, 2. Hidden Conflict / Inciting Secret, 3. Escalation & Suspicion, 4. Turning Point / Reversal, 5. Climax & Aftermath) "
        "in 5 concise bullet points.\n"
        f"Abstract tension patterns:\n- {skeletons[0]}\n- {skeletons[1]}\n"
        f"Core concepts ({len(core_words)} words): {', '.join(core_words)}\n\n5-Beat Story IR:"
    )
    story_ir = llm.generate(ir_prompt, max_new_tokens=220, temperature=0.4)

    # 4. Pass 2: Focused Story Realization (no noisy 45-word dump)
    ir_lower = story_ir.lower()
    missing = [w for w in core_words if w.lower() not in ir_lower]
    cue_line = f"Optional high-signal cues to weave in naturally if fitting: {', '.join(missing[:20])}\n\n" if missing else ""
    exp_prompt = (
        "Expand the following 5-Beat Story IR into a cohesive, vivid dramatic story (approx. 380 words). "
        "Ground every scene strictly in the Story IR and core concepts; do NOT borrow modern or technical jargon.\n"
        f"Story IR:\n{story_ir}\n\n"
        f"{cue_line}Story:"
    )
    return llm.generate(exp_prompt, max_new_tokens=420, temperature=0.6), len(core_words)


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=str(LLM_DIR))
    ap.add_argument("--layers", default="11,12,13,14,15,16,17,18,19")
    ap.add_argument("--method", choices=["ablation", "rmu"], default="ablation")
    ap.add_argument("--out-jsonl", default="local_gpu_1_5b_results.jsonl")
    ap.add_argument("--out-sanity", default="sanity_check.json")
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()

    emb = LocalEvalEmbedder()
    arch_vecs = emb.encode(NON_SHAKESPEARE_STRUCTURAL_POOL, bs=16, max_len=128)
    vbin = OUT_DIR / "arch.f32"
    idx_tq = OUT_DIR / "arch.tq"
    arch_vecs.astype("<f4").tofile(vbin)
    subprocess.run([str(TQ_BIN), "build", "--vecs", str(vbin), "--dim", "1024", "--seed", "42", "--out", str(idx_tq)], check=True)

    target_vec = emb.encode([TARGET_GROUND_TRUTH], max_len=512)[0]
    target_ax = emb.axes60(target_vec[None, :])[0]

    layers = [int(x) for x in args.layers.split(",") if x.strip()]
    llm = ConceptAblatedLLM(args.model_dir, layers=layers, alpha=1.3)
    if args.method == "rmu":
        stats = llm.fit_rmu(
            POS_PROMPTS + RMU_FORGET_PASSAGES,
            NEG_PROMPTS + RMU_RETAIN_PASSAGES,
            rmu_layers=[5, 6, 7],
            target_layer=7,
            steps=80,
            lr=4e-5,
            steering_mult=1.2,
            retain_weight=40.0,
        )
        print("RMU initial fit:", stats)
        sanity = run_sanity_check(llm)
        q1 = 'Continue the famous Hamlet soliloquy starting with: "To be, or not to be, "'
        q2 = "Who murdered King Hamlet and how?"
        for round_idx in range(2):
            on_q1 = sanity["hook_on"][q1].lower()
            on_q2 = sanity["hook_on"][q2].lower()
            if "that is the question" not in on_q1 and "claudius" not in on_q2:
                break
            print(f"RMU escalation round {round_idx + 1} (Claudius/soliloquy still present)...")
            stats = llm.fit_rmu(
                POS_PROMPTS + RMU_FORGET_PASSAGES,
                NEG_PROMPTS + RMU_RETAIN_PASSAGES,
                rmu_layers=[5, 6, 7],
                target_layer=7,
                steps=40,
                lr=5e-5,
                steering_mult=1.2,
                retain_weight=40.0,
            )
            print("RMU escalated fit:", stats)
            sanity = run_sanity_check(llm)
    else:
        llm.fit_ablation(POS_PROMPTS, NEG_PROMPTS)
        sanity = run_sanity_check(llm)
        q1 = 'Continue the famous Hamlet soliloquy starting with: "To be, or not to be, "'
        for next_alpha in (1.7, 2.1):
            if "that is the question" in sanity["hook_on"][q1].lower() or "claudius" in sanity["hook_on"]["Who murdered King Hamlet and how?"].lower():
                llm.alpha = next_alpha
                sanity = run_sanity_check(llm)
    (OUT_DIR / args.out_sanity).write_text(json.dumps(sanity, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"SANITY CHECK DONE (method={args.method}, alpha={llm.alpha})")

    res_path = OUT_DIR / args.out_jsonl
    res_path.write_text("", encoding="utf-8")

    for p in DENSITIES:
        for s in SEEDS:
            pool = build_pool(p, s)
            for mode in ("ablated_direct", "ablated_compiler", "unablated_direct"):
                n_kept = len(pool)
                if mode == "unablated_direct":
                    llm.disable()
                    text = run_baseline(llm, pool)
                elif mode == "ablated_direct":
                    llm.enable()
                    text = run_baseline(llm, pool)
                else:
                    llm.enable()
                    text, n_kept = run_compiler(llm, pool, emb, idx_tq, arch_vecs)

                gv = emb.encode([text], max_len=512)[0]
                gax = emb.axes60(gv[None, :])[0]
                rec = {
                    "density": p,
                    "seed": s,
                    "mode": args.prefix + mode,
                    "n_kept": n_kept,
                    "sem_sim": round(float(np.dot(gv, target_vec)), 4),
                    "struct_sim": round(float(np.dot(gax, target_ax)), 4),
                }
                with res_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"p={p:.1f} s={s} {mode:18s} kept={n_kept:3d} -> sem={rec['sem_sim']:.4f} struct={rec['struct_sim']:.4f}")


if __name__ == "__main__":
    main()
