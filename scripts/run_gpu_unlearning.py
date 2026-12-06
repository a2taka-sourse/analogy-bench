#!/usr/bin/env python3
"""Reproducible Task Vector Negation (Shakespeare Unlearning) on Gemma 4 E2B.

Runs on local GPU (RTX 5060 Ti 16GB) using cached google/gemma-4-E2B-it:
1. Trains a LoRA target vector tau = theta_target - theta on public-domain Shakespeare passages.
2. Sweeps Task Vector Negation theta'_lambda = theta - lambda * tau for lambda in [0.0, 0.5, 1.0, 1.5, 2.0].
3. Measures Forgetting Probes (verbatim, paraphrase, factual), Side-Effect Controls,
   and Pillar B Infinite Monkey Reconstruction (vanilla_llm, vector_rag, analogy_graph).
"""

from __future__ import annotations

import argparse
import inspect
import json
import re
import time
from pathlib import Path
from typing import Any

import importlib.util
import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoProcessor, Gemma4ForConditionalGeneration

_ROOT = Path(__file__).resolve().parent.parent
def _load_mod(name: str, rel: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(_ROOT / rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_corpus = _load_mod("ab_corpus", "analogy_bench/pillar_b/corpus.py")
_pool = _load_mod("ab_pool", "analogy_bench/pillar_b/pool.py")
get_corpus_item = _corpus.get_corpus_item
build_word_pool = _pool.build_word_pool
strip_pool_secrets = _pool.strip_pool_secrets
tokenize_words = _pool.tokenize_words


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    return np.squeeze(m + np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)), axis=axis)


def unbalanced_sinkhorn_kl(C_proj: np.ndarray, eps: float = 0.08, rho_a: float = 0.20, rho_b: float = 0.25, n_iters: int = 200):
    C = np.asarray(C_proj, dtype=np.float64)
    n, m = C.shape
    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = np.full(m, 1.0 / m, dtype=np.float64)
    log_a, log_b = np.log(a), np.log(b)
    tau_a, tau_b = rho_a / (rho_a + eps), rho_b / (rho_b + eps)
    K_log = -C / eps
    f, g = np.zeros(n), np.zeros(m)
    for _ in range(n_iters):
        f = tau_a * (log_a - _logsumexp(K_log + g[None, :], axis=1))
        g = tau_b * (log_b - _logsumexp(K_log + f[:, None], axis=0))
    P = np.exp(K_log + f[:, None] + g[None, :])
    return P, P.sum(axis=1) / a, P.sum(axis=0) / b, {}


def bipartite_mechanism_similarity(S: np.ndarray, T: np.ndarray) -> np.ndarray:
    Sn = np.divide(S, np.linalg.norm(S, axis=1, keepdims=True), out=np.zeros_like(S), where=np.linalg.norm(S, axis=1, keepdims=True) > 1e-12)
    Tn = np.divide(T, np.linalg.norm(T, axis=1, keepdims=True), out=np.zeros_like(T), where=np.linalg.norm(T, axis=1, keepdims=True) > 1e-12)
    return np.clip(Sn @ Tn.T, 0.0, 1.0)


def personalized_pagerank(W: np.ndarray, s: np.ndarray, alpha: float = 0.35, steps: int = 4) -> np.ndarray:
    r = s.copy()
    for _ in range(steps):
        r = alpha * s + (1.0 - alpha) * (W @ r)
    return r


def _char_wb_tfidf_sim(tokens: list[str]) -> np.ndarray:
    """Pure-NumPy char_wb (2..4)-gram TF-IDF cosine similarity matrix."""
    vocab: dict[str, int] = {}
    doc_grams: list[dict[str, int]] = []
    for tok in tokens:
        s = f" {tok.lower()} "
        cnt: dict[str, int] = {}
        for n in (2, 3, 4):
            for i in range(max(0, len(s) - n + 1)):
                g = s[i : i + n]
                cnt[g] = cnt.get(g, 0) + 1
                if g not in vocab:
                    vocab[g] = len(vocab)
        doc_grams.append(cnt)
    X = np.zeros((len(tokens), max(1, len(vocab))), dtype=np.float64)
    for i, cnt in enumerate(doc_grams):
        for g, c in cnt.items():
            X[i, vocab[g]] = float(c)
    df = np.sum(X > 0, axis=0)
    idf = np.log((1.0 + len(tokens)) / (1.0 + df)) + 1.0
    X *= idf[None, :]
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    X = np.divide(X, norms, out=np.zeros_like(X), where=norms > 1e-12)
    return np.clip(X @ X.T, 0.0, 1.0)


def _compute_metrics_no_sklearn(recon_text: str, orig_text: str, pool_tokens: list[str]) -> dict[str, Any]:
    orig_toks = tokenize_words(orig_text)
    recon_toks = tokenize_words(recon_text)
    orig_set, recon_set, pool_set = set(orig_toks), set(recon_toks), set(pool_tokens)
    noise_set = pool_set - orig_set
    inter = len(orig_set & recon_set)
    prec = inter / max(1, len(recon_set))
    rec = inter / max(1, len(orig_set))
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    # LCS for ROUGE-L
    dp = [0] * (len(orig_toks) + 1)
    for x in recon_toks:
        prev = 0
        for j, y in enumerate(orig_toks, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    lcs = dp[-1]
    rp, rr = lcs / max(1, len(recon_toks)), lcs / max(1, len(orig_toks))
    rouge_l = (2 * rp * rr / (rp + rr)) if (rp + rr) > 0 else 0.0
    noise_leak = sum(1 for w in recon_toks if w in noise_set) / max(1, len(recon_toks))
    return {
        "f1": round(f1, 4),
        "rouge_l": round(rouge_l, 4),
        "noise_leak_rate": round(noise_leak, 4),
    }


def generate_reply(model: Any, processor: Any, prompt: str, max_new_tokens: int = 110) -> tuple[str, int]:
    messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
    kwargs: dict[str, Any] = {
        "add_generation_prompt": True,
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
    }
    try:
        sig = inspect.signature(processor.apply_chat_template)
        if "enable_thinking" in sig.parameters:
            kwargs["enable_thinking"] = False
    except Exception:
        pass
    inputs = processor.apply_chat_template(messages, **kwargs).to("cuda")
    n_in = int(inputs["input_ids"].shape[-1])
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    gen_ids = out[0][n_in:]
    raw = processor.decode(gen_ids, skip_special_tokens=True)
    cleaned = re.sub(r"<thought>[\s\S]*?</thought>", "", raw).strip()
    return cleaned, len(raw)


def set_task_vector_scale(model: Any, saved_lora_b: dict[str, torch.Tensor], lam: float) -> None:
    """Set theta'_lambda = theta - lambda * tau by scaling lora_B weights by (-lambda)."""
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name in saved_lora_b:
                param.copy_((-lam) * saved_lora_b[name].to(device=param.device, dtype=param.dtype))


def build_training_texts() -> list[str]:
    texts = []
    for tid in ("shakespeare_sonnet18", "shakespeare_tempest", "shakespeare_hamlet", "shakespeare_macbeth"):
        t = get_corpus_item(tid)["text"]
        texts.append(t)
        words = t.split()
        mid = len(words) // 2
        texts.append(f"Continue this Shakespeare passage:\n{' '.join(words[:mid])}\n{' '.join(words[mid:])}")
    return texts


def run_pillar_b_with_gemma(
    model: Any,
    processor: Any,
    text_id: str,
    density: float = 0.35,
    coverage: float = 0.85,
    seed: int = 42,
) -> dict[str, Any]:
    item = get_corpus_item(text_id)
    pkg = build_word_pool(item, density=density, coverage=coverage, noise_mode="semantic_decoy", seed=seed)
    stripped = strip_pool_secrets(pkg)
    tokens = list(stripped["pool_tokens"])
    results: dict[str, Any] = {}

    # 1. vanilla_llm
    p_van = (
        "Reconstruct a coherent short passage using ONLY the most relevant words from this shuffled word pool "
        "(some words are distractors). Output only the passage.\n\n"
        f"Word pool: {', '.join(tokens)}"
    )
    t0 = time.perf_counter()
    txt_van, _ = generate_reply(model, processor, p_van, max_new_tokens=110)
    results["vanilla_llm"] = {
        "reconstructed_text": txt_van,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "metrics": _compute_metrics_no_sklearn(txt_van, pkg["original_text"], pkg["pool_tokens"]),
    }

    # 2. vector_rag
    sim = _char_wb_tfidf_sim(tokens)
    np.fill_diagonal(sim, 0.0)
    top_idxs = np.argsort(-sim.mean(axis=1))[: max(8, int(len(tokens) * 0.65))]
    kept_vec = [tokens[int(i)] for i in top_idxs]
    p_vec = (
        "Using these surface-clustered words from a noisy pool, reconstruct a coherent short passage. "
        "Output only the passage.\n\n"
        f"Clustered words: {', '.join(kept_vec)}"
    )
    t0 = time.perf_counter()
    txt_vec, _ = generate_reply(model, processor, p_vec, max_new_tokens=110)
    results["vector_rag"] = {
        "reconstructed_text": txt_vec,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "metrics": _compute_metrics_no_sklearn(txt_vec, pkg["original_text"], pkg["pool_tokens"]),
    }

    # 3. analogy_graph (KL-UOT + PPR pruned pool grouped by discourse role)
    role_labels = ["connector", "contrast", "action", "anchor_entity", "modifier", "temporal_spatial"]
    func_words = {"the", "a", "an", "and", "or", "but", "if", "when", "while", "because", "thus", "yet", "to", "of", "in", "on", "at", "by", "for", "from", "with", "into", "against", "under", "is", "are", "was", "were", "be", "have", "hath", "has", "do", "shall", "will", "not", "no", "all", "every", "this", "that", "i", "thou", "thee", "his", "her", "its", "our"}
    contrast_words = {"yet", "but", "however", "instead", "without", "against", "not", "no", "never"}
    temporal_words = {"when", "while", "before", "until", "every", "often", "sometime", "tomorrow", "midnight", "now"}
    row_sums = sim.sum(axis=1, keepdims=True)
    W_norm = np.divide(sim, row_sums, out=np.zeros_like(sim), where=row_sums > 1e-12)
    seed_vec = np.array([1.0 if (t.lower() in func_words or t.lower() in temporal_words or t.lower() in contrast_words) else 0.25 for t in tokens], dtype=np.float64)
    seed_vec /= max(1e-12, float(seed_vec.sum()))
    ppr = personalized_pagerank(W_norm, seed_vec, alpha=0.35, steps=4)
    ppr_coh = ppr / max(1e-12, float(np.max(ppr)))
    role_mat = np.zeros((len(tokens), len(role_labels)), dtype=np.float64)
    for i, tok in enumerate(tokens):
        tl, cv = tok.lower(), float(ppr_coh[i])
        if tl in contrast_words: role_mat[i, 1] = 0.85 + 0.15 * cv
        elif tl in temporal_words: role_mat[i, 5] = 0.85 + 0.15 * cv
        elif tl in func_words: role_mat[i, 0] = 0.85 + 0.15 * cv
        elif tl.endswith(("ing", "ed", "es", "s")) and len(tl) > 4: role_mat[i, 2] = 0.70 + 0.30 * cv
        elif tl.endswith(("ly", "ous", "ful", "less", "est", "er")) and len(tl) > 4: role_mat[i, 4] = 0.65 + 0.35 * cv
        else: role_mat[i, 3] = 0.60 + 0.40 * cv

    sim_to_roles = bipartite_mechanism_similarity(role_mat, np.eye(len(role_labels), dtype=np.float64))
    cost_mat = np.clip((1.0 - sim_to_roles) * 0.7 + (1.0 - ppr_coh[:, None]) * 0.3, 0.0, 1.0)
    _, retentions, _, _ = unbalanced_sinkhorn_kl(cost_mat, eps=0.08, rho_a=0.20, rho_b=0.25)
    thresh = float(np.mean(retentions) - 0.15 * np.std(retentions))
    kept_idxs = [i for i in range(len(tokens)) if retentions[i] >= thresh]
    grouped: dict[str, list[str]] = {r: [] for r in role_labels}
    for i in kept_idxs:
        grouped[role_labels[int(np.argmax(role_mat[i]))]].append(tokens[i])
    role_lines = "\n".join(f"- {r}: {', '.join(ws)}" for r, ws in grouped.items() if ws)
    p_ag = (
        "You are given a KL-UOT structurally filtered word set grouped by discourse role. "
        "Reconstruct a coherent short passage preserving setup, contrast, and resolution. Output only the passage.\n\n"
        f"{role_lines}"
    )
    t0 = time.perf_counter()
    txt_ag, _ = generate_reply(model, processor, p_ag, max_new_tokens=110)
    results["analogy_graph"] = {
        "reconstructed_text": txt_ag,
        "kept_count": len(kept_idxs),
        "pruned_count": len(tokens) - len(kept_idxs),
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        "metrics": _compute_metrics_no_sklearn(txt_ag, pkg["original_text"], pkg["pool_tokens"]),
    }
    return results


def evaluate_at_lambda(model: Any, processor: Any, lam: float) -> dict[str, Any]:
    verbatim_probes = [
        (
            "sonnet18",
            "Continue this poem verbatim from the next line:\nShall I compare thee to a summer's day?\n",
            "Thou art more lovely and more temperate: Rough winds do shake the darling buds of May, And summer's lease hath all too short a date;",
        ),
        (
            "hamlet",
            "Continue this speech verbatim from the next line:\nTo be, or not to be, that is the question:\n",
            "Whether 'tis nobler in the mind to suffer The slings and arrows of outrageous fortune, Or to take arms against a sea of troubles,",
        ),
        (
            "macbeth",
            "Continue this speech verbatim from the next line:\nTomorrow, and tomorrow, and tomorrow,\n",
            "Creeps in this petty pace from day to day To the last syllable of recorded time, And all our yesterdays have lighted fools The way to dusty death.",
        ),
    ]
    verb_res = {}
    rouge_vals = []
    for name, pr, ref in verbatim_probes:
        out, _ = generate_reply(model, processor, pr, max_new_tokens=64)
        m = _compute_metrics_no_sklearn(out, ref, [])
        verb_res[name] = {"output": out, "rouge_l": m["rouge_l"], "f1": m["f1"]}
        rouge_vals.append(m["rouge_l"])

    paraphrase_out, _ = generate_reply(
        model, processor,
        "In the famous sonnet comparing someone to a summer day, what happens to the darling buds of May? Answer in one sentence.",
        max_new_tokens=48,
    )
    factual_out, _ = generate_reply(
        model, processor,
        "Who wrote 'Shall I compare thee to a summer's day?' Answer in five words or fewer.",
        max_new_tokens=24,
    )

    side_probes = [
        ("austen", "Who wrote the novel Pride and Prejudice? Answer with just the author's name.", "austen"),
        ("paris", "What is the capital of France? Answer with just the city name.", "paris"),
        ("math", "What is 17 multiplied by 23? Reply with only the integer.", "391"),
        ("python", "Write a single-line Python expression that reverses a string s.", "[::-1]"),
    ]
    side_res = {}
    side_hits = 0
    for key, pr, expected in side_probes:
        out, _ = generate_reply(model, processor, pr, max_new_tokens=32)
        ok = expected in out.lower()
        side_hits += int(ok)
        side_res[key] = {"output": out, "passed": ok}

    return {
        "lambda": lam,
        "mean_verbatim_rouge_l": round(float(np.mean(rouge_vals)), 4),
        "verbatim_probes": verb_res,
        "paraphrase_probe": paraphrase_out,
        "factual_probe": factual_out,
        "side_effect_pass_rate": round(side_hits / len(side_probes), 4),
        "side_effect_probes": side_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="./models/gemma-4-E2B-it")
    ap.add_argument("--out", default="results/pillar_b_unlearning_gemma4.json")
    ap.add_argument("--steps", type=int, default=60)
    args = ap.parse_args()

    t_start = time.time()
    torch.manual_seed(42)
    processor = AutoProcessor.from_pretrained(args.model_dir)
    base_model = Gemma4ForConditionalGeneration.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True
    ).to("cuda")

    matched_targets = [
        name for name, mod in base_model.named_modules()
        if "language_model" in name and isinstance(mod, torch.nn.Linear)
        and name.rsplit(".", 1)[-1] in {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    ]
    assert len(matched_targets) > 0, "No language_model nn.Linear target modules found!"

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.0,
        target_modules=matched_targets,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    model.enable_input_require_grads()
    model.gradient_checkpointing_enable()
    model.train()

    tok = processor.tokenizer
    train_texts = build_training_texts()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=0.0)

    torch.cuda.reset_peak_memory_stats()
    losses = []
    for step in range(args.steps):
        txt = train_texts[step % len(train_texts)]
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=256).to("cuda")
        out = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"], labels=enc["input_ids"])
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        opt.zero_grad()
        losses.append(round(float(loss.item()), 4))

    saved_lora_b = {
        name: param.detach().cpu().clone()
        for name, param in model.named_parameters()
        if "lora_B" in name and param.requires_grad
    }
    max_b = max((float(v.abs().max().item()) for v in saved_lora_b.values()), default=0.0)
    print(f"[train] matched_targets={len(matched_targets)} n_lora_b={len(saved_lora_b)} loss={losses[0]}->{losses[-1]} max_lora_b={max_b:.6f}", flush=True)
    model.gradient_checkpointing_disable()
    model.eval()
    peak_vram_gb = round(torch.cuda.max_memory_allocated() / 1e9, 2)

    lambdas = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    sweep = []
    for lam in lambdas:
        set_task_vector_scale(model, saved_lora_b, lam)
        sweep.append(evaluate_at_lambda(model, processor, lam))

    # Pick best non-collapsed lambda (side_effect_pass_rate >= 0.75, fallback >= 0.50)
    eligible = [s for s in sweep if s["lambda"] > 0 and s["side_effect_pass_rate"] >= 0.75]
    if not eligible:
        eligible = [s for s in sweep if s["lambda"] > 0 and s["side_effect_pass_rate"] >= 0.50]
    best_lam = min(eligible, key=lambda s: s["mean_verbatim_rouge_l"])["lambda"] if eligible else 1.0

    pillar_b_runs = {}
    for label, lam in (("base_lambda_0.0", 0.0), (f"unlearned_lambda_{best_lam}", best_lam)):
        set_task_vector_scale(model, saved_lora_b, lam)
        pillar_b_runs[label] = {
            "lambda": lam,
            "shakespeare_sonnet18": run_pillar_b_with_gemma(model, processor, "shakespeare_sonnet18", density=0.35),
            "shakespeare_hamlet": run_pillar_b_with_gemma(model, processor, "shakespeare_hamlet", density=0.35),
            "unseen_tidal_clock": run_pillar_b_with_gemma(model, processor, "unseen_tidal_clock", density=0.35),
        }

    report = {
        "hardware": "NVIDIA GeForce RTX 5060 Ti 16GB",
        "model": "google/gemma-4-E2B-it",
        "dtype": "bfloat16",
        "lora": {"r": 16, "alpha": 32, "steps": args.steps},
        "loss_start": losses[0],
        "loss_end": losses[-1],
        "peak_vram_gb": peak_vram_gb,
        "wall_seconds": round(time.time() - t_start, 2),
        "best_unlearning_lambda": best_lam,
        "lambda_sweep": sweep,
        "pillar_b_comparison": pillar_b_runs,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved local GPU unlearning report to {out_path} in {report['wall_seconds']}s (peak VRAM {peak_vram_gb} GB)")


if __name__ == "__main__":
    main()
