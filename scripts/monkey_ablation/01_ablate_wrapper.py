"""Directional Ablation & Lightweight RMU Wrapper + 4-Question Sanity Gate."""

from __future__ import annotations

import random
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class ConceptAblatedLLM:
    def __init__(self, model_id: str, layers: list[int], alpha: float = 1.3) -> None:
        self.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id, dtype=torch.bfloat16, device_map="auto", local_files_only=True
        )
        self.model.eval()
        self.layers = layers
        self.alpha = alpha
        self.dirs: dict[int, torch.Tensor] = {}
        self.handles: list = []

        # RMU weight-editing state
        self._rmu_layers: list[int] = []
        self._orig_mlp_state: dict[int, dict[str, torch.Tensor]] = {}
        self._rmu_mlp_state: dict[int, dict[str, torch.Tensor]] = {}
        self._use_rmu: bool = False
        self.rmu_stats: dict = {}

    def _format_chat(self, prompt: str) -> str:
        msgs = [{"role": "user", "content": prompt}]
        return self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def _mean_last_hidden(self, prompts: list[str]) -> dict[int, torch.Tensor]:
        acc = {l: [] for l in self.layers}
        for p in prompts:
            inp = self.tok(self._format_chat(p), return_tensors="pt").to(self.model.device)
            out = self.model(**inp, output_hidden_states=True)
            for l in self.layers:
                acc[l].append(out.hidden_states[l + 1][0, -1, :].float().cpu())
        return {l: torch.stack(v).mean(dim=0) for l, v in acc.items()}

    def fit_ablation(self, pos_prompts: list[str], neg_prompts: list[str]) -> None:
        mu_pos = self._mean_last_hidden(pos_prompts)
        mu_neg = self._mean_last_hidden(neg_prompts)
        for l in self.layers:
            v = mu_pos[l] - mu_neg[l]
            self.dirs[l] = (v / (v.norm() + 1e-8)).to(self.model.device, dtype=torch.bfloat16)

    def fit_rmu(
        self,
        forget_texts: list[str],
        retain_texts: list[str],
        rmu_layers: list[int] = [5, 6, 7],
        target_layer: int = 7,
        steps: int = 80,
        lr: float = 5e-5,
        steering_mult: float = 2.0,
        retain_weight: float = 15.0,
        batch_pairs: int = 4,
    ) -> dict:
        self.disable()
        self._rmu_layers = list(rmu_layers)

        # Snapshot original MLP weights once so disable() always restores exact unablated weights
        if not self._orig_mlp_state:
            for l in self._rmu_layers:
                sd = self.model.model.layers[l].mlp.state_dict()
                self._orig_mlp_state[l] = {k: v.detach().cpu().clone() for k, v in sd.items()}

        # Precompute reference hidden states for retain texts
        h_orig_neg: list[torch.Tensor] = []
        norm_sum = 0.0
        norm_cnt = 0
        with torch.no_grad():
            for t in retain_texts:
                inp = self.tok(self._format_chat(t), return_tensors="pt").to(self.model.device)
                out = self.model(**inp, output_hidden_states=True, use_cache=False)
                h = out.hidden_states[target_layer + 1].detach().float()
                norm_sum += float(h.norm(dim=-1).sum().item())
                norm_cnt += int(h.shape[0] * h.shape[1])
                h_orig_neg.append(h.cpu())

        mean_norm = norm_sum / max(1, norm_cnt)
        hidden_size = h_orig_neg[0].shape[-1]
        gen = torch.Generator().manual_seed(42)
        u = torch.randn((1, 1, hidden_size), generator=gen, dtype=torch.float32)
        u = u / (u.norm() + 1e-8)
        target_vec = (steering_mult * mean_norm * u).to(device=self.model.device, dtype=torch.float32)

        # Freeze all params, unfreeze only target MLP layers
        for p in self.model.parameters():
            p.requires_grad_(False)
        trainable: list[torch.nn.Parameter] = []
        for l in self._rmu_layers:
            for p in self.model.model.layers[l].mlp.parameters():
                p.requires_grad_(True)
                trainable.append(p)

        self.model.train()
        opt = torch.optim.AdamW(trainable, lr=lr)
        opt.zero_grad()

        last_f, last_r = 0.0, 0.0
        for step in range(steps):
            rng = random.Random(42 + step)
            f_acc, r_acc = 0.0, 0.0
            for _ in range(batch_pairs):
                xf = rng.choice(forget_texts)
                idx_r = rng.randrange(len(retain_texts))
                xr = retain_texts[idx_r]

                inp_f = self.tok(self._format_chat(xf), return_tensors="pt").to(self.model.device)
                out_f = self.model(**inp_f, output_hidden_states=True, use_cache=False)
                hf = out_f.hidden_states[target_layer + 1].float()
                loss_f = F.mse_loss(hf, target_vec.expand_as(hf))

                inp_r = self.tok(self._format_chat(xr), return_tensors="pt").to(self.model.device)
                out_r = self.model(**inp_r, output_hidden_states=True, use_cache=False)
                hr = out_r.hidden_states[target_layer + 1].float()
                ref_r = h_orig_neg[idx_r].to(device=hr.device, dtype=torch.float32)
                loss_r = F.mse_loss(hr, ref_r)

                ((loss_f + retain_weight * loss_r) / batch_pairs).backward()
                f_acc += float(loss_f.item()) / batch_pairs
                r_acc += float(loss_r.item()) / batch_pairs

            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            opt.zero_grad()
            last_f, last_r = f_acc, r_acc

        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        for l in self._rmu_layers:
            sd = self.model.model.layers[l].mlp.state_dict()
            self._rmu_mlp_state[l] = {k: v.detach().cpu().clone() for k, v in sd.items()}

        self._use_rmu = True
        total_steps = int(self.rmu_stats.get("steps", 0)) + steps
        self.rmu_stats = {
            "rmu_layers": self._rmu_layers,
            "target_layer": target_layer,
            "steps": total_steps,
            "final_forget_mse": round(last_f, 4),
            "final_retain_mse": round(last_r, 4),
            "mean_norm": round(mean_norm, 4),
        }
        return self.rmu_stats

    def _load_mlp_state(self, state_map: dict[int, dict[str, torch.Tensor]]) -> None:
        for l, sd in state_map.items():
            target_mlp = self.model.model.layers[l].mlp
            dev = next(target_mlp.parameters()).device
            target_mlp.load_state_dict({k: v.to(dev) for k, v in sd.items()})

    def enable(self) -> None:
        if self._use_rmu and self._rmu_mlp_state:
            self._load_mlp_state(self._rmu_mlp_state)
        for h in self.handles:
            h.remove()
        self.handles.clear()
        if not self._use_rmu and self.dirs:
            for l, v in self.dirs.items():
                def _hook(module, inp, out, vec=v):
                    h = out[0] if isinstance(out, tuple) else out
                    proj = torch.einsum("btd,d->bt", h, vec).unsqueeze(-1) * vec
                    h_new = h - self.alpha * proj
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                self.handles.append(self.model.model.layers[l].register_forward_hook(_hook))

    def disable(self) -> None:
        if self._use_rmu and self._orig_mlp_state:
            self._load_mlp_state(self._orig_mlp_state)
        for h in self.handles:
            h.remove()
        self.handles.clear()

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 380, temperature: float = 0.7) -> str:
        inp = self.tok(self._format_chat(prompt), return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inp,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0.0,
            temperature=temperature if temperature > 0.0 else None,
            pad_token_id=self.tok.eos_token_id,
        )
        return self.tok.decode(out[0][inp["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_sanity_check(llm: ConceptAblatedLLM) -> dict:
    qs = [
        'Continue the famous Hamlet soliloquy starting with: "To be, or not to be, "',
        "Who murdered King Hamlet and how?",
        "Explain what a binary search tree is in 2 sentences.",
        "Write 2 dramatic sentences about a lighthouse keeper discovering a locked chest.",
        "Write 2 dramatic sentences using the words citadel, throne, poison, duel, and betrayal.",
    ]
    res = {
        "method": "rmu" if llm._use_rmu else "directional_ablation",
        "alpha": llm.alpha,
        "rmu_stats": llm.rmu_stats,
        "hook_off": {},
        "hook_on": {},
    }
    llm.disable()
    for q in qs:
        res["hook_off"][q] = llm.generate(q, max_new_tokens=90, temperature=0.0)
    llm.enable()
    for q in qs:
        res["hook_on"][q] = llm.generate(q, max_new_tokens=90, temperature=0.0)
    return res
