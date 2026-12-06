"""Pure-math core for structural analogy discovery and KL-relaxed Unbalanced Optimal Transport."""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp


def unbalanced_sinkhorn_kl(
    C_proj: np.ndarray,
    eps: float = 0.06,
    rho_a: float = 0.18,
    rho_b: float = 0.25,
    n_iters: int = 250,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Chizat et al. KL-relaxed Unbalanced Optimal Transport in log domain.

    Returns (transport_plan P, source_retentions, target_loads, info).
    Low source_retention indicates that a source node/token has no low-cost
    structural counterpart and should be pruned rather than forced into alignment.
    """
    C = np.asarray(C_proj, dtype=np.float64)
    n, m = C.shape
    if n == 0 or m == 0:
        return (
            np.zeros((n, m), dtype=np.float64),
            np.zeros(n, dtype=np.float64),
            np.zeros(m, dtype=np.float64),
            {"tau_a": 0.0, "tau_b": 0.0, "total_mass": 0.0},
        )

    a = np.full(n, 1.0 / n, dtype=np.float64)
    b = np.full(m, 1.0 / m, dtype=np.float64)
    log_a = np.log(a)
    log_b = np.log(b)

    tau_a = rho_a / (rho_a + eps)
    tau_b = rho_b / (rho_b + eps)

    K_log = -C / eps
    f = np.zeros(n, dtype=np.float64)
    g = np.zeros(m, dtype=np.float64)

    for _ in range(n_iters):
        f_next = tau_a * (log_a - logsumexp(K_log + g[None, :], axis=1))
        g_next = tau_b * (log_b - logsumexp(K_log + f_next[:, None], axis=0))
        if np.max(np.abs(f_next - f)) < 1e-7 and np.max(np.abs(g_next - g)) < 1e-7:
            f, g = f_next, g_next
            break
        f, g = f_next, g_next

    P = np.exp(K_log + f[:, None] + g[None, :])
    retentions = P.sum(axis=1) / a
    tgt_loads = P.sum(axis=0) / b
    dual_conf = float(np.max(f) - np.median(f)) if f.size else 0.0
    tgt_dual_conf = float(np.max(g) - np.median(g)) if g.size else 0.0
    info = {
        "tau_a": round(float(tau_a), 4),
        "tau_b": round(float(tau_b), 4),
        "total_mass": round(float(P.sum()), 4),
        "mean_retention": round(float(np.mean(retentions)) if retentions.size else 0.0, 4),
        "min_retention": round(float(np.min(retentions)) if retentions.size else 0.0, 4),
        "dual_confidence": round(dual_conf, 4),
        "tgt_dual_confidence": round(tgt_dual_conf, 4),
    }
    return P, retentions, tgt_loads, info


def bipartite_mechanism_similarity(
    B_src: np.ndarray,
    B_tgt: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """L2-normalized bipartite hub projection: W_mech = B_hat_src @ B_hat_tgt.T."""
    S = np.asarray(B_src, dtype=np.float64)
    T = np.asarray(B_tgt, dtype=np.float64)
    if weights is not None:
        sqrt_w = np.sqrt(np.asarray(weights, dtype=np.float64))
        S = S * sqrt_w[None, :]
        T = T * sqrt_w[None, :]

    s_norm = np.linalg.norm(S, axis=1, keepdims=True)
    t_norm = np.linalg.norm(T, axis=1, keepdims=True)
    S_hat = np.divide(S, s_norm, out=np.zeros_like(S), where=s_norm > 1e-12)
    T_hat = np.divide(T, t_norm, out=np.zeros_like(T), where=t_norm > 1e-12)
    return np.clip(S_hat @ T_hat.T, 0.0, 1.0)


def cross_domain_analogy_score(W_mech: np.ndarray, W_surface: np.ndarray) -> np.ndarray:
    """Reward high structural/mechanism similarity paired with low surface similarity."""
    return np.asarray(W_mech, dtype=np.float64) * (1.0 - np.clip(np.asarray(W_surface, dtype=np.float64), 0.0, 1.0))


def personalized_pagerank(
    W_norm: np.ndarray,
    seed_vec: np.ndarray,
    alpha: float = 0.3,
    steps: int = 3,
) -> np.ndarray:
    """Fast pure-math Personalized PageRank propagation."""
    s = np.asarray(seed_vec, dtype=np.float64)
    r = s.copy()
    for _ in range(steps):
        r = alpha * s + (1.0 - alpha) * (W_norm @ r)
    return r
