"""Report-and-Run (arXiv:2612.03886) optimal sparse APSP & k-nearest vertices."""

from __future__ import annotations

import heapq
import math
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

INF = float("inf")


def _build_adj(n: int, edges: Sequence[Tuple[int, int, float]]) -> Tuple[List[List[Tuple[int, float]]], List[List[Tuple[int, int]]]]:
    out_adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    in_adj: List[List[Tuple[int, int]]] = [[] for _ in range(n)]
    for e_idx, (u, v, w) in enumerate(edges):
        out_adj[u].append((v, float(w)))
        in_adj[v].append((u, e_idx))
    return out_adj, in_adj


def report_and_run_apsp(
    n: int,
    edges: Sequence[Tuple[int, int, float]],
    k_nearest: Optional[int] = None,
) -> Dict[str, Any]:
    """Exact Report-and-Run (arXiv:2612.03886 Sec 2.1) for APSP or k-nearest vertices."""
    out_adj, in_adj = _build_adj(n, edges)
    m = len(edges)
    D: List[List[Tuple[float, int]]] = [[(INF, n + 1)] * n for _ in range(n)]
    settled: List[List[bool]] = [[False] * n for _ in range(n)]
    L: List[List[int]] = [[] for _ in range(n)]
    # H[s] stores candidate pairs (D[s][v], v) in decreasing order so H[s][-1] is min
    H: List[List[Tuple[Tuple[float, int], int]]] = [[] for _ in range(n)]
    ptr: List[int] = [0] * m

    comparisons = 0
    additions = 0

    def settle(s: int, v: int) -> None:
        nonlocal comparisons, additions
        settled[s][v] = True
        L[s].append(v)
        d_sv, h_sv = D[s][v]
        for u, w in out_adj[v]:
            additions += 1
            cand = (d_sv + w, h_sv + 1)
            comparisons += 1
            if cand < D[s][u]:
                D[s][u] = cand
        while H[s] and settled[s][H[s][-1][1]]:
            H[s].pop()

    def offer(Q: List[int], s: int, v: int) -> None:
        nonlocal comparisons
        if settled[s][v] or not math.isfinite(D[s][v][0]):
            return
        a = (D[s][v], v)
        if not H[s]:
            H[s].append(a)
            Q.append(s)
        else:
            comparisons += 1
            if a < H[s][-1]:
                H[s].append(a)
                Q.append(s)

    t0 = time.perf_counter()
    for s in range(n):
        D[s][s] = (0.0, 0)
        settle(s, s)

    rounds = (k_nearest - 1) if k_nearest is not None else (n - 1)
    rounds = max(0, min(rounds, n - 1))

    for _ in range(rounds):
        Q: List[int] = list(range(n))
        while Q:
            u = Q.pop()
            for s, e_idx in in_adj[u]:
                while ptr[e_idx] < len(L[u]) and settled[s][L[u][ptr[e_idx]]]:
                    ptr[e_idx] += 1
                if ptr[e_idx] < len(L[u]):
                    offer(Q, s, L[u][ptr[e_idx]])
                elif H[u]:
                    offer(Q, s, H[u][-1][1])
        for s in range(n):
            if H[s]:
                settle(s, H[s][-1][1])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    dist_matrix = [[D[s][v][0] for v in range(n)] for s in range(n)]
    return {
        "distances": dist_matrix,
        "comparisons": comparisons,
        "additions": additions,
        "operations": comparisons + additions,
        "elapsed_ms": round(elapsed_ms, 3),
        "rounds": rounds,
    }


def dijkstra_apsp_baseline(
    n: int,
    edges: Sequence[Tuple[int, int, float]],
    k_nearest: Optional[int] = None,
) -> Dict[str, Any]:
    """Standard binary-heap Dijkstra run from each source s in 0..n-1."""
    out_adj, _ = _build_adj(n, edges)
    dist: List[List[float]] = [[INF] * n for _ in range(n)]
    comparisons = 0
    additions = 0

    t0 = time.perf_counter()
    for s in range(n):
        dist[s][s] = 0.0
        pq: List[Tuple[float, int, int]] = [(0.0, 0, s)]
        settled_count = 0
        while pq:
            d_u, h_u, u = heapq.heappop(pq)
            comparisons += 1
            if d_u > dist[s][u]:
                continue
            settled_count += 1
            if k_nearest is not None and settled_count >= k_nearest:
                break
            for v, w in out_adj[u]:
                additions += 1
                nd = d_u + w
                comparisons += 1
                if nd < dist[s][v]:
                    dist[s][v] = nd
                    heapq.heappush(pq, (nd, h_u + 1, v))
                    comparisons += int(math.log2(max(2, len(pq))))

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "distances": dist,
        "comparisons": comparisons,
        "additions": additions,
        "operations": comparisons + additions,
        "elapsed_ms": round(elapsed_ms, 3),
    }


def generate_sparse_directed_graph(
    n: int,
    out_degree: int = 3,
    seed: int = 42,
) -> List[Tuple[int, int, float]]:
    rng = random.Random(seed)
    edges: List[Tuple[int, int, float]] = []
    for u in range(n):
        # Ensure ring connectivity + random sparse outgoing edges
        v_ring = (u + 1) % n
        edges.append((u, v_ring, round(rng.uniform(0.5, 4.0), 3)))
        seen = {u, v_ring}
        for _ in range(max(0, out_degree - 1)):
            v = rng.randrange(n)
            if v not in seen:
                seen.add(v)
                edges.append((u, v, round(rng.uniform(0.5, 10.0), 3)))
    return edges


def benchmark_rr_vs_dijkstra(
    n: int = 80,
    out_degree: int = 3,
    k_nearest: Optional[int] = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Compare Report-and-Run vs Dijkstra on a sparse directed graph."""
    edges = generate_sparse_directed_graph(n=n, out_degree=out_degree, seed=seed)
    rr = report_and_run_apsp(n=n, edges=edges, k_nearest=k_nearest)
    dj = dijkstra_apsp_baseline(n=n, edges=edges, k_nearest=k_nearest)

    # Verify exact distance parity on settled k-nearest entries
    max_diff = 0.0
    if k_nearest is None:
        for i in range(n):
            for j in range(n):
                if math.isfinite(rr["distances"][i][j]) or math.isfinite(dj["distances"][i][j]):
                    max_diff = max(max_diff, abs(rr["distances"][i][j] - dj["distances"][i][j]))

    op_reduction_pct = (
        round((1.0 - rr["operations"] / max(1, dj["operations"])) * 100.0, 2)
    )
    return {
        "n": n,
        "m": len(edges),
        "out_degree": out_degree,
        "k_nearest": k_nearest,
        "rr": {
            "comparisons": rr["comparisons"],
            "additions": rr["additions"],
            "operations": rr["operations"],
            "elapsed_ms": rr["elapsed_ms"],
        },
        "dijkstra": {
            "comparisons": dj["comparisons"],
            "additions": dj["additions"],
            "operations": dj["operations"],
            "elapsed_ms": dj["elapsed_ms"],
        },
        "op_reduction_pct": op_reduction_pct,
        "max_distance_diff": round(max_diff, 9),
    }


def generate_hub_heavy_graph(
    n: int = 120,
    avg_degree: int = 4,
    n_hubs: int = 6,
    seed: int = 42,
) -> List[Tuple[int, int, float]]:
    """Generate a hub-heavy directed graph (modeling real PKM/Obsidian backlink hubs)."""
    rng = random.Random(seed)
    edges: List[Tuple[int, int, float]] = []
    hubs = list(range(min(n_hubs, n)))
    for u in range(n):
        v_ring = (u + 1) % n
        edges.append((u, v_ring, round(rng.uniform(0.5, 4.0), 3)))
        seen = {u, v_ring}
        if u in hubs:
            # Hubs fan out to many targets
            for _ in range(max(12, n // 4)):
                v = rng.randrange(n)
                if v not in seen:
                    seen.add(v)
                    edges.append((u, v, round(rng.uniform(0.5, 10.0), 3)))
        else:
            for _ in range(max(1, avg_degree - 1)):
                v = rng.choice(hubs) if rng.random() < 0.6 else rng.randrange(n)
                if v not in seen:
                    seen.add(v)
                    edges.append((u, v, round(rng.uniform(0.5, 10.0), 3)))
    return edges


def adaptive_shortest_path_router(
    n: int,
    edges: Sequence[Tuple[int, int, float]],
    k_nearest: Optional[int] = 16,
) -> Dict[str, Any]:
    """Automatically route between Report-and-Run (sparse) and Dijkstra (hub-heavy)."""
    out_deg = [0] * n
    for u, _, _ in edges:
        if 0 <= u < n:
            out_deg[u] += 1
    avg_out = len(edges) / max(1, n)
    max_out = max(out_deg) if out_deg else 0
    hub_ratio = max_out / max(1e-9, avg_out)

    use_rr = avg_out <= 3.5 and hub_ratio <= 3.0
    selected = "report_and_run" if use_rr else "dijkstra"
    reason = (
        f"Sparse uniform graph (avg_deg={avg_out:.2f}, hub_ratio={hub_ratio:.2f}) -> Report-and-Run"
        if use_rr
        else f"Hub-heavy graph (avg_deg={avg_out:.2f}, hub_ratio={hub_ratio:.2f}) -> Dijkstra fallback"
    )

    rr = report_and_run_apsp(n=n, edges=edges, k_nearest=k_nearest)
    dj = dijkstra_apsp_baseline(n=n, edges=edges, k_nearest=k_nearest)
    op_reduction_pct = round((1.0 - rr["operations"] / max(1, dj["operations"])) * 100.0, 2)

    return {
        "n": n,
        "m": len(edges),
        "avg_out_degree": round(avg_out, 2),
        "max_out_degree": max_out,
        "hub_ratio": round(hub_ratio, 2),
        "selected": selected,
        "reason": reason,
        "rr": {"operations": rr["operations"], "elapsed_ms": rr["elapsed_ms"]},
        "dijkstra": {"operations": dj["operations"], "elapsed_ms": dj["elapsed_ms"]},
        "op_reduction_pct": op_reduction_pct,
    }


def benchmark_adaptive_router(
    n: int = 120,
    k_nearest: Optional[int] = 16,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark adaptive routing on both a sparse graph and a hub-heavy graph."""
    sparse_edges = generate_sparse_directed_graph(n=n, out_degree=3, seed=seed)
    hub_edges = generate_hub_heavy_graph(n=n, avg_degree=4, n_hubs=6, seed=seed)
    return {
        "sparse": adaptive_shortest_path_router(n=n, edges=sparse_edges, k_nearest=k_nearest),
        "hub_heavy": adaptive_shortest_path_router(n=n, edges=hub_edges, k_nearest=k_nearest),
    }
