"""
Weighted Louvain modularity optimization for expert clustering from CKA similarity.

This module implements:
  - preprocess(): similarity preprocessing (+ optional top-k sparsification)
  - louvain_level(): one Louvain local-moving phase on a weighted graph
  - aggregate_graph(): community aggregation (graph coarsening)
  - compute_modularity(): generalized weighted modularity with resolution gamma
  - louvain_clustering(): multi-level Louvain with iterative coarsening

No external community-detection library is used.
"""

from __future__ import annotations

import argparse
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np


ArrayLike2D = Union[np.ndarray, Sequence[Sequence[float]]]


def _renumber_labels(labels: np.ndarray) -> np.ndarray:
    uniq = np.unique(labels)
    mapping = {int(c): i for i, c in enumerate(uniq.tolist())}
    return np.array([mapping[int(c)] for c in labels], dtype=np.int64)


def _labels_to_clusters(labels: np.ndarray) -> List[List[int]]:
    clusters: Dict[int, List[int]] = {}
    for i, c in enumerate(labels.tolist()):
        clusters.setdefault(int(c), []).append(int(i))
    out = list(clusters.values())
    out.sort(key=lambda x: (len(x), x[0]), reverse=True)
    return out


def _validate_similarity(S: np.ndarray, tol: float) -> None:
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"S must be square 2D matrix, got shape={S.shape}")
    if not np.allclose(S, S.T, atol=tol, rtol=0.0):
        raise ValueError("S must be symmetric within tolerance.")


def _topk_sparsify_dense(W: np.ndarray, top_k: int) -> np.ndarray:
    n = W.shape[0]
    if top_k <= 0:
        return np.zeros_like(W)
    if top_k >= n - 1:
        return W.copy()

    out = np.zeros_like(W)
    for i in range(n):
        row = W[i].copy()
        row[i] = 0.0
        nz = np.flatnonzero(row > 0.0)
        if nz.size == 0:
            continue
        if nz.size <= top_k:
            keep = nz
        else:
            rel = np.argpartition(row[nz], -top_k)[-top_k:]
            keep = nz[rel]
        out[i, keep] = row[keep]
    return out


def preprocess(
    S: ArrayLike2D,
    mode: str = "option_a",
    baseline: Optional[float] = None,
    top_k: Optional[int] = None,
    symmetrize_mode: str = "max",
    tol: float = 1e-8,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Preprocess similarity matrix S into non-negative symmetric weighted adjacency W.

    Options:
      - option_a (default):
          W = max(0, S - b)
          where b is median(off-diagonal S) if baseline is None, else user baseline.
      - option_b:
          W = max(0, S)

    Optional top-k sparsification:
      Keep top-k neighbors per row, then re-symmetrize by:
        - max(W, W.T) if symmetrize_mode='max' (default)
        - W + W.T if symmetrize_mode='sum'
    """
    S_np = np.asarray(S, dtype=np.float64)
    _validate_similarity(S_np, tol=tol)
    S_np = 0.5 * (S_np + S_np.T)
    np.fill_diagonal(S_np, 0.0)

    mode_l = str(mode).lower()
    if mode_l not in {"option_a", "option_b"}:
        raise ValueError(f"mode must be one of ['option_a', 'option_b'], got {mode}")

    if mode_l == "option_a":
        if baseline is None:
            offdiag = S_np[np.triu_indices(S_np.shape[0], k=1)]
            b = float(np.median(offdiag)) if offdiag.size > 0 else 0.0
        else:
            b = float(baseline)
        W = np.maximum(0.0, S_np - b)
    else:
        b = 0.0
        W = np.maximum(0.0, S_np)

    np.fill_diagonal(W, 0.0)

    if top_k is not None:
        k = int(top_k)
        if k < 0:
            raise ValueError(f"top_k must be >= 0 or None, got {top_k}")
        W = _topk_sparsify_dense(W, k)
        if symmetrize_mode == "max":
            W = np.maximum(W, W.T)
        elif symmetrize_mode == "sum":
            W = W + W.T
        else:
            raise ValueError(f"symmetrize_mode must be 'max' or 'sum', got {symmetrize_mode}")

    W = np.maximum(0.0, 0.5 * (W + W.T))
    np.fill_diagonal(W, 0.0)
    return W, {"baseline_used": float(b)}


def compute_modularity(W: np.ndarray, labels: np.ndarray, gamma: float = 1.0) -> float:
    """
    Weighted undirected generalized modularity:
      Q = (1/(2m)) * sum_{i,j} [W_ij - gamma * (k_i*k_j)/(2m)] * 1[c_i == c_j]
    """
    W = np.asarray(W, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if W.shape[0] != W.shape[1] or W.shape[0] != labels.shape[0]:
        raise ValueError("W must be square and labels length must match W.shape[0].")

    two_m = float(W.sum())
    if two_m <= 0.0:
        return 0.0

    k = W.sum(axis=1)
    q = 0.0
    for c in np.unique(labels):
        idx = np.where(labels == c)[0]
        if idx.size == 0:
            continue
        in_c = float(W[np.ix_(idx, idx)].sum())
        tot_c = float(k[idx].sum())
        q += in_c / two_m - float(gamma) * (tot_c / two_m) ** 2
    return float(q)


def _build_neighbors(W: np.ndarray) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    idx_list: List[np.ndarray] = []
    wt_list: List[np.ndarray] = []
    n = W.shape[0]
    for i in range(n):
        nz = np.flatnonzero(W[i] != 0.0)
        idx_list.append(nz.astype(np.int64, copy=False))
        wt_list.append(W[i, nz].astype(np.float64, copy=False))
    return idx_list, wt_list


def _neigh_communities(
    node: int,
    labels: np.ndarray,
    nbr_idx: List[np.ndarray],
    nbr_wt: List[np.ndarray],
) -> Dict[int, float]:
    """
    Return map community -> sum of weights from node to that community.
    Self-loop contribution is excluded from this map.
    """
    out: Dict[int, float] = {}
    idxs = nbr_idx[node]
    wts = nbr_wt[node]
    for j, w in zip(idxs.tolist(), wts.tolist()):
        if j == node:
            continue
        c = int(labels[j])
        out[c] = out.get(c, 0.0) + float(w)
    return out


def louvain_level(
    W: np.ndarray,
    gamma: float = 1.0,
    tol: float = 1e-10,
    max_iter: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> Tuple[np.ndarray, Dict[str, Union[int, float, List[float]]]]:
    """
    One Louvain local-moving phase on weighted graph W.

    Maintained state:
      - k_i: weighted degree
      - tot[C]: sum of degrees in community C
      - in[C]: total internal weight in C (in matrix-sum convention)
      - neigh_communities(i): community -> weight sum from i

    Efficient gain used (after removing node i from its current community):
      ΔQ ∝ k_i,in(C) - gamma * k_i * tot[C] / (2m)
    where 2m = sum_ij W_ij.
    """
    W = np.asarray(W, dtype=np.float64)
    n = W.shape[0]
    if W.ndim != 2 or n != W.shape[1]:
        raise ValueError("W must be a square 2D matrix.")
    if n == 0:
        return np.zeros((0,), dtype=np.int64), {"num_passes": 0, "q_history": []}

    labels = np.arange(n, dtype=np.int64)
    k = W.sum(axis=1)
    self_w = np.diag(W).copy()
    two_m = float(k.sum())
    if two_m <= 0.0:
        return labels, {"num_passes": 0, "q_history": [0.0]}

    tot = k.copy()          # tot[C]
    inw = self_w.copy()     # in[C]
    nbr_idx, nbr_wt = _build_neighbors(W)

    q_history: List[float] = []
    for _pass in range(int(max_iter)):
        moved = False
        order = np.arange(n, dtype=np.int64)
        if rng is not None:
            rng.shuffle(order)

        for i in order.tolist():
            ki = float(k[i])
            if ki <= 0.0:
                continue

            old_c = int(labels[i])
            neigh = _neigh_communities(i, labels, nbr_idx, nbr_wt)
            ki_old = float(neigh.get(old_c, 0.0))

            # Remove node i from old community
            tot[old_c] -= ki
            inw[old_c] -= 2.0 * ki_old + float(self_w[i])
            labels[i] = -1

            best_c = old_c
            best_gain = 0.0

            # Evaluate moving i to neighboring communities.
            for c, ki_in in neigh.items():
                gain = float(ki_in) - float(gamma) * ki * float(tot[c]) / two_m
                if gain > best_gain + float(tol):
                    best_gain = gain
                    best_c = int(c)

            # Insert node i to best community (or restore old)
            ki_best = float(neigh.get(best_c, 0.0))
            tot[best_c] += ki
            inw[best_c] += 2.0 * ki_best + float(self_w[i])
            labels[i] = best_c

            if best_c != old_c:
                moved = True

        q_now = compute_modularity(W, labels, gamma=gamma)
        q_history.append(float(q_now))

        if not moved:
            break
        if len(q_history) >= 2 and abs(q_history[-1] - q_history[-2]) < float(tol):
            break

    labels = _renumber_labels(labels)
    return labels, {"num_passes": len(q_history), "q_history": q_history}


def aggregate_graph(W: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """
    Build super-graph where each community is a node.
    New edge weights are summed between communities.
    """
    W = np.asarray(W, dtype=np.float64)
    labels = _renumber_labels(np.asarray(labels, dtype=np.int64))
    n = W.shape[0]
    if n == 0:
        return np.zeros((0, 0), dtype=np.float64)

    n_new = int(labels.max()) + 1
    W_new = np.zeros((n_new, n_new), dtype=np.float64)

    # Accumulate matrix entries directly in matrix-sum convention.
    for i in range(n):
        ci = int(labels[i])
        row = W[i]
        for j, w in enumerate(row.tolist()):
            if w == 0.0:
                continue
            cj = int(labels[j])
            W_new[ci, cj] += float(w)

    W_new = 0.5 * (W_new + W_new.T)
    return W_new


def louvain_clustering(
    S: ArrayLike2D,
    gamma: float = 1.0,
    mode: str = "option_a",
    baseline: Optional[float] = None,
    top_k: Optional[int] = None,
    symmetrize_mode: str = "max",
    tol: float = 1e-10,
    max_iter: int = 10,
    max_levels: int = 20,
    seed: int = 0,
) -> Tuple[List[List[int]], float, Dict[str, Union[float, List[Dict[str, Union[int, float, List[float]]]]]]]:
    """
    Multi-level Louvain (local moving + coarsening) on preprocessed similarity graph.
    """
    W0, prep_info = preprocess(
        S=S,
        mode=mode,
        baseline=baseline,
        top_k=top_k,
        symmetrize_mode=symmetrize_mode,
        tol=1e-8,
    )

    n0 = W0.shape[0]
    if n0 == 0:
        return [], 0.0, {"baseline_used": prep_info["baseline_used"], "levels": []}

    rng = np.random.default_rng(int(seed))
    labels_orig = np.arange(n0, dtype=np.int64)  # original node -> current graph node id
    W_cur = W0

    best_q = -np.inf
    best_labels_orig = labels_orig.copy()
    level_history: List[Dict[str, Union[int, float, List[float]]]] = []
    prev_level_q: Optional[float] = None

    for level in range(int(max_levels)):
        labels_cur, info = louvain_level(
            W=W_cur,
            gamma=gamma,
            tol=tol,
            max_iter=max_iter,
            rng=rng,
        )
        labels_cur = _renumber_labels(labels_cur)

        labels_orig = labels_cur[labels_orig]
        q_orig = compute_modularity(W0, labels_orig, gamma=gamma)
        n_com = int(labels_cur.max()) + 1 if labels_cur.size > 0 else 0

        level_history.append(
            {
                "level": int(level),
                "num_communities": int(n_com),
                "Q": float(q_orig),
                "q_pass_history": info["q_history"],  # on current level graph
            }
        )

        if q_orig > best_q + float(tol):
            best_q = float(q_orig)
            best_labels_orig = labels_orig.copy()

        if prev_level_q is not None and (q_orig - prev_level_q) < float(tol):
            break
        prev_level_q = float(q_orig)

        if n_com == W_cur.shape[0]:
            break

        W_cur = aggregate_graph(W_cur, labels_cur)
        if W_cur.shape[0] <= 1:
            break

    best_labels_orig = _renumber_labels(best_labels_orig)
    clusters = _labels_to_clusters(best_labels_orig)
    final_q = compute_modularity(W0, best_labels_orig, gamma=gamma)

    return clusters, float(final_q), {"baseline_used": prep_info["baseline_used"], "levels": level_history}


def _demo() -> None:
    rng = np.random.default_rng(0)
    n = 36
    n_blocks = 3
    block_size = n // n_blocks

    # Build block-structured similarity for a readable demo.
    S = rng.normal(loc=0.05, scale=0.03, size=(n, n))
    S = 0.5 * (S + S.T)
    for b in range(n_blocks):
        lo = b * block_size
        hi = (b + 1) * block_size
        S[lo:hi, lo:hi] += 0.45
    np.fill_diagonal(S, 0.0)

    clusters, q_final, hist = louvain_clustering(
        S=S,
        gamma=1.0,
        mode="option_a",
        baseline=None,
        top_k=12,
        symmetrize_mode="max",
        tol=1e-10,
        max_iter=10,
        max_levels=20,
        seed=0,
    )

    print("Demo results")
    print("  num_nodes:", n)
    print("  num_clusters:", len(clusters))
    print("  cluster_sizes:", [len(c) for c in clusters])
    print("  final_Q:", q_final)
    print("  baseline_used:", hist["baseline_used"])
    print("  levels:", len(hist["levels"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Weighted Louvain modularity clustering demo.")
    parser.add_argument("--demo", action="store_true", help="Run built-in random demo.")
    args = parser.parse_args()
    _demo()
