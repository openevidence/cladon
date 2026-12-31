"""Reversible CTMC evolutionary models (LG/WAG/JTT/Q.pfam +F, 3Di, C20, empirical DNA/RNA GTR) & ML distances."""
from __future__ import annotations
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
_CTMC_CACHE: Optional[Dict[str, np.ndarray]] = None


def load_ctmc_tables() -> Dict[str, np.ndarray]:
    global _CTMC_CACHE
    if _CTMC_CACHE is None:
        path = os.path.join(DATA_DIR, "ctmc_tables.npz")
        data = np.load(path)
        _CTMC_CACHE = {k: np.ascontiguousarray(data[k]) for k in data.files}
    return _CTMC_CACHE



def _det_eigh(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic cyclic Jacobi symmetric eigensolver for small rate matrices (zero BLAS/LAPACK CPU-arch drift)."""
    n = A.shape[0]
    a = [[float(A[i, j]) for j in range(n)] for i in range(n)]
    v = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for _ in range(80):
        max_off = 0.0
        for p in range(n - 1):
            for q in range(p + 1, n):
                apq = a[p][q]
                if abs(apq) > max_off:
                    max_off = abs(apq)
                if abs(apq) <= 1e-15:
                    continue
                app, aqq = a[p][p], a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                t = (1.0 / (tau + (1.0 + tau * tau) ** 0.5)) if tau >= 0.0 else (-1.0 / (-tau + (1.0 + tau * tau) ** 0.5))
                c = 1.0 / ((1.0 + t * t) ** 0.5)
                s = t * c
                a[p][p] = app - t * apq
                a[q][q] = aqq + t * apq
                a[p][q] = a[q][p] = 0.0
                for r in range(n):
                    if r != p and r != q:
                        arp, arq = a[r][p], a[r][q]
                        a[r][p] = a[p][r] = c * arp - s * arq
                        a[r][q] = a[q][r] = s * arp + c * arq
                for r in range(n):
                    vrp, vrq = v[r][p], v[r][q]
                    v[r][p] = c * vrp - s * vrq
                    v[r][q] = s * vrp + c * vrq
        if max_off <= 1e-15:
            break
    ev = [a[i][i] for i in range(n)]
    order = sorted(range(n), key=lambda i: ev[i])
    ev_out = np.array([ev[i] for i in order], dtype=np.float64)
    V_out = np.empty((n, n), dtype=np.float64)
    for j, col in enumerate(order):
        best_r = max(range(n), key=lambda r: abs(v[r][col]))
        sgn = -1.0 if v[best_r][col] < 0.0 else 1.0
        for r in range(n):
            V_out[r, j] = sgn * v[r][col]
    return ev_out, V_out


def _det_mm(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Deterministic scalar small-matrix multiply (zero OpenBLAS SIMD drift on 4x4/20x20 matrices)."""
    m, k = A.shape
    n = B.shape[1]
    out = np.zeros((m, n), dtype=np.float64)
    for i in range(m):
        for j in range(n):
            s = 0.0
            for t in range(k):
                s += float(A[i, t]) * float(B[t, j])
            out[i, j] = s
    return out


def build_reversible_spectral(R: np.ndarray, pi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact unit-rate reversible Q = R * diag(pi) and symmetric eigensystem (pi, ev, U, Uinv)."""
    pi = np.asarray(pi, dtype=np.float64).copy()
    pi = np.maximum(pi, 1e-8)
    pi /= pi.sum()
    R = 0.5 * (R + R.T)
    Q = R * pi[None, :]
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    rate = -np.sum(pi * np.diag(Q))
    Q /= max(rate, 1e-12)
    sq = np.sqrt(pi)
    isq = 1.0 / sq
    S = (sq[:, None] * Q) * isq[None, :]
    S = 0.5 * (S + S.T)
    ev, V = _det_eigh(S)
    ev = np.minimum(ev, 0.0)
    ev[int(np.argmax(ev))] = 0.0
    U = isq[:, None] * V
    Uinv = V.T * sq[None, :]
    return (
        np.ascontiguousarray(pi, dtype=np.float64),
        np.ascontiguousarray(ev, dtype=np.float64),
        np.ascontiguousarray(U, dtype=np.float64),
        np.ascontiguousarray(Uinv, dtype=np.float64),
    )


def _alignment_counts(aln: np.ndarray, states: int, weights: Optional[np.ndarray]) -> np.ndarray:
    """State totals across rows, optionally weighted by exact integer column multiplicities."""
    counts = np.zeros(states, dtype=np.float64)
    for row in aln:
        counts += np.bincount(row, weights=weights, minlength=states)[:states]
    return counts


def get_protein_model_candidates(
    ctmc: Dict[str, np.ndarray],
    aln_u8: Optional[np.ndarray] = None,
    *,
    weights: Optional[np.ndarray] = None,
    state_counts: Optional[np.ndarray] = None,
) -> List[Tuple[str, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    Build the canonical BIC candidate set of reversible protein models:
      LG, LG+F, WAG, WAG+F, JTT, JTT+F, Q.pfam, Q.pfam+F
    Each tuple is (name, n_extra_params, pi, ev, U, Uinv).
    Empirical +F frequencies add 19 free parameters in BIC.
    """
    if state_counts is not None:
        counts = np.asarray(state_counts[:20], dtype=np.float64) + 0.5
    else:
        assert aln_u8 is not None
        counts = _alignment_counts(aln_u8, 20, weights) + 0.5
    pi_emp = counts / counts.sum()

    candidates = []
    for label, key in [("LG", "lg"), ("WAG", "wag"), ("JTT", "jtt"), ("Q.pfam", "qpfam")]:
        if f"pi_{key}" not in ctmc:
            continue
        candidates.append((
            label, 0,
            np.ascontiguousarray(ctmc[f"pi_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"ev_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"U_{key}"], dtype=np.float64),
            np.ascontiguousarray(ctmc[f"Uinv_{key}"], dtype=np.float64),
        ))
        pi_f, ev_f, U_f, Uinv_f = build_reversible_spectral(ctmc[f"R_{key}"], pi_emp)
        candidates.append((f"{label}+F", 19, pi_f, ev_f, U_f, Uinv_f))
    return candidates


def build_reversible_dna_gtr(
    aln_u8: Optional[np.ndarray] = None,
    flat_u8: Optional[np.ndarray] = None,
    rates6: Optional[np.ndarray] = None,
    *,
    weights: Optional[np.ndarray] = None,
    state_counts: Optional[np.ndarray] = None,
    rep_idx: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Build an exact unit-rate reversible 4x4 DNA/RNA GTR CTMC eigensystem (pi, ev, U, Uinv)
    directly from empirical base frequencies and (when aligned) empirical pair counts or explicit 6 GTR rates.
    """
    if aln_u8 is not None and aln_u8.size > 0:
        if state_counts is not None:
            counts = np.asarray(state_counts[:4], dtype=np.float64) + 1.0
        else:
            counts = _alignment_counts(aln_u8, 4, weights) + 1.0
        pi = counts / counts.sum()
        if rates6 is not None:
            r = np.asarray(rates6, dtype=np.float64)
            R = np.zeros((4, 4), dtype=np.float64)
            pairs = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
            for idx_p, (a, b) in enumerate(pairs):
                R[a, b] = R[b, a] = max(1e-3, float(r[idx_p]))
        else:
            N = aln_u8.shape[0]
            F = np.full((4, 4), 0.5, dtype=np.float64)
            step = max(1, N // 16)
            idx_list = list(range(0, N, step))
            sampled = [aln_u8[i, rep_idx] if rep_idx is not None else aln_u8[i] for i in idx_list]
            for a_i in range(len(sampled)):
                su = sampled[a_i]
                for b_i in range(a_i + 1, len(sampled)):
                    sv = sampled[b_i]
                    mask = (su < 4) & (sv < 4)
                    if not np.any(mask):
                        continue
                    idx = su[mask].astype(np.int32) * 4 + sv[mask].astype(np.int32)
                    w = None if weights is None else weights[mask]
                    c16 = np.bincount(idx, weights=w, minlength=16).reshape(4, 4)
                    F += c16 + c16.T
            F /= max(F.sum(), 1.0)
            p_marg = np.maximum(F.sum(axis=1), 1e-8)
            p_marg /= p_marg.sum()
            sq = np.sqrt(p_marg)
            isq = 1.0 / sq
            Ps = (isq[:, None] * F) * isq[None, :]
            Ps = 0.5 * (Ps + Ps.T)
            ev, V = _det_eigh(Ps)
            ev = np.clip(ev, 0.05, 1.0)
            log_ev = np.array([math.log(x) for x in ev])      # np.log rounds differently on processors with AVX-512
            logPs = _det_mm(V * log_ev[None, :], V.T)
            Q_raw = (isq[:, None] * logPs) * sq[None, :]
            R = Q_raw / np.maximum(p_marg[None, :], 1e-8)
            R = 0.5 * (R + R.T)
            np.fill_diagonal(R, 0.0)
            R = np.maximum(R, 1e-3)
            mean_off = R[np.triu_indices(4, 1)].mean()
            R /= max(mean_off, 1e-8)
            R = np.clip(R, 0.05, 25.0)
    else:
        if flat_u8 is not None and flat_u8.size > 0:
            valid = flat_u8[flat_u8 < 4]
            counts = np.bincount(valid, minlength=4).astype(np.float64) + 1.0
            pi = counts / counts.sum()
        else:
            pi = np.full(4, 0.25, dtype=np.float64)
        R = np.array([
            [0.0, 1.0, 2.5, 1.0],
            [1.0, 0.0, 1.0, 2.5],
            [2.5, 1.0, 0.0, 1.0],
            [1.0, 2.5, 1.0, 0.0],
        ], dtype=np.float64)

    return build_reversible_spectral(R, pi)


def compute_ml_distance_matrix(
    aln_u8: np.ndarray, S_dim: int, pi: np.ndarray, ev: np.ndarray, U: np.ndarray, Uinv: np.ndarray
) -> np.ndarray:
    """
    Vectorized pairwise ML evolutionary distance matrix D[N x N] under the reversible CTMC
    for BIONJ initialization.
    """
    N, M = aln_u8.shape
    t_grid = np.geomspace(1e-5, 4.5, 64)
    logP_grid = np.empty((len(t_grid), S_dim * S_dim), dtype=np.float64)
    for k, t in enumerate(t_grid):
        # Continuous-Gamma(alpha=1) marginal transition matrix prevents long-branch compression
        P = (U * (1.0 / (1.0 - t * ev))[None, :]) @ Uinv
        logP_grid[k] = np.log(np.maximum(P, 1e-15)).ravel()

    D = np.zeros((N, N), dtype=np.float64)
    valid_mask = (aln_u8 < S_dim)
    for i in range(N):
        ai = aln_u8[i]
        vi = valid_mask[i]
        for j in range(i + 1, N):
            mask = vi & valid_mask[j]
            n_v = int(mask.sum())
            if n_v == 0:
                D[i, j] = D[j, i] = -1.0  # mark zero-overlap for data-driven imputation
                continue
            a = ai[mask]
            b = aln_u8[j, mask]
            idx = a.astype(np.int32) * S_dim + b.astype(np.int32)
            cnt = np.bincount(idx, minlength=S_dim * S_dim).astype(np.float64)
            lls = logP_grid @ cnt
            best_k = int(np.argmax(lls))
            t_hat = t_grid[best_k]
            if 0 < best_k < len(t_grid) - 1:
                y0, y1, y2 = lls[best_k - 1], lls[best_k], lls[best_k + 1]
                denom = (y0 - 2.0 * y1 + y2)
                if denom < -1e-9:
                    delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                    lt = np.log(t_grid[best_k]) + delta * (np.log(t_grid[best_k + 1]) - np.log(t_grid[best_k]))
                    t_hat = float(np.exp(lt))
            D[i, j] = D[j, i] = max(1e-5, t_hat)
    missing = (D < 0.0)
    if np.any(missing):
        obs = D[(~missing) & (D > 0.0)]
        fill = float(np.max(obs)) if obs.size > 0 else 1.0
        D[missing] = fill
    return D


def fit_pair_distance(blocks: Sequence[Tuple[np.ndarray, Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]]) -> Tuple[float, float]:
    """Maximum-likelihood distance between two aligned sequences and its log likelihood. blocks: aligned state pairs as counts [S, S],
    with the reversible model (pi, ev, U, Uinv) that each follows; site rates are exponentially distributed (Gamma, shape 1)."""
    # Under a reversible model neither sequence comes first.
    blocks = [(0.5 * (cnt + cnt.T), model) for cnt, model in blocks if cnt.sum() > 0]
    shortest, longest = 1e-5, 4.5
    if not blocks:
        return shortest, 0.0

    def value(log_t: float) -> float:
        t, total = math.exp(log_t), 0.0
        for cnt, (pi, ev, U, Uinv) in blocks:
            P = np.maximum((U * (1.0 / (1.0 - t * ev))[None, :]) @ Uinv, 1e-15)
            total += float((cnt * np.log(pi[:, None] * P)).sum())
        return total

    grid = np.linspace(math.log(shortest), math.log(longest), 64)
    values = [value(x) for x in grid]
    k = int(np.argmax(values))
    lo, hi = float(grid[max(0, k - 1)]), float(grid[min(63, k + 1)])
    golden = 0.5 * (math.sqrt(5.0) - 1.0)
    a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
    fa, fb = value(a), value(b)
    while hi - lo > 1e-9:
        if fa >= fb:
            hi, b, fb = b, a, fa
            a = hi - golden * (hi - lo)
            fa = value(a)
        else:
            lo, a, fa = a, b, fb
            b = lo + golden * (hi - lo)
            fb = value(b)
    best, x = max((values[k], float(grid[k])), (fa, a), (fb, b))
    return math.exp(x), best
