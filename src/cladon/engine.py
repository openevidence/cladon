"""Unified CLADON v1.2.0 structure-aware MSA & phylogenetic tree engine (C++20/OpenMP + optional CUDA)."""
from __future__ import annotations
import ctypes
import functools
import hashlib
import math
import os
import threading
import platform
import time
import warnings
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

from .io import (
    AA_ALPHABET, DNA_ALPHABET, CanonicalDataset,
    canonicalize_sequences, detect_alphabet, detect_coding_orf,
    encode_aligned_matrix_uint8, encode_flat_uint8, encode_struct_3di_flat,
    parse_fasta, write_fasta,
)
from .evo import (
    DATA_DIR, build_reversible_dna_gtr, compute_ml_distance_matrix,
    get_protein_model_candidates, load_ctmc_tables,
)

_LIB = None


def _load_native():
    global _LIB
    if _LIB is not None:
        return _LIB
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    so_path = os.path.join(os.path.dirname(__file__), "_native", f"libcladon_native{ext}")
    if not os.path.exists(so_path):
        raise RuntimeError(f"CLADON native library not found at {so_path}. Run `cladon build-native`.")
    lib = ctypes.CDLL(so_path)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.cladon_load_encoder.argtypes = [ctypes.c_char_p]
    lib.cladon_load_encoder.restype = ctypes.c_int

    lib.cladon_encode_batch.argtypes = [ctypes.c_int, c_i64_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p]
    lib.cladon_encode_batch.restype = ctypes.c_int

    lib.cladon_score_forward_block_null.argtypes = [
        ctypes.c_int, c_i32_p, c_i32_p, c_i64_p, c_u8_p,
        c_f32_p, c_f32_p, c_u16_p, c_f32_p, ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int,
        c_f32_p, c_f32_p, c_f32_p,
    ]
    lib.cladon_score_forward_block_null.restype = ctypes.c_int

    lib.cladon_run_msa.argtypes = [
        ctypes.c_int, c_i64_p, c_u8_p,
        c_f32_p, c_f32_p, c_u16_p, c_f32_p,
        c_f32_p, ctypes.c_int,
        ctypes.c_int, c_i32_p, c_i32_p,
        ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, ctypes.c_int,
    ]
    lib.cladon_run_msa.restype = ctypes.c_int


    lib.cladon_kernel_plan7_project.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float,
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.cladon_kernel_plan7_project.restype = ctypes.c_int

    lib.cladon_bka_pack_all_buckets.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
    ]
    lib.cladon_bka_pack_all_buckets.restype = ctypes.c_int

    lib.cladon_msa_get_dims.argtypes = [c_i32_p, c_i32_p, c_f32_p]
    lib.cladon_msa_get_dims.restype = ctypes.c_int

    lib.cladon_msa_copy_result.argtypes = [c_i32_p, c_f32_p]
    lib.cladon_msa_copy_result.restype = ctypes.c_int


    lib.cladon_infer_tree.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_f64_p, c_i32_p, c_f64_p,
        ctypes.c_int, c_i32_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double,
    ]
    lib.cladon_infer_tree.restype = ctypes.c_int

    lib.cladon_phylo_get_newick.argtypes = [c_f64_p, c_i32_p]
    lib.cladon_phylo_get_newick.restype = ctypes.c_char_p

    _LIB = lib
    return lib


def _load_cuda_tree():
    """The optional local build exposes exactly the CPU tree ABI."""
    from .build_native import tree_library

    path = tree_library()
    return _cuda_symbols(path) if path.is_file() else None


@functools.lru_cache(maxsize=1)
def _cuda_symbols(path):
    lib = ctypes.CDLL(str(path))
    cpu = _load_native()
    for symbol in ("cladon_infer_tree", "cladon_phylo_get_newick"):
        fn, reference = getattr(lib, symbol), getattr(cpu, symbol)
        fn.argtypes = reference.argtypes
        fn.restype = reference.restype
    return lib


_FALLBACK_LOADED = False
_FALLBACK_LOCK = threading.Lock()


def _ensure_fallback_encoder(lib: ctypes.CDLL) -> None:
    global _FALLBACK_LOADED
    if _FALLBACK_LOADED:
        return
    with _FALLBACK_LOCK:
        if _FALLBACK_LOADED:
            return
        cldn_path = os.path.join(DATA_DIR, "cladon_hybrid.cldn").encode("utf-8")
        if lib.cladon_load_encoder(cldn_path) != 0:
            raise RuntimeError(f"Failed to load CLADON fallback encoder weights from {cldn_path}")
        _FALLBACK_LOADED = True


def _insert_low_occ(b_lens: np.ndarray, occ_mask: np.ndarray, tot_b: int, match_occ_min: float) -> np.ndarray:
    w_num = b_lens.astype(np.int64) @ occ_mask.astype(np.int64)
    if match_occ_min == 0.5:
        return (2 * w_num) < int(tot_b)
    return w_num.astype(np.float64) < (float(match_occ_min) * float(tot_b))



def _effective_length_backbone_ids(sk_n: np.ndarray, lens: np.ndarray, k_cap: int) -> np.ndarray:
    """Select up to k_cap diverse, homologous full-length backbone landmarks.

    Maximizes novelty times coherence-blended effective homologous length:
        c_soft(u) = (1 - min(||mu||, 1)) + min(||mu||, 1) * max(cos(z_u, mu_hat), 0)
        score(u)  = (1 - max_{s in S} cos(z_u, z_s)) * L_u * c_soft(u)^3.
    Removes the hard 0.65 * median_len length cutoff while preserving canonical-order determinism.
    """
    n = int(len(sk_n))
    k_cap = min(int(k_cap), n)
    if k_cap >= n:
        return np.arange(n, dtype=np.int32)
    sk64 = np.asarray(sk_n, dtype=np.float64)
    l_f = np.maximum(lens.astype(np.float64), 1.0)
    mu = np.einsum("ij->j", sk64) / float(n)
    mu_n = float(np.sqrt(np.dot(mu, mu)))
    cent = mu / max(mu_n, 1e-12)
    c_pos = np.maximum(np.einsum("ij,j->i", sk64, cent), 0.0)
    # Blend centroid homology by ||mu|| so structureless inputs (||mu|| ~ 0) stay neutral,
    # and cube c_soft so pure full-length members outrank foreign-domain carriers while penalizing fragments linearly.
    coh = min(mu_n, 1.0)
    c_soft = (1.0 - coh) + coh * c_pos
    l_eff = l_f * (c_soft * c_soft * c_soft)
    if float(l_eff.max()) <= 0.0:
        l_eff = l_f
    first = int(np.argmax(l_eff))
    chosen = [first]
    max_sim = np.einsum("ij,j->i", sk64, sk64[first])
    used = np.zeros(n, dtype=bool)
    used[first] = True
    for _ in range(1, k_cap):
        sc = np.maximum(1.0 - max_sim, 0.0) * l_eff
        sc[used] = -1.0
        nxt = int(np.argmax(sc))
        chosen.append(nxt)
        used[nxt] = True
        np.maximum(max_sim, np.einsum("ij,j->i", sk64, sk64[nxt]), out=max_sim)
    return np.ascontiguousarray(sorted(chosen), dtype=np.int32)


def _leading_pc_proj(x: np.ndarray) -> np.ndarray:
    """Deterministic leading-PC projection via power iteration with canonical sign."""
    m = len(x)
    xc = x - x.mean(axis=0, keepdims=True)
    # Deterministic initialization from the row farthest from centroid (tie broken by canonical index)
    r2 = np.einsum("ij,ij->i", xc, xc)
    i0 = int(np.argmax(r2))
    if r2[i0] <= 1e-14:
        return np.arange(m, dtype=np.float64)
    v = xc[i0].astype(np.float64, copy=True)
    v /= max(float(np.linalg.norm(v)), 1e-12)
    for _ in range(10):
        u = np.einsum("ij,j->i", xc, v)
        vn = np.einsum("ij,i->j", xc, u)
        nrm = float(np.sqrt(np.dot(vn, vn)))
        if nrm <= 1e-12:
            break
        v = vn / nrm
    proj = np.einsum("ij,j->i", xc, v)
    skew3 = float(np.sum(proj * proj * proj))
    if abs(skew3) > 1e-12:
        if skew3 < 0.0:
            proj = -proj
    else:
        idx_s = sorted(range(int(proj.size)), key=lambda i: (-round(abs(float(proj[i])), 12), -float(proj[i])))
        k = 0
        while k < len(idx_s):
            pk = float(proj[idx_s[k]])
            if k + 1 < len(idx_s):
                pn = float(proj[idx_s[k + 1]])
                if abs(abs(pk) - abs(pn)) <= 1e-12 and pk * pn < 0.0:
                    k += 2
                    continue
            if abs(pk) > 1e-12:
                if pk < 0.0:
                    proj = -proj
                break
            k += 1
    return proj


def _partition_bisect_clades(sk_n: np.ndarray, g_max: int) -> Tuple[List[np.ndarray], np.ndarray]:
    """O(N log G) deterministic divisive Ward / 2-means clade partition (exact canonical-order invariant)."""
    n = int(len(sk_n))
    g_max = max(1, min(int(g_max), n))
    if g_max <= 1 or n <= 2:
        return [np.arange(n, dtype=np.int32)], np.zeros(n, dtype=np.int32)

    def _sse(arr: np.ndarray) -> float:
        if len(arr) <= 1:
            return 0.0
        x = sk_n[arr].astype(np.float64)
        xc = x - x.mean(axis=0, keepdims=True)
        return float(np.einsum("ij,ij->", xc, xc))

    clusters: List[Tuple[float, np.ndarray]] = [(_sse(np.arange(n, dtype=np.int32)), np.arange(n, dtype=np.int32))]
    while len(clusters) < g_max:
        bi = max(
            range(len(clusters)),
            key=lambda i: (clusters[i][0], len(clusters[i][1]), -int(clusters[i][1][0])) if len(clusters[i][1]) > 1 else (-1.0, 0, 0),
        )
        if len(clusters[bi][1]) <= 1:
            break
        _, g = clusters.pop(bi)
        x = sk_n[g].astype(np.float64)
        proj = _leading_pc_proj(x)
        side = proj >= 0.0
        if side.all() or (~side).all():
            med = float(np.median(proj))
            side = proj > med
            if side.all() or (~side).all():
                side = np.arange(len(g)) >= (len(g) // 2)
        for _ in range(3):
            m0 = x[~side].mean(axis=0)
            m1 = x[side].mean(axis=0)
            d0 = np.einsum("ij,ij->i", x - m0, x - m0)
            d1 = np.einsum("ij,ij->i", x - m1, x - m1)
            ns = d1 < d0
            if ns.all() or (~ns).all() or np.array_equal(ns, side):
                break
            side = ns
        g_l = np.sort(g[~side])
        g_r = np.sort(g[side])
        clusters.append((_sse(g_l), g_l))
        clusters.append((_sse(g_r), g_r))
    groups = sorted([c[1] for c in clusters], key=lambda arr: int(arr[0]))
    seq_group = np.empty(n, dtype=np.int32)
    for gi, g in enumerate(groups):
        seq_group[g] = gi
    return groups, seq_group


def _unit_std_kernel_weights(sk_n: np.ndarray, groups: List[np.ndarray], core_ids: np.ndarray) -> np.ndarray:
    """Smooth empirical-Bayes shrunk subfamily kernel weights over core landmarks:
    w_{g,k} ~ exp((cos(c_g, s_k) - max) * sd / (sd^2 + 1 / D_sk))."""
    g_cnt = len(groups)
    k_cnt = len(core_ids)
    sk64 = np.asarray(sk_n, dtype=np.float64)
    core_sk = sk64[core_ids]
    cents = np.empty((g_cnt, sk64.shape[1]), dtype=np.float64)
    for gi, g in enumerate(groups):
        c = np.einsum("ij->j", sk64[g]) / float(len(g))
        cents[gi] = c / max(float(np.sqrt(np.dot(c, c))), 1e-12)
    sim = np.einsum("ik,jk->ij", cents, core_sk)
    out = np.empty((g_cnt, k_cnt), dtype=np.float32)
    # Unit-sphere variance scale sigma0^2 = 1 / D_sk: smooth shrinkage dampening low-spread
    # noise and single-clade rows while preserving sharp subfamily specialization on multi-clade families.
    sigma0_sq = 1.0 / float(max(1, sk64.shape[1]))
    for gi in range(g_cnt):
        row = sim[gi]
        sd = float(np.std(row))
        if sd > 1e-6:
            z = (row - float(row.max())) * (sd / (sd * sd + sigma0_sq))
            w = np.exp(np.clip(z, -40.0, 0.0))
        else:
            w = np.ones(k_cnt, dtype=np.float64)
        sw = float(w.sum())
        out[gi] = (w / max(sw, 1e-12)).astype(np.float32)
    return np.ascontiguousarray(out, dtype=np.float32)


def _insert_unsupported(
    b_lens: np.ndarray, occ_mask: np.ndarray, tot_b: int, match_occ_min: float, sg_v: np.ndarray, a_dim: int
) -> np.ndarray:
    occ_cnt = np.sum(occ_mask, axis=0)
    low_occ = _insert_low_occ(b_lens, occ_mask, tot_b, match_occ_min)
    return (occ_cnt < 2) | low_occ | (sg_v < (1.0 / float(a_dim)))


def _p_f32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous float32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _p_f64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    if arr.dtype != np.float64 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous float64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _p_i32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    if arr.dtype != np.int32 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous int32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _p_i64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int64)()
    if arr.dtype != np.int64 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous int64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _p_u8(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    if arr.dtype != np.uint8 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous uint8 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _p_u16(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint16)()
    if arr.dtype != np.uint16 or not arr.flags["C_CONTIGUOUS"]:
        raise TypeError("Expected C-contiguous uint16 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


# Exact Student-t upper-tail survival probability P(T_df >= t_val) via regularized incomplete beta
def _betacf(a: float, b: float, x: float) -> float:
    qab = a + b; qap = a + 1.0; qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < 1e-30: d = 1e-30
    d = 1.0 / d
    h = d
    for m in range(1, 200):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < 1e-30: d = 1e-30
        c = 1.0 + aa / c
        if abs(c) < 1e-30: c = 1e-30
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-12:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0: return 0.0
    if x >= 1.0: return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


_HOMOLOGY_BLOCKS = 5
_HOMOLOGY_MAX_PAIRS = 32


def _is_homology_testable(offsets: np.ndarray, aa_flat: np.ndarray, u: int, A_dim: int) -> bool:
    """Return True iff sequence u has >= 5 canonical residues and is not a homopolymer."""
    st, en = int(offsets[u]), int(offsets[u + 1])
    if en - st < _HOMOLOGY_BLOCKS:
        return False
    seg = aa_flat[st:en]
    valid = seg[seg < A_dim]
    if valid.size < _HOMOLOGY_BLOCKS:
        return False
    return bool(np.any(valid != valid[0]))


def _student_t_sf(t_val: float, df: float) -> float:
    if df <= 0.0:
        return 1.0
    if t_val <= 0.0:
        return 1.0 - 0.5 * _reg_inc_beta(0.5 * df, 0.5, df / (df + t_val * t_val))
    x = df / (df + t_val * t_val)
    return 0.5 * _reg_inc_beta(0.5 * df, 0.5, x)


def _build_multiscale_sketches(
    N: int, offsets: np.ndarray, aa_flat: np.ndarray,
    q3di: Optional[np.ndarray], z_emb: Optional[np.ndarray], alphabet: str
) -> np.ndarray:
    """
    Full-channel L2-normalized sequence sketches:
      - DNA/RNA: centered 3-mer (64-dim) composition vector.
      - Protein: unit-normalized AA composition (20) + unit-normalized 3Di mean (20) +
        unit-normalized full mean-pooled pLM embedding (D_emb), concatenated with equal unit weight!
    """
    is_nuc = alphabet in ("dna", "rna")
    A_dim = 4 if is_nuc else 20
    if is_nuc:
        dim = 64
        sk = np.zeros((N, dim), dtype=np.float32)
        for u in range(N):
            st, en = int(offsets[u]), int(offsets[u + 1])
            if en - st < 3:
                continue
            a = aa_flat[st:en]
            valid = (a[:-2] < 4) & (a[1:-1] < 4) & (a[2:] < 4)
            if np.any(valid):
                k3 = a[:-2][valid].astype(np.int32) * 16 + a[1:-1][valid].astype(np.int32) * 4 + a[2:][valid].astype(np.int32)
                c3 = np.bincount(k3, minlength=64).astype(np.float32)
                c3 = c3 / max(1.0, c3.sum()) - (1.0 / 64.0)
                nrm = float(np.linalg.norm(c3))
                if nrm > 1e-8:
                    sk[u] = c3 / nrm
        return sk

    d_emb = int(z_emb.shape[1]) if z_emb is not None else 0
    has_struct = (q3di is not None and z_emb is not None)
    # Compact full-embedding sketch: AA(20) + 3Di(20) + full mean-pooled pLM(d_emb)
    dim = A_dim + (20 + d_emb if has_struct else 0)
    sk = np.zeros((N, dim), dtype=np.float32)
    for u in range(N):
        st, en = int(offsets[u]), int(offsets[u + 1])
        if en <= st:
            continue
        a_all = aa_flat[st:en]
        c_all = np.bincount(a_all[a_all < A_dim], minlength=A_dim).astype(np.float32)
        c_nrm = float(np.linalg.norm(c_all))
        if c_nrm > 1e-8:
            sk[u, 0:A_dim] = c_all / c_nrm
        if has_struct:
            q_mean = q3di[st:en].mean(axis=0)
            qn = float(np.linalg.norm(q_mean))
            if qn > 1e-8:
                sk[u, A_dim : A_dim + 20] = q_mean / qn
            z_mean = z_emb[st:en].astype(np.float32, copy=False).mean(axis=0)
            zn = float(np.linalg.norm(z_mean))
            if zn > 1e-8:
                sk[u, A_dim + 20 : A_dim + 20 + d_emb] = z_mean / zn
        nrm = float(np.linalg.norm(sk[u]))
        if nrm > 1e-8:
            sk[u] /= nrm
    return sk


def _build_canonical_spanner_with_hubs(sketches: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str, np.ndarray]:
    """
    Deterministic canonical sparse homology spanner for progressive MSA (N <= 256; N > 256 uses Plan-7):
      - `complete` (N <= 36): exact complete graph K_N.
      - `sparse_exact` (N > 36): k-NN U Prim MST U farthest-point hubs.
    """
    N = sketches.shape[0]
    if N <= 1:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.int32), "trivial", np.zeros(0, dtype=np.int32)
    k = min(N - 1, max(2, int(math.ceil(2.0 * math.log2(max(2, N))))))
    n_hubs = min(N, int(math.ceil(math.sqrt(N))))

    if N <= 36 or 2 * k >= N - 1:
        u_idx, v_idx = np.triu_indices(N, k=1)
        return np.ascontiguousarray(u_idx, dtype=np.int32), np.ascontiguousarray(v_idx, dtype=np.int32), "complete", np.zeros(0, dtype=np.int32)

    edges_set: set = set()
    top_hubs: List[int] = []
    mode = "sparse_exact"
    sk64_s = np.asarray(sketches, dtype=np.float64)
    sim = np.einsum("ik,jk->ij", sk64_s, sk64_s).astype(np.float32)
    np.fill_diagonal(sim, -2.0)
    top_k = np.argpartition(-sim, kth=min(k, N - 2), axis=1)[:, :k]
    for u in range(N):
        for v in top_k[u]:
            a, b = (u, int(v)) if u < v else (int(v), u)
            if a != b:
                edges_set.add((a, b))
    in_mst = np.zeros(N, dtype=bool)
    best_sim = np.full(N, -2.0, dtype=np.float32)
    best_par = np.zeros(N, dtype=np.int32)
    in_mst[0] = True
    best_sim[:] = sim[0]
    for _ in range(N - 1):
        best_sim[in_mst] = -3.0
        nxt = int(np.argmax(best_sim))
        par = int(best_par[nxt])
        edges_set.add((par, nxt) if par < nxt else (nxt, par))
        in_mst[nxt] = True
        upd = (~in_mst) & (sim[nxt] > best_sim)
        best_sim[upd] = sim[nxt, upd]
        best_par[upd] = nxt
    hubs = [0]
    max_sim_to_hub = sim[0].copy()
    for _ in range(1, n_hubs):
        max_sim_to_hub[hubs] = 2.0
        h = int(np.argmin(max_sim_to_hub))
        hubs.append(h)
        max_sim_to_hub = np.maximum(max_sim_to_hub, sim[h])
    hubs_arr = np.array(hubs, dtype=np.int32)
    for i in range(len(hubs)):
        for j in range(i + 1, len(hubs)):
            a, b = (hubs[i], hubs[j]) if hubs[i] < hubs[j] else (hubs[j], hubs[i])
            edges_set.add((a, b))
    kh = min(len(hubs), max(2, int(math.ceil(math.log2(N)))))
    sim_h = sim[:, hubs_arr]
    top_h = np.argpartition(-sim_h, kth=min(kh - 1, len(hubs) - 1), axis=1)[:, :kh]
    for u in range(N):
        for hi in top_h[u]:
            v = int(hubs_arr[hi])
            if u != v:
                edges_set.add((u, v) if u < v else (v, u))

    elist = sorted(edges_set)
    eu = np.ascontiguousarray([e[0] for e in elist], dtype=np.int32)
    ev = np.ascontiguousarray([e[1] for e in elist], dtype=np.int32)
    hubs_out = np.ascontiguousarray(sorted(set(top_hubs)), dtype=np.int32)
    return eu, ev, mode, hubs_out


@dataclass
class MSAResult:
    names: List[str]
    aligned_seqs: List[str]
    alphabet: str
    col_reliability: np.ndarray
    homologous: Optional[bool]
    homology_z: float
    homology_p: float
    stats: Dict[str, object] = field(default_factory=dict)

    def to_fasta(self, path: str | os.PathLike[str]) -> None:
        write_fasta(path, list(zip(self.names, self.aligned_seqs)))


@dataclass
class PhyloResult:
    newick: str
    loglik: float
    c_hac: float  # Retained at 1.0 for backwards compatibility (v1.4.0 uses nonparametric RELL support)
    gamma_alpha: float
    homologous: Optional[bool]
    stats: Dict[str, object] = field(default_factory=dict)


_CODON_TABLE = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "TAT":"Y","TAC":"Y","TAA":"X","TAG":"X","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E",
    "TGT":"C","TGC":"C","TGA":"X","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}


def _translate_codon_seq(dna: str, frame: int = 0) -> Tuple[str, List[str], str, str]:
    s = dna.replace("-", "").replace(".", "").upper()
    lead = s[:frame]
    body = s[frame:]
    n_cod = len(body) // 3
    codons = [body[3*i:3*i+3] for i in range(n_cod)]
    tail = body[3 * n_cod:]
    prot = "".join(_CODON_TABLE.get(c.replace("U", "T"), "X") for c in codons)
    return prot, codons, lead, tail



_DNA_RC_TRANS = str.maketrans("ACGTUacgtuMRWSYKVHDBmrwsykvhdb", "TGCAAtgcaaKYWSRMBDHVkywsrmbdhv")


def _revcomp_dna(seq: str) -> str:
    return seq.translate(_DNA_RC_TRANS)[::-1]


def _should_canonicalize_rc(seqs: Sequence[str]) -> bool:
    """Return True iff the multiset of reverse-complemented sequences strictly precedes the forward multiset."""
    fwd = sorted(s.upper().replace("U", "T") for s in seqs)
    rc = sorted(_revcomp_dna(s.upper().replace("U", "T")) for s in seqs)
    return rc < fwd




def _should_canonicalize_rc_aligned(
    seqs: Sequence[str], names: Optional[Sequence[str]] = None, *, distinguish_ambiguous: bool = True
) -> bool:
    """Simultaneously row-order AND column-order invariant strand canonicalizer for aligned DNA.
    Compares sorted per-column (nA, nC, nG, nT) count multisets against their exact RC swap (nT, nG, nC, nA),
    tie-breaking by sorted per-taxon composition multisets and finally by the exact sorted multiset of
    taxon-labelled aligned columns (0 overhead unless both composition multisets tie)."""
    if not seqs:
        return False
    aln = encode_aligned_matrix_uint8(list(seqs), "dna", distinguish_ambiguous=distinguish_ambiguous)
    cA = np.sum(aln == 0, axis=0)
    cC = np.sum(aln == 1, axis=0)
    cG = np.sum(aln == 2, axis=0)
    cT = np.sum(aln == 3, axis=0)
    fwd_cols = sorted(zip(cA.tolist(), cC.tolist(), cG.tolist(), cT.tolist()))
    rc_cols = sorted(zip(cT.tolist(), cG.tolist(), cC.tolist(), cA.tolist()))
    if rc_cols != fwd_cols:
        return rc_cols < fwd_cols
    rA = np.sum(aln == 0, axis=1)
    rC = np.sum(aln == 1, axis=1)
    rG = np.sum(aln == 2, axis=1)
    rT = np.sum(aln == 3, axis=1)
    fwd_rows = sorted(zip(rA.tolist(), rC.tolist(), rG.tolist(), rT.tolist()))
    rc_rows = sorted(zip(rT.tolist(), rG.tolist(), rC.tolist(), rA.tolist()))
    if rc_rows != fwd_rows:
        return rc_rows < fwd_rows
    # Exact final tie-breaker: sorted multiset of taxon-ordered columns (A<->T, C<->G)
    if names is not None and len(names) == len(seqs):
        row_ord = sorted(range(len(seqs)), key=lambda i: names[i])
        mat = aln[row_ord, :]
    else:
        mat = aln
    rc_lut = np.array([3, 2, 1, 0, 4, 5], dtype=np.uint8)
    rc_mat = rc_lut[np.minimum(mat, 5)]
    fwd_exact = sorted(mat[:, j].tobytes() for j in range(mat.shape[1]))
    rc_exact = sorted(rc_mat[:, j].tobytes() for j in range(rc_mat.shape[1]))
    return rc_exact < fwd_exact


class Cladon:
    """
    CLADON: Structure-Aware Multiple Sequence Alignment & Phylogenetic Tree Inference Engine
    with no dataset-specific tuning.
    """
    _W_SEQ = 1.0
    _W_3DI = 1.0
    _W_PSSM = 1.0
    _RHO_3DI = 1.0
    _CONSISTENCY_ROUNDS = 2
    _REFINE_ROUNDS = 2
    _NULL_ALPHA = 0.01

    def __init__(self, device: str = "auto"):
        self.lib = _load_native()
        self.ctmc = load_ctmc_tables()
        self.device = device
        self._warned_fallback = False

    def _encode_proteins(
        self, offsets: np.ndarray, aa_flat: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, str, Optional[str]]:
        """
        Encode proteins returning (q3, zp_f32, zp_f16_u16view, qp, encoder_name, mmap_path_to_cleanup).
        For large corpora (tot > 500k residues), zp is returned as a memory-mapped float16 uint16 view (zp_f16)
        to avoid holding a full float32 480-dim embedding array in RAM!
        """
        if self.device != "cpp_lite":
            from .encoder import encode_proteins_esm35

            res = encode_proteins_esm35(offsets, aa_flat, device=self.device)
            if res is not None:
                q3, h, qp, mmap_path = res
                q3_c = np.ascontiguousarray(q3, dtype=np.float32)
                qp_c = np.ascontiguousarray(qp, dtype=np.float32)
                if h.dtype == np.float16:
                    # Keep memory-mapped FP16 view directly (zero RAM copy!)
                    h_u16 = h.view(np.uint16)
                    return q3_c, None, h_u16, qp_c, "cladon_esm35", mmap_path
                return q3_c, np.ascontiguousarray(h, dtype=np.float32), None, qp_c, "cladon_esm35", None
            if not self._warned_fallback:
                warnings.warn(
                    "CLADON-ESM35 encoder unavailable (install PyTorch or provide cladon_esm35.pt); "
                    "falling back to lightweight pure-C++ CladonHybrid encoder with lower remote-homology accuracy.",
                    UserWarning,
                    stacklevel=2,
                )
                self._warned_fallback = True

        N = len(offsets) - 1
        tot = int(offsets[-1])
        q3 = np.empty((tot, 20), dtype=np.float32)
        zp = np.empty((tot, 32), dtype=np.float32)
        qp = np.empty((tot, 20), dtype=np.float32)
        _ensure_fallback_encoder(self.lib)
        rc = self.lib.cladon_encode_batch(
            N, _p_i64(offsets), _p_u8(aa_flat), _p_f32(q3), _p_f32(zp), _p_f32(qp)
        )
        if rc != 0:
            raise RuntimeError("Native C++ fallback encoder failed")
        return q3, zp, None, qp, "cladon_hybrid_cpp", None

    def _run_forward_homology_test(
        self,
        ds: CanonicalDataset,
        nonempty_unique: List[int],
        eu: np.ndarray,
        ev: np.ndarray,
        offsets: np.ndarray,
        aa_flat: np.ndarray,
        q3: Optional[np.ndarray],
        zp_f32: Optional[np.ndarray],
        zp_f16: Optional[np.ndarray],
        qp: Optional[np.ndarray],
        is_prot: bool,
        A_dim: int,
        D_emb: int,
        pi_seq, ev_seq, U_seq, Uinv_seq,
        pi_3di, ev_3di, U_3di, Uinv_3di,
        em_d1: float, em_e1: float, em_d2: float, em_e2: float,
    ) -> Tuple[bool, float, float, float, float]:
        """
        Orientation-Preserving Forward Column-Block Permutation Homology Test (Zero Re-Encoding):
          - Pairs consecutive sequences in canonical SHA-256 order (strictly uniform random disjoint pairs
            at every N, eliminating k-NN spanner selection bias past N = 36).
          - Reuses already-encoded forward residue features (preserving N->C chirality so unrelated natural
            proteins and reversed proteins are treated symmetrically with zero extra encoder passes).
          - Scores strictly on residue-level channels (sequence, 3Di, PSSM; omitting the contextual embedding
            channel whose local window correlations break exchangeability across block boundaries), trims pLM
            terminal residues, removes smooth 2D degree-3 Legendre positional trends on protein score matrices,
            and evaluates gap-aware Pair-HMM logZ over forward B = 5 column-block permutations.
          - For N_unique >= 8 (k >= 4 disjoint pairs): exact 1-sample paired Student-t test on
            d_k = logZ(u_k, v_k) - mean_4_derangements logZ(u_k, pi(v_k)) (df = k - 1).
          - For N_unique < 8 (k = 1..3 pairs or identical duplicates): exact sequential Phipson-Smyth
            permutation test over all 119 non-identity B = 5 permutations (p_min = 1/120 < 0.01).
        """
        w0 = self._W_SEQ
        w1 = self._W_3DI if is_prot else 0.0
        w2 = 0.0  # Omit contextual embedding channel in null test (breaks block-permutation exchangeability)
        w3 = self._W_PSSM if is_prot else 0.0

        # Exclude sequences that cannot be tested under the B=5 block-permutation null (<5 valid residues
        # or homopolymers, matching is_untestable in cladon_native.cpp) BEFORE disjoint pairing. Stop once
        # enough sequences for _HOMOLOGY_MAX_PAIRS are collected so large homogeneous inputs stop after 64
        # testable sequences instead of scanning all N. Returning (False, 0.0, 1.0, 0.0, 0.0) preserves the
        # existing MSAResult contract used for empty/gap-only/homopolymer inputs.
        max_testable = 2 * _HOMOLOGY_MAX_PAIRS
        testable: List[int] = []
        for u in nonempty_unique:
            if _is_homology_testable(offsets, aa_flat, u, A_dim):
                testable.append(u)
                if len(testable) >= max_testable:
                    break
        if not testable:
            return False, 0.0, 1.0, 0.0, 0.0
        if len(testable) == 1:
            if len(ds.unique_to_origs[testable[0]]) < 2:
                return False, 0.0, 1.0, 0.0, 0.0
            k_pairs = 0
        else:
            k_pairs = min(_HOMOLOGY_MAX_PAIRS, len(testable) // 2)

        if k_pairs >= 4:
            u_arr = np.ascontiguousarray([testable[2 * i] for i in range(k_pairs)], dtype=np.int32)
            v_arr = np.ascontiguousarray([testable[2 * i + 1] for i in range(k_pairs)], dtype=np.int32)
            r_sc = np.zeros(k_pairs, dtype=np.float32)
            n_sc = np.zeros(k_pairs, dtype=np.float32)
            self.lib.cladon_score_forward_block_null(
                k_pairs, _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
                _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp), A_dim,
                _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                D_emb, self._RHO_3DI, w0, w1, w2, w3,
                em_d1, em_e1, em_d2, em_e2, 1,
                _p_f32(r_sc), _p_f32(n_sc), None,
            )
            r64 = r_sc.astype(np.float64)
            n64 = n_sc.astype(np.float64)
            fin = np.isfinite(r64) & np.isfinite(n64)
            if int(np.sum(fin)) < 2:
                return False, 0.0, 1.0, 0.0, 0.0
            diffs = r64[fin] - n64[fin]
            n_fin = len(diffs)
            mean_d = float(np.mean(diffs))
            sd_d = float(np.std(diffs, ddof=1))
            se = sd_d / math.sqrt(n_fin)
            if not math.isfinite(se) or se < 1e-6:
                t_val = 0.0 if (not math.isfinite(mean_d) or abs(mean_d) < 1e-4) else (100.0 if mean_d > 0.0 else -100.0)
            else:
                t_val = mean_d / se
            p_val = float(_student_t_sf(t_val, float(n_fin - 1)))
            if not math.isfinite(p_val):
                p_val = 1.0
            n_mu = float(np.mean(n64[fin]))
            n_sd = float(np.std(n64[fin], ddof=1)) if n_fin >= 2 else 0.0
            return (p_val < self._NULL_ALPHA), float(t_val), float(p_val), (n_mu if math.isfinite(n_mu) else 0.0), (n_sd if math.isfinite(n_sd) else 0.0)

        if k_pairs >= 1:
            u_list = [testable[2 * i] for i in range(k_pairs)]
            v_list = [testable[2 * i + 1] for i in range(k_pairs)]
        else:
            u_list = [testable[0]]
            v_list = [testable[0]]

        u_arr = np.ascontiguousarray(u_list, dtype=np.int32)
        v_arr = np.ascontiguousarray(v_list, dtype=np.int32)
        r_sc = np.zeros(len(u_list), dtype=np.float32)
        stats4 = np.zeros(4, dtype=np.float32)
        self.lib.cladon_score_forward_block_null(
            len(u_list), _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
            _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp), A_dim,
            _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
            _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
            D_emb, self._RHO_3DI, w0, w1, w2, w3,
            em_d1, em_e1, em_d2, em_e2, 0,
            _p_f32(r_sc), None, _p_f32(stats4),
        )
        p_val = float(stats4[0]) if math.isfinite(float(stats4[0])) else 1.0
        z_val = float(stats4[1]) if math.isfinite(float(stats4[1])) else 0.0
        n_mu  = float(stats4[2]) if math.isfinite(float(stats4[2])) else 0.0
        n_sd  = float(stats4[3]) if math.isfinite(float(stats4[3])) else 0.0
        return (p_val < self._NULL_ALPHA), z_val, p_val, n_mu, n_sd

    def _align_codon_mode(
        self,
        records: Sequence[Tuple[str, str]],
        frame: int,
        run_null_calibration: bool,
        auto_detected: bool,
        orf_p: Optional[float] = None,
    ) -> MSAResult:
        prot_recs, codon_lists, leads, tails = [], [], [], []
        n_u = sum(sq.upper().count("U") for _, sq in records)
        n_t = sum(sq.upper().count("T") for _, sq in records)
        out_alpha = "rna" if n_u > n_t else "dna"
        for nm, sq in records:
            raw_clean = sq.replace("-", "").replace(".", "").upper()
            raw_clean = raw_clean.replace("T", "U") if out_alpha == "rna" else raw_clean.replace("U", "T")
            prot, codons, lead, tail = _translate_codon_seq(raw_clean, frame=frame)
            prot_recs.append((nm, prot))
            codon_lists.append(codons)
            leads.append(lead)
            tails.append(tail)

        p_res = self.align(prot_recs, alphabet="protein", run_null_calibration=run_null_calibration)
        max_lead = max((len(x) for x in leads), default=0)
        max_tail = max((len(x) for x in tails), default=0)
        nuc_aligned = []
        for aln_p, codons, lead, tail in zip(p_res.aligned_seqs, codon_lists, leads, tails):
            out_c = []
            if max_lead > 0:
                out_c.append("-" * (max_lead - len(lead)) + lead)
            ci = 0
            for ch in aln_p:
                if ch == "-":
                    out_c.append("---")
                else:
                    out_c.append(codons[ci] if ci < len(codons) else "---")
                    ci += 1
            if max_tail > 0:
                out_c.append(tail + "-" * (max_tail - len(tail)))
            nuc_aligned.append("".join(out_c))

        col_rel = np.repeat(p_res.col_reliability, 3)
        if max_lead > 0:
            col_rel = np.concatenate([np.zeros(max_lead, dtype=np.float32), col_rel])
        if max_tail > 0:
            col_rel = np.concatenate([col_rel, np.zeros(max_tail, dtype=np.float32)])
        st = {**p_res.stats, "mode": "codon_auto" if auto_detected else "codon", "orf_frame": frame}
        if orf_p is not None:
            st["orf_p"] = float(orf_p)
        return MSAResult(
            names=p_res.names, aligned_seqs=nuc_aligned, alphabet=out_alpha,
            col_reliability=col_rel, homologous=p_res.homologous,
            homology_z=p_res.homology_z, homology_p=p_res.homology_p,
            stats=st,
        )

    def align(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
        struct_3di: Optional[Dict[str, str] | str] = None,
    ) -> MSAResult:
        t0 = time.perf_counter()
        if isinstance(records, (str, os.PathLike)):
            records = parse_fasta(records)

        if alphabet == "codon":
            return self._align_codon_mode(records, frame=0, run_null_calibration=run_null_calibration, auto_detected=False)

        # Automatic Frame-Aware Codon Alignment via Exact Non-Coding ORF Null Test when alphabet == "auto"
        if alphabet == "auto":
            raw_seqs = [r[1] for r in records]
            det = detect_alphabet(raw_seqs)
            if det in ("dna", "rna"):
                is_coding, best_frame, orf_p = detect_coding_orf(raw_seqs, alpha=self._NULL_ALPHA)
                if is_coding:
                    if best_frame >= 3:
                        rc_recs = [(nm, _revcomp_dna(sq)) for nm, sq in records]
                        rc_res = self._align_codon_mode(
                            rc_recs, frame=best_frame - 3, run_null_calibration=run_null_calibration,
                            auto_detected=True, orf_p=orf_p,
                        )
                        st_rc = dict(rc_res.stats)
                        st_rc["orf_strand"] = "-"
                        aligned = [_revcomp_dna(s) for s in rc_res.aligned_seqs]
                        if det == "rna":  # _revcomp_dna() always emits T
                            aligned = [s.replace("T", "U") for s in aligned]
                        return MSAResult(
                            names=rc_res.names,
                            aligned_seqs=aligned,
                            alphabet=det,
                            col_reliability=rc_res.col_reliability[::-1].copy(),
                            homologous=rc_res.homologous,
                            homology_z=rc_res.homology_z,
                            homology_p=rc_res.homology_p,
                            stats=st_rc,
                        )
                    return self._align_codon_mode(
                        records, frame=best_frame, run_null_calibration=run_null_calibration,
                        auto_detected=True, orf_p=orf_p,
                    )
            alphabet = det

        # Exact Z_2 canonical-strand symmetry for unstranded non-coding DNA:
        # Both X and revcomp(X) map to the identical canonical multiset min(X, revcomp(X)),
        # yielding exact 0 differing residue pairs (Jaccard == 1.0) and identical homology_p!
        if alphabet == "dna" and len(records) >= 2 and _should_canonicalize_rc([r[1] for r in records]):
            rc_records = [(nm, _revcomp_dna(sq)) for nm, sq in records]
            rc_res = self.align(rc_records, alphabet="dna", run_null_calibration=run_null_calibration, struct_3di=struct_3di)
            return MSAResult(
                names=rc_res.names,
                aligned_seqs=[_revcomp_dna(s) for s in rc_res.aligned_seqs],
                alphabet=rc_res.alphabet,
                col_reliability=rc_res.col_reliability[::-1].copy(),
                homologous=rc_res.homologous,
                homology_z=rc_res.homology_z,
                homology_p=rc_res.homology_p,
                stats=rc_res.stats,
            )

        ds = canonicalize_sequences(records, alphabet=alphabet)
        N = len(ds.unique_seqs)
        is_prot = (ds.alphabet == "protein")
        A_dim = 20 if is_prot else 4

        offsets, aa_flat = encode_flat_uint8(ds.unique_seqs, ds.alphabet)
        encoder_used = "nucleotide_gtr"
        q3 = zp_f32 = zp_f16 = qp = None
        mmap_path: Optional[str] = None
        used_direct_3di = 0

        try:
            if is_prot:
                q3, zp_f32, zp_f16, qp, encoder_used, mmap_path = self._encode_proteins(offsets, aa_flat)
                # Direct experimental/AlphaFold 3Di structure input override!
                if struct_3di is not None:
                    s3_map = dict(parse_fasta(struct_3di)) if isinstance(struct_3di, (str, os.PathLike)) else dict(struct_3di)
                    # Map by any original name matching each unique representative
                    rep_map: Dict[str, str] = {}
                    for uid, orig_idxs in enumerate(ds.unique_to_origs):
                        for oi in orig_idxs:
                            nm = ds.orig_names[oi]
                            if nm in s3_map:
                                rep_map[ds.unique_names[uid]] = s3_map[nm]
                                break
                    if rep_map:
                        q3_ov, has_ov = encode_struct_3di_flat(ds.unique_names, ds.unique_seqs, offsets, rep_map)
                        for u in range(N):
                            if has_ov[u]:
                                st, en = int(offsets[u]), int(offsets[u + 1])
                                q3[st:en] = q3_ov[st:en]
                                used_direct_3di += 1

                pi_seq = np.ascontiguousarray(self.ctmc["pi_lg"], dtype=np.float64)
                ev_seq = np.ascontiguousarray(self.ctmc["ev_lg"], dtype=np.float64)
                U_seq  = np.ascontiguousarray(self.ctmc["U_lg"], dtype=np.float64)
                Uinv_seq = np.ascontiguousarray(self.ctmc["Uinv_lg"], dtype=np.float64)
                pi_3di = np.ascontiguousarray(self.ctmc["pi_3di"], dtype=np.float64)
                ev_3di = np.ascontiguousarray(self.ctmc["ev_3di"], dtype=np.float64)
                U_3di  = np.ascontiguousarray(self.ctmc["U_3di"], dtype=np.float64)
                Uinv_3di = np.ascontiguousarray(self.ctmc["Uinv_3di"], dtype=np.float64)
            else:
                pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr(None, aa_flat)
                pi_3di = ev_3di = U_3di = Uinv_3di = None

            z_for_sketch = zp_f32 if zp_f32 is not None else (zp_f16.view(np.float16) if zp_f16 is not None else None)
            sketches = np.ascontiguousarray(_build_multiscale_sketches(N, offsets, aa_flat, q3, z_for_sketch, ds.alphabet), dtype=np.float32)
            D_emb = int(zp_f32.shape[1]) if zp_f32 is not None else (int(zp_f16.shape[1]) if zp_f16 is not None else 0)
            k_core_cap = 64
            match_occ_min = 0.50
            use_plan7 = (N > 256)
            if use_plan7:
                lens_u = (offsets[1:] - offsets[:-1]).astype(np.int64)
                sk_n = sketches / np.maximum(np.linalg.norm(sketches, axis=1, keepdims=True), 1e-8)
                core_ids = _effective_length_backbone_ids(sk_n, lens_u, k_core_cap)
                K_c = len(core_ids)

                c_lens = lens_u[core_ids]
                c_off = np.zeros(K_c + 1, dtype=np.int64)
                np.cumsum(c_lens, out=c_off[1:])
                tot_c = int(c_off[-1])
                c_aa = np.empty(tot_c, dtype=np.uint8)
                c_q3 = np.empty((tot_c, 20), dtype=np.float32) if q3 is not None else None
                c_qp = np.empty((tot_c, 20), dtype=np.float32) if qp is not None else None
                c_z32 = np.empty((tot_c, D_emb), dtype=np.float32) if zp_f32 is not None else None
                c_z16 = np.empty((tot_c, D_emb), dtype=np.uint16) if zp_f16 is not None else None
                for k_i, u in enumerate(core_ids):
                    s0, s1 = int(offsets[u]), int(offsets[u + 1])
                    d0_i, d1_i = int(c_off[k_i]), int(c_off[k_i + 1])
                    c_aa[d0_i:d1_i] = aa_flat[s0:s1]
                    if c_q3 is not None: c_q3[d0_i:d1_i] = q3[s0:s1]
                    if c_qp is not None: c_qp[d0_i:d1_i] = qp[s0:s1]
                    if c_z32 is not None: c_z32[d0_i:d1_i] = zp_f32[s0:s1]
                    if c_z16 is not None: c_z16[d0_i:d1_i] = zp_f16[s0:s1]

                c_sk = np.ascontiguousarray(sketches[core_ids], dtype=np.float32)
                c_eu, c_ev, _, _ = _build_canonical_spanner_with_hubs(c_sk)
                rc_c = self.lib.cladon_run_msa(
                    K_c, _p_i64(c_off), _p_u8(c_aa),
                    _p_f32(c_q3), _p_f32(c_z32), _p_u16(c_z16), _p_f32(c_qp),
                    _p_f32(c_sk), int(c_sk.shape[1]),
                    len(c_eu), _p_i32(c_eu), _p_i32(c_ev),
                    A_dim,
                    _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                    _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                    D_emb,
                    self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                    1.0 if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                    self._CONSISTENCY_ROUNDS, self._REFINE_ROUNDS, 1,
                    None, 0,
                )
                if rc_c != 0:
                    raise RuntimeError("Native CLADON Plan-7 backbone MSA failed")
                b_N = ctypes.c_int32(0)
                b_M = ctypes.c_int32(0)
                b_stats6 = np.zeros(6, dtype=np.float32)
                self.lib.cladon_msa_get_dims(ctypes.byref(b_N), ctypes.byref(b_M), _p_f32(b_stats6))
                M_B = int(b_M.value)
                core_pos = np.empty((K_c, M_B), dtype=np.int32)
                core_gamma = np.empty(M_B, dtype=np.float32)
                if M_B > 0:
                    self.lib.cladon_msa_copy_result(_p_i32(core_pos), _p_f32(core_gamma))
                em_d1_b = float(b_stats6[0]) if b_stats6[0] > 0 else (0.030 if is_prot else 0.012)
                em_e1_b = float(b_stats6[1]) if b_stats6[1] > 0 else (0.68 if is_prot else 0.86)
                em_d2_b = float(b_stats6[2]) if b_stats6[2] > 0 else (0.006 if is_prot else 0.002)
                em_e2_b = float(b_stats6[3]) if b_stats6[3] > 0 else (0.94 if is_prot else 0.96)
                stats6 = b_stats6.copy()

                # Unit-std subfamily kernel Plan-7 projection -> O(sum L) sparse residue->column indices
                groups, seq_group = _partition_bisect_clades(sk_n, min(64, N))
                group_core_w = _unit_std_kernel_weights(sk_n, groups, core_ids)
                tot_res = int(offsets[-1])
                out_col = np.empty(tot_res, dtype=np.int32)
                m_m_c = ctypes.c_int32(0)
                t_mid_c = ctypes.c_float(0.0)
                match_cols_buf = np.empty(max(1, M_B), dtype=np.int32)
                match_gamma_buf = np.empty(max(1, M_B), dtype=np.float32)

                M = int(self.lib.cladon_kernel_plan7_project(
                    N, _p_i64(offsets), _p_u8(aa_flat),
                    _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp),
                    A_dim,
                    _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                    _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                    D_emb,
                    self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                    1.0 if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                    K_c, _p_i32(core_ids), M_B, _p_i32(core_pos), _p_f32(core_gamma),
                    em_d1_b, em_e1_b, em_d2_b, em_e2_b,
                    match_occ_min,
                    len(groups), _p_i32(seq_group), _p_f32(group_core_w),
                    _p_i32(out_col), ctypes.byref(m_m_c), _p_i32(match_cols_buf), _p_f32(match_gamma_buf), ctypes.byref(t_mid_c),
                ))
                if M < 0:
                    raise RuntimeError("Native CLADON kernel Plan-7 projection failed")
                M_m = int(m_m_c.value)
                match_cols = match_cols_buf[:M_m].copy()
                match_gamma = match_gamma_buf[:M_m].copy()

                # Karlin-Altschul progressive block packing for ALL insert buckets (dense <= 32M cells, exact Myers-Miller linear-space > 32M)
                # (unbounded K_b >= 2, O(sum L) sparse coordinate assembly)
                if M_m > 0 and M > 0:
                    M_packed = int(self.lib.cladon_bka_pack_all_buckets(
                        N, _p_i64(offsets), _p_u8(aa_flat),
                        _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp),
                        A_dim,
                        _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                        _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                        D_emb,
                        self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                        1.0 if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                        em_d1_b, em_e1_b, em_d2_b, em_e2_b,
                        float(t_mid_c.value), M, M_m, _p_i32(match_cols), _p_i32(out_col),
                    ))
                    if M_packed > 0:
                        M = M_packed
                    col_gamma = np.zeros(M, dtype=np.float32)
                    col_gamma[match_cols] = match_gamma
                else:
                    col_gamma = np.zeros(M, dtype=np.float32)

                # Vectorized O(N*M) byte assembly from sparse per-residue coordinates (zero dense int32 matrix!)
                unique_aligned = []
                gap_byte = ord("-")
                row_buf = np.empty(M, dtype=np.uint8)
                for u in range(N):
                    o0, o1 = int(offsets[u]), int(offsets[u + 1])
                    seq_u = ds.unique_seqs[u]
                    if ds.alphabet == "rna":
                        seq_u = seq_u.replace("T", "U")
                    if seq_u.isascii():
                        row_buf.fill(gap_byte)
                        if o1 > o0:
                            row_buf[out_col[o0:o1]] = np.frombuffer(seq_u.encode("ascii"), dtype=np.uint8)
                        unique_aligned.append(row_buf.tobytes().decode("ascii"))
                    else:
                        uch = np.full(M, "-", dtype="<U1")
                        if o1 > o0:
                            uch[out_col[o0:o1]] = list(seq_u)
                        unique_aligned.append("".join(uch))
                eu, ev, spanner_mode = c_eu, c_ev, "plan7_medoid_hmm"
            else:
                eu, ev, spanner_mode, hub_ids = _build_canonical_spanner_with_hubs(sketches)
                rc = self.lib.cladon_run_msa(
                    N, _p_i64(offsets), _p_u8(aa_flat),
                    _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp),
                    _p_f32(sketches), int(sketches.shape[1]),
                    len(eu), _p_i32(eu), _p_i32(ev),
                    A_dim,
                    _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                    _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                    D_emb,
                    self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                    1.0 if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                    self._CONSISTENCY_ROUNDS, self._REFINE_ROUNDS, 1,
                    _p_i32(hub_ids) if len(hub_ids) > 0 else None, len(hub_ids),
                )
                if rc != 0:
                    raise RuntimeError("Native CLADON MSA failed")

                out_N = ctypes.c_int32(0)
                out_M = ctypes.c_int32(0)
                stats6 = np.zeros(6, dtype=np.float32)
                self.lib.cladon_msa_get_dims(ctypes.byref(out_N), ctypes.byref(out_M), _p_f32(stats6))
                M = int(out_M.value)
                aln_pos = np.empty((N, M), dtype=np.int32)
                col_gamma = np.empty(M, dtype=np.float32)
                if M > 0 and N > 0:
                    self.lib.cladon_msa_copy_result(_p_i32(aln_pos), _p_f32(col_gamma))

                unique_aligned = []
                for u in range(N):
                    seq_u = ds.unique_seqs[u]
                    row = aln_pos[u]
                    aln_u = "".join(seq_u[r] if r >= 0 else "-" for r in row)
                    if ds.alphabet == "rna":
                        aln_u = aln_u.replace("T", "U")
                    unique_aligned.append(aln_u)

            orig_aligned = [unique_aligned[ds.orig_to_unique[i]] for i in range(len(ds.orig_names))]

            mean_gamma = float(np.mean(col_gamma)) if M > 0 else 0.0
            homologous: Optional[bool] = None
            hom_z = float("nan")
            hom_p = float("nan")
            null_mu = float("nan")
            null_sigma = float("nan")

            lens_arr = offsets[1:] - offsets[:-1]
            nonempty_unique = [u for u in range(N) if int(lens_arr[u]) > 0]
            nonempty_orig_count = sum(len(ds.unique_to_origs[u]) for u in nonempty_unique)

            if run_null_calibration and nonempty_orig_count >= 2:
                em_d1 = float(stats6[0]) if stats6[0] > 0 else (0.030 if is_prot else 0.012)
                em_e1 = float(stats6[1]) if stats6[1] > 0 else (0.68 if is_prot else 0.86)
                em_d2 = float(stats6[2]) if stats6[2] > 0 else (0.006 if is_prot else 0.002)
                em_e2 = float(stats6[3]) if stats6[3] > 0 else (0.94 if is_prot else 0.96)
                homologous, hom_z, hom_p, null_mu, null_sigma = self._run_forward_homology_test(
                    ds, nonempty_unique, eu, ev, offsets, aa_flat,
                    q3, zp_f32, zp_f16, qp, is_prot, A_dim, D_emb,
                    pi_seq, ev_seq, U_seq, Uinv_seq, pi_3di, ev_3di, U_3di, Uinv_3di,
                    em_d1, em_e1, em_d2, em_e2,
                )
                if not homologous:
                    col_gamma[:] = 0.0
        finally:
            # Release memory-mapped FP16 embedding file cleanly!
            zp_f16 = None
            if mmap_path and os.path.exists(mmap_path):
                try:
                    os.unlink(mmap_path)
                except OSError:
                    pass

        dt = time.perf_counter() - t0
        return MSAResult(
            names=ds.orig_names,
            aligned_seqs=orig_aligned,
            alphabet=ds.alphabet,
            col_reliability=col_gamma,
            homologous=homologous,
            homology_z=float(hom_z),
            homology_p=float(hom_p),
            stats={
                "time_s": round(dt, 4),
                "encoder": encoder_used,
                "used_fp16_mmap": int(mmap_path is not None),
                "used_direct_3di": used_direct_3di,
                "scaling_path": spanner_mode,
                "n_seqs": len(ds.orig_names),
                "n_unique": N, "homology_status": ("no_homology_detected" if homologous is False else ("homologous" if homologous is True else "not_tested")),
                "n_cols": M,
                "n_spanner_edges": len(eu),
                "mean_col_reliability": round(mean_gamma, 4),
                "em_delta1": round(float(stats6[0]), 5),
                "em_eps1": round(float(stats6[1]), 4),
                "em_delta2": round(float(stats6[2]), 5),
                "em_eps2": round(float(stats6[3]), 4),
                "mean_beta_ka": round(float(stats6[4]), 4),
                "rejected_rearr_frac": round(float(stats6[5]), 4),
                "null_mu": round(null_mu, 4) if not math.isnan(null_mu) else None,
                "null_sigma": round(null_sigma, 4) if not math.isnan(null_sigma) else None,
            },
        )

    def add_to_alignment(
        self,
        existing: MSAResult | Sequence[Tuple[str, str]] | str,
        new_records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
    ) -> MSAResult:
        """
        Incremental `--add` alignment mode:
        Aligns `new_records` onto an existing MSA without altering the existing alignment's column homology,
        inserting new gap columns cleanly where added sequences carry insertions.
        """
        t0 = time.perf_counter()
        if isinstance(existing, MSAResult):
            ex_recs = list(zip(existing.names, existing.aligned_seqs))
            if alphabet == "auto":
                alphabet = existing.alphabet
        elif isinstance(existing, (str, os.PathLike)):
            ex_recs = parse_fasta(existing)
        else:
            ex_recs = list(existing)

        if isinstance(new_records, (str, os.PathLike)):
            new_recs = parse_fasta(new_records)
        else:
            new_recs = list(new_records)

        if not ex_recs:
            return self.align(new_recs, alphabet=alphabet, run_null_calibration=False)
        M_ex = len(ex_recs[0][1])
        if any(len(s) != M_ex for _, s in ex_recs):
            raise ValueError("Existing alignment sequences must have equal length.")
        if not new_recs:
            return MSAResult(
                names=[r[0] for r in ex_recs], aligned_seqs=[r[1] for r in ex_recs],
                alphabet=alphabet if alphabet != "auto" else detect_alphabet([r[1] for r in ex_recs]),
                col_reliability=np.ones(M_ex, dtype=np.float32),
                homologous=None, homology_z=float("nan"), homology_p=float("nan"),
                stats={"time_s": round(time.perf_counter() - t0, 4), "mode": "add", "n_added": 0},
            )

        if alphabet == "auto":
            alphabet = detect_alphabet([r[1] for r in ex_recs])
        is_prot = (alphabet == "protein")
        S_dim = 20 if is_prot else 4

        # Build column profile of existing MSA (AA/nt frequencies + optional 3Di mean from up to 64 strided refs)
        aln_u8 = encode_aligned_matrix_uint8([r[1].upper() for r in ex_recs], alphabet)
        prof_seq = np.zeros((M_ex, S_dim), dtype=np.float32)
        for s in range(S_dim):
            prof_seq[:, s] = (aln_u8 == s).sum(axis=0)
        rs = np.maximum(prof_seq.sum(axis=1, keepdims=True), 1.0)
        prof_seq /= rs

        # Compute log-odds scoring matrix against profile using exact CTMC M_ratio(t=1.0)
        if is_prot:
            pi_s, ev_s, U_s, Uinv_s = self.ctmc["pi_lg"], self.ctmc["ev_lg"], self.ctmc["U_lg"], self.ctmc["Uinv_lg"]
            P1 = (U_s * np.exp(1.0 * ev_s)[None, :]) @ Uinv_s
            M_mat = (P1 / np.maximum(pi_s[None, :], 1e-12)).astype(np.float32)
            # Profile log-odds [M_ex, 20]
            prof_score = np.log(np.maximum(prof_seq @ M_mat.T, 1e-6))
            # Optional 3Di profile from strided existing refs
            step_r = max(1, len(ex_recs) // 32)
            ref_sub = ex_recs[::step_r]
            ug_ref = [s.replace("-", "").replace(".", "").upper() for _, s in ref_sub]
            off_r, flat_r = encode_flat_uint8(ug_ref, "protein")
            q3_r, _, _, _, _, mmp_r = self._encode_proteins(off_r, flat_r)
            if mmp_r and os.path.exists(mmp_r):
                try: os.unlink(mmp_r)
                except OSError: pass
            prof_3di = np.zeros((M_ex, 20), dtype=np.float32)
            cnt_3di = np.zeros(M_ex, dtype=np.float32)
            for idx_r, (_, sq) in enumerate(ref_sub):
                st = int(off_r[idx_r]); pos_r = 0
                for c, ch in enumerate(sq):
                    if ch not in ("-", "."):
                        if st + pos_r < len(q3_r):
                            prof_3di[c] += q3_r[st + pos_r]
                            cnt_3di[c] += 1.0
                        pos_r += 1
            prof_3di /= np.maximum(cnt_3di[:, None], 1.0)
            pi_3, ev_3, U_3, Uinv_3 = self.ctmc["pi_3di"], self.ctmc["ev_3di"], self.ctmc["U_3di"], self.ctmc["Uinv_3di"]
            P3 = (U_3 * np.exp(1.0 * ev_3)[None, :]) @ Uinv_3
            M3 = (P3 / np.maximum(pi_3[None, :], 1e-12)).astype(np.float32)
            prof_3di_M = prof_3di @ M3.T
        else:
            pi_s, ev_s, U_s, Uinv_s = build_reversible_dna_gtr(aln_u8)
            P1 = (U_s * np.exp(0.5 * ev_s)[None, :]) @ Uinv_s
            M_mat = (P1 / np.maximum(pi_s[None, :], 1e-12)).astype(np.float32)
            prof_score = np.log(np.maximum(prof_seq @ M_mat.T, 1e-6))
            prof_3di_M = None

        # Encode new sequences once
        new_clean = [s.replace("-", "").replace(".", "").upper() for _, s in new_recs]
        if alphabet == "rna":
            new_clean = [s.replace("T", "U") for s in new_clean]
        elif alphabet == "dna":
            new_clean = [s.replace("U", "T") for s in new_clean]
        off_n, flat_n = encode_flat_uint8(new_clean, alphabet)
        q3_n = None
        if is_prot:
            q3_n, _, _, _, _, mmp_n = self._encode_proteins(off_n, flat_n)
            if mmp_n and os.path.exists(mmp_n):
                try: os.unlink(mmp_n)
                except OSError: pass

        # Align each new sequence to the existing profile via exact affine Needleman-Wunsch (keeping existing cols fixed!)
        # Track max insertion length before each existing column c in 0..M_ex (slot M_ex = trailing insertion)
        gap_open = -2.5 if is_prot else -2.0
        gap_ext  = -0.35 if is_prot else -0.30
        max_ins = np.zeros(M_ex + 1, dtype=np.int32)
        new_mappings: List[Tuple[Dict[int, str], Dict[int, str]]] = []

        for k, seq_k in enumerate(new_clean):
            st, en = int(off_n[k]), int(off_n[k + 1])
            L = en - st
            if L == 0:
                new_mappings.append(({}, {}))
                continue
            a_k = flat_n[st:en]
            # Score matrix S[L, M_ex]
            S_mat = np.zeros((L, M_ex), dtype=np.float32)
            valid_a = a_k < S_dim
            if np.any(valid_a):
                S_mat[valid_a] = prof_score[:, a_k[valid_a]].T
            if is_prot and q3_n is not None and prof_3di_M is not None:
                S_mat += np.log(np.maximum(q3_n[st:en] @ prof_3di_M.T, 1e-6))

            # Fast affine-gap DP (M, Ix=gap in seq / advance col, Iy=insertion in seq)
            NEG = -1e20
            dpM = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            dpX = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            dpY = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            tbM = np.zeros((L + 1, M_ex + 1), dtype=np.uint8)
            dpM[0, 0] = 0.0
            for j in range(1, M_ex + 1):
                dpX[0, j] = gap_open + (j - 1) * gap_ext
            for i in range(1, L + 1):
                dpY[i, 0] = gap_open + (i - 1) * gap_ext

            for i in range(1, L + 1):
                srow = S_mat[i - 1]
                for j in range(1, M_ex + 1):
                    m0 = dpM[i - 1, j - 1]; x0 = dpX[i - 1, j - 1]; y0 = dpY[i - 1, j - 1]
                    best_p = m0; st_p = 0
                    if x0 > best_p: best_p = x0; st_p = 1
                    if y0 > best_p: best_p = y0; st_p = 2
                    dpM[i, j] = best_p + srow[j - 1]
                    tbM[i, j] = st_p
                    dpX[i, j] = max(dpM[i, j - 1] + gap_open, dpX[i, j - 1] + gap_ext)
                    dpY[i, j] = max(dpM[i - 1, j] + gap_open, dpY[i - 1, j] + gap_ext)

            # Backtrack
            i, j = L, M_ex
            state = int(np.argmax([dpM[i, j], dpX[i, j], dpY[i, j]]))
            col_char: Dict[int, str] = {}
            ins_buf: Dict[int, List[str]] = {}
            while i > 0 or j > 0:
                if state == 0 and i > 0 and j > 0:
                    col_char[j - 1] = seq_k[i - 1]
                    state = int(tbM[i, j])
                    i -= 1; j -= 1
                elif state == 1 and j > 0:
                    # Gap in new sequence (advance existing column j)
                    state = 0 if (dpM[i, j - 1] + gap_open >= dpX[i, j - 1] + gap_ext) else 1
                    j -= 1
                elif i > 0:
                    # Insertion in new sequence before column j
                    ins_buf.setdefault(j, []).append(seq_k[i - 1])
                    state = 0 if (dpM[i - 1, j] + gap_open >= dpY[i - 1, j] + gap_ext) else 2
                    i -= 1
                else:
                    j -= 1
            ins_str = {c: "".join(reversed(v)) for c, v in ins_buf.items()}
            for c, s_ins in ins_str.items():
                if len(s_ins) > max_ins[c]:
                    max_ins[c] = len(s_ins)
            new_mappings.append((col_char, ins_str))

        # Assemble combined alignment preserving all existing columns + inserting gap columns for insertions
        out_names = [r[0] for r in ex_recs] + [r[0] for r in new_recs]
        out_seqs: List[str] = []
        for _, sq in ex_recs:
            parts = []
            for c in range(M_ex):
                if max_ins[c] > 0:
                    parts.append("-" * int(max_ins[c]))
                parts.append(sq[c])
            if max_ins[M_ex] > 0:
                parts.append("-" * int(max_ins[M_ex]))
            out_seqs.append("".join(parts))

        for col_char, ins_str in new_mappings:
            parts = []
            for c in range(M_ex):
                mi = int(max_ins[c])
                if mi > 0:
                    ins = ins_str.get(c, "")
                    parts.append(ins + "-" * (mi - len(ins)))
                parts.append(col_char.get(c, "-"))
            mi_end = int(max_ins[M_ex])
            if mi_end > 0:
                ins = ins_str.get(M_ex, "")
                parts.append(ins + "-" * (mi_end - len(ins)))
            out_seqs.append("".join(parts))

        M_tot = len(out_seqs[0]) if out_seqs else 0
        return MSAResult(
            names=out_names, aligned_seqs=out_seqs, alphabet=alphabet,
            col_reliability=np.ones(M_tot, dtype=np.float32),
            homologous=None, homology_z=float("nan"), homology_p=float("nan"),
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "mode": "add",
                "n_existing": len(ex_recs),
                "n_added": len(new_recs),
                "n_cols": M_tot,
            },
        )

    def infer_tree(
        self,
        aligned: MSAResult | Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        use_indel_model: bool = False,
        use_c20_model: bool = False,
        collapse_polytomies: bool = False,
        min_support_collapse: float = 0.95,
    ) -> PhyloResult:
        t0 = time.perf_counter()
        homologous: Optional[bool] = None
        col_gamma = None
        if isinstance(aligned, MSAResult):
            records = list(zip(aligned.names, aligned.aligned_seqs))
            alphabet = aligned.alphabet
            homologous = aligned.homologous
            col_gamma = aligned.col_reliability.astype(np.float64)
        elif isinstance(aligned, (str, os.PathLike)):
            records = parse_fasta(aligned)
        else:
            records = list(aligned)

        names_raw = [r[0] for r in records]
        seqs_raw  = [r[1].upper() for r in records]
        if len(seqs_raw) > 0:
            lens_set = {len(s) for s in seqs_raw}
            if len(lens_set) != 1:
                raise ValueError(
                    f"Input sequences to infer_tree() must be aligned to equal length (found lengths {sorted(lens_set)[:5]}); run align() first."
                )

        if alphabet == "auto":
            alphabet = detect_alphabet(seqs_raw)

        def _star(flag: str) -> PhyloResult:
            """Unresolved tree for alignments that carry no information about it."""
            def _q(nm: str) -> str:
                if not nm or any(c <= " " or c in "():,;[]'\"" for c in nm):
                    return "'" + nm.replace("'", "''") + "'"
                return nm
            star = "(" + ",".join(f"{_q(nm)}:0.000001" for nm in sorted(names_raw)) + ");"
            return PhyloResult(newick=star, loglik=0.0, c_hac=1.0, gamma_alpha=float("nan"), homologous=homologous,
                               stats={"time_s": round(time.perf_counter() - t0, 4), flag: 1})

        if homologous is False:
            return _star("collapsed_null_star")
        if seqs_raw and not seqs_raw[0]:
            return _star("no_columns")

        distinguish_ambig = bool(use_indel_model)

        # Exact Z_2 canonical-strand symmetry for reversible DNA ML phylogeny:
        if alphabet == "dna" and len(seqs_raw) >= 2 and _should_canonicalize_rc_aligned(
            seqs_raw, names_raw, distinguish_ambiguous=distinguish_ambig
        ):
            seqs_raw = [_revcomp_dna(sq) for sq in seqs_raw]
            if col_gamma is not None:
                col_gamma = np.asarray(col_gamma, dtype=np.float64)[::-1].copy()

        # Simultaneously row-order AND column-order invariant canonical taxon sorting:
        n_tax = len(seqs_raw)
        aln_tmp = encode_aligned_matrix_uint8(seqs_raw, alphabet, distinguish_ambiguous=distinguish_ambig)
        n_codes = (22 if alphabet == "protein" else 6) if distinguish_ambig else (21 if alphabet == "protein" else 5)
        comp_keys = [tuple(int(c) for c in np.bincount(aln_tmp[i], minlength=n_codes)) for i in range(n_tax)]
        order_comp = sorted(range(n_tax), key=lambda i: (comp_keys[i], names_raw[i]))
        n_anc = min(n_tax, 64)
        anc_mat = aln_tmp[order_comp[:n_anc]]
        dist_sigs = []
        for i in range(n_tax):
            d_row = np.sum(anc_mat != aln_tmp[i][None, :], axis=1, dtype=np.int32)
            d_row.sort()
            dist_sigs.append(hashlib.sha256(d_row.tobytes()).digest())
        items = [(comp_keys[i], dist_sigs[i], names_raw[i], seqs_raw[i]) for i in range(n_tax)]
        items.sort(key=lambda x: (x[0], x[1], x[2]))

        N = len(items)
        M = len(items[0][3]) if N > 0 else 0
        canon_names = [x[2] for x in items]
        canon_seqs  = [x[3] for x in items]

        is_prot = (alphabet == "protein")
        S_dim = 20 if is_prot else 4
        aln_u8 = encode_aligned_matrix_uint8(canon_seqs, alphabet, distinguish_ambiguous=distinguish_ambig)

        # BIC Protein Matrix Candidates (LG, LG+F, WAG, WAG+F, JTT, JTT+F, Q.pfam, Q.pfam+F) vs DNA GTR
        cand_names: List[str] = []
        if is_prot:
            cands = get_protein_model_candidates(self.ctmc, aln_u8)
            cand_names = [c[0] for c in cands]
            cand_extra = np.ascontiguousarray([c[1] for c in cands], dtype=np.int32)
            cand_pi    = np.ascontiguousarray(np.vstack([c[2] for c in cands]), dtype=np.float64)
            cand_ev    = np.ascontiguousarray(np.vstack([c[3] for c in cands]), dtype=np.float64)
            cand_U     = np.ascontiguousarray(np.vstack([c[4].ravel() for c in cands]), dtype=np.float64)
            cand_Uinv  = np.ascontiguousarray(np.vstack([c[5].ravel() for c in cands]), dtype=np.float64)
            pi_init, ev_init, U_init, Uinv_init = cands[0][2], cands[0][3], cands[0][4], cands[0][5]
            c20_pi = np.ascontiguousarray(self.ctmc["c20_pi"], dtype=np.float64)
            c20_ev = np.ascontiguousarray(self.ctmc["c20_ev"], dtype=np.float64)
            c20_U  = np.ascontiguousarray(self.ctmc["c20_U"], dtype=np.float64)
            c20_Uinv = np.ascontiguousarray(self.ctmc["c20_Uinv"], dtype=np.float64)
        else:
            pi_d, ev_d, U_d, Uinv_d = build_reversible_dna_gtr(aln_u8)
            cand_names = ["GTR"]
            cand_extra = np.ascontiguousarray([0], dtype=np.int32)
            cand_pi    = np.ascontiguousarray(pi_d[None, :], dtype=np.float64)
            cand_ev    = np.ascontiguousarray(ev_d[None, :], dtype=np.float64)
            cand_U     = np.ascontiguousarray(U_d.ravel()[None, :], dtype=np.float64)
            cand_Uinv  = np.ascontiguousarray(Uinv_d.ravel()[None, :], dtype=np.float64)
            pi_init, ev_init, U_init, Uinv_init = pi_d, ev_d, U_d, Uinv_d
            c20_pi = c20_ev = c20_U = c20_Uinv = None

        col_struct_cls = None
        if is_prot and use_c20_model and N > 0 and M > 0:
            ug_seqs = [x[3].replace("-", "").replace(".", "") for x in items]
            off, flat = encode_flat_uint8(ug_seqs, "protein")
            q3, _, _, _, _, mmp = self._encode_proteins(off, flat)
            if mmp and os.path.exists(mmp):
                try: os.unlink(mmp)
                except OSError: pass
            col_q3 = np.zeros((M, 20), dtype=np.float64)
            for u in range(N):
                st = int(off[u])
                r = 0
                for c, ch in enumerate(canon_seqs[u]):
                    if ch not in ("-", "."):
                        if st + r < len(q3):
                            col_q3[c] += q3[st + r]
                        r += 1
            col_struct_cls = np.ascontiguousarray(np.argmax(col_q3, axis=1), dtype=np.int32)

        dist_init = None   # only two taxa and the optional models start from distances
        if M > 0 and (N == 2 or (N <= 512 and (use_indel_model or use_c20_model))):
            dist_init = np.ascontiguousarray(
                compute_ml_distance_matrix(aln_u8, S_dim, pi_init, ev_init, U_init, Uinv_init), dtype=np.float64
            )

        cg = None
        if col_gamma is not None and len(col_gamma) == M:
            cg = np.ascontiguousarray(np.clip(col_gamma, 0.1, 1.0), dtype=np.float64)

        c_names = (ctypes.c_char_p * N)(*[nm.encode("utf-8") for nm in canon_names])
        tree_args = (
            N, M, S_dim,
            _p_u8(aln_u8), _p_f64(cg), _p_i32(col_struct_cls), _p_f64(dist_init),
            len(cand_names), _p_i32(cand_extra),
            _p_f64(cand_pi), _p_f64(cand_ev), _p_f64(cand_U), _p_f64(cand_Uinv),
            _p_f64(c20_pi), _p_f64(c20_ev), _p_f64(c20_U), _p_f64(c20_Uinv),
            c_names,
            1 if use_indel_model else 0,
            1 if (use_c20_model and col_struct_cls is not None) else 0,
            1 if collapse_polytomies else 0,
            float(min_support_collapse),
        )
        lib = self.lib
        if N >= 3 and not use_indel_model and not use_c20_model and (self.device == "cuda" or (self.device == "auto" and N * M >= 16384)):
            lib = _load_cuda_tree() or lib
        rc = lib.cladon_infer_tree(*tree_args)
        if rc == 2 and lib is not self.lib:
            # Unsupported hardware or an allocation failure. Recompute from
            # the original alignment; never switch out a failed estimator.
            lib = self.lib
            rc = lib.cladon_infer_tree(*tree_args)
        if rc != 0:
            raise RuntimeError("Native CLADON tree inference failed")

        stats4 = np.zeros(4, dtype=np.float64)
        counts7 = np.zeros(7, dtype=np.int32)
        nwk_b = lib.cladon_phylo_get_newick(_p_f64(stats4), _p_i32(counts7))
        nwk = nwk_b.decode("utf-8")
        sel_idx = int(counts7[4])
        sel_model = cand_names[sel_idx] if 0 <= sel_idx < len(cand_names) else cand_names[0]
        used_pathml = int(counts7[5])
        used_R = int(counts7[6])
        if used_pathml == 1:
            t_path = "pathml_g4_spr"
        elif N <= 2000:
            t_path = "bionj_fitch_ml_nni_spr"
        elif used_R == 1:
            t_path = "landmark_bme_cat20_f32_nni"
        else:
            t_path = "landmark_bme_g2_f32_nni"

        return PhyloResult(
            newick=nwk,
            loglik=float(stats4[0]),
            c_hac=float(stats4[1]),
            gamma_alpha=float(stats4[2]),
            homologous=homologous,
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "n_taxa": N,
                "n_cols": M,
                "selected_model": sel_model,
                "mu_indel": round(float(stats4[3]), 5),
                "n_nni_swaps": int(counts7[0]),
                "n_spr_moves": int(counts7[1]),
                "used_c20": int(counts7[2]),
                "used_indel": int(counts7[3]),
                "n_rate_categories": used_R,
                "tree_scaling_path": t_path,
                "tree_device": "cuda" if lib is not self.lib else "cpu",
            },
        )

    def align_and_tree(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
        struct_3di: Optional[Dict[str, str] | str] = None,
        **tree_kwargs,
    ) -> Tuple[MSAResult, PhyloResult]:
        msa = self.align(records, alphabet=alphabet, run_null_calibration=run_null_calibration, struct_3di=struct_3di)
        tree = self.infer_tree(msa, alphabet=msa.alphabet, **tree_kwargs)
        return msa, tree


def align(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
    struct_3di: Optional[Dict[str, str] | str] = None,
) -> MSAResult:
    return Cladon(device=device).align(
        records, alphabet=alphabet, run_null_calibration=run_null_calibration, struct_3di=struct_3di
    )


def add_to_alignment(
    existing: MSAResult | Sequence[Tuple[str, str]] | str,
    new_records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
) -> MSAResult:
    return Cladon(device=device).add_to_alignment(existing, new_records, alphabet=alphabet)


def infer_tree(
    aligned: MSAResult | Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    use_indel_model: bool = False,
    use_c20_model: bool = False,
    collapse_polytomies: bool = False,
    min_support_collapse: float = 0.95,
) -> PhyloResult:
    return Cladon(device=device).infer_tree(
        aligned,
        alphabet=alphabet,
        use_indel_model=use_indel_model,
        use_c20_model=use_c20_model,
        collapse_polytomies=collapse_polytomies,
        min_support_collapse=min_support_collapse,
    )


def align_and_tree(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    run_null_calibration: bool = True,
    struct_3di: Optional[Dict[str, str] | str] = None,
    **tree_kwargs,
) -> Tuple[MSAResult, PhyloResult]:
    return Cladon(device=device).align_and_tree(
        records, alphabet=alphabet, run_null_calibration=run_null_calibration, struct_3di=struct_3di, **tree_kwargs
    )
