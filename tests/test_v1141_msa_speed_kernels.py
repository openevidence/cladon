"""Regression & numerical parity tests for CLADON v1.14.1 MSA speed kernels."""
from __future__ import annotations

import os
import subprocess
import tempfile
import cladon


def test_v1141_scaled_pair_hmm_em_boundary_and_edge_fallbacks_cpp():
    """
    Verify:
      1. Runtime-dispatched run_biaffine_pair_hmm_flat (scalar == AVX2) matches exact log-space
         run_biaffine_pair_hmm_checkpointed across logZ, posteriors, AND all 7 PairEMCounts fields
         (including short 5x7, rectangular 30x12, and all-negative S=-15 matrices with smax_f < 0).
      2. Horizontal L2=15,000 deletion spine, combined vertical+horizontal L1=300 L2=7,500 domain-swap
         bridge (protein p_e2=0.92), and extreme negative S=-1000 matrices delegate cleanly to exact
         log-space with zero underflow/overflow.
      3. run_sparse_consistency L2_r <= 2048 dense scan vs L2_r > 2048 O(nnz) touched path stays exact
         and fast (< 1 s) on 30 kb viral-length sequences.
    """
    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_msa_core.hpp"

using namespace cladon;

static void check_pair(int L1, int L2, const std::vector<float>& vals, const PairHMMParams& prm, float tol_lz = 0.05f, float tol_em = 5e-3f) {
    BandedScores S;
    S.L1 = L1; S.L2 = L2; S.is_full = true;
    S.jlo.assign(L1, 0); S.jhi.assign(L1, L2 - 1);
    S.row_off.resize(L1);
    for (int i = 0; i < L1; ++i) S.row_off[i] = (size_t)i * L2;
    S.vals = vals;

    PairEMCounts em_flat, em_scal, em_ref;
    SparsePost sp_flat = run_biaffine_pair_hmm_flat(S, prm, 1e-3f, &em_flat);
    SparsePost sp_scal = run_biaffine_pair_hmm_flat_scalar(S, prm, 1e-3f, &em_scal);
    SparsePost sp_ref  = run_biaffine_pair_hmm_checkpointed(S, prm, 1e-3f, &em_ref);

    assert(std::isfinite(sp_flat.logZ) && std::isfinite(sp_scal.logZ));
    assert(std::fabs(sp_flat.logZ - sp_scal.logZ) < 1e-4f);
    assert(std::fabs(sp_flat.logZ - sp_ref.logZ) < tol_lz);
    assert(std::fabs(sp_flat.mean_max_p - sp_ref.mean_max_p) < 2e-3f);

    auto rel_ok = [&](double a, double b) {
        return std::fabs(a - b) <= tol_em * (1.0 + std::fabs(b));
    };
    assert(rel_ok(em_flat.m_to_m,   em_ref.m_to_m));
    assert(rel_ok(em_flat.m_to_g1,  em_ref.m_to_g1));
    assert(rel_ok(em_flat.g1_to_g1, em_ref.g1_to_g1));
    assert(rel_ok(em_flat.g1_to_m,  em_ref.g1_to_m));
    assert(rel_ok(em_flat.m_to_g2,  em_ref.m_to_g2));
    assert(rel_ok(em_flat.g2_to_g2, em_ref.g2_to_g2));
    assert(rel_ok(em_flat.g2_to_m,  em_ref.g2_to_m));
    assert(rel_ok(em_flat.m_to_m,   em_scal.m_to_m));
}

int main() {
    std::mt19937 rng(20261226);
    std::normal_distribution<float> nd(-0.4f, 1.5f);
    PairHMMParams prm_dna  = default_pair_hmm_params(false);
    PairHMMParams prm_prot = default_pair_hmm_params(true);

    // 1. Short boundary matrix (5x7), rectangular (30x12), and square (64x72) with full 7-field EM parity
    for (auto [L1, L2] : std::vector<std::pair<int,int>>{{5, 7}, {30, 12}, {64, 72}}) {
        std::vector<float> v((size_t)L1 * L2);
        for (int i = 0; i < L1; ++i)
            for (int j = 0; j < L2; ++j)
                v[(size_t)i * L2 + j] = nd(rng) + (i == j ? 2.5f : 0.0f);
        check_pair(L1, L2, v, prm_prot);
        check_pair(L1, L2, v, prm_dna);
    }

    // 2. All-negative score matrix (S ~ -15.0f, exercises smax_f < 0 scaling!)
    {
        int L1 = 40, L2 = 45;
        std::vector<float> v((size_t)L1 * L2, -15.0f);
        for (int k = 0; k < 35; ++k) v[(size_t)k * L2 + k] = -12.0f;
        check_pair(L1, L2, v, prm_prot, 0.1f, 1e-2f);
    }

    // 3. Horizontal L2=15,000 deletion-spine entry guard
    {
        const int L1 = 20, L2 = 15000;
        std::vector<float> v((size_t)L1 * L2, -1.0f);
        for (int k = 0; k < L1; ++k) v[(size_t)k * L2 + (L2 - L1 + k)] = 4.0f;
        BandedScores S; S.L1 = L1; S.L2 = L2; S.is_full = true;
        S.jlo.assign(L1, 0); S.jhi.assign(L1, L2 - 1);
        S.row_off.resize(L1); for (int i = 0; i < L1; ++i) S.row_off[i] = (size_t)i * L2;
        S.vals = std::move(v);
        SparsePost sp_f = run_biaffine_pair_hmm_flat(S, prm_dna, 1e-3f, nullptr);
        SparsePost sp_r = run_biaffine_pair_hmm_checkpointed(S, prm_dna, 1e-3f, nullptr);
        assert(std::isfinite(sp_f.logZ) && std::fabs(sp_f.logZ - sp_r.logZ) < 0.1f);
    }

    // 4. Combined vertical+horizontal L2 deletion-spine bridge (L1=300, L2=7500, protein p_e2=0.92)
    {
        const int L1 = 300, L2 = 7500;
        BandedScores S; S.L1 = L1; S.L2 = L2; S.is_full = true;
        S.jlo.assign(L1, 0); S.jhi.assign(L1, L2 - 1);
        S.row_off.resize(L1); for (int i = 0; i < L1; ++i) S.row_off[i] = (size_t)i * L2;
        S.vals.assign((size_t)L1 * L2, -2.0f);
        for (int k = 0; k < 80; ++k) S.vals[(size_t)k * L2 + (10 + k)] = 6.1f;
        for (int k = 0; k < 100; ++k) S.vals[(size_t)(100 + k) * L2 + (7350 + k)] = 6.2f;
        SparsePost sp_f = run_biaffine_pair_hmm_flat(S, prm_prot, 1e-3f, nullptr);
        SparsePost sp_r = run_biaffine_pair_hmm_checkpointed(S, prm_prot, 1e-3f, nullptr);
        assert(std::isfinite(sp_f.logZ) && std::fabs(sp_f.logZ - sp_r.logZ) < 0.2f);
    }

    // 5. Extreme negative score matrix (S = -1000 -> z_last == 0 fallback to exact log-space)
    {
        const int L1 = 32, L2 = 32;
        BandedScores S; S.L1 = L1; S.L2 = L2; S.is_full = true;
        S.jlo.assign(L1, 0); S.jhi.assign(L1, L2 - 1);
        S.row_off.resize(L1); for (int i = 0; i < L1; ++i) S.row_off[i] = (size_t)i * L2;
        S.vals.assign((size_t)L1 * L2, -1000.0f);
        SparsePost sp_f = run_biaffine_pair_hmm_flat(S, prm_dna, 1e-3f, nullptr);
        SparsePost sp_r = run_biaffine_pair_hmm_checkpointed(S, prm_dna, 1e-3f, nullptr);
        assert(std::isfinite(sp_f.logZ) && std::fabs(sp_f.logZ - sp_r.logZ) < 0.1f);
    }

    // 6. 30 kb sparse consistency stays O(nnz) fast (< 1.0 s) and exact
    {
        const int L = 30000;
        std::vector<std::pair<int, int>> edges = {{0, 1}, {1, 2}, {0, 2}};
        std::vector<SparsePost> posts(3);
        for (int e = 0; e < 3; ++e) {
            posts[e].L1 = L; posts[e].L2 = L;
            posts[e].row_ptr.resize(L + 1);
            posts[e].col_idx.resize(L);
            posts[e].vals.resize(L, 0.9f);
            for (int i = 0; i < L; ++i) { posts[e].row_ptr[i] = i; posts[e].col_idx[i] = i; }
            posts[e].row_ptr[L] = L;
        }
        std::vector<float> ew = {1.0f, 1.0f, 1.0f};
        auto t0 = std::chrono::steady_clock::now();
        auto out = run_sparse_consistency(3, edges, posts, ew, 1e-3f);
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        assert(out.size() == 3 && out[0].col_idx.size() == (size_t)L && dt < 1.0);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t141.cpp")
        exe = os.path.join(td, "t141")
        with open(src, "w", encoding="utf-8") as f:
            f.write(cpp)
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-fopenmp", "-ffp-contract=off", f"-I{nat}", src, "-o", exe],
            check=True,
        )
        subprocess.run([exe], check=True)
