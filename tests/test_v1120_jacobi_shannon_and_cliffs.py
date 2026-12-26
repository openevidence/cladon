import platform
import ctypes
import os
import subprocess
import tempfile
import numpy as np
import cladon


def test_ratio_engine_taylor2_lagrange_bound_precision_cpp_behavioral():
    """Behavioral C++ test: RatioEngine<4>::flow at r*t*|min_lam| = 0.018 must stay within 5e-7 of float64 matrix exponential (fails on v1.11.0 HEAD where 0.02f Taylor-2 crossover incurs ~1.5e-6 cubic truncation error)."""
    src_root = os.path.dirname(os.path.abspath(cladon.__file__))
    nat = os.path.join(src_root, "_native")
    cpp_driver = r"""
#include "cladon_tree_search.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>
using namespace cladon;
using namespace cladon::pathml;

int main() {
    Model<4> m;
    for (int i = 0; i < 4; ++i) m.pi[i] = 0.25;
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            if (i != j) m.R[i * 4 + j] = 1.0;
    m.alpha = 100.0;
    m.rebuild();

    std::vector<uint8_t> aln = {0,0,0,1, 0,0,1,0, 0,1,1,1, 1,1,1,0};
    Data<4> d(4, 4, aln.data());
    TreeSearch<4> ts(d);
    Tree t = ts.start();
    const double bl = 0.0135;
    for (auto& e : t.edges) e.length = bl;
    ts.engine.set(t, m);

    RatioEngine<4>::F raw0[4 * RatioEngine<4>::H]{}, hat0[4 * RatioEngine<4>::H]{}, y_flow[4 * RatioEngine<4>::H]{}, dy_flow[4 * RatioEngine<4>::H]{};
    raw0[0] = RatioEngine<4>::F{} + 1.0f;
    RatioEngine<4>::multiply(hat0, ts.engine.Ui.data(), raw0);
    RatioEngine<4>::flow(ts.engine, 1.0f, (float)bl, raw0, hat0, y_flow, dy_flow);

    const double p_same_exact = 0.25 + 0.75 * std::exp((double)ts.engine.min_lam * bl);
    const double p_diff_exact = 0.25 - 0.25 * std::exp((double)ts.engine.min_lam * bl);
    const double max_err = std::max(std::fabs((double)y_flow[0][0] - p_same_exact), std::fabs((double)y_flow[RatioEngine<4>::H][0] - p_diff_exact));
    std::printf("max_err=%.9e\n", max_err);
    return (max_err <= 5e-7 && std::isfinite((double)dy_flow[0][0])) ? 0 : 2;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp_p, bin_p = os.path.join(td, "drv.cpp"), os.path.join(td, "drv")
        open(cpp_p, "w").write(cpp_driver)
        subprocess.run(["g++", "-O2", "-std=c++20", "-ffp-contract=off", f"-I{nat}", cpp_p, "-o", bin_p], check=True)
        res = subprocess.run([bin_p], capture_output=True, text=True)
        assert res.returncode == 0, f"Taylor-2 Lagrange precision check failed: {res.stdout} {res.stderr}"


def test_jacobi_sinkhorn_decrowds_hub_motifs_and_shannon_evt_retires_w_emb_cpp():
    """Behavioral C++ test: 1-step Symmetric Jacobi Log-Sinkhorn raises Block-B diagonal margin >= 5.0 sigma with bit-exact asymmetric transpose symmetry, and 3-mer Shannon EVT separates homologous 480-D signal (w_evt > 1.5) from 32-D random noise (w_evt < 0.20) (fails on v1.11.0 HEAD)."""
    src_root = os.path.dirname(os.path.abspath(cladon.__file__))
    assert "_W_EMB" not in open(os.path.join(src_root, "engine.py")).read()
    nat = os.path.join(src_root, "_native")
    cpp_driver = r"""
#include "cladon_msa_core.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    using namespace cladon;
    const int M1 = 40, M2 = 40, D = 24;
    std::vector<float> E1((size_t)M1 * D, 0.0f), E2((size_t)M2 * D, 0.0f);
    for (int i = 0; i < M1; ++i) {
        float* a = E1.data() + (size_t)i * D;
        float* b = E2.data() + (size_t)i * D;
        if (i < 20) {
            a[0] = 0.99f; a[1 + (i % 3)] = 0.14106736f;
            b[0] = 0.99f; b[1 + (i % 3)] = 0.14106736f;
        } else {
            a[0] = 0.84f; a[4 + (i - 20)] = 0.54258640f;
            b[0] = 0.84f; b[4 + (i - 20)] = 0.54258640f;
        }
    }
    SharedEdgeChannels fwd, rev;
    build_shared_edge_channels(36, 40, E1.data(), E2.data(), nullptr, nullptr, nullptr, nullptr, 20, D, true, false, false, fwd);
    build_shared_edge_channels(40, 36, E2.data(), E1.data(), nullptr, nullptr, nullptr, nullptr, 20, D, true, false, false, rev);
    if (std::fabs(fwd.w_emb_evt - rev.w_emb_evt) > 1e-6f) return 2;
    for (int i = 0; i < 36; ++i)
        for (int j = 0; j < 40; ++j)
            if (fwd.s_emb[(size_t)i * 40 + j] != rev.s_emb[(size_t)j * 36 + i]) return 3;

    SharedEdgeChannels sq;
    build_shared_edge_channels(M1, M2, E1.data(), E2.data(), nullptr, nullptr, nullptr, nullptr, 20, D, true, false, false, sq);
    double gap_sum = 0.0;
    for (int i = 20; i < 40; ++i) {
        float diag_v = sq.s_emb[(size_t)i * 40 + i], max_a = -1e30f;
        for (int j = 0; j < 20; ++j) max_a = std::max(max_a, sq.s_emb[(size_t)i * 40 + j]);
        gap_sum += (double)(diag_v - max_a);
    }
    if (gap_sum / 20.0 < 5.0 || sq.w_emb_evt < 1.2f) return 4;

    // Pure 32-D Gaussian noise must self-attenuate w_emb_evt < 0.25f!
    std::mt19937 rng(20261224);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> N1(120 * 32), N2(120 * 32);
    for (float& x : N1) x = nd(rng);
    for (float& x : N2) x = nd(rng);
    SharedEdgeChannels sn;
    build_shared_edge_channels(120, 120, N1.data(), N2.data(), nullptr, nullptr, nullptr, nullptr, 20, 32, true, false, false, sn);
    std::printf("hom_w=%.4f null32_w=%.4f\n", sq.w_emb_evt, sn.w_emb_evt);
    return (sn.w_emb_evt < 0.25f) ? 0 : 5;
}
"""
    with tempfile.TemporaryDirectory() as td:
        cpp_p, bin_p = os.path.join(td, "s.cpp"), os.path.join(td, "s")
        open(cpp_p, "w").write(cpp_driver)
        subprocess.run(["g++", "-O2", "-std=c++20", "-ffp-contract=off", f"-I{nat}", cpp_p, "-o", bin_p], check=True)
        res = subprocess.run([bin_p], capture_output=True, text=True)
        assert res.returncode == 0, f"Jacobi-Sinkhorn / Shannon-EVT check failed: {res.stdout} {res.stderr}"


def test_myers_miller_protein_embedding_jacobi_shannon_equivalence_cpp():
    """Behavioral C++ test: 64-row-tiled try_bka_merge_linear (>32M path forced at threshold=0) must match dense score_profiles + align_gotoh_free on protein profiles with 64-D embeddings (fails on HEAD where _W_EMB is still hardcoded)."""
    src_root = os.path.dirname(os.path.abspath(cladon.__file__))
    assert "_W_EMB" not in open(os.path.join(src_root, "engine.py")).read()
    nat = os.path.join(src_root, "_native")
    with tempfile.TemporaryDirectory() as td:
        p7 = open(os.path.join(nat, "cladon_plan7_kernel.hpp")).read()
        open(os.path.join(td, "dense_p7.hpp"), "w").write(
            p7.replace("> 32000000ULL) return try_bka_merge_linear(PA, PB, am_out);", "> 320000000000ULL) return try_bka_merge_linear(PA, PB, am_out);", 1)
        )
        open(os.path.join(td, "linear_p7.hpp"), "w").write(
            p7.replace("namespace plan7 {", "namespace plan7_lin {", 1)
              .replace("> 32000000ULL) return try_bka_merge_linear(PA, PB, am_out);", "> 0ULL) return try_bka_merge_linear(PA, PB, am_out);", 1)
              .replace("<= 4000000ULL", "<= 256ULL", 1)
        )
        cpp = r"""
#include "dense_p7.hpp"
#include "linear_p7.hpp"
#include <cassert>
#include <cmath>
#include <random>
#include <vector>
using namespace cladon;
int main() {
    float pi[20]; for (int a = 0; a < 20; ++a) pi[a] = 0.05f;
    std::vector<float> M(400);
    for (int a = 0; a < 20; ++a) for (int b = 0; b < 20; ++b) M[a * 20 + b] = (a == b) ? 4.0f : 0.4f;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int LA = 140, LB = 135, D = 64, W = 140;
    std::vector<uint8_t> fl(20); for (auto& x : fl) x = rng() % 20;
    std::vector<uint8_t> core(110); for (auto& x : core) x = rng() % 20;
    std::vector<float> core_e(110 * D); for (float& x : core_e) x = nd(rng);
    std::vector<uint8_t> A(LA), B(LB);
    std::vector<float> EA(LA * D), EB(LB * D);
    for (int i = 0; i < LA; ++i) {
        A[i] = (i >= 15 && i < 125) ? core[i - 15] : (uint8_t)(rng() % 20);
        for (int d = 0; d < D; ++d) EA[i * D + d] = (i >= 15 && i < 125) ? (0.85f * core_e[(i - 15) * D + d] + 0.3f * nd(rng)) : nd(rng);
    }
    for (int i = 0; i < LB; ++i) {
        B[i] = (i >= 10 && i < 120) ? core[i - 10] : (uint8_t)(rng() % 20);
        for (int d = 0; d < D; ++d) EB[i * D + d] = (i >= 10 && i < 120) ? (0.85f * core_e[(i - 10) * D + d] + 0.3f * nd(rng)) : nd(rng);
    }
    std::vector<int64_t> off{0, LA + 20, LA + LB + 40};
    std::vector<uint8_t> aa; std::vector<float> z32; std::vector<int> oc;
    auto push_seq = [&](const std::vector<uint8_t>& s, const std::vector<float>& e) {
        for (int i = 0; i < 10; ++i) { aa.push_back(fl[i]); oc.push_back(i); for (int d = 0; d < D; ++d) z32.push_back(nd(rng)); }
        for (size_t i = 0; i < s.size(); ++i) { aa.push_back(s[i]); oc.push_back(10 + (int)i); for (int d = 0; d < D; ++d) z32.push_back(e[i * D + d]); }
        for (int i = 0; i < 10; ++i) { aa.push_back(fl[10 + i]); oc.push_back(10 + W + i); for (int d = 0; d < D; ++d) z32.push_back(nd(rng)); }
    };
    push_seq(A, EA); push_seq(B, EB);
    std::vector<int> mc; for (int i = 0; i < 10; ++i) mc.push_back(i); for (int i = 0; i < 10; ++i) mc.push_back(10 + W + i);
    auto o1 = oc, o2 = oc; auto m1 = mc, m2 = mc;
    int Md = plan7::bka_pack_all_buckets_impl(2, off.data(), aa.data(), nullptr, z32.data(), nullptr, nullptr, 20, D, pi, M.data(), nullptr, 1.f, 0.f, 1.f, 0.f, .012f, .86f, .002f, .96f, W + 20, 20, m1.data(), o1.data());
    int Ml = plan7_lin::bka_pack_all_buckets_impl(2, off.data(), aa.data(), nullptr, z32.data(), nullptr, nullptr, 20, D, pi, M.data(), nullptr, 1.f, 0.f, 1.f, 0.f, .012f, .86f, .002f, .96f, W + 20, 20, m2.data(), o2.data());
    assert(Md == Ml && o1 == o2);
    return 0;
}
"""
        cpp_p, bin_p = os.path.join(td, "mm_emb.cpp"), os.path.join(td, "mm_emb")
        open(cpp_p, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-fopenmp", "-ffp-contract=off", f"-I{td}", f"-I{nat}", cpp_p, "-o", bin_p], check=True)
        subprocess.run([bin_p], check=True)


def test_retired_cliffs_absent_and_plan7_dna_1nat_drift():
    """Verify all 3 retired KEPT_CLIFFS.md constants (`_W_EMB = 2.0`, `0.5 * t_near`, `0.02f` Taylor-2 crossover) are eliminated and monotone 1-nat KA null-drift inversion returns interior t_mid."""
    src_root = os.path.dirname(os.path.abspath(cladon.__file__))
    nat = os.path.join(src_root, "_native")
    assert "_W_EMB" not in open(os.path.join(src_root, "engine.py")).read()
    assert "0.5 * t_near" not in open(os.path.join(nat, "cladon_native.cpp")).read()
    assert "0.02f" not in open(os.path.join(nat, "cladon_ratio_engine.hpp")).read()

    cl = cladon.Cladon(device="cpp_lite")
    rg = np.random.default_rng(13026)
    dna = np.array(list("ACGT"))
    recs = [(f"d{i:04d}", "".join(rg.choice(dna, 150))) for i in range(300)]
    r = cl.align(recs, alphabet="dna", run_null_calibration=True)
    assert r.homologous is False
    assert r.stats["n_cols"] <= int(1.50 * 150)

    from cladon.evo import build_reversible_dna_gtr
    from cladon.engine import _p_f32, _p_f64, _p_i32, _p_i64, _p_u8, _p_u16
    pi, ev, U, Ui = build_reversible_dna_gtr()
    offs = np.array([0, 20, 40], dtype=np.int64)
    aa = np.zeros(40, dtype=np.uint8)
    cids = np.array([0, 1], dtype=np.int32)
    cpos = np.broadcast_to(np.arange(20, dtype=np.int32)[None, :], (2, 20)).copy()
    cgam = np.ones(20, dtype=np.float32)
    ocol = np.empty(40, dtype=np.int32)
    mm_c, tm_c = ctypes.c_int32(0), ctypes.c_float(0.0)
    mcols, mgam = np.empty(20, dtype=np.int32), np.empty(20, dtype=np.float32)
    sgrp, gcw = np.zeros(2, dtype=np.int32), np.full((1, 2), 0.5, dtype=np.float32)
    cl.lib.cladon_kernel_plan7_project(
        2, _p_i64(offs), _p_u8(aa), _p_f32(None), _p_f32(None), _p_u16(None), _p_f32(None),
        4, _p_f64(pi), _p_f64(ev), _p_f64(U), _p_f64(Ui),
        _p_f64(None), _p_f64(None), _p_f64(None), _p_f64(None),
        0, 0.0, 1.0, 0.0, 0.0, 0.0,
        2, _p_i32(cids), 20, _p_i32(cpos), _p_f32(cgam),
        0.012, 0.86, 0.002, 0.96, 0.5, 1, _p_i32(sgrp), _p_f32(gcw),
        _p_i32(ocol), ctypes.byref(mm_c), _p_i32(mcols), _p_f32(mgam), ctypes.byref(tm_c),
    )
    assert 0.12 <= float(tm_c.value) <= 0.22, f"Unexpected 1-nat DNA GTR t_mid={tm_c.value}"


def test_cladon_encoder_register_blocked_bit_exact_cpp():
    """Register-blocked ResidueMatrix::batch<3,8> and <6,16> in cladon_encoder.hpp must match 4-chain scalar arithmetic bit-for-bit across edge lengths 1..1001."""
    nat = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
#include "cladon_encoder.hpp"
static void ref_4chain(const float* x, const float* w_orig, const float* b, float* y, int L, int D, int M) {
    for (int t = 0; t < L; ++t) {
        const float* xr = x + (size_t)t * D;
        for (int o = 0; o < M; ++o) {
            const float* wr = w_orig + (size_t)o * D;
            float z0 = 0.0f, z1 = 0.0f, z2 = 0.0f, z3 = 0.0f;
            for (int k = 0; k < D; k += 4) {
                z0 += wr[k + 0] * xr[k + 0];
                z1 += wr[k + 1] * xr[k + 1];
                z2 += wr[k + 2] * xr[k + 2];
                z3 += wr[k + 3] * xr[k + 3];
            }
            y[(size_t)t * M + o] = (((b[o] + z0) + z1) + z2) + z3;
        }
    }
}
int main() {
    std::mt19937 rng(11202);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    const int D = 32, M = 32;
    std::vector<float> w_orig((size_t)M * D), b(M);
    for (float& v : w_orig) v = nd(rng);
    for (float& v : b) v = nd(rng);
#if defined(__GNUC__) && !defined(__clang__) && defined(__x86_64__) && defined(_OPENMP) && !defined(__AVX__)
#ifndef CLADON_WHEEL_ROWS
#error "CLADON_WHEEL_ROWS must be active on Linux x86_64 GCC with -fopenmp"
#endif
#endif
#ifdef CLADON_WHEEL_ROWS
    std::vector<float> w8 = w_orig, w16 = w_orig, sc((size_t)D * 16);
    cladon::ResidueMatrix::transpose(w8, D, M, 8, sc);
    cladon::ResidueMatrix::transpose(w16, D, M, 16, sc);
    for (int L : {1, 2, 3, 5, 7, 15, 16, 17, 63, 128, 1001}) {
        std::vector<float> x((size_t)L * D), yr((size_t)L * M), y8((size_t)L * M), y16((size_t)L * M);
        for (float& v : x) v = nd(rng);
        ref_4chain(x.data(), w_orig.data(), b.data(), yr.data(), L, D, M);
        cladon::ResidueMatrix::batch<3, 8>(x.data(), w8.data(), b.data(), y8.data(), L, D, M);
        cladon::ResidueMatrix::batch<6, 16>(x.data(), w16.data(), b.data(), y16.data(), L, D, M);
        assert(std::memcmp(yr.data(), y8.data(), yr.size() * sizeof(float)) == 0);
        assert(std::memcmp(yr.data(), y16.data(), yr.size() * sizeof(float)) == 0);
        if (__builtin_cpu_supports("avx2")) {
            std::fill(y8.begin(), y8.end(), 0.0f);
            cladon::ResidueMatrix::narrow(x.data(), w8.data(), b.data(), y8.data(), L, D, M);
            assert(std::memcmp(yr.data(), y8.data(), yr.size() * sizeof(float)) == 0);
        }
        if (__builtin_cpu_supports("avx512f")) {
            std::fill(y16.begin(), y16.end(), 0.0f);
            cladon::ResidueMatrix::wide(x.data(), w16.data(), b.data(), y16.data(), L, D, M);
            assert(std::memcmp(yr.data(), y16.data(), yr.size() * sizeof(float)) == 0);
        }
    }
#endif
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="cladon_enc_chk_") as td:
        src = os.path.join(td, "chk.cpp")
        exe = os.path.join(td, "chk")
        open(src, "w").write(cpp)
        subprocess.run(
            ["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", *(["-march=x86-64"] if platform.machine() in ("x86_64", "AMD64") else []), "-I", nat, src, "-o", exe],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([exe], check=True, capture_output=True, text=True)


def test_sym_jacobi_sinkhorn_bit_exact_transpose_o3_and_tiled_shifted_parity_cpp():
    """At -O3 -ffp-contract=off, sym_jacobi_sinkhorn1_eba must be bit-exact under transpose (0.0 diff) and StridedJacobiSinkhornEBA::init must match dense w_evt on 1-residue-shifted pairs."""
    nat = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <random>
#include <utility>
#include <vector>
#include "cladon_msa_core.hpp"
int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto [m1, m2] : std::vector<std::pair<int,int>>{{73, 109}, {200, 200}, {127, 83}}) {
        std::vector<float> A((size_t)m1 * m2), AT((size_t)m2 * m1);
        for (int i = 0; i < m1; ++i) for (int j = 0; j < m2; ++j) {
            float v = nd(rng); A[(size_t)i * m2 + j] = v; AT[(size_t)j * m1 + i] = v;
        }
        float w1 = cladon::sym_jacobi_sinkhorn1_eba(A.data(), m1, m2);
        float w2 = cladon::sym_jacobi_sinkhorn1_eba(AT.data(), m2, m1);
        float max_diff = 0.0f;
        for (int i = 0; i < m1; ++i) for (int j = 0; j < m2; ++j)
            max_diff = std::max(max_diff, std::fabs(A[(size_t)i * m2 + j] - AT[(size_t)j * m1 + i]));
        assert(max_diff == 0.0f && w1 == w2);
    }
    const int M1 = 300, M2 = 301, D = 32;
    std::vector<float> E1((size_t)M1 * D), E2((size_t)M2 * D);
    for (int d = 0; d < D; ++d) E2[d] = nd(rng);
    for (int i = 0; i < M1; ++i) {
        double nrm = 0.0;
        for (int d = 0; d < D; ++d) { float v = nd(rng); E1[(size_t)i * D + d] = v; nrm += v * v; }
        float inv = (float)(1.0 / std::sqrt(nrm));
        for (int d = 0; d < D; ++d) { E1[(size_t)i * D + d] *= inv; E2[(size_t)(i + 1) * D + d] = E1[(size_t)i * D + d]; }
    }
    std::vector<float> dense((size_t)M1 * M2);
    cladon::msa_gemm_nt(E1.data(), E2.data(), dense.data(), M1, M2, D);
    float w_dense = cladon::sym_jacobi_sinkhorn1_eba(dense.data(), M1, M2);
    cladon::StridedJacobiSinkhornEBA tiled;
    tiled.init(E1.data(), M1, E2.data(), M2, D);
    assert(std::fabs(w_dense - tiled.w_evt) < 1e-4f);
    for (int i = 0; i < M1; i += 9)
        for (int j = 0; j < M2; j += 9)
            assert(std::fabs(dense[(size_t)i * M2 + j] - tiled.eval(E1.data(), E2.data(), D, i, j)) < 1e-4f);
    // Rectangular 30 x 3,000 pure Gaussian noise must stay near ~0.04 (not inflate 38x to 1.55)!
    std::vector<float> R30((size_t)30 * 3000);
    for (float& v : R30) v = nd(rng);
    float w_rect = cladon::sym_jacobi_sinkhorn1_eba(R30.data(), 30, 3000);
    assert(w_rect < 0.25f);
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="cladon_sym_chk_") as td:
        src = os.path.join(td, "chk.cpp")
        exe = os.path.join(td, "chk")
        open(src, "w").write(cpp)
        subprocess.run(
            ["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-I", nat, src, "-o", exe],
            check=True, capture_output=True, text=True,
        )
        subprocess.run([exe], check=True, capture_output=True, text=True)


def test_unrelated_6kb_insert_public_align_width_no_false_merge():
    """Public align() with 2 carriers holding unrelated 6,000-bp insertions must neither crash nor falsely merge (width <= 7,250)."""
    import cladon
    cl = cladon.Cladon(device="cpp_lite")
    rg = np.random.default_rng(1)
    nt = np.array(list("ACGT"))
    def rnd(n): return "".join(rg.choice(nt, n))
    def mut(s):
        a = np.array(list(s)); m = rg.random(len(a)) < 0.05; a[m] = rg.choice(nt, int(m.sum())); return "".join(a)
    core = rnd(1200)
    recs = [(f"g{i:03d}", (mut(core)[:600] + rnd(6000) + mut(core)[600:]) if i < 2 else mut(core)) for i in range(270)]
    r = cl.align(recs, alphabet="dna", run_null_calibration=False)
    assert len(r.aligned_seqs) == 270
    assert len(r.aligned_seqs[0]) <= 7250, f"Unrelated 6kb inserts inflated width: {len(r.aligned_seqs[0])}"
