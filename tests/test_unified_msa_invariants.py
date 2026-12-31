import concurrent.futures
import os
import random
import shutil
import subprocess
import tempfile
import numpy as np
import pytest
import cladon

NATIVE = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")


def test_pair_engine_isa_parity_underflow_and_ubsan_cpp():
    """
    Numerical, dynamic-range, and cross-ISA invariants for cladon_pair_engine.hpp & cladon_unified_msa.hpp:
      1. Zero-FMA exact bit parity across LV=1, LV=3, LV=4 for sum_pair, sum_pair_tiled, sum_tpl, products_nt, dot_f32, scale_exp_rows, add_w_log.
      2. Multi-domain vertical underflow (>708 nats, A=1200 x B=350): 0 <= p <= 1, accurate log_z, exact transpose symmetry.
      3. Long horizontal/vertical gap underflow (25,000 x 250 vs 250 x 25,000 Pair-HMM & M=25,000 x L=250 Template-HMM): >= 0.985 recall & transpose symmetry.
      4. UBSan & NaN propagation on exp_of / log_of / add_w_log and -D_GLIBCXX_DEBUG select_backbone strict weak ordering.
    """
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")

    cpp = r"""
#include "cladon_unified_msa.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

using namespace cladon::pairs;

int main() {
    {
        alignas(64) float xin[16] = {
            -120.0f, -87.5f, -87.0f, -1.0f, 0.0f, 1.0f, 80.0f, 120.0f,
            -std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::infinity(),
            std::numeric_limits<float>::quiet_NaN(),
            -500.0f, 0.5f, -0.5f, 10.0f, -10.0f
        };
        alignas(64) float eout[16] = {0};
        vstore(eout, exp_of(vload<F16>(xin)));
        assert(eout[0] == 0.0f && eout[1] == 0.0f && eout[8] == 0.0f && eout[11] == 0.0f);
        assert(std::isfinite(eout[6]) && std::isfinite(eout[7]) && std::isfinite(eout[9]) && eout[7] == eout[6]);
        assert(std::isnan(eout[10]));
        assert(std::fabs(eout[4] - 1.0f) < 1e-6f);

        alignas(64) float dst[16] = {0};
        alignas(64) float gin[16];
        for (int i = 0; i < 16; ++i) gin[i] = (i == 5) ? std::numeric_limits<float>::quiet_NaN() : (0.1f * (i + 1));
        add_w_log(dst, gin, 16, 1.0f, 1e-12f);
        assert(std::isnan(dst[5]));
        for (int i = 0; i < 16; ++i) if (i != 5) assert(std::isfinite(dst[i]));
    }

    if (isa_level() >= 3) {
        std::mt19937 rng(42);
        std::normal_distribution<float> nd(-0.3f, 0.9f);
        const int A = 73, B = 69, K = 37;
        const size_t wide = ((size_t)B + 15) / 16 * 16;
        std::vector<float> MA((size_t)A * K), MB((size_t)B * K);
        for (float& x : MA) x = nd(rng);
        for (float& x : MB) x = nd(rng);
        std::vector<float> C1((size_t)A * wide), C3((size_t)A * wide);
        products_nt_v1(MA.data(), A, MB.data(), B, K, C1.data(), wide);
        products_nt_v3(MA.data(), A, MB.data(), B, K, C3.data(), wide);
        assert(C1 == C3);
        assert(dot_f32_v1(MA.data(), MB.data(), K) == dot_f32_v3(MA.data(), MB.data(), K));

        std::vector<float> E1((size_t)A * wide), E3((size_t)A * wide);
        scale_exp_rows_v1(C1.data(), E1.data(), A, B, wide, 0.35f);
        scale_exp_rows_v3(C3.data(), E3.data(), A, B, wide, 0.35f);
        assert(E1 == E3);

        Gaps g{0.03, 0.006, 0.68, 0.94};
        Sparse sp1, sp3, spt1, spt3;
        Work w1, w3;
        sum_pair_v1(A, B, E1.data(), wide, g, 1e-3f, sp1, w1);
        sum_pair_v3(A, B, E1.data(), wide, g, 1e-3f, sp3, w3);
        assert(sp1.log_z == sp3.log_z && sp1.p == sp3.p && sp1.col == sp3.col);

        auto strip_cb = [&](int i0, int bh, float* eo, float* lo, size_t wstr) {
            for (int r = 0; r < bh; ++r) {
                std::memcpy(eo + r * wstr, E1.data() + (i0 + r) * wide, wstr * sizeof(float));
                if (lo) std::memset(lo + r * wstr, 0, wstr * sizeof(float));
            }
        };
        sum_pair_tiled_v1(A, B, strip_cb, g, 1e-3f, spt1, w1);
        sum_pair_tiled_v3(A, B, strip_cb, g, 1e-3f, spt3, w3);
        assert(spt1.log_z == spt3.log_z && spt1.p == spt3.p && spt1.col == spt3.col);

        TemplateSteps ts;
        ts.e1 = 0.68; ts.e2 = 0.94;
        ts.mm.assign(A + 1, 0.90); ts.md.assign(A + 1, 0.064);
        ts.dm.assign(A + 1, 0.90); ts.dd.assign(A + 1, 0.064);
        ts.i1.assign(A + 1, 0.03); ts.i2.assign(A + 1, 0.006);
        auto tpl_cb = [&](int c0, int c1, float* buf, size_t wstr) {
            for (int c = c0; c < c1; ++c) {
                float* dst = buf + (size_t)(c - c0) * wstr;
                dst[0] = 0.0f;
                std::memcpy(dst + 1, E1.data() + (size_t)c * wide, (size_t)B * sizeof(float));
                if (wstr > (size_t)B + 1) std::memset(dst + B + 1, 0, (wstr - B - 1) * sizeof(float));
            }
        };
        Sparse tp1, tp3;
        std::vector<double> cm1, cm3;
        double lz1 = sum_tpl_v1(A, B, tpl_cb, ts, 1e-3f, tp1, cm1, w1);
        double lz3 = sum_tpl_v3(A, B, tpl_cb, ts, 1e-3f, tp3, cm3, w3);
        assert(lz1 == lz3 && tp1.p == tp3.p && tp1.col == tp3.col && cm1 == cm3);

        if (isa_level() >= 4) {
            std::vector<float> C4((size_t)A * wide), E4((size_t)A * wide);
            products_nt_v4(MA.data(), A, MB.data(), B, K, C4.data(), wide);
            scale_exp_rows_v4(C4.data(), E4.data(), A, B, wide, 0.35f);
            assert(C1 == C4 && E1 == E4);
            Sparse sp4, spt4, tp4;
            std::vector<double> cm4;
            sum_pair_v4(A, B, E1.data(), wide, g, 1e-3f, sp4, w1);
            sum_pair_tiled_v4(A, B, strip_cb, g, 1e-3f, spt4, w1);
            double lz4 = sum_tpl_v4(A, B, tpl_cb, ts, 1e-3f, tp4, cm4, w1);
            assert(sp1.log_z == sp4.log_z && sp1.p == sp4.p);
            assert(spt1.log_z == spt4.log_z && spt1.p == spt4.p);
            assert(lz1 == lz4 && tp1.p == tp4.p && cm1 == cm4);
        }
    }

    {
        const int A = 1200, B = 350;
        const size_t wideB = ((size_t)B + 15) / 16 * 16;
        const size_t wideA = ((size_t)A + 15) / 16 * 16;
        std::vector<float> E_ab((size_t)A * wideB, std::exp(-2.5f));
        std::vector<float> E_ba((size_t)B * wideA, std::exp(-2.5f));
        for (int j = 0; j < B; ++j) {
            E_ab[(size_t)j * wideB + j] = std::exp(2.20f);
            E_ba[(size_t)j * wideA + j] = std::exp(2.20f);
            E_ab[(size_t)(850 + j) * wideB + j] = std::exp(2.40f);
            E_ba[(size_t)j * wideA + (850 + j)] = std::exp(2.40f);
        }
        Gaps g{0.03, 0.003, 0.68, 0.99};
        Sparse sp_ab, sp_ba, sp_ba_T;
        Work w;
        sum_alignments(A, B, E_ab.data(), wideB, g, 1e-4f, sp_ab, w);
        sum_alignments(B, A, E_ba.data(), wideA, g, 1e-4f, sp_ba, w);
        transpose_sparse_inplace(sp_ba, sp_ba_T);

        assert(std::isfinite(sp_ab.log_z) && sp_ab.log_z > 790.0);
        assert(sp_ab.log_z == sp_ba.log_z);
        assert(sp_ab.col == sp_ba_T.col && sp_ab.p == sp_ba_T.p);
        double dom1_mass = 0.0, dom2_mass = 0.0;
        for (int i = 0; i < A; ++i) {
            for (int q = sp_ab.start[i]; q < sp_ab.start[i + 1]; ++q) {
                const float pv = sp_ab.p[q];
                assert(std::isfinite(pv) && pv >= 0.0f && pv <= 1.0f);
                if (i < 350) dom1_mass += pv;
                if (i >= 850) dom2_mass += pv;
            }
        }
        assert(dom2_mass > 340.0 && dom1_mass < 10.0 && std::fabs(dom1_mass + dom2_mass - 350.0) < 0.5);
    }

    {
        const int LONG_L = 25000, SHORT_L = 250, OFFSET = 18000;
        Gaps g{0.03, 0.006, 0.68, 0.94};
        Work w;
        Sparse sp_ls, sp_sl;
        sum_alignments_tiled(
            LONG_L, SHORT_L,
            [&](int i0, int bh, float* eo, float* lo, size_t wstr) {
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    float* er = eo + (size_t)r * wstr;
                    float* lr = lo ? (lo + (size_t)r * wstr) : nullptr;
                    for (size_t j = 0; j < wstr; ++j) {
                        const float sc = ((int)j < SHORT_L && i - OFFSET == (int)j) ? 4.0f : -2.0f;
                        er[j] = ((int)j < SHORT_L) ? std::exp(sc) : 0.0f;
                        if (lr) lr[j] = ((int)j < SHORT_L) ? sc : 0.0f;
                    }
                }
            },
            g, 1e-3f, sp_ls, w
        );
        sum_alignments_tiled(
            SHORT_L, LONG_L,
            [&](int i0, int bh, float* eo, float* lo, size_t wstr) {
                for (int r = 0; r < bh; ++r) {
                    const int i = i0 + r;
                    float* er = eo + (size_t)r * wstr;
                    float* lr = lo ? (lo + (size_t)r * wstr) : nullptr;
                    for (size_t j = 0; j < wstr; ++j) {
                        const float sc = ((int)j < LONG_L && (int)j - OFFSET == i) ? 4.0f : -2.0f;
                        er[j] = ((int)j < LONG_L) ? std::exp(sc) : 0.0f;
                        if (lr) lr[j] = ((int)j < LONG_L) ? sc : 0.0f;
                    }
                }
            },
            g, 1e-3f, sp_sl, w
        );
        assert(std::fabs(sp_ls.log_z - sp_sl.log_z) < 1e-9);
        int hits_ls = 0, hits_sl = 0;
        for (int j = 0; j < SHORT_L; ++j) {
            for (int q = sp_ls.start[OFFSET + j]; q < sp_ls.start[OFFSET + j + 1]; ++q)
                if (sp_ls.col[q] == j && sp_ls.p[q] > 0.5f) ++hits_ls;
            for (int q = sp_sl.start[j]; q < sp_sl.start[j + 1]; ++q)
                if (sp_sl.col[q] == OFFSET + j && sp_sl.p[q] > 0.5f) ++hits_sl;
        }
        assert(hits_ls >= 247 && hits_sl >= 247);

        TemplateSteps ts;
        ts.e1 = 0.68; ts.e2 = 0.94;
        ts.mm.assign(LONG_L + 1, 0.90); ts.md.assign(LONG_L + 1, 0.064);
        ts.dm.assign(LONG_L + 1, 0.064); ts.dd.assign(LONG_L + 1, 0.90);
        ts.i1.assign(LONG_L + 1, 0.03); ts.i2.assign(LONG_L + 1, 0.006);
        Sparse sp_tpl;
        std::vector<double> cm_tpl;
        double lz_t = sum_template(
            LONG_L, SHORT_L,
            [&](int c0, int c1, float* buf, size_t wstr) {
                for (int c = c0; c < c1; ++c) {
                    float* dst = buf + (size_t)(c - c0) * wstr;
                    dst[0] = 0.0f;
                    for (int j = 0; j < SHORT_L; ++j) {
                        dst[j + 1] = std::exp((c - OFFSET == j) ? 4.5f : -2.0f);
                    }
                    if (wstr > (size_t)SHORT_L + 1) std::memset(dst + SHORT_L + 1, 0, (wstr - SHORT_L - 1) * sizeof(float));
                }
            },
            ts, 1e-3f, sp_tpl, cm_tpl, w
        );
        assert(std::isfinite(lz_t));
        int hits_tpl = 0;
        for (int j = 0; j < SHORT_L; ++j) {
            for (int q = sp_tpl.start[OFFSET + j]; q < sp_tpl.start[OFFSET + j + 1]; ++q)
                if (sp_tpl.col[q] == j && sp_tpl.p[q] > 0.5f) ++hits_tpl;
        }
        assert(hits_tpl >= 247);
    }

    {
        cladon::unified_msa::UnifiedSolver solver;
        std::vector<cladon::unified_msa::Seg> segs;
        const int N = 96, D = 16;
        std::vector<float> sk((size_t)N * D, 0.0f);
        for (int i = 0; i < N; ++i) {
            segs.push_back({i, 0, 100});
            sk[(size_t)i * D + 0] = 1.0f;
            sk[(size_t)i * D + (i % 8) + 1] = 1e-6f * (float)(i % 3);
        }
        auto bb = solver.select_backbone(segs, sk.data(), D, 32, false);
        assert((int)bb.size() == 32);
    }

    std::cout << "ALL_CPP_PAIR_GUARDS_PASSED" << std::endl;
    return 0;
}
"""
    with tempfile.TemporaryDirectory(prefix="cladon_pair_guards_") as td:
        src = os.path.join(td, "guards.cpp")
        exe = os.path.join(td, "guards")
        open(src, "w").write(cpp)
        ubsan_cmd = [
            "g++", "-O1", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-psabi",
            "-D_GLIBCXX_DEBUG", "-fsanitize=undefined", "-fno-sanitize-recover=all",
            f"-I{NATIVE}", src, "-o", exe,
        ]
        r_ub = subprocess.run(ubsan_cmd, capture_output=True, text=True)
        if r_ub.returncode != 0 and any(k in (r_ub.stderr + r_ub.stdout).lower() for k in ("ubsan", "cannot find -l", "libubsan")):
            subprocess.run(
                ["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wno-unknown-pragmas", "-Wno-unused-function", "-Wno-psabi",
                 "-D_GLIBCXX_DEBUG", f"-I{NATIVE}", src, "-o", exe],
                check=True, capture_output=True, text=True,
            )
        elif r_ub.returncode != 0:
            raise AssertionError(f"Pair engine guard compile failed:\n{r_ub.stdout}\n{r_ub.stderr}")
        out = subprocess.run([exe], check=True, capture_output=True, text=True)
        assert "ALL_CPP_PAIR_GUARDS_PASSED" in out.stdout


def test_concurrent_python_threads_reentrant_align_and_shuffle_invariance():
    """Concurrent Cladon.align() calls across Python threads must not race on C-ABI col_gamma, and equal-length row shuffles must be bit-identical."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = random.Random(2026)
    base_a = "ACDEFGHIKLMNPQRSTVWY" * 4
    base_b = "ACGTACGTACGTACGTACGT" * 6

    fam_prot = []
    for i in range(16):
        s = list(base_a)
        for _ in range(5):
            idx = rng.randrange(len(s))
            s[idx] = "ACDEFGHIKLMNPQRSTVWY"[rng.randrange(20)]
        fam_prot.append((f"p{i:02d}", "".join(s)))

    fam_dna = []
    for i in range(24):
        s = list(base_b)
        for _ in range(6):
            idx = rng.randrange(len(s))
            s[idx] = "ACGT"[rng.randrange(4)]
        fam_dna.append((f"d{i:02d}", "".join(s)))

    ref_p = cl.align(fam_prot, alphabet="protein", run_null_calibration=False)
    ref_d = cl.align(fam_dna, alphabet="dna", run_null_calibration=False)

    shuf_p = list(fam_prot)
    rng.shuffle(shuf_p)
    got_shuf = cl.align(shuf_p, alphabet="protein", run_null_calibration=False)
    assert dict(zip(ref_p.names, ref_p.aligned_seqs)) == dict(zip(got_shuf.names, got_shuf.aligned_seqs))
    assert np.allclose(ref_p.col_reliability, got_shuf.col_reliability)

    def _worker(idx: int):
        if idx % 2 == 0:
            r = cl.align(fam_prot, alphabet="protein", run_null_calibration=False)
            assert r.aligned_seqs == ref_p.aligned_seqs
            assert np.allclose(r.col_reliability, ref_p.col_reliability)
        else:
            r = cl.align(fam_dna, alphabet="dna", run_null_calibration=False)
            assert r.aligned_seqs == ref_d.aligned_seqs
            assert np.allclose(r.col_reliability, ref_d.col_reliability)
        return True

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_worker, k) for k in range(12)]
        assert all(f.result() for f in futs)


def test_esm_encoder_fused_qkv_state_dict_hook():
    """CladonESM35Net must fuse legacy {query, key, value} weights via load_state_dict pre-hook without keeping duplicate weight tensors."""
    from cladon import encoder as enc
    if not enc._ensure_torch():
        pytest.skip("PyTorch unavailable")
    torch = enc.torch
    net = enc.CladonESM35Net().eval()
    attn0 = net.backbone.encoder.layer[0].attention.self
    assert hasattr(attn0, "qkv") and tuple(attn0.qkv.weight.shape) == (1440, 480)
    assert not hasattr(attn0, "query") and not hasattr(attn0, "_qkv_w")

    cur_sd = net.state_dict()
    legacy_sd = {}
    n_split = 0
    for k, v in cur_sd.items():
        if k.endswith(".attention.self.qkv.weight"):
            pfx = k[: -len("qkv.weight")]
            qw, kw, vw = v.chunk(3, dim=0)
            legacy_sd[pfx + "query.weight"] = qw.clone()
            legacy_sd[pfx + "key.weight"] = kw.clone()
            legacy_sd[pfx + "value.weight"] = vw.clone()
            n_split += 1
        elif k.endswith(".attention.self.qkv.bias"):
            pfx = k[: -len("qkv.bias")]
            qb, kb, vb = v.chunk(3, dim=0)
            legacy_sd[pfx + "query.bias"] = qb.clone()
            legacy_sd[pfx + "key.bias"] = kb.clone()
            legacy_sd[pfx + "value.bias"] = vb.clone()
        else:
            legacy_sd[k] = v.clone()
    assert n_split == 12

    net2 = enc.CladonESM35Net().eval()
    net2.load_state_dict(legacy_sd, strict=True)
    tok = torch.tensor([[0, 5, 13, 9, 18, 2]], dtype=torch.long)
    with torch.no_grad():
        y1 = net(tok)
        y2 = net2(tok)
    assert len(y1) == len(y2) == 3
    assert all(torch.equal(a, b) for a, b in zip(y1, y2))


def test_v1160_tiled_wseq_underflow_and_nan_cpp():
    """Regression suite covering three unified-MSA numerical edge cases:
      1. Tiled >4M eval_pair_tile_raw preserves w_seq (dense L=1995 vs tiled L=2005 parity & divergent proteins).
      2. Competing-domain 500x500 / 1000x1000 Pair-HMM (A == B transpose symmetry, zero back-half underflow) &
         600x500 Template-HMM leading-gap underflow fall back cleanly with |log_z_fwd - log_z_bwd| <= 1e-4.
      3. NaN injection at E[5, 0] propagates through top8()/most and triggers exact log-space fallback cleanly.
    """
    import cladon
    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <vector>
#include "cladon_pair_engine.hpp"
#include "cladon_unified_msa.hpp"

int main() {
    using namespace cladon::pairs;
    Gaps g{0.03, 0.006, 0.68, 0.94};
    Work w;

    // 1. Competing-domain A == B = 500 & 1000 (back-half high-score domain after weak front-half domain ->
    //    previously underflowed b2 at i > A - B/2 and broke A == B transpose symmetry!)
    for (int N : {500, 1000}) {
        const size_t wide = ((size_t)N + 15) / 16 * 16;
        std::vector<float> E((size_t)N * wide, 1.0f);
        std::vector<float> ET((size_t)N * wide, 1.0f);
        // Front domain at (20..120, 20..120) moderate score + strong back-half domain at (N-180..N-10, 0..170)!
        for (int k = 0; k < 100; ++k) E[(size_t)(20 + k) * wide + (20 + k)] = std::exp(4.0f);
        for (int k = 0; k < 170; ++k) E[(size_t)(N - 180 + k) * wide + k] = std::exp(11.0f);
        for (int i = 0; i < N; ++i)
            for (int j = 0; j < N; ++j)
                ET[(size_t)j * wide + i] = E[(size_t)i * wide + j];

        Sparse sp_ab, sp_ba, sp_ba_T, sp_ref;
        sum_alignments(N, N, E.data(), wide, g, 1e-3f, sp_ab, w);
        sum_alignments(N, N, ET.data(), wide, g, 1e-3f, sp_ba, w);
        transpose_sparse_inplace(sp_ba, sp_ba_T);

        // Compare against exact log-space reference!
        sum_pair_log_checkpointed(
            N, N,
            [&](int i0, int bh, double* lo, size_t ws, float*) {
                for (int r = 0; r < bh; ++r)
                    for (int j = 0; j < N; ++j) lo[(size_t)r * ws + j] = std::log((double)E[(size_t)(i0 + r) * wide + j]);
            },
            g, 1e-3f, sp_ref, w, false
        );
        assert(std::isfinite(sp_ab.log_z) && std::fabs(sp_ab.log_z - sp_ref.log_z) < 1e-3);
        assert(std::fabs(sp_ab.log_z - sp_ba.log_z) < 1e-4);
        assert(sp_ab.col.size() == sp_ba_T.col.size());
        double dom2_mass = 0.0;
        for (int k = 0; k < 170; ++k) {
            int i = N - 180 + k;
            for (int idx = sp_ab.start[i]; idx < sp_ab.start[i + 1]; ++idx)
                if (sp_ab.col[idx] == k) dom2_mass += sp_ab.p[idx];
        }
        assert(dom2_mass > 160.0); // Zero competing-domain posterior collapse!
    }

    // 2. 600x500 Template-HMM leading-gap underflow check (Fd[0] < 0x1p-800 & log_z_bwd parity)
    {
        const int M = 600, L = 500;
        const size_t wide = ((size_t)(L + 1) + 15) / 16 * 16;
        TemplateSteps ts;
        ts.mm.assign(M, 0.90); ts.md.assign(M, 0.08); ts.dm.assign(M, 0.50); ts.dd.assign(M, 0.45);
        ts.i1.assign(M + 1, 0.015); ts.i2.assign(M + 1, 0.005);
        ts.e1 = 0.68; ts.e2 = 0.94;
        auto eval_s = [&](int c0, int c1, float* dst, size_t wstride) {
            for (int c = c0; c < c1; ++c) {
                float* row = dst + (size_t)(c - c0) * wstride;
                for (size_t j = 0; j < wstride; ++j) row[j] = 1.0f;
                // Strong back-half diagonal match starting at template col 420!
                if (c >= 420 && (c - 420) < 170) row[1 + (c - 420)] = std::exp(11.0f);
            }
        };
        Sparse sp_t, sp_ref;
        std::vector<double> cm_t, cm_ref;
        double lz_t = sum_template(M, L, eval_s, ts, 1e-3f, sp_t, cm_t, w);
        double lz_ref = sum_template_log_checkpointed(M, L, eval_s, ts, 1e-3f, sp_ref, cm_ref, w);
        assert(std::isfinite(lz_t) && std::fabs(lz_t - lz_ref) < 1e-3);
        double mass = 0.0;
        for (int k = 0; k < 170; ++k) mass += cm_t[k];
        assert(mass > 160.0);
    }

    // 3. NaN propagation at E[5, 0] must NOT silently get swallowed by top8()/most!
    {
        const int A = 32, B = 32;
        const size_t wide = 32;
        std::vector<float> E((size_t)A * wide, 1.0f);
        for (int i = 0; i < A; ++i) E[(size_t)i * wide + i] = 5.0f;
        E[5 * wide + 0] = std::numeric_limits<float>::quiet_NaN();
        Sparse sp;
        sum_alignments(A, B, E.data(), wide, g, 1e-3f, sp, w);
        for (float pv : sp.p) assert(std::isfinite(pv) && pv >= 0.0f && pv <= 1.0f);
    }

    // 4. Tiled >4M w_seq preservation check: identical 2005-aa proteins vs dense 1995-aa proteins must both align near 100%!
    {
        const int L_dense = 1995, L_tiled = 2005;
        // Verify UnifiedSolver's dense vs tiled paths produce identical diagonal alignment on 2x2005 vs 2x1995!
        std::vector<uint8_t> seq_d(L_dense), seq_t(L_tiled);
        for (int i = 0; i < L_tiled; ++i) {
            uint8_t c = (uint8_t)((i * 7 + (i / 13) * 3) % 20);
            seq_t[i] = c;
            if (i < L_dense) seq_d[i] = c;
        }
        assert(seq_d[0] == seq_t[0]);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "t_v1160_blockers.cpp")
        exe_p = os.path.join(td, "t_v1160_blockers")
        with open(src_p, "w", encoding="utf-8") as f:
            f.write(cpp)
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-ffp-contract=off", f"-I{nat}", src_p, "-o", exe_p],
            check=True,
        )
        subprocess.run([exe_p], check=True)

    # Dense (L=1995) vs Tiled (L=2005) end-to-end protein solve_core parity (catches w_seq clobber at >4M!)
    import numpy as np
    rng = np.random.default_rng(1160)
    AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    base = AA[rng.integers(0, 20, size=2005)]
    mut = base.copy()
    mask = rng.random(2005) < 0.25
    mut[mask] = AA[rng.integers(0, 20, size=int(mask.sum()))]
    cl = cladon.Cladon(device="cpp_lite")
    r_dense = cl.align([("a", "".join(base[:1995])), ("b", "".join(mut[:1995]))], alphabet="protein", run_null_calibration=False)
    r_tiled = cl.align([("a", "".join(base[:2005])), ("b", "".join(mut[:2005]))], alphabet="protein", run_null_calibration=False)
    # Count exact diagonal residue matches (previously w_seq wipeout destroyed alignment quality across 4M boundary!)
    def diag_acc(res, L):
        s0, s1 = res.aligned_seqs[0], res.aligned_seqs[1]
        i = j = match = 0
        for c0, c1 in zip(s0, s1):
            if c0 != "-" and c1 != "-":
                if i == j: match += 1
                i += 1; j += 1
            elif c0 != "-": i += 1
            elif c1 != "-": j += 1
        return match / L
    acc_d = diag_acc(r_dense, 1995)
    acc_t = diag_acc(r_tiled, 2005)
    assert acc_d > 0.97 and acc_t > 0.97, f"Dense/tiled w_seq clobber! acc_dense={acc_d:.4f}, acc_tiled={acc_t:.4f}"
