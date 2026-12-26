import os
import subprocess
import tempfile
import numpy as np
import cladon


def test_resample_gemm_edge_rows_and_widths_bit_exact_cpp():
    """Register-blocked 8x16 AVX2 resample_gemm_full must match scalar reference bit-for-bit across odd row counts (1..17) and widths (1..19)."""
    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
#include "cladon_pathml.hpp"
#include "cladon_ratio_engine.hpp"
#include "cladon_branch_support.hpp"
using namespace cladon::pathml;

template<int NCOLS>
static void run_case(std::mt19937& rng) {
    std::uniform_real_distribution<float> ud(-1.5f, 1.5f);
    std::uniform_int_distribution<int> id(0, 5);
    for (int rows : {1, 2, 7, 8, 9, 15, 16, 17}) {
        for (int width : {1, 2, 5, 13, 19}) {
            const int ldX = width + 3;
            std::vector<float> X((size_t)rows * ldX, 0.0f);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < width; ++c) X[(size_t)r * ldX + c] = ud(rng);
            std::vector<float> T((size_t)width * NCOLS);
            for (auto& v : T) v = (float)id(rng);
            std::vector<float> Y_ref((size_t)rows * NCOLS, 0.0f);
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < width; ++c)
                    for (int b = 0; b < NCOLS; ++b)
                        Y_ref[(size_t)r * NCOLS + b] += T[(size_t)c * NCOLS + b] * X[(size_t)r * ldX + c];
            std::vector<float> Y_got((size_t)rows * NCOLS, -99.0f);
            resample_gemm_full<NCOLS, false>(X.data(), ldX, T.data(), Y_got.data(), rows, width);
            assert(std::memcmp(Y_ref.data(), Y_got.data(), Y_ref.size() * sizeof(float)) == 0);
            std::vector<float> Y_acc = Y_ref;
            std::vector<float> Y_acc_ref = Y_ref;
            for (int r = 0; r < rows; ++r)
                for (int c = 0; c < width; ++c)
                    for (int b = 0; b < NCOLS; ++b)
                        Y_acc_ref[(size_t)r * NCOLS + b] += T[(size_t)c * NCOLS + b] * X[(size_t)r * ldX + c];
            resample_gemm_full<NCOLS, true>(X.data(), ldX, T.data(), Y_acc.data(), rows, width);
            assert(std::memcmp(Y_acc_ref.data(), Y_acc.data(), Y_acc_ref.size() * sizeof(float)) == 0);
        }
    }
}

int main() {
    std::mt19937 rng(2026);
    run_case<16>(rng);
    run_case<24>(rng);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "rg.cpp")
        exe = os.path.join(td, "rg")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-I", nat, src, "-o", exe], check=True)
        subprocess.run([exe], check=True)


def test_gt4m_shared_edge_channels_tiled_sink_cache_bit_exact_cpp():
    """SharedEdgeChannels::tiled_sink must cache O(L1+L2) tiled Jacobi-Sinkhorn EBA duals once for >4M protein pairs and match uncached scoring bit-for-bit (fails on v1.12.0)."""
    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cassert>
#include <cmath>
#include <random>
#include <vector>
#include "cladon_msa_core.hpp"
using namespace cladon;

int main() {
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const int L1 = 2050, L2 = 2055, D = 32, A = 20;
    std::vector<float> z1((size_t)L1 * D), z2((size_t)L2 * D);
    for (int i = 0; i < L1; ++i) {
        double n2 = 0.0;
        for (int d = 0; d < D; ++d) { float v = nd(rng); z1[(size_t)i * D + d] = v; n2 += v * v; }
        float inv = (float)(1.0 / std::sqrt(n2));
        for (int d = 0; d < D; ++d) { z1[(size_t)i * D + d] *= inv; if (i < L2) z2[(size_t)i * D + d] = z1[(size_t)i * D + d]; }
    }
    for (int i = L1; i < L2; ++i) for (int d = 0; d < D; ++d) z2[(size_t)i * D + d] = nd(rng);
    std::vector<uint8_t> aa1(L1), aa2(L2);
    for (int i = 0; i < L1; ++i) aa1[i] = (uint8_t)(i % A);
    for (int i = 0; i < L2; ++i) aa2[i] = (uint8_t)(i % A);
    std::vector<float> Mseq((size_t)A * A, -0.5f);
    for (int a = 0; a < A; ++a) Mseq[(size_t)a * A + a] = 2.0f;

    SharedEdgeChannels sh;
    build_shared_edge_channels(L1, L2, z1.data(), z2.data(), nullptr, nullptr, nullptr, nullptr, A, D, true, false, false, sh);
    assert(sh.has_tiled_sink && sh.s_emb.empty());

    BandedScores bs_cached, bs_uncached;
    compute_multichannel_scores_banded(
        L1, L2, aa1.data(), aa2.data(), nullptr, nullptr,
        z1.data(), z2.data(), nullptr, nullptr, nullptr, nullptr,
        Mseq.data(), A, nullptr, D, 1.0f, 0.0f, 1.0f, 0.0f,
        true, false, 64, 0, 0, bs_cached, &sh, false
    );
    compute_multichannel_scores_banded(
        L1, L2, aa1.data(), aa2.data(), nullptr, nullptr,
        z1.data(), z2.data(), nullptr, nullptr, nullptr, nullptr,
        Mseq.data(), A, nullptr, D, 1.0f, 0.0f, 1.0f, 0.0f,
        true, false, 64, 0, 0, bs_uncached, nullptr, false
    );
    assert(bs_cached.vals == bs_uncached.vals && bs_cached.beta_ka == bs_uncached.beta_ka);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "gt4m.cpp")
        exe = os.path.join(td, "gt4m")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-I", nat, src, "-o", exe], check=True)
        subprocess.run([exe], check=True)


def test_resampling_odr_abi_layout_matches_cpu_and_cuda_cpp():
    """struct Resampling must have identical sizeof and member offsets with and without CLADON_CUDA (prevents ELF weak-symbol ODR mismatch)."""
    nat = os.path.join(os.path.dirname(os.path.abspath(cladon.__file__)), "_native")
    cpp = r"""
#include <cstddef>
#include <cstdio>
#include "cladon_pathml.hpp"
#include "cladon_ratio_engine.hpp"
#include "cladon_branch_support.hpp"
int main() {
    using R = cladon::pathml::Resampling;
    std::vector<int> dummy_w{1, 2};
    R r(dummy_w);
    const size_t off_p = (size_t)((const char*)&r.patterns - (const char*)&r);
    const size_t off_c = (size_t)((const char*)&r.counts - (const char*)&r);
    std::printf("%zu %zu %zu\n", sizeof(R), off_p, off_c);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "abi.cpp")
        open(src, "w").write(cpp)
        e_cpu = os.path.join(td, "abi_cpu")
        e_gpu = os.path.join(td, "abi_gpu")
        subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-I", nat, src, "-o", e_cpu], check=True)
        subprocess.run(["g++", "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-DCLADON_CUDA", "-I", nat, src, "-o", e_gpu], check=True)
        o_cpu = subprocess.check_output([e_cpu], text=True).strip()
        o_gpu = subprocess.check_output([e_gpu], text=True).strip()
        assert o_cpu == o_gpu, f"ABI mismatch: CPU={o_cpu} vs CUDA={o_gpu}"
