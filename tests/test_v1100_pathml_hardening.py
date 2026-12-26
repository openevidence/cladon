import os
import platform
import re
import shutil
import subprocess
import tempfile

import cladon
from cladon.build_native import _macos_omp_flags
import numpy as np
import pytest

NATIVE = os.path.join(os.path.dirname(cladon.__file__), "_native")


def _find_cxx() -> str | None:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    return None


def _compile_and_run_cpp(cpp_source: str, include_dir: str = NATIVE) -> str:
    cxx = _find_cxx()
    if cxx is None:
        pytest.skip("C++20 compiler unavailable")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t.cpp")
        exe = os.path.join(td, "t")
        with open(src, "w", encoding="utf-8") as fh:
            fh.write(cpp_source)
        base = [
            cxx,
            "-O2",
            "-std=c++20",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Wno-unused-function",
            "-Werror",
            "-D_GLIBCXX_ASSERTIONS",
            f"-I{include_dir}",
            src,
            "-o",
            exe,
        ]
        if platform.system() == "Darwin":
            omp = _macos_omp_flags()
            cmd = [base[0], *base[1:-3], *omp, *base[-3:]] if omp else base
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0 and omp:
                p = subprocess.run(base, capture_output=True, text=True)
        else:
            cmd = [base[0], *base[1:-3], "-fopenmp", *base[-3:]]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode != 0:
                p = subprocess.run(base, capture_output=True, text=True)
        assert p.returncode == 0, f"C++ compilation failed:\n{p.stderr}"
        out = subprocess.run(
            [exe],
            env={**os.environ, "OMP_NUM_THREADS": "2"},
            capture_output=True,
            text=True,
        )
        assert out.returncode == 0, f"C++ test failed (rc={out.returncode}):\nstdout:\n{out.stdout}\nstderr:\n{out.stderr}"
        return out.stdout


def test_fit_parameters_two_sided_branch_bounds_cpp():
    """Coordinates::project and fit_parameters must enforce both branch bounds [x_lo(e), x_hi(e)]:
    1) Saturated branches at t=10.0 converge cleanly without burning hundreds of evaluations;
    2) Zero-mutation branches at t=min_t (where x_lo > 0) exit immediately at KKT stationarity;
    3) All-saturated branches at t=10.0 (where x_hi is active) project positive gradients to 0;
    4) to_coord / decode round-trip stays accurate to <1e-13 at tiny scale*min_t."""
    cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"

using namespace cladon;
using namespace cladon::pathml;

static Model<4> make_jc(double alpha) {
    Model<4> m;
    m.pi = {0.25, 0.25, 0.25, 0.25};
    m.R.fill(1.0);
    for (int i = 0; i < 4; ++i) m.R[i * 4 + i] = 0.0;
    m.alpha = alpha;
    m.rebuild();
    return m;
}

int main() {
    // 1. Saturated branch at t=10.0 with strong Gamma heterogeneity (M=10,000, JC and GTR)
    {
        int N = 6, M = 10000;
        std::vector<uint8_t> aln((size_t)N * M, 0);
        uint64_t rng = 55555ULL;
        auto nxt = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
        auto flip = [&](uint8_t b, double p) -> uint8_t {
            double u = (double)(nxt() >> 11) / 9007199254740992.0;
            return u < p ? (uint8_t)((b + 1 + (nxt() % 3)) & 3) : b;
        };
        for (int c = 0; c < M; ++c) {
            uint8_t root = (uint8_t)(c & 3);
            if (c < 7000) {
                for (int u = 0; u < N; ++u) aln[(size_t)u * M + c] = root;
            } else if (c < 9000) {
                aln[(size_t)0 * M + c] = (uint8_t)((root + 1) & 3);
                for (int u = 1; u < N; ++u) aln[(size_t)u * M + c] = root;
            } else {
                uint8_t c12 = flip(root, 0.25), c345 = flip(root, 0.25), c45 = flip(c345, 0.25);
                aln[(size_t)0 * M + c] = (uint8_t)((root + 1 + (c % 3)) & 3);
                aln[(size_t)1 * M + c] = flip(c12, 0.15);
                aln[(size_t)2 * M + c] = flip(c12, 0.15);
                aln[(size_t)3 * M + c] = flip(c345, 0.15);
                aln[(size_t)4 * M + c] = flip(c45, 0.15);
                aln[(size_t)5 * M + c] = flip(c45, 0.15);
            }
        }
        Data<4> data(N, M, aln.data());
        TreeSearch<4> ts(data);
        Tree t0 = ts.start();
        for (auto& e : t0.edges) e.length = (e.u == 0 || e.v == 0) ? 10.0 : 0.001;
        const double min_t = min_branch_len(M);
        RatioEngine<4> eng(data);

        Tree t_jc = t0;
        Model<4> m_jc = make_jc(0.15);
        int evals_jc = 0;
        double ll_jc = fit_parameters<4>(
            [&](const Tree& a, const Model<4>& b, Stats<4>& z) { ++evals_jc; return eng.eval(a, b, z, false); },
            t_jc, m_jc, 1e-6, false, min_t);
        assert(std::isfinite(ll_jc) && evals_jc <= 250);
        for (const auto& e : t_jc.edges) assert(e.length >= min_t && e.length <= 10.0);

        Tree t_gtr = t0;
        Model<4> m_gtr = make_jc(0.15);
        int evals_gtr = 0;
        double ll_gtr = fit_parameters<4>(
            [&](const Tree& a, const Model<4>& b, Stats<4>& z) { ++evals_gtr; return eng.eval(a, b, z, true); },
            t_gtr, m_gtr, 1e-6, true, min_t);
        assert(std::isfinite(ll_gtr) && evals_gtr <= 250);
        assert(ll_gtr > ll_jc);
        std::cout << "SAT_FIT evals_jc=" << evals_jc << " evals_gtr=" << evals_gtr
                  << " ll_jc=" << ll_jc << " ll_gtr=" << ll_gtr << "\n";
    }

    // 2. Exact upper-bound KKT stationarity at t = 10.0 on a 4-taxon all-disagreeing alignment
    {
        int N = 4, M = 4000;
        std::vector<uint8_t> aln((size_t)N * M, 0);
        for (int c = 0; c < M; ++c)
            for (int u = 0; u < N; ++u) aln[(size_t)u * M + c] = (uint8_t)((u + c) & 3);
        Data<4> data(N, M, aln.data());
        const double min_t = min_branch_len(data.m);
        TreeSearch<4> ts(data);
        Tree t = ts.start();
        for (auto& e : t.edges) e.length = 10.0;
        Model<4> m = make_jc(1e6);
        RatioEngine<4> eng(data);
        Stats<4> z;
        eng.eval(t, m, z, false);
        Coordinates<4> c(z, t, m, false, min_t);
        Vec x = c.encode(t, m), g = c.gradient(z, t, m);
        Vec pg = c.project(x, g, g);
        for (int e = 0; e < c.E; ++e) {
            assert(g[e] > 0.0);
            assert(pg[e] == 0.0);
        }
        int evals = 0;
        double ll = fit_parameters<4>(
            [&](const Tree& a, const Model<4>& b, Stats<4>& z2) { ++evals; return eng.eval(a, b, z2, false); },
            t, m, 1e-6, false, min_t);
        assert(std::isfinite(ll));
        assert(evals <= 2);
        for (const auto& e : t.edges) assert(e.length == 10.0);
        std::cout << "CEIL_STATIONARY evals=" << evals << "\n";
    }

    // 3. Exact lower-bound KKT stationarity at t = min_t (x_lo > 0) on a 1 Mb all-invariant alignment
    {
        int N = 10, M0 = 4;
        std::vector<uint8_t> aln((size_t)N * M0, 0);
        for (int c = 0; c < M0; ++c)
            for (int u = 0; u < N; ++u) aln[(size_t)u * M0 + c] = (uint8_t)c;
        Data<4> data(N, M0, aln.data());
        for (int j = 0; j < data.p; ++j) data.weight[j] = 250000;
        data.m = 1000000;
        const double min_t = min_branch_len(data.m);
        TreeSearch<4> ts(data);
        Tree t = ts.start();
        for (auto& e : t.edges) e.length = min_t;
        Model<4> m = make_jc(0.02);
        RatioEngine<4> eng(data);
        int evals = 0;
        double ll = fit_parameters<4>(
            [&](const Tree& a, const Model<4>& b, Stats<4>& z) { ++evals; return eng.eval(a, b, z, false); },
            t, m, 1e-6, false, min_t);
        assert(std::isfinite(ll));
        assert(evals == 1);
        // Verify encode / decode round-trip accuracy at tiny scale*min_t = 1e-12
        Stats<4> z;
        eng.eval(t, m, z, false);
        Coordinates<4> c(z, t, m, false, 1e-12);
        c.scale[0] = 1.0;
        Tree t_tiny = t;
        t_tiny.edges[0].length = 1e-12;
        Vec x = c.encode(t_tiny, m);
        double back = x[0] * (1.0 + 0.25 * x[0]) / c.scale[0];
        assert(std::abs(back - 1e-12) / 1e-12 < 1e-13);
        std::cout << "FLOOR_STATIONARY evals=" << evals << " roundtrip_rel=" << std::abs(back - 1e-12) / 1e-12 << "\n";
    }
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp)
    assert "SAT_FIT" in out and "CEIL_STATIONARY" in out and "FLOOR_STATIONARY evals=1" in out


def test_info_advance_two_sided_box_kkt_cpp():
    """Info<D>::advance must solve coupled box constraints on [min_t, 10.0]^D without
    post-hoc upper-bound clamping stalls, and satisfy exact KKT conditions across 200 random SPD Info<5> tests."""
    cpp = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <iostream>
#include "cladon_pathml.hpp"

using namespace cladon::pathml;

template<int D>
static double quad_val(const Info<D>& raw, const std::array<double, D>& x, const std::array<double, D>& t) {
    double trace = 0.0;
    for (int j = 0; j < D; ++j) trace += raw.h[j][j];
    double d[D];
    for (int j = 0; j < D; ++j) d[j] = t[j] - x[j];
    double q = 0.0;
    for (int j = 0; j < D; ++j) {
        double hd = 0.0;
        for (int k = 0; k < D; ++k) {
            double hjk = (k <= j) ? raw.h[j][k] : raw.h[k][j];
            if (j == k) hjk += trace * std::sqrt(EPS);
            hd += hjk * d[k];
        }
        q += d[j] * raw.g[j] - 0.5 * d[j] * hd;
    }
    return q;
}

int main() {
    // Case A: coupled upper-bound stall (stock returned gain=0, next=x)
    {
        Info<2> info;
        info.g = {10.0, 1.0};
        info.h[0][0] = 1.0; info.h[1][0] = -0.95; info.h[1][1] = 1.0;
        auto [gain, next] = info.advance({9.5, 1.0}, 1e-7);
        assert(std::abs(next[0] - 10.0) < 1e-9);
        assert(std::abs(next[1] - 2.475) < 1e-4);
        assert(std::abs(gain - 5.9628125) < 1e-4);
    }
    // Case B: coupled upper-bound suboptimal clamp (stock missed d1=+1.35)
    {
        Info<2> info;
        info.g = {20.0, 18.0};
        info.h[0][0] = 10.0; info.h[1][0] = 9.0; info.h[1][1] = 10.0;
        auto [gain, next] = info.advance({9.5, 1.0}, 1e-7);
        assert(std::abs(next[0] - 10.0) < 1e-9);
        assert(std::abs(next[1] - 2.35) < 1e-4);
        assert(std::abs(gain - 17.8625) < 1e-4);
    }
    // Case C: 3D simultaneous active upper bound, active lower bound, and free coordinate
    {
        Info<3> info;
        info.g = {20.0, -0.1, 1.0};
        info.h[0][0] = 10.0;
        info.h[1][0] = 9.0;  info.h[1][1] = 10.0;
        info.h[2][0] = -8.0; info.h[2][1] = 0.0; info.h[2][2] = 10.0;
        auto [gain, next] = info.advance({9.5, 0.01, 1.0}, 1e-7);
        assert(std::abs(next[0] - 10.0) < 1e-9);
        assert(std::abs(next[1] - 1e-7) < 1e-9);
        assert(std::abs(next[2] - 1.5) < 1e-4);
        assert(gain > 10.04);
    }
    // Case D: 200 random SPD Info<5> quadratics hitting upper and lower bounds -> exact KKT certification
    uint64_t rng = 20261224ULL;
    auto nxt = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
    auto uni = [&]() { return (double)(nxt() >> 11) / 9007199254740992.0; };
    const double min_t = 1e-7;
    int hi_active_cases = 0;
    for (int trial = 0; trial < 200; ++trial) {
        Info<5> raw;
        double A[5][5];
        for (int i = 0; i < 5; ++i)
            for (int j = 0; j < 5; ++j) A[i][j] = 2.0 * uni() - 1.0;
        for (int i = 0; i < 5; ++i) {
            raw.g[i] = (trial % 2 == 0 ? 15.0 : 5.0) * (2.0 * uni() - 0.7);
            for (int j = 0; j <= i; ++j) {
                double s = (i == j) ? 0.5 : 0.0;
                for (int k = 0; k < 5; ++k) s += A[k][i] * A[k][j];
                raw.h[i][j] = s;
            }
        }
        std::array<double, 5> x;
        for (int i = 0; i < 5; ++i) {
            double u = uni();
            x[i] = (u < 0.35) ? (9.0 + uni()) : ((u < 0.6) ? (min_t + 0.05 * uni()) : (1.0 + 7.0 * uni()));
        }
        Info<5> work = raw;
        auto [gain, next] = work.advance(x, min_t);
        double trace = 0.0;
        for (int j = 0; j < 5; ++j) trace += raw.h[j][j];
        for (int i = 0; i < 5; ++i) {
            assert(std::isfinite(next[i]) && next[i] >= min_t && next[i] <= 10.0);
            if (next[i] >= 10.0 - 1e-12) ++hi_active_cases;
            double z = raw.g[i];
            for (int k = 0; k < 5; ++k) {
                double hik = (k <= i) ? raw.h[i][k] : raw.h[k][i];
                if (i == k) hik += trace * std::sqrt(EPS);
                z -= hik * (next[k] - x[k]);
            }
            const double tol = 1e-7 * std::max(1.0, trace);
            if (next[i] <= min_t + 1e-12) assert(z <= tol);
            else if (next[i] >= 10.0 - 1e-12) assert(z >= -tol);
            else assert(std::abs(z) <= tol);
        }
        double q_best = quad_val<5>(raw, x, next);
        assert(std::abs(gain - q_best) <= 1e-7 * std::max(1.0, std::abs(q_best)));
        assert(q_best >= -1e-10);
    }
    assert(hi_active_cases >= 50);
    std::cout << "INFO_ADVANCE_KKT_OK hi_active=" << hi_active_cases << "\n";
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp)
    assert "INFO_ADVANCE_KKT_OK" in out


def test_patch_kernel_exact_exponent_scaling_and_fuse_sign_cpp():
    """RatioEngine::patch_kernel must track per-rate mantissa + exact int32 exponents across
    all 4 rate categories (including rate categories whose float32 posterior underflowed to 0
    on the source tree) without [-126, +120] premature clamping or float32 product underflow:
    1) N=60 asymmetric branch lengths (both directions) match FP64 within 1e-2 (vs ~4,000-nat error);
    2) N=40 fuse() sign-inversion oracle matches FP64 +174.84 nats (vs -282.09 wrong sign);
    3) S=20 protein differing-part patch gain matches FP64;
    4) N=150 very different topologies with low alpha (0.1, 0.5, 100) preserve underflowed
       posterior rate categories and match FP64 within 5e-2 (vs ~611-nat error without exponent-tracked posteriors)."""
    cpp = r"""
#include <algorithm>
#include <cassert>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"

using namespace cladon;
using namespace cladon::pathml;

static Model<4> make_jc(double alpha) {
    Model<4> m;
    m.pi = {0.25, 0.25, 0.25, 0.25};
    m.R.fill(1.0);
    for (int i = 0; i < 4; ++i) m.R[i * 4 + i] = 0.0;
    m.alpha = alpha;
    m.rebuild();
    return m;
}

static Tree make_cat(int N, const std::vector<int>& ord, double bl) {
    Tree t;
    t.N = N;
    t.edges.push_back({ord[0], N, bl, 1.0});
    t.edges.push_back({ord[1], N, bl, 1.0});
    for (int k = 0; k < N - 3; ++k) t.edges.push_back({N + k, N + k + 1, bl, 1.0});
    for (int k = 1; k < N - 3; ++k) t.edges.push_back({ord[k + 1], N + k, bl, 1.0});
    t.edges.push_back({ord[N - 2], 2 * N - 3, bl, 1.0});
    t.edges.push_back({ord[N - 1], 2 * N - 3, bl, 1.0});
    t.adj_node.assign((size_t)(2 * N - 2) * 3, -1);
    t.adj_edge.assign((size_t)(2 * N - 2) * 3, -1);
    t.rebuild_adj();
    return t;
}

int main() {
    // 1. N=60 asymmetric branch lengths (1e-4 vs 0.5, both directions)
    {
        int N = 60, M = 32;
        std::vector<uint8_t> aln(N * M, 0);
        uint64_t rng = 99999ULL;
        auto nxt = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
        for (int c = 0; c < M; ++c)
            for (int u = 0; u < N; ++u) aln[u * M + c] = (uint8_t)((nxt() >> 33) & 3);
        Data<4> data(N, M, aln.data());
        std::vector<int> o1(N), o2(N);
        std::iota(o1.begin(), o1.end(), 0);
        for (int i = 0; i < N; ++i) o2[i] = (i * 19 + 5) % N;
        Model<4> m = make_jc(0.5);
        for (double bl1 : {1e-4, 0.5}) {
            double bl2 = (bl1 < 0.01) ? 0.5 : 1e-4;
            Tree t1 = make_cat(N, o1, bl1), t2 = make_cat(N, o2, bl2);
            Differences<4> diff(t1, t2, min_branch_len(M));
            RatioEngine<4> eng(data);
            eng.set(t1, m); eng.posterior();
            std::vector<RatioEngine<4>::Patch> p1;
            for (const auto& pt : diff.part) p1.push_back(pt.patch[1]);
            auto g = eng.gains(p1);
            Tree tr = t1; diff.replace(0, t2, tr); tr.rebuild_adj();
            double exact = log_likelihood(data, tr, m) - log_likelihood(data, t1, m);
            assert(std::abs(g[0] - exact) < 1e-2);
        }
    }

    // 2. N=40 exact fuse() sign-inversion oracle (+174.84 true vs -282.09 clipped)
    {
        int N = 40, wA = 10, wB = 80, M = wA + wB;
        std::vector<uint8_t> aln(N * M, 0);
        for (int c = 0; c < wA; ++c)
            for (int u = 0; u < N; ++u) aln[u * M + c] = (uint8_t)(u % 2);
        for (int c = wA; c < M; ++c)
            for (int u = 0; u < N; ++u) aln[u * M + c] = (uint8_t)((u >= 8 && u < 20) ? 2 : 0);
        Data<4> data(N, M, aln.data());
        std::vector<int> o1(N), o2(N);
        std::iota(o1.begin(), o1.end(), 0);
        for (int i = 0; i < N / 2; ++i) { o2[i] = 2 * i; o2[N / 2 + i] = 2 * i + 1; }
        Tree t1 = make_cat(N, o1, 1e-3), t2 = make_cat(N, o2, 1e-3);
        Model<4> m = make_jc(1.0);
        Differences<4> diff(t1, t2, min_branch_len(M));
        RatioEngine<4> eng(data);
        eng.set(t1, m); eng.posterior();
        std::vector<RatioEngine<4>::Patch> p1;
        for (const auto& pt : diff.part) p1.push_back(pt.patch[1]);
        auto g1 = eng.gains(p1);
        eng.set(t2, m); eng.posterior();
        std::vector<RatioEngine<4>::Patch> p0;
        for (const auto& pt : diff.part) p0.push_back(pt.patch[0]);
        auto g0 = eng.gains(p0);
        Tree tr = t1; diff.replace(0, t2, tr); tr.rebuild_adj();
        double exact = log_likelihood(data, tr, m) - log_likelihood(data, t1, m);
        double fuse_score = 0.5 * (g1[0] - g0[0]);
        assert(exact > 170.0 && fuse_score > 170.0);
        assert(std::abs(g1[0] - exact) < 1e-2);
        assert(std::abs(g0[0] + exact) < 1e-2);
        assert(std::abs(fuse_score - exact) < 1e-2);
        std::cout << "FUSE_SIGN_OK fuse=" << fuse_score << " exact=" << exact << "\n";
    }

    // 3. S=20 protein differing part with large exponent spread (N=36, bl=1e-4 vs 0.4)
    {
        int N = 36, M = 24;
        std::vector<uint8_t> aln(N * M, 0);
        uint64_t rng = 314159ULL;
        auto nxt = [&]() { rng = rng * 6364136223846793005ULL + 1442695040888963407ULL; return rng; };
        for (int c = 0; c < M; ++c)
            for (int u = 0; u < N; ++u) aln[u * M + c] = (uint8_t)((nxt() >> 33) % 20);
        Data<20> data(N, M, aln.data());
        Model<20> m;
        for (int i = 0; i < 20; ++i) m.pi[i] = 0.05;
        for (int i = 0; i < 20; ++i)
            for (int j = 0; j < 20; ++j)
                m.R[i * 20 + j] = (i == j) ? 0.0 : (0.3 + 0.1 * ((i + j) % 5));
        m.alpha = 0.25; m.rebuild();
        std::vector<int> o1(N), o2(N);
        std::iota(o1.begin(), o1.end(), 0);
        for (int i = 0; i < N; ++i) o2[i] = (i * 11 + 7) % N;
        Tree t1 = make_cat(N, o1, 1e-4), t2 = make_cat(N, o2, 0.4);
        Differences<20> diff(t1, t2, min_branch_len(M));
        RatioEngine<20> eng(data);
        eng.set(t1, m); eng.posterior();
        std::vector<RatioEngine<20>::Patch> p1;
        for (const auto& pt : diff.part) p1.push_back(pt.patch[1]);
        auto g = eng.gains(p1);
        Tree tr = t1; diff.replace(0, t2, tr); tr.rebuild_adj();
        double exact = log_likelihood(data, tr, m) - log_likelihood(data, t1, m);
        assert(std::abs(g[0] - exact) < 5e-2);
        std::cout << "PROTEIN_PATCH_OK g=" << g[0] << " exact=" << exact << "\n";
    }

    // 4. N=150 very different topologies with low alpha where source post[r] underflows float32 to 0
    {
        const int N = 150, M = 160;
        std::mt19937_64 r(1);
        auto u = [&]() { return (double)(r() >> 11) * 0x1.0p-53; };
        std::vector<int> a(N), b;
        std::iota(a.begin(), a.end(), 0);
        b = a;
        for (int i = N - 1; i > 0; --i) std::swap(b[i], b[r() % (i + 1)]);
        std::vector<uint8_t> aln((size_t)N * M);
        for (int c = 0; c < M; ++c) {
            int s = (int)(r() % 4);
            for (int i = 0; i < N; ++i) {
                if (u() < 0.02 * (c % 4)) s = (int)(r() % 4);
                aln[(size_t)i * M + c] = (uint8_t)s;
            }
        }
        auto make_rand_cat = [&](const std::vector<int>& o) {
            Tree t; t.N = N;
            auto add = [&](int p, int q) { t.edges.push_back({p, q, 1e-6 - 0.02 * std::log(1.0 - u()), 1.0}); };
            add(o[0], N); add(o[1], N);
            for (int k = 0; k < N - 3; ++k) {
                add(N + k, N + k + 1);
                if (k) add(o[k + 1], N + k);
            }
            add(o[N - 2], 2 * N - 3); add(o[N - 1], 2 * N - 3);
            t.adj_node.assign((size_t)(2 * N - 2) * 3, -1);
            t.adj_edge.assign((size_t)(2 * N - 2) * 3, -1);
            t.rebuild_adj();
            return t;
        };
        Data<4> d(N, M, aln.data());
        Tree from = make_rand_cat(b), to = make_rand_cat(a);
        for (double alpha : {0.1, 0.5, 100.0}) {
            Model<4> m = make_jc(alpha);
            Differences<4> diff(from, to, min_branch_len(M));
            RatioEngine<4> eng(d);
            eng.set(from, m); eng.posterior();
            auto g = eng.gains({diff.part[0].patch[1]});
            Tree tr = from; diff.replace(0, to, tr); tr.rebuild_adj();
            double exact = log_likelihood(d, tr, m) - log_likelihood(d, from, m);
            assert(std::abs(g[0] - exact) < 5e-2);
            std::cout << "UNDERFLOW_POST_OK alpha=" << alpha << " g=" << g[0] << " exact=" << exact << "\n";
        }
    }
    return 0;
}
"""
    out = _compile_and_run_cpp(cpp)
    assert "FUSE_SIGN_OK" in out and "PROTEIN_PATCH_OK" in out and out.count("UNDERFLOW_POST_OK") == 3


def test_end_to_end_saturated_outlier_invariance_and_null_calibration():
    """End-to-end PathML inference with a saturated outlier taxon preserves exact DNA RC,
    column-shuffle, and row-order invariance while keeping random null false splits at 0."""
    rng = np.random.default_rng(110099)
    bases = np.array(list("ACGT"))
    M = 1200
    anc = rng.choice(bases, M)
    seqs = [anc.copy() for _ in range(8)]
    # Taxon 0 diverges at 400 sites (saturated outlier) while taxa 1..7 form clean clades
    seqs[0][:400] = bases[(np.searchsorted(bases, anc[:400]) + 1) % 4]
    for u in (1, 2, 3):
        seqs[u][400:460] = bases[(np.searchsorted(bases, anc[400:460]) + 1) % 4]
    for u in (4, 5, 6, 7):
        seqs[u][460:520] = bases[(np.searchsorted(bases, anc[460:520]) + 2) % 4]
    for u in range(1, 8):
        m = rng.random(M) < 0.02
        seqs[u][m] = rng.choice(bases, int(m.sum()))

    recs = [(f"t{u}", "".join(seqs[u])) for u in range(8)]
    rc_tab = str.maketrans("ACGT", "TGCA")
    recs_rc = [(n, s.translate(rc_tab)[::-1]) for n, s in recs]
    cperm = np.random.default_rng(110100).permutation(M)
    recs_col = [(n, "".join(s[j] for j in cperm)) for n, s in recs]
    recs_row = list(reversed(recs))

    cl = cladon.Cladon(device="cpu")
    t0 = cl.infer_tree(recs, alphabet="dna")
    t_rc = cl.infer_tree(recs_rc, alphabet="dna")
    t_col = cl.infer_tree(recs_col, alphabet="dna")
    t_row = cl.infer_tree(recs_row, alphabet="dna")

    assert np.isfinite(t0.loglik)
    assert t0.newick == t_rc.newick == t_col.newick
    assert t0.loglik == t_rc.loglik == t_col.loglik
    assert abs(t0.loglik - t_row.loglik) < 1e-6

    # Null control: 24 x 400 iid random DNA must emit 0 false splits >= 0.95
    null_rng = np.random.default_rng(110101)
    null_recs = [(f"n{i:02d}", "".join(null_rng.choice(bases, 400))) for i in range(24)]
    tn = cl.infer_tree(null_recs, alphabet="dna")
    sups = [float(x) for x in re.findall(r"\)([0-9.]+):", tn.newick)]
    assert np.isfinite(tn.loglik)
    assert sum(s >= 0.95 for s in sups) == 0
