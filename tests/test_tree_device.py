"""The optional CUDA implementation is an execution choice, not a new model."""
import numpy as np
import pytest

import cladon
from cladon import engine


def _alignment(symbols):
    rng = np.random.default_rng(377)
    parent = rng.choice(list(symbols), 83)
    records = []
    for i in range(11):
        child = parent.copy()
        sites = rng.choice(len(child), 12, replace=False)
        child[sites] = rng.choice(list(symbols) + ["-"], len(sites))
        records.append((f"row {i}", "".join(child)))
    return records


def _result(tree):
    stats = {k: v for k, v in tree.stats.items() if k not in {"time_s", "tree_device"}}
    return tree.newick, tree.loglik, tree.gamma_alpha, stats


@pytest.mark.parametrize("alphabet,symbols", [("dna", "ACGT"), ("protein", "ACDEFGHIKLMNPQRSTVWY")])
def test_tree_device_does_not_change_the_model(alphabet, symbols):
    records = _alignment(symbols)
    cpu = cladon.infer_tree(records, alphabet=alphabet, device="cpu")
    assert cpu.stats["tree_device"] == "cpu"
    for device in ("cpp_lite", "auto", "cuda"):
        other = cladon.infer_tree(records[::-1], alphabet=alphabet, device=device)
        assert _result(cpu) == _result(other)
        if device == "cpp_lite" or engine._load_cuda_tree() is None:
            assert other.stats["tree_device"] == "cpu"
        else:
            assert other.stats["tree_device"] in {"cuda", "cpu"}


def test_tree_fallback_is_for_resources_only(monkeypatch):
    class Companion:
        code = 2
        calls = 0

        def cladon_infer_tree_quotient(self, *args):
            self.calls += 1
            return self.code

    optional = Companion()
    monkeypatch.setattr(engine, "_load_cuda_tree", lambda: optional)
    records = _alignment("ACGT")
    cpu = cladon.infer_tree(records, device="cpu", alphabet="dna")
    assert optional.calls == 0
    # Tiny alignment (N*M < 16,384) stays cleanly on CPU under device="auto" (0 GPU launch overhead!)
    auto_tiny = cladon.infer_tree(records, alphabet="dna")
    assert optional.calls == 0 and auto_tiny.stats["tree_device"] == "cpu"
    assert _result(auto_tiny) == _result(cpu)
    # Explicit device="cuda" invokes the companion and falls back cleanly on resource code 2 (non-sticky)
    other = cladon.infer_tree(records, device="cuda", alphabet="dna")
    assert optional.calls == 1 and other.stats["tree_device"] == "cpu"
    assert _result(other) == _result(cpu)
    optional.code = 1
    with pytest.raises(RuntimeError, match="tree inference failed"):
        cladon.infer_tree(records, device="cuda", alphabet="dna")
    assert optional.calls == 2


def test_install_after_first_inference(monkeypatch, tmp_path):
    """The first CPU call must not hide a later local install."""
    from cladon import build_native

    path = tmp_path / "optional.so"
    monkeypatch.setattr(build_native, "tree_library", lambda: path)
    assert engine._load_cuda_tree() is None
    path.touch()
    from types import SimpleNamespace

    def symbol():
        return SimpleNamespace(argtypes=[], restype=None)

    fake = SimpleNamespace(
        cladon_infer_tree=symbol(), cladon_infer_tree_quotient=symbol(), cladon_infer_partitioned_tree=symbol(),
        cladon_phylo_get_newick=symbol(),
    )
    monkeypatch.setattr(engine, "ctypes", SimpleNamespace(CDLL=lambda _: fake))
    monkeypatch.setattr(engine, "_load_native", lambda: fake)
    assert engine._load_cuda_tree() is fake


@pytest.mark.parametrize("portable", [False, True])
def test_local_build_does_not_contract_tree_operations(monkeypatch, tmp_path, portable):
    """Use the same rounding order even where the compiler can emit FMA."""
    from types import SimpleNamespace
    from cladon import build_native

    commands = []

    def record(cmd, **kwargs):
        commands.append(cmd)
        open(cmd[cmd.index("-o") + 1], "w").close()
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(build_native, "_writable_output_dir", lambda root: tmp_path)
    monkeypatch.setattr(build_native.platform, "system", lambda: "Linux")
    monkeypatch.setattr(build_native.platform, "machine", lambda: "x86_64")
    monkeypatch.setenv("CXX", "g++")
    monkeypatch.setattr(build_native.subprocess, "run", record)
    build_native.build_native(portable=portable, verbose=False)
    cmd, = commands
    assert ("-march=native" in cmd) is not portable
    assert "-ffp-contract=off" in cmd


def test_cuda_mantissa_and_exponent_round_trip(tmp_path):
    """Test the actual kernel through every binary32 subnormal, including both endpoints."""
    import shutil
    import subprocess

    if engine._load_cuda_tree() is None or not shutil.which("nvcc"):
        pytest.skip("optional CUDA build and compiler required")
    from cladon import build_native
    native = build_native.tree_library().parent
    source = tmp_path / "arithmetic.cu"
    exe = tmp_path / "arithmetic"
    source.write_text(r"""
#include "cladon_cuda.cu"
#include <cstdio>
#include <cmath>
using namespace cladon::pathml::device;

__global__ void verify(unsigned* counts) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    // All 2^23 bit patterns below the smallest normal, plus directed edge cases.
    unsigned bits = id;
    if (id >= (1u<<23)) {
        const unsigned edges[] = {0x00800000u,0x00800001u,0x7f7fffffu,0x3f800000u,
                                  0x80000000u,0xbf800000u,0xff800000u,0x7f800000u,0x7fc00001u};
        if (id - (1u<<23) >= sizeof(edges)/sizeof(edges[0])) return;
        bits = edges[id - (1u<<23)];
    }
    const float original = __uint_as_float(bits);
    float x = original;
    int e = 11;
    split(x,e);
    if (isfinite(original)) {
        if (original > 0) {
            if (!(x >= 1.0f && x < 2.0f && ldexp((double)x,e-11)==(double)original)) atomicAdd(counts,1u);
        } else if (x!=0.0f || e!=11) atomicAdd(counts+1,1u);
    } else if (__float_as_uint(x)!=bits || e!=11) atomicAdd(counts+2,1u);
    if (id<601) {
        const int p = (int)id - 300;
        if (power(p)!=ldexpf(1.0f,max(-126,min(120,p)))) atomicAdd(counts+3,1u);
    }
}

int main() {
    // A real resource failure must not leak to a subsequent kernel launch.
    size_t free_bytes, total_bytes;
    if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess) return 3;
    try {
        void* p = allocate(total_bytes + 1);
        release(p);
        return 4;
    } catch (const Unavailable&) {
        if (cudaPeekAtLastError() != cudaSuccess) {
            std::fprintf(stderr, "stale device error after allocation failure\n");
            return 5;
        }
    }
    try {
        check(cudaErrorInvalidValue);
        return 6;
    } catch (const Unavailable&) {
        return 7;
    } catch (const std::runtime_error&) {}
    unsigned* bad = nullptr;
    if (cudaMallocManaged(&bad,4*sizeof(unsigned))!=cudaSuccess) return 2;
    for(int i=0;i<4;i++) bad[i]=0;
    verify<<<(1u<<15)+1,256>>>(bad);
    if(cudaDeviceSynchronize()!=cudaSuccess) return 2;
    std::printf("%u %u %u %u\n",bad[0],bad[1],bad[2],bad[3]);
    int fail = bad[0] || bad[1] || bad[2] || bad[3];
    if(cudaFree(bad)!=cudaSuccess) return 2;
    return fail;
}
""")
    subprocess.run([
        "nvcc", "-O3", "-std=c++20", "-arch=native", "--fmad=false", "--ftz=false",
        "--prec-div=true", "--prec-sqrt=true", f"-I{native}", str(source), "-o", str(exe),
    ], check=True)
    check = subprocess.run([str(exe)], capture_output=True, text=True)
    assert check.returncode == 0 and check.stdout.strip() == "0 0 0 0", (check.stdout, check.stderr)


def test_cuda_likelihood_blocks(tmp_path):
    """Every half-warp block reduction (incl. NaN/0/-Inf/subnormals), tiny-edge interchange, and protein SPR placement must match CPU Plain bit-for-bit."""
    import os
    import shutil
    import subprocess
    from cladon import build_native

    if engine._load_cuda_tree() is None or not shutil.which("nvcc"):
        pytest.skip("optional CUDA build and compiler required")
    native = build_native.tree_library().parent
    cxx = os.environ.get("CXX", "g++")
    source = tmp_path / "blocks.cpp"
    obj = tmp_path / "blocks.o"
    exe = tmp_path / "blocks"
    source.write_text(r"""
#include "cladon_native.cpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <limits>
#include <random>
using namespace cladon::pathml;

template<int D> void check_close(int p, long& cases, long& bad_value, long& bad_gradient, long& bad_curvature) {
    using Q = TreeEngine<4>;
    constexpr int W = Q::W, NS = SUMS<D>, NF = D + 2;
    const int nb = (p + W - 1) / W;
    std::vector<float> count((size_t)nb * W, 0.0f);
    for (int j = 0; j < p; ++j) count[j] = (float)(1 + j % 3);
    const int rows = 1 + 8 * p;
    std::vector<float> site_gpu((size_t)rows * NF * nb * W, 0.0f);
    std::vector<float> expected((size_t)rows * nb * NS, 0.0f);
    for (int i = 0; i < rows; ++i) {
        const int at = i ? (i - 1) / 8 : -3, kind = i ? (i - 1) % 8 : -1;
        for (int b = 0; b < nb; ++b) {
            float blk[NF * W]{};
            for (int lane = 0; lane < W; ++lane) {
                const int j = b * W + lane;
                if (j >= p) continue;
                float v = (1 + j % 19) / 7.f;
                if (j == at) {
                    const float probes[] = {0.f, -1.f, NAN, -INFINITY, INFINITY, 0.f, NAN, std::numeric_limits<float>::denorm_min()};
                    v = probes[kind];
                }
                if (j == at + 1 && kind == 5) v = NAN;
                if (j == at + 1 && kind == 6) v = 0.f;
                blk[lane] = v;
                for (int k = 1; k < NF; ++k) blk[k * W + lane] = ((j + k * 3) % 19 - 9) / 11.f;
                for (int k = 0; k < NF; ++k) site_gpu[((size_t)i * NF + k) * (nb * W) + j] = blk[k * W + lane];
            }
            Q::Kernel<Plain>::template close<D>(
                reinterpret_cast<const Plain::F*>(blk),
                reinterpret_cast<const Plain::F*>(count.data() + b * W),
                expected.data() + ((size_t)b * rows + i) * NS, 1
            );
        }
    }
    device::Buffer<float> d_site, d_cnt, d_sums;
    d_site.copy(site_gpu);
    d_cnt.copy(count);
    d_sums.reserve((size_t)nb * rows * NS);
    device::launch_close_blocks<D>(d_site.data, d_cnt.data, nb, rows, d_sums.data);
    std::vector<float> actual((size_t)nb * rows * NS, 0.0f);
    device::copy_to_host(actual.data(), d_sums.data, actual.size() * sizeof(float));
    for (int b = 0; b < nb; ++b) {
        for (int i = 0; i < rows; ++i) {
            ++cases;
            const float* a = actual.data() + ((size_t)b * rows + i) * NS;
            const float* e = expected.data() + ((size_t)b * rows + i) * NS;
            bad_value += (a[0] != e[0] && !(std::isnan(a[0]) && std::isnan(e[0])));
            for (int k = 1; k < 2 + D; ++k) bad_gradient += (a[k] != e[k] && !(std::isnan(a[k]) && std::isnan(e[k])));
            for (int k = 2 + D; k < NS; ++k) bad_curvature += (a[k] != e[k] && !(std::isnan(a[k]) && std::isnan(e[k])));
        }
    }
}

long check_corners(long& bad) {
    using Q = TreeEngine<4>;
    constexpr int n = 8, m = 33;
    Model<4> model;
    model.pi = {.10, .27, .31, .32};
    model.R.fill(1.);
    for (int k = 0; k < 4; ++k) model.R[5 * k] = 0.;
    model.alpha = 1.;
    model.rebuild();
    long cases = 0;
    for (double len : {1e-10, 1e-9, 1e-8, 1e-7}) {
        std::vector<uint8_t> x(n * m);
        Tree tree; tree.N = n;
        for (int i = 0; i < 4; ++i) {
            for (int j = 0; j < m; ++j) {
                const int a = (j >> i) & 3;
                x[(2 * i) * m + j] = a;
                x[(2 * i + 1) * m + j] = (a + 1 + (j + i) % 3) % 4;
            }
            tree.edges.push_back({2 * i, n + i, len, 1.});
            tree.edges.push_back({2 * i + 1, n + i, len, 1.});
            tree.edges.push_back({n + i, n + 4 + i / 2, len, 1.});
        }
        tree.edges.push_back({n + 4, n + 5, len, 1.});
        tree.adj_edge.assign((2 * n - 2) * 3, -1);
        tree.adj_node.assign((2 * n - 2) * 3, -1);
        tree.rebuild_adj();
        Data<4> data(n, m, x.data());
        Q q(data);
        q.set(tree, model);
        if (!std::isfinite(q.posterior())) std::abort();
        Q::Pass pass;
        for (int e = 0; e < q.g.E; ++e) {
            if (q.g.src[2 * e] < n || q.g.src[2 * e + 1] < n) continue;
            auto left = q.g.child[2 * e], right = q.g.child[2 * e + 1];
            const int edges[] = {left[0] / 2, left[1] / 2, right[0] / 2, right[1] / 2, e};
            for (int i = 0; i < 3; ++i) {
                pass.swap.push_back(q.swap.size());
                auto& t = q.swap.emplace_back();
                t.e = e; t.which = i;
                for (int j = 0; j < 5; ++j) t.t[j] = (float)tree.edges[edges[j]].length;
            }
        }
        q.run(pass, false);
        const size_t rows = pass.s.size();
        std::vector<float> sites(rows * data.p), ref(rows * data.p, 0.0f);
        q.sites(pass, sites.data());
        // Compare against CPU Plain path directly
        std::vector<Q::Part> parts;
        q.plan(parts, pass, {{0, 0}, {0, pass.swap.size()}}, false);
        std::vector<Info<5>> values(rows);
        Q::Arena a;
        a.bind_visit(q.input.size() * Q::MSG, 1 * Q::MSG);
        for (int b = 0; b < q.blocks(); ++b) {
            for (const auto& pt : parts) {
                std::vector<float> sv(pt.swap.size() * 7 * Q::W, 0.0f), sv1(pt.swap.size() * Q::W, 0.0f);
                for (int r = 0; r < RATES; ++r) if ((q.mask[b] >> r) & 1u) {
                    Q::sweep_base(q, a.msg, r, b * Q::W);
                    Q::template part_base<false, true>(q, pt, r, b * Q::W, a.msg, a.ref, sv.data());
                    Q::template part_base<false, false>(q, pt, r, b * Q::W, a.msg, a.ref, sv1.data());
                }
                std::vector<float> sm(pt.swap.size() * SUMS<5>, 0.0f);
                Q::finish_base(q, pt, b * Q::W, sv.data(), sm.data());
                const float* sp = sm.data();
                for (const auto& y : pt.swap) Q::template take<5>(sp, values[y.out]);
                Q::logs_base(sv1.data(), pt.swap.size());
                const float* vp = sv1.data();
                for (const auto& y : pt.swap) { q.spread(b, vp, ref.data() + (size_t)y.out * data.p); vp += Q::W; }
            }
        }
        for (size_t j = 0; j < rows; ++j) {
            const auto& z = pass.s[j];
            bad += (z.ll != values[j].ll || z.g != values[j].g || z.h != values[j].h);
        }
        for (size_t j = 0; j < sites.size(); ++j) bad += (sites[j] != ref[j]);
        cases += rows + sites.size();
    }
    return cases;
}

long check_placements(long& bad) {
    constexpr int n = 12, m = 40, states = 20;
    Model<states> model;
    for (int i = 0; i < states; ++i) {
        model.pi[i] = 2. * (1 + i) / (states * (states + 1));
        for (int j = 0; j < states; ++j) model.R[i * states + j] = i == j ? 0. : 1. + (i + j) % 7;
    }
    model.rebuild();
    std::mt19937_64 gen(5000);
    std::vector<uint8_t> x(n * m);
    for (int j = 0; j < m; ++j) {
        uint8_t ancestor = gen() % states;
        for (int i = 0; i < n; ++i) x[i * m + j] = (gen() >> 63) ? ancestor : gen() % states;
    }
    Tree tree; tree.N = n;
    for (int i = 0; i < 3; ++i) tree.edges.push_back({i, n, 0., 1.});
    for (int i = 3; i < n; ++i) {
        const int node = n + i - 2;
        auto& split = tree.edges[gen() % tree.edges.size()];
        const int v = split.v;
        split.v = node;
        tree.edges.push_back({node, v, 0., 1.});
        tree.edges.push_back({i, node, 0., 1.});
    }
    for (auto& e : tree.edges) e.length = 1e-10 * std::pow(1000., (gen() >> 11) * 0x1p-53);
    tree.adj_edge.assign((2 * n - 2) * 3, -1);
    tree.adj_node.assign((2 * n - 2) * 3, -1);
    tree.rebuild_adj();
    Data<states> data(n, m, x.data());
    using Q = TreeEngine<states>;
    Q q(data);
    q.set(tree, model);
    if (!std::isfinite(q.posterior())) std::abort();
    TreeSearch<states> ts(data);
    auto places = ts.near_places(tree, model);
    q.clear();
    q.list((int)places.size(), [&](int k) { return places[k]; });
    Q::Pass pass;
    auto length = [&](int d) { return tree.edges[d / 2].length; };
    for (int k = 0; k < (int)q.move.size(); ++k) {
        auto& mv = q.move[k];
        mv.t[0] = (float)length(mv.d);
        mv.t[1] = mv.t[2] = (float)(0.5 * length(mv.z));
        mv.gap = (float)(length(mv.a) + length(mv.b));
        if (pass.gap.empty() || pass.gap.back() != mv.d) pass.gap.push_back(mv.d);
        pass.move.push_back(k);
    }
    const size_t rows = pass.move.size();
    q.run(pass, false);
    std::vector<float> got(rows * data.p), expected(got.size(), 0.0f);
    q.sites(pass, got.data());
    std::vector<Q::Part> parts;
    q.plan(parts, pass, {{0, pass.move.size()}, {0, 0}}, false);
    std::vector<Info<3>> moves(rows);
    std::vector<Info<1>> gaps(pass.g.size());
    size_t depth = 1; for (const auto& pt : parts) depth = std::max<size_t>(depth, pt.depth);
    Q::Arena arena;
    arena.bind_visit(q.input.size() * Q::MSG, depth * Q::MSG);
    for (int b = 0; b < q.blocks(); ++b) {
        for (const auto& pt : parts) {
            std::vector<float> sv((pt.move.size() * 5 + pt.gaps * 3) * Q::W, 0.0f), sv1(pt.move.size() * Q::W, 0.0f);
            for (int r = 0; r < RATES; ++r) if ((q.mask[b] >> r) & 1u) {
                Q::sweep_base(q, arena.msg, r, b * Q::W);
                Q::template part_base<false, true>(q, pt, r, b * Q::W, arena.msg, arena.ref, sv.data());
                Q::template part_base<false, false>(q, pt, r, b * Q::W, arena.msg, arena.ref, sv1.data());
            }
            std::vector<float> sm(pt.move.size() * SUMS<3> + pt.gaps * SUMS<1>, 0.0f);
            Q::finish_base(q, pt, b * Q::W, sv.data(), sm.data());
            const float* sp = sm.data();
            for (const auto& y : pt.move) Q::template take<3>(sp, moves[y.out]);
            for (int gk : pt.g_out) Q::template take<1>(sp, gaps[gk]);
            Q::logs_base(sv1.data(), pt.move.size());
            const float* vp = sv1.data();
            for (const auto& y : pt.move) { q.spread(b, vp, expected.data() + (size_t)y.out * data.p); vp += Q::W; }
        }
    }
    for (size_t j = 0; j < rows; ++j) bad += (moves[j].ll != pass.m[j].ll || moves[j].g != pass.m[j].g || moves[j].h != pass.m[j].h);
    for (size_t j = 0; j < gaps.size(); ++j) bad += (gaps[j].ll != pass.g[j].ll || gaps[j].g != pass.g[j].g || gaps[j].h != pass.g[j].h);
    for (size_t j = 0; j < got.size(); ++j) bad += (got[j] != expected[j]);
    return rows + gaps.size() + got.size();
}

int main() {
    long cases = 0, value = 0, gradient = 0, curvature = 0;
    for (int p : {1, 2, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129, 257}) {
        check_close<1>(p, cases, value, gradient, curvature);
        check_close<3>(p, cases, value, gradient, curvature);
        check_close<5>(p, cases, value, gradient, curvature);
    }
    long bad_close = value, bad_corn = 0, bad_plac = 0;
    cases += check_corners(bad_corn);
    cases += check_placements(bad_plac);
    value += bad_corn + bad_plac;
    std::fprintf(stderr, "DETAIL close=%ld corners=%ld placements=%ld grad=%ld curv=%ld\n", bad_close, bad_corn, bad_plac, gradient, curvature);
    std::printf("%ld %ld %ld %ld\n", cases, value, gradient, curvature);
    return !cases || value || gradient || curvature;
}
""")
    subprocess.run([
        cxx, "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-DCLADON_CUDA",
        "-c", f"-I{native}", str(source), "-o", str(obj),
    ], check=True)
    subprocess.run([
        "nvcc", "-O3", "-std=c++20", "-arch=native", "--fmad=false", "--ftz=false",
        "--prec-div=true", "--prec-sqrt=true", "-Xcompiler", "-fopenmp",
        f"-I{native}", str(native / "cladon_cuda.cu"), str(obj), "-o", str(exe),
    ], check=True)
    check = subprocess.run([str(exe)], capture_output=True, text=True)
    assert check.returncode == 0, (check.stdout, check.stderr)
    fields = check.stdout.strip().split()
    assert len(fields) == 4 and int(fields[0]) > 0 and fields[1:] == ["0", "0", "0"], check.stdout
