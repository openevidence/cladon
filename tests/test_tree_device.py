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

        def cladon_infer_tree(self, *args):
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

    fake = SimpleNamespace(cladon_infer_tree=symbol(), cladon_phylo_get_newick=symbol())
    monkeypatch.setattr(engine, "ctypes", SimpleNamespace(CDLL=lambda _: fake))
    monkeypatch.setattr(engine, "_load_native", lambda: fake)
    assert engine._load_cuda_tree() is fake


@pytest.mark.parametrize("portable", [False, True])
def test_local_build_does_not_contract_tree_operations(monkeypatch, portable):
    """Use the same rounding order even where the compiler can emit FMA."""
    from types import SimpleNamespace
    from cladon import build_native

    commands = []

    def record(cmd, **kwargs):
        commands.append(cmd)
        return SimpleNamespace(returncode=0)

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
    """Every local score and state-pair product must match the portable reducer."""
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
#include <random>
using namespace cladon::pathml;

// A zero likelihood ends this block. A bad input following it in the same
// block is unreachable; a bad input in the next block must still be seen.
template<int D> void check(int p, long& cases, long& bad_value, long& bad_gradient, long& bad_curvature) {
    using Q = RatioEngine<4>;
    constexpr int w = Q::W;
    std::vector<int> site;
    for (int j = 0; j < p; ++j) for (int r = 0; r <= j % 3; ++r) site.push_back(j);
    const int m = site.size();
    std::vector<uint8_t> x(5 * m);
    for (int i = 0; i < 5; ++i) for (int j = 0; j < m; ++j) x[i * m + j] = (site[j] >> (2 * i)) & 3;
    Data<4> data(5, m, x.data());
    if (data.p != p) std::abort();
    Q q(data);
    auto& g = q.gpu;
    if (!g.reserve(q, q.blocks())) std::abort();
    using Block = Q::Sites<D>;
    static_assert(sizeof(Block) == w * (D + 1) * sizeof(float));
    const int rows = 1 + 8 * p;
    std::vector<Info<D>> expected(rows), actual(rows);
    std::vector<Block> values((size_t)rows * q.blocks());
    for (int i = 0; i < rows; ++i) {
        const int at = i ? (i - 1) / 8 : -3, kind = i ? (i - 1) % 8 : -1;
        auto* row = values.data() + (size_t)i * q.blocks();
        for (int j = 0; j < p; ++j) {
            auto& a = row[j / w].v;
            int y = (j % w) / 8, z = j % 8;
            float v = (1 + j % 19) / 7.f;
            if (j == at) {
                const float probes[] = {0.f, -1.f, NAN, -INFINITY, INFINITY, 0.f, NAN, std::numeric_limits<float>::denorm_min()};
                v = probes[kind];
            }
            if (j == at + 1 && kind == 5) v = NAN;
            if (j == at + 1 && kind == 6) v = 0.f;
            a[0][y][z] = v;
            for (int k = 1; k <= D; ++k) a[k][y][z] = ((j + k * 3) % 19 - 9) / 11.f;
        }
        for (int j = 0; j < q.blocks(); ++j) {
            Info<D> part;
            Q::close(q, row[j], j * w, part);
            expected[i].add(part);
        }
    }
    // Compare one transfer with a sequence of single-block windows. For
    // both, take only as many rows at once as will fit in the reservation.
    const size_t chunk = g.totals.capacity / 20;
    if (!chunk) std::abort();
    for (int span : {q.blocks(), 1}) {
        for (int start = 0; start < q.blocks(); start += span) {
            g.offset = start * w;
            const int blocks = std::min(span, q.blocks() - start);
            g.v.p = std::min(p - g.offset, blocks * w);
            g.v.pitch = blocks * w;
            g.counts.copy(data.weight.data() + g.offset, g.v.p);
            for (size_t row = 0; row < (size_t)rows; row += chunk) {
                const size_t n = std::min(chunk, rows - row);
                std::vector<float> packed(n * blocks * sizeof(Block) / sizeof(float));
                for (size_t i = 0; i < n; ++i)
                    std::memcpy(packed.data() + i * blocks * w * (D + 1),
                                values.data() + (row + i) * q.blocks() + start, blocks * sizeof(Block));
                g.close<D>(q, g.output.copy(packed.data(), packed.size()), n, actual.data() + row);
            }
        }
        for (int i = 0; i < rows; ++i) {
            ++cases;
            const auto& a = actual[i]; const auto& b = expected[i];
            bad_value += a.ll != b.ll && !(std::isnan(a.ll) && std::isnan(b.ll));
            bad_gradient += a.g != b.g;
            bad_curvature += a.h != b.h;
        }
    }
}
long check_products(int n, int m, long& bad) {
    std::vector<uint8_t> x(n * m);
    uint32_t state = 7;
    for (auto& b : x) {
        state = state * 1664525u + 1013904223u;
        b = (state >> 16) % 5;
    }
    Data<4> data(n, m, x.data());
    TreeSearch<4> search(data);
    Tree tree = search.start();
    for (size_t i = 0; i < tree.edges.size(); ++i) tree.edges[i].length = (1 + i) / 137.;
    Model<4> model;
    model.pi = {.12, .23, .31, .34};
    model.R.fill(1.);
    model.rebuild();
    using Q = RatioEngine<4>;
    Q q(data);
    q.set(tree, model);
    if (m % Q::W) q.gpu.grid = 1;
    if (!std::isfinite(q.gpu.posterior(q, true, true))) std::abort();
    const auto& actual = q.gpu.sums;
    std::vector<double> joint(q.g.E * RATES * 4 * 4);
    Q::Arena a;
    a.pieces(q);
    a.slope.size(q.g.E * RATES);
    a.joint.size(joint.size());
    for (int j = 0; j < q.blocks(); ++j) {
        Q::slope_base(q, j * Q::W, a, q.weight.get()[j].v, q.modal.data(), true);
        for (size_t i = 0; i < joint.size(); ++i) joint[i] += a.joint.get()[i];
    }
    if (joint.size() != actual.size()) std::abort();
    for (size_t i = 0; i < joint.size(); ++i) bad += joint[i] != actual[i];
    return (long)joint.size();
}
// Corner products on tiny edges can underflow even when the ratio is
// finite. Compare every orientation and derivative to the scalar path.
long check_corners(long& bad) {
    using Q = RatioEngine<4>;
    constexpr int n = 8, m = 33;
    Model<4> model;
    model.pi = {.10, .27, .31, .32};
    model.R.fill(1.);
    for (int k = 0; k < 4; ++k) model.R[5 * k] = 0.;
    model.alpha = 1.;
    model.rebuild();
    long cases = 0;
    // Each cherry contributes a term of order branch length. With four
    // cherries, directly multiplying those terms can underflow binary32.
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
        q.gpu.grid = 1;
        q.set(tree, model);
        if (!std::isfinite(q.posterior()) || q.gpu.blocks != 1) std::abort();
        q.gpu.transfer = 0;
        Q::Pass pass;
        for (int e = 0; e < q.g.E; ++e) {
            if (q.g.src[2 * e] < n || q.g.src[2 * e + 1] < n) continue;
            auto left = q.g.child[2 * e], right = q.g.child[2 * e + 1];
            const int edges[] = {left[0] / 2, left[1] / 2, right[0] / 2, right[1] / 2, e};
            for (int i = 0; i < 3; ++i) {
                pass.swap.push_back(q.swap.size());
                auto& t = q.swap.emplace_back();
                t.e = e; t.which = i;
                for (int j = 0; j < 5; ++j) t.t[j] = tree.edges[edges[j]].length;
            }
        }
        q.run(pass);
        const size_t rows = 3 * (n - 3);
        if (rows != pass.s.size()) std::abort();
        std::vector<float> sites(rows * data.p), ref(sites.size());
        q.sites(pass, sites.data());
        std::vector<Info<5>> values(rows);
        Q::Arena a;
        a.size(q, pass);
        for (int i = 0; i < q.blocks(); ++i) {
            Q::pass_base(q, pass, i * Q::W, q.weight.get()[i].v, a);
            for (size_t j = 0; j < rows; ++j) values[j].add(a.s.get()[j]);
            Q::site_base(q, pass, i * Q::W, q.weight.get()[i].v, a, ref.data());
        }
        for (size_t j = 0; j < rows; ++j) {
            const auto& z = pass.s[j];
            bad += z.ll != values[j].ll || z.g != values[j].g || z.h != values[j].h;
        }
        for (size_t j = 0; j < sites.size(); ++j) bad += sites[j] != ref[j];
        cases += rows + sites.size();
    }
    return cases;
}
// The cut and destination can each contain a tiny product. Check both
// their normalization and the restored exponent in every legal long move.
long check_placements(long& bad) {
    constexpr int n = 12, m = 40, states = 20;
    Model<states> model;
    for (int i = 0; i < states; ++i) {
        model.pi[i] = 2. * (1 + i) / (states * (states + 1));
        for (int j = 0; j < states; ++j)
            model.R[i * states + j] = i == j ? 0. : 1. + (i + j) % 7;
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
    using Q = RatioEngine<states>;
    Q q(data);
    q.set(tree, model);
    q.gpu.grid = 1;
    if (!std::isfinite(q.posterior()) || q.blocks() < 2 || q.gpu.blocks != 1) std::abort();
    Q::Pass pass;
    auto length = [&](int d) { return tree.edges[d / 2].length; };
    for (int d = 0; d < 2 * q.g.E; ++d) {
        if (q.g.src[d ^ 1] < n) continue;
        auto [a, b] = q.g.child[d ^ 1];
        for (int z = 0; z < 2 * q.g.E; z += 2) {
            Route r(q.g, d, z), reversed(q.g, d, z ^ 1);
            if (r.through != reversed.through) std::abort();
            if (r.through.size() < 2) continue;
            if (r.z != reversed.z || r.other != reversed.other || r.side != reversed.side) std::abort();
            if (pass.gap.empty() || pass.gap.back() != d) pass.gap.push_back(d);
            pass.move.push_back(q.move.size());
            q.add_move(r, {length(d), length(z) / 2, length(z) / 2}, length(a) + length(b));
        }
    }
    // Four incident-arm choices per ordered nonadjacent pair of internal vertices.
    constexpr size_t rows = 4 * (n - 3) * (n - 4);
    q.run(pass);
    if (pass.m.size() != rows || pass.gap.empty() || pass.g.size() != pass.gap.size()) std::abort();
    auto by_site = pass;
    std::vector<float> got(rows * data.p), expected(got.size());
    q.sites(by_site, got.data());
    std::vector<Info<3>> moves(rows);
    std::vector<Info<1>> gaps(pass.g.size());
    Q::Arena arena;
    arena.size(q, pass);
    for (int b = 0; b < q.blocks(); ++b) {
        Q::pass_base(q, pass, b * Q::W, q.weight.get()[b].v, arena);
        for (size_t j = 0; j < rows; ++j) moves[j].add(arena.m.get()[j]);
        for (size_t j = 0; j < gaps.size(); ++j) gaps[j].add(arena.g.get()[j]);
        Q::site_base(q, by_site, b * Q::W, q.weight.get()[b].v, arena, expected.data());
    }
    auto compare = [&](const auto& a, const auto& b) {
        bad += a.ll != b.ll || a.g != b.g || a.h != b.h;
    };
    for (size_t j = 0; j < rows; ++j) compare(moves[j], pass.m[j]);
    for (size_t j = 0; j < gaps.size(); ++j) compare(gaps[j], pass.g[j]);
    for (size_t j = 0; j < got.size(); ++j) bad += got[j] != expected[j];
    return rows + gaps.size() + got.size();
}
int main(int argc, char** argv) {
    const int d = argc > 1 ? std::atoi(argv[1]) : 0;
    long cases = 0, value = 0, gradient = 0, curvature = 0;
    for (int p : {1, 2, 7, 15, 16, 17, 31, 32, 33, 127, 128, 129, 257}) {
        if (!d || d == 1) check<1>(p, cases, value, gradient, curvature);
        if (!d || d == 3) check<3>(p, cases, value, gradient, curvature);
        if (!d || d == 5) check<5>(p, cases, value, gradient, curvature);
    }
    if (!d || d == 2) {
        cases += check_products(6, 15, value);
        cases += check_products(11, 128, value);
        cases += check_products(16, 129, value);
    }
    if (!d || d == 4) cases += check_corners(value);
    if (!d || d == 6) cases += check_placements(value);
    std::printf("%ld %ld %ld %ld\n", cases, value, gradient, curvature);
    return !cases || value || gradient || curvature;
}
""")
    subprocess.run([
        cxx, "-O3", "-std=c++20", "-fopenmp", "-ffp-contract=off", "-DCLADON_CUDA",
        "-D_GLIBCXX_ASSERTIONS", "-Wall", "-Wextra", "-Werror", f"-I{native}",
        "-c", str(source), "-o", str(obj),
    ], check=True)
    subprocess.run([
        "nvcc", "-ccbin", cxx, "-O3", "-std=c++20", "-arch=native", "--cudart=static",
        "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
        "-Xcompiler=-fopenmp,-ffp-contract=off", str(native / "cladon_cuda.cu"),
        str(obj), "-o", str(exe),
    ], check=True)
    check = subprocess.run([str(exe)], capture_output=True, text=True)
    assert check.returncode == 0, (check.stdout, check.stderr)
    count, value, gradient, curvature = map(int, check.stdout.split())
    assert count > 0 and value == gradient == curvature == 0


def test_reservation_uses_actual_memory(tmp_path):
    """Allocation may fail below the reported size. No CUDA installation needed."""
    import os
    import shutil
    import subprocess
    from cladon import build_native

    cxx = os.environ.get("CXX", "g++")
    if not shutil.which(cxx):
        pytest.skip("C++20 compiler required")
    source, exe = tmp_path / "layout.cpp", tmp_path / "layout"
    source.write_text(r"""
#include "cladon_cuda.hpp"
#include <cassert>
#include <map>

namespace cladon::pathml::device {
size_t reported, available, held;
bool unexpected = false;
size_t available_bytes() { return reported; }
void* allocate(size_t n) {
    assert(!held && n && n <= reported);
    if (unexpected) throw std::logic_error("not a capacity failure");
    if (n > available) throw NoMemory("too large");
    held = n;
    return new std::byte[n];
}
void release(void* p) noexcept {
    if (p) { assert(held); held = 0; delete[] static_cast<std::byte*>(p); }
}
void unpin(void* p) noexcept { assert(!p); }
}
using namespace cladon::pathml::device;
struct Request {
    static constexpr int W = 16;
    static constexpr size_t draws = 1112;
    struct Weights { float x[4 * W]; };
    struct { int n = 4, p = 769; std::vector<uint8_t> obs; } data;
    struct Graph {
        int n = 4;
        std::vector<int> order{0, 2, 4, 6, 8, 9, 1, 3, 5, 7};
        std::vector<int> src{0, 4, 1, 4, 2, 5, 3, 5, 4, 5};
        std::vector<std::array<int, 2>> child;
        Graph() : child(10) { child[8] = {0, 2}; child[9] = {4, 6}; }
    } g;
    Request() {
        data.obs.resize(size_t(data.n) * data.p);
        for (int u = 0; u < data.n; ++u) for (int j = 0; j < data.p; ++j)
            data.obs[size_t(u) * data.p + j] = (j / (1 << u)) % 5;
    }
    int blocks() const { return 1 + (data.p - 1) / W; }
};

// Check class numbers against literal two-tip words. Keep the data fixed,
// but reverse children, exchange tips and restore an earlier topology.
template<int S> void check_classes(Request& q) {
    Backend<S> b;
    b.check_extent(q);
    for (int state = 0; state < 5; ++state) {
        if (state == 1 || state == 4) std::swap(q.g.child[8][0], q.g.child[8][1]);
        if (state == 2 || state == 3) std::swap(q.g.src[0], q.g.src[4]);
        b.arrange(q);
        assert(!b.paged && b.blocks == q.blocks());
        const auto& code = b.code;
        size_t slots = 0;
        for (int d : {8, 9}) {
            auto [l, r] = q.g.child[d];
            const int p = q.data.p;
            const auto at = code.part[d].at;
            std::map<std::array<int, 2>, int> seen;
            for (int i = 0; i < p; ++i) {
                std::array<int, 2> word{q.data.obs[q.g.src[l] * p + i], q.data.obs[q.g.src[r] * p + i]};
                auto [it, first] = seen.emplace(word, seen.size());
                assert(code.map.at(at + i) == it->second);
                if (first) assert(code.map.at(at + p + it->second) == i);
            }
            assert(seen.size() == size_t(code.part[d].size));
            slots += (1 + (seen.size() - 1) / q.W) * q.W;
        }
        assert(b.keys.capacity == code.map.size());
        assert(b.messages.capacity == 4 * (S + 1) * slots);
        assert(b.messages.capacity < 8 * (S + 1) * size_t(q.blocks()) * q.W);
    }
}

template<int S> void test() {
    Request q;
    Backend<S> measure;
    auto bytes = [&](int w) { return measure.layout(q, w, measure.demand(q, w)); };
    const int count = q.blocks(), minimum = std::min(count, THREADS / q.W);
    const size_t full = bytes(count);
    reported = available = full;
    check_classes<S>(q);
    assert(!held);

    // Force direct storage with a smaller grid. Enumerate all balanced
    // width choices, independently of the production quotient jumps.
    for (int grid : {1, minimum, count / 2, count - 1}) {
        const int last = std::min(grid, minimum);
        const auto choices = [&](size_t limit) {
            for (int visits = 1; visits <= count; ++visits) {
                const int width = std::max(last, (count + visits - 1) / visits);
                if (width <= grid && bytes(width) <= limit) return width;
            }
            return 0;
        };
        for (int w : {1, minimum, count / 3, count / 2, count}) {
            for (size_t n : {bytes(w) - 1, bytes(w)}) for (size_t limit : {full, n}) {
                assert(!held);
                available = n;
                reported = limit;
                const int width = choices(std::min(n, limit));
                Backend<S> b;
                try {
                    b.check_extent(q);
                    b.grid = grid;
                    b.arrange(q);
                    assert(width && b.paged && b.blocks == width);
                    assert(b.transfer == b.demand(q, width));
                    assert(held == bytes(width));
                    assert(b.totals.capacity >= 20 && b.votes.capacity >= q.draws);
                    assert(b.messages.capacity == 8u * (S + 1) * width * q.W);
                    try { b.votes.reserve(b.votes.capacity + 1); std::abort(); } catch (const std::logic_error&) {}
                } catch (const Unavailable&) {
                    assert(!width && !held);
                }
            }
        }
    }
    reported = available = full;
    unexpected = true;
    Backend<S> b;
    try { b.check_extent(q); b.arrange(q); std::abort(); } catch (const std::logic_error&) {}
    unexpected = false;
    assert(!held);
}
int main() { test<4>(); test<20>(); }
""")
    subprocess.run([
        cxx, "-O3", "-std=c++20", "-Wall", "-Wextra", "-Werror",
        f"-I{build_native.tree_library().parent}", str(source), "-o", str(exe),
    ], check=True)
    subprocess.run([str(exe)], check=True)
