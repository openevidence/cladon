"""Maximum-likelihood tree search and branch supports."""
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pytest

import cladon

DNA = np.array(list("ACGT"))
AA = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
NATIVE = os.path.join(os.path.dirname(cladon.__file__), "_native")


def _run_cpp(cpp, *flags, edit=None):
    """Compiles a small program against the installed headers (optionally edited copies) and returns its output lines."""
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    with tempfile.TemporaryDirectory() as td:
        inc = NATIVE
        if edit:
            for fn in os.listdir(NATIVE):
                if fn.endswith(".hpp"):
                    text = open(os.path.join(NATIVE, fn)).read()
                    for old, new in edit.get(fn, []):
                        assert text.count(old) == 1, old
                        text = text.replace(old, new)
                    open(os.path.join(td, fn), "w").write(text)
            inc = td
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-ffp-contract=off", "-fopenmp", *flags, f"-I{inc}", src, "-o", exe], check=True)
        return subprocess.run([exe], capture_output=True, text=True, check=True).stdout.strip().splitlines()


def _splits(newick):
    """{taxa on the side without the first name: support} for all internal branches."""
    out, stack, i = [], [], 0
    while newick[i] != ";":
        c = newick[i]
        if c == "(":
            stack.append(set()); i += 1
        elif c == ",":
            i += 1
        else:
            closing = c == ")"
            i += closing
            m = re.compile(r"([^(),:;]*)(?::([0-9.eE+-]+))?").match(newick, i)
            i = m.end()
            if closing:
                taxa = stack.pop()
                if m.group(1):
                    out.append((taxa, float(m.group(1))))
            else:
                taxa = {m.group(1)}
            if stack:
                stack[-1] |= taxa
            else:
                everyone = taxa
    first = min(everyone)
    return {frozenset(t if first not in t else everyone - t): s for t, s in out if 1 < len(t) < len(everyone) - 1}


def _mutate(rng, parent, share, letters=DNA):
    child = parent.copy()
    hit = rng.random(len(parent)) < share
    child[hit] = rng.choice(letters, int(hit.sum()))
    return child


def _tree(records, alphabet):
    return cladon.Cladon(device="cpp_lite").infer_tree([(n, "".join(s)) for n, s in records], alphabet=alphabet)


def test_random_sequences_support_no_split():
    """Independent random DNA has no tree. None of 1,265 splits reaches 0.95, and none of the 498 splits of longer random sequences."""
    for n, L, draws in ((256, 200, 5), (252, 1000, 2)):
        for draw in range(draws):
            rng = np.random.default_rng(70000 + n * 100 + L + draw)
            tree = _tree([(f"d{i:03d}", rng.choice(DNA, L)) for i in range(n)], "dna")
            assert max(_splits(tree.newick).values()) < 0.95


def test_true_splits_of_simulated_trees_are_supported():
    """Sixteen taxa on a balanced tree with 6% change on every branch and 1,000 sites: every true split is found and reaches 0.95."""
    rng = np.random.default_rng(11)
    level = [("", rng.choice(AA, 1000))]
    for _ in range(4):
        level = [(n + b, _mutate(rng, s, 0.06, AA)) for n, s in level for b in "01"]
    splits = _splits(_tree(level, "protein").newick)
    names = [n for n, _ in level]
    for depth in (1, 2, 3):
        for stem in {n[:depth] for n in names}:
            clade = frozenset(n for n in names if n.startswith(stem))
            key = clade if min(names) not in clade else frozenset(names) - clade
            assert splits[key] >= 0.95, stem


def test_a_branch_with_few_changes_gets_the_support_of_a_bootstrap():
    """Forty pairs of sequences, each held together by 1 to 4 shared changes that nothing contradicts. Resampled sites miss k changes with probability
    exp(-k); the pair then has no branch, so its support is 1 - exp(-k). Trees compared at fixed branch lengths alone give more, 0.67 for one change."""
    rng = np.random.default_rng(5)
    root, sites, records, pairs = rng.choice(DNA, 3000), iter(rng.permutation(3000)), [], {k: [] for k in (1, 2, 3, 4)}
    def change(seq, count):
        seq = seq.copy()
        for _ in range(count):
            k = next(sites)
            seq[k] = rng.choice(DNA[DNA != seq[k]])
        return seq
    for i in range(40):
        stem = change(root, 1 + i % 4)
        records += [(f"p{i:02d}{x}", change(stem, 2)) for x in "ab"]
        pairs[1 + i % 4].append(frozenset(n for n, _ in records[-2:]))
    splits = _splits(_tree(records, "dna").newick)
    everyone = frozenset(n for n, _ in records)
    for k, found in pairs.items():
        mean = np.mean([splits.get(p, splits.get(everyone - p)) for p in found])
        assert abs(mean - (1 - np.exp(-k))) < 0.03, (k, mean)


def test_the_starting_model_is_the_same_on_every_processor():
    """numpy takes another logarithm, with other last bits, on processors with AVX-512. The nucleotide model must not depend on that."""
    code = """
import numpy as np
from cladon.evo import build_reversible_dna_gtr
for seed in range(40):
    rng = np.random.default_rng(seed)
    root = rng.integers(0, 4, 500)
    aln = np.array([np.where(rng.random(500) < 0.2, rng.integers(0, 4, 500), root) for _ in range(12)], dtype=np.uint8)
    print("".join(x.tobytes().hex() for x in build_reversible_dna_gtr(aln)))
"""
    umath = getattr(np, "_core", None) or np.core
    features = " ".join(umath._multiarray_umath.__cpu_dispatch__)
    here, plain = (subprocess.run([sys.executable, "-W", "ignore", "-c", code], env={**os.environ, **env}, capture_output=True, text=True, check=True).stdout
                   for env in ({}, {"NPY_DISABLE_CPU_FEATURES": features}))
    assert len(here) > 1000 and here == plain


def test_an_alignment_without_residues_is_refused():
    for sequence in ("", "---"):
        with pytest.raises(ValueError, match="no residues"):
            cladon.infer_tree([(name, sequence) for name in "abcd"], alphabet="dna")


SETUP = r"""
#include <cstdio>
#include <functional>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;
template<int S> Model<S> even(double alpha) {
    Model<S> m;
    m.pi.fill(1.0 / S); m.R.fill(1.0);
    for (int i = 0; i < S; ++i) m.R[i * S + i] = 0.0;
    m.alpha = alpha; m.rebuild();
    return m;
}
// Fits everything that is free on the engine; returns the double-precision log likelihood.
template<int S> double fitted(const Data<S>& data, Tree& t, Model<S>& m) {
    TreeEngine<S> engine(data);
    fit_parameters<S>([&](const Tree& a, const Model<S>& b, Stats<S>& z) { return engine.eval(a, b, z, S == 4); }, t, m, 1e-4, S == 4, 1e-7);
    return log_likelihood(data, t, m);
}
template<int S> InferredTree infer(int N, int M, const std::vector<uint8_t>& aln, const Model<S>& m) {
    const int extra = 0;
    return infer_ml_tree<S>(N, M, aln.data(), 1, &extra, m.eig.pi.data(), m.eig.evals.data(), m.eig.U.data(), m.eig.Uinv.data());
}
// sequences evolved along a random tree with few changes per branch
std::vector<uint8_t> evolve(std::mt19937_64& rg, int N, int M, int S, int percent) {
    std::vector<std::vector<uint8_t>> now(1, std::vector<uint8_t>(M));
    for (auto& x : now[0]) x = rg() % S;
    auto change = [&](std::vector<uint8_t> s) { for (auto& x : s) if ((int)(rg() % 100) < percent) x = rg() % S; return s; };
    while ((int)now.size() < N) { const size_t k = rg() % now.size(); const auto parent = now[k]; now[k] = change(parent); now.push_back(change(parent)); }
    std::vector<uint8_t> out;
    for (auto& s : now) { s = change(s); out.insert(out.end(), s.begin(), s.end()); }
    return out;
}
"""


def test_the_search_finds_the_best_of_all_topologies_cpp():
    """Six taxa have 105 topologies. Each is fitted and valued in double precision; the search must return one that is as likely as the best."""
    out = _run_cpp(SETUP + r"""
int main() {
    const int N = 6, M = 60;
    for (int rep = 0; rep < 12; ++rep) {
        std::mt19937_64 rg(500 + rep);
        const auto aln = evolve(rg, N, M, 20, 15 + 5 * (rep % 4));
        const Data<20> data(N, M, aln.data());
        const auto model = even<20>(1.0);
        double best = -INFINITY;
        int count = 0;
        // all ways to add taxa 3, 4, 5 to the three-taxon tree
        std::function<void(Tree, int)> add = [&](Tree t, int x) {
            if (x == N) {
                Tree u; u.N = N; u.edges = t.edges;
                u.adj_node.assign((2 * N - 2) * 3, -1); u.adj_edge.assign((2 * N - 2) * 3, -1); u.rebuild_adj();
                Model<20> m = model;
                best = std::max(best, fitted(data, u, m)); ++count;
                return;
            }
            for (size_t e = 0; e < t.edges.size(); ++e) {
                Tree u = t;
                const int c = N + x - 2, v = u.edges[e].v;
                u.edges[e].v = c;
                u.edges.push_back({c, v, 0.1, 1.0});
                u.edges.push_back({c, x, 0.1, 1.0});
                add(u, x + 1);
            }
        };
        Tree t; t.N = N;
        for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.1, 1.0});
        add(t, 3);
        const auto found = infer<20>(N, M, aln, model);
        std::printf("%d %.6f %.6f\n", count, best, found.ll);
    }
}
""")
    assert len(out) == 12
    for line in out:
        count, best, found = line.split()
        assert int(count) == 105
        assert float(found) >= float(best) - 0.02, line


def test_instruction_sets_group_sizes_and_hardened_containers_agree_cpp():
    """The wide and the plain build of every kernel, any number of places looked at together, and pieces of the tree of any size return the same bits."""
    cpp = SETUP + r"""
int main() {
    auto show = [](const InferredTree& t) { std::printf("%.17g", t.ll); for (const auto& e : t.tree.edges) std::printf(" %d %d %.17g %.6f", e.u, e.v, e.length, e.support); std::printf("\n"); };
    std::mt19937_64 rg(9);
    for (int N : {4, 5, 40}) {
        show(infer<4>(N, 700, evolve(rg, N, 700, 4, 8), even<4>(0.7)));
        show(infer<20>(N, 150, evolve(rg, N, 150, 20, 12), even<20>(0.7)));
    }
}
"""
    plain = _run_cpp(cpp, "-D_GLIBCXX_ASSERTIONS", edit={
        "cladon_tree_engine.hpp": [('__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")', "false"),
                                   ("PIECE = (1 << 17) / (2 * (int)MSG);", "PIECE = 3;"), ("size_t room = 2 * (size_t)g.E;", "size_t room = 5;")],
        "cladon_branch_support.hpp": [("constexpr size_t GROUP = size_t(1) << 22,", "constexpr size_t GROUP = 5000,"), ("last - next < 8 * (size_t)g.E", "last - next < 7")]})
    half = _run_cpp(cpp, edit={"cladon_tree_engine.hpp": [('__builtin_cpu_supports("avx512f")', "false")]})
    assert _run_cpp(cpp) == half == plain


def test_a_branch_at_its_longest_length_does_not_block_the_others_cpp():
    """A Newton step that would take one length far beyond the longest allowed one stops that length there and still moves the other."""
    out = _run_cpp(r"""
#include <cstdio>
#include "cladon_pathml.hpp"
int main() {
    cladon::pathml::Info<2> v;
    v.ll = -50.0; v.g = {4.0, -3.0}; v.h[0][0] = 0.01; v.h[1][1] = 10.0;
    const auto [gain, x] = v.advance({1.0, 1.0}, 1e-7);
    std::printf("%.6f %.6f %.6f\n", gain, x[0], x[1]);
}
""")
    gain, first, second = map(float, out[0].split())
    assert first == 10.0 and abs(second - 0.7) < 1e-3 and gain > 30.0


def test_branches_without_length_take_the_most_probable_arrangement_cpp():
    """Where a branch has no length its three arrangements are equally likely. With five taxa every inner branch cuts off two of them, so the shape
    of the tree says nothing, and the returned arrangement loses least when the branch gets a tiny length (double-precision likelihoods of all three)."""
    out = _run_cpp(SETUP + r"""
int main() {
    int checked = 0, best_kept = 0;
    for (int rep = 0; rep < 60; ++rep) {
        std::mt19937_64 rg(900 + rep);
        const int N = 5, M = 80;
        std::vector<uint8_t> aln((size_t)N * M), anc(M);
        for (auto& x : anc) x = rg() % 4;
        for (int i = 0; i < N; ++i) for (int j = 0; j < M; ++j) aln[(size_t)i * M + j] = rg() % 100 < 30 ? rg() % 4 : anc[j];
        auto best = infer<4>(N, M, aln, even<4>(1.0));
        const Data<4> data(N, M, aln.data());
        Model<4> m = even<4>(1.0);
        fitted(data, best.tree, m);
        const Tree& t = best.tree;
        const Graph g(t);
        std::vector<int> bare;
        for (int e = 0; e < g.E; ++e) if (g.src[2 * e] >= N && g.src[2 * e + 1] >= N && t.edges[e].length <= 2e-7) bare.push_back(e);
        if (bare.size() != 1) continue;
        const int e = bare[0];
        const auto a = g.child[2 * e], b = g.child[2 * e + 1];
        auto len = [&](int d) { return t.edges[d / 2].length; };
        double value[3];
        for (int j = 0; j < 3; ++j) {
            Tree u = t;
            if (j < 2) Rearrangement{a[0], b[j], len(a[0]), 1e-5, len(b[j]), len(a[1]), 0.0, b[1 - j], len(b[1 - j])}.apply(g, t, u, 1e-7);
            else u.edges[e].length = 1e-5;
            u.rebuild_adj();
            value[j] = log_likelihood(data, u, m);
        }
        ++checked;
        best_kept += value[2] >= std::max(value[0], value[1]) - 1e-6;
    }
    std::printf("%d %d\n", checked, best_kept);
}
""")
    checked, best_kept = map(int, out[-1].split())
    assert checked >= 8 and best_kept == checked


def test_the_unresolved_part_of_a_tree_takes_the_shape_of_the_resolved_part_cpp():
    """The exponent of clade sizes that is fitted to the branches with length: about 1 on pure-birth trees, about 0 where all trees are equally likely,
    negative on ladders, 0 without any branch to learn from, and finite when every branch agrees. Then 400 taxa with few changes per branch, on
    balanced trees and on ladders: arranging the branches without length by it finds more true splits than the likelihood slopes alone, on both."""
    out = _run_cpp(SETUP + r"""
Tree grown(std::mt19937_64& rg, int N, int kind) {                         // 0 pure birth, 1 uniform, 2 ladder
    std::vector<int> tips{0, 1, 2};
    Tree t; t.N = N;
    for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.05, 0.0});
    std::vector<int> pendant{0, 1, 2};
    for (int i = 3; i < N; ++i) {
        const int e = kind == 0 ? pendant[rg() % i] : kind == 1 ? (int)(rg() % t.edges.size()) : pendant[i - 1], c = N + i - 2, v = t.edges[e].v;
        // a new taxon joins edge e = (u, v), which becomes (u, c) and (c, v)
        t.edges[e].v = c;
        t.edges.push_back({c, v, 0.05, 0.0});
        t.edges.push_back({i, c, 0.05, 0.0});
        pendant.push_back((int)t.edges.size() - 1);
    }
    t.adj_node.assign((2 * N - 2) * 3, -1); t.adj_edge.assign((2 * N - 2) * 3, -1); t.rebuild_adj();
    return t;
}
double exponent(const Tree& t) {
    const Graph g(t);
    std::vector<int> size(2 * g.E, 1);
    for (int d : g.order) if (g.src[d] >= g.n) size[d] = size[g.child[d][0]] + size[g.child[d][1]];
    return TreeSearch<4>::shape(g, t, size, 1e-7);
}
int main() {
    std::mt19937_64 rg(3);
    for (int kind = 0; kind < 3; ++kind) { double sum = 0.0; for (int k = 0; k < 10; ++k) sum += exponent(grown(rg, 1000, kind)); std::printf("%.4f\n", sum / 10); }
    Tree bare = grown(rg, 50, 1);
    for (auto& e : bare.edges) e.length = 1e-7;
    std::printf("%.4f\n%.4f\n", exponent(bare), exponent(grown(rg, 6, 2)));
}
""")
    birth, uniform, ladder, nothing, few = map(float, out)
    assert 0.6 < birth < 1.4 and abs(uniform) < 0.2 and ladder < -1.0 and nothing == 0.0 and np.isfinite(few), out

    slopes = [("- bend * std::log((double)std::min(with, g.n - with))", "")]
    cpp = SETUP + r"""
int main() {
    const int N = 256, M = 300;
    for (int ladder = 0; ladder < 2; ++ladder)
        for (int rep = 0; rep < 6; ++rep) {
            std::mt19937_64 rg(40 + rep);
            auto change = [&](std::vector<uint8_t> s, int tenths) { for (auto& x : s) if ((int)(rg() % 1000) < tenths) x = rg() % 4; return s; };
            std::vector<uint8_t> root(M);
            for (auto& x : root) x = rg() % 4;
            std::vector<std::vector<uint8_t>> now{root};
            if (ladder) { std::vector<std::vector<uint8_t>> tips; auto s = root; for (int i = 0; i + 1 < N; ++i) { tips.push_back(change(s, 6)); s = change(s, 6); } tips.push_back(s); now = tips; }
            else while ((int)now.size() < N) { std::vector<std::vector<uint8_t>> two; for (auto& s : now) { two.push_back(change(s, 8)); two.push_back(change(s, 8)); } now = two; }
            std::vector<int> name(N);
            for (int i = 0; i < N; ++i) name[i] = i;
            std::shuffle(name.begin(), name.end(), rg);
            std::vector<uint8_t> aln((size_t)N * M);
            for (int i = 0; i < N; ++i) std::copy(now[i].begin(), now[i].end(), aln.begin() + (size_t)name[i] * M);
            const auto t = infer<4>(N, M, aln, even<4>(5.0)).tree;
            // splits of the true tree that were found: clades of a balanced tree are blocks of 2^k neighbours, those of a ladder are prefixes
            std::vector<int> where(N);
            for (int i = 0; i < N; ++i) where[name[i]] = i;
            const Graph g(t);
            std::vector<std::vector<int>> below(2 * g.E);
            int found = 0;
            for (int d : g.order) {
                if (g.src[d] < N) below[d] = {where[g.src[d]]};
                else { below[d] = below[g.child[d][0]]; const auto& b = below[g.child[d][1]]; below[d].insert(below[d].end(), b.begin(), b.end()); }
                const int size = (int)below[d].size();
                if (size < 2 || size > N - 2) continue;
                const auto [low, high] = std::minmax_element(below[d].begin(), below[d].end());
                if (*high - *low + 1 != size) continue;
                if (ladder ? *low == 0 : (size & (size - 1)) == 0 && *low % size == 0 && !(size == N / 2 && *low == 0)) ++found;
            }
            std::printf("%d ", found);
        }
}
"""
    fitted, alone = ([list(map(int, x.split())) for x in _run_cpp(cpp, edit=e)][0] for e in (None, {"cladon_tree_search.hpp": slopes}))
    for name, part in (("balanced", slice(0, 6)), ("ladder", slice(6, 12))):
        assert sum(fitted[part]) > sum(alone[part]), (name, fitted[part], alone[part])


def test_protein_masks_do_not_interfere_across_sites_cpp():
    """All amino acid subsets can be joined and counted even beside different masks."""
    _run_cpp(SETUP + r"""
#include <cassert>
int main() {
    using T = Masks<20>;
    for (unsigned k = 0; k <= T::ANY; ++k) {
        T::Word a{}, b{}, out{};
        int conflicts = 0, seen = 0;
        for (int j = 0; j < T::SITES; ++j) {
            const uint64_t x = (k + ((j + 1) % T::DIGITS) * T::ANY) & T::ANY;
            const uint64_t y = ((k ^ (T::ANY >> (j % 20))) + j) & T::ANY;
            a.v[j / T::DIGITS] |= x << (T::STEP * (j % T::DIGITS));
            b.v[j / T::DIGITS] |= y << (T::STEP * (j % T::DIGITS));
            conflicts += !(x & y);
            seen += x != T::ANY;
        }
        assert(T::observed(a) == seen);
        Fitch<20>::merge(&out, &a, &b, 1);
        assert(Fitch<20>::conflicts(&a, &b, 1) == conflicts);
        for (int j = 0; j < T::SITES; ++j) {
            auto value = [&](const auto& v) { return (v.v[j / T::DIGITS] >> (T::STEP * (j % T::DIGITS))) & T::ANY; };
            const auto x = value(a), y = value(b);
            assert(value(out) == ((x & y) ? (x & y) : (x | y)));
            assert(!(out.v[j / T::DIGITS] & T::FLAG));
        }
    }
}
""")


def test_stepwise_addition_matches_exhaustive_scalar_joins_cpp():
    """Every split, including ties and missing observations, agrees with a fresh all-edge search."""
    _run_cpp(SETUP + r"""
#include <cassert>

template<int S> void check(int n, int width, bool empty, std::mt19937_64& rng) {
    auto raw = evolve(rng, n, width, S, 12);
    for (auto& x : raw) if (empty || rng() % 5 == 0) x = S;
    Data<S> data(n, width, raw.data());
    TreeSearch<S> search(data);
    auto tree = search.grow();
    std::vector<int> observed(n, 0), order(n);
    for (int col : search.fitch.informative)
        for (int i = 0; i < n; ++i) observed[i] += data.get(i, col) != Data<S>::full;
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int i, int j) { return observed[i] > observed[j]; });
    std::vector<std::array<int, 2>> edges;
    for (int i = 0; i < 3; ++i) edges.push_back({order[i], n});
    auto join = [](unsigned x, unsigned y) { return (x & y) ? x & y : x | y; };
    for (int i = 3; i < n; ++i) {
        const int size = (int)edges.size();
        std::vector<std::vector<int>> incident(2 * n - 2);
        for (int d = 0; d < 2 * size; ++d) incident[edges[d / 2][d % 2]].push_back(d);
        std::vector<int> cost(size, 0);
        for (int col : search.fitch.informative) {
            std::vector<unsigned> label(2 * size, 0);
            auto state = [&](auto&& self, int d) -> unsigned {
                if (label[d]) return label[d];
                const int u = edges[d / 2][d % 2];
                if (u < n) return label[d] = data.get(u, col);
                unsigned mask = 0;
                for (int p : incident[u]) if (p != d) mask = join(mask, self(self, p ^ 1));
                return label[d] = mask;
            };
            for (int e = 0; e < size; ++e) {
                const auto midpoint = join(state(state, 2 * e), state(state, 2 * e + 1));
                cost[e] += !(midpoint & data.get(order[i], col));
            }
        }
        const int e = (int)(std::min_element(cost.begin(), cost.end()) - cost.begin());
        const int c = n + i - 2, v = edges[e][1];
        edges[e][1] = c;
        edges.push_back({c, v});
        edges.push_back({c, order[i]});
    }
    assert(tree.edges.size() == edges.size());
    for (size_t i = 0; i < edges.size(); ++i)
        assert(tree.edges[i].u == edges[i][0] && tree.edges[i].v == edges[i][1]);
}
int main() {
    std::mt19937_64 rng(404);
    check<4>(49, 513, false, rng);
    check<20>(49, 129, false, rng);
    check<4>(35, 1, true, rng);
    check<20>(35, 1, true, rng);
}
""")


def test_whole_tree_length_can_exceed_the_per_branch_range_cpp():
    """Every four successive tips on this ladder cost three changes per column."""
    out = _run_cpp(SETUP + r"""
int main() {
    using F = Fitch<4>;
    constexpr int n = 8192, copies = 1 << 19;
    Tree t;
    t.init_star_or_empty(n);
    t.edges.push_back({0, n, 0.1, 0.0});
    t.edges.push_back({1, n, 0.1, 0.0});
    for (int i = 2; i < n - 1; ++i) {
        const int v = n + i - 1;
        t.edges.push_back({v - 1, v, 0.1, 0.0});
        t.edges.push_back({i, v, 0.1, 0.0});
    }
    t.edges.push_back({n - 1, 2 * n - 3, 0.1, 0.0});
    t.rebuild_adj();
    std::vector<uint8_t> raw(n);
    for (int i = 0; i < n; ++i) raw[i] = i % 4;
    Data<4> data(n, 1, raw.data());
    F f(data);
    f.refresh(t);
    std::printf("%lld\n", (long long)f.length());

    // All columns are identical. Share their expanded messages by state
    // set so the native length reduction needs no multi-gigabyte matrix.
    f.width = copies / F::Sets::SITES;
    std::array<std::vector<F::Word>, 16> rows;
    for (auto& d : f.msg) {
        F::Word block{};
        unsigned key = 0;
        for (int s = 0; s < 4; ++s) if ((*d)[s].v[0] & 1) {
            key |= 1u << s;
            for (auto& bits : block[s].v) bits = ~uint64_t(0);
        }
        if (rows[key].empty()) rows[key].assign(f.width, block);
        d = rows[key].data();
    }
    std::printf("%lld\n", (long long)f.length());
}
""")
    single, repeated = map(int, out)
    assert single == 8192 * 3 // 4
    assert repeated == single * (1 << 19)


def test_protein_parsimony_storage_is_lossless_cpp():
    """Insertion and both edge directions are independent of the storage budget."""
    _run_cpp(SETUP + r"""
#include <cassert>
int main() {
    using F = Fitch<20>;
    using Word = F::Word;
    std::mt19937_64 rng(141);
    for (int n : {3, 7, 73}) for (int m : {1, 23, 24, 25, 409}) {
        auto raw = evolve(rng, n, m, 20, 17);
        for (auto& x : raw) if (rng() % 4 == 0) x = 255;
        const Data<20> data(n, m, raw.data());
        TreeSearch<20> s(data);
        const Tree before = s.grow();
        auto& f = s.fitch;
        f.release(); f.cache = 0; f.arrange(nullptr);
        s.begin_survey();
        const Tree after = s.grow();
        assert(before.edges.size() == after.edges.size());
        for (size_t i = 0; i < before.edges.size(); ++i) {
            assert(before.edges[i].u == after.edges[i].u);
            assert(before.edges[i].v == after.edges[i].v);
        }
        F dense(data);
        dense.refresh(before); f.refresh(after);
        assert(f.compact() && f.length() == dense.length());
        dense.survey(); f.survey();
        const size_t bytes = f.width * sizeof(Word);
        std::vector<Word> tmp(f.width);
        for (int d = 0; d < 2 * f.g.E; ++d)
            assert(!std::memcmp(f.incoming(d, tmp.data()), dense.msg[d], bytes));
        for (size_t k = 0; k < f.regions.size(); ++k)
            assert(!std::memcmp(f.envelope(k), dense.at(k, 0), bytes));
        const auto released = f.fixed_rows.bytes() + f.scratch.bytes.room + f.terminal.room * sizeof(F::Codes);
        s.end_survey();
        assert(f.release() == released - std::min(released, s.engine.tips.capacity()));
        assert(!f.release());
    }
    // Changes in a lane may include several states at once, not only
    // singletons or exchanges of two states.
    F::Ribbon tape;
    tape.init(1, 1, 1);
    Word a{}, b{}, out{};
    for (int j = 0; j < 8; ++j) {
        a.v[j] = F::Sets::ONES;
        b.v[j] = a.v[j] | ((uint64_t{1} << (j + 1)) - 1);
    }
    tape.write_core(0, &a); tape.write(0, &b, &a, 0);
    assert(!std::memcmp(&b, tape.read(0, &out), sizeof(Word)));
}
""")


def test_reusing_a_likelihood_engine_drops_an_undersized_bank_cpp():
    """A tree evaluated from locators must not read the preceding tree's matrices."""
    _run_cpp(SETUP + r"""
#include <cassert>
int main() {
    using E = TreeEngine<20>;
    auto tree = [](int n) {
        Tree t; t.init_star_or_empty(n);
        for (int i = 0; i < 3; ++i) t.edges.push_back({i, n, 0.5, 0.0});
        for (int i = 3; i < n; ++i) {
            const int parent = t.edges[i - 3].v, x = n + i - 2;
            t.edges[i - 3].v = x;
            t.edges.push_back({x, parent, 0.5, 0.0});
            t.edges.push_back({x, i, 0.5, 0.0});
        }
        t.rebuild_adj();
        return t;
    };
    const uint8_t three[] = {0, 1, 2};
    const Data<20> small(3, 1, three);
    const size_t limit = E(small).reusable() / (RATES * E::M);
    const int n = (int)((limit + 3) / 2 + 1);
    std::vector<uint8_t> raw(n);
    for (int i = 0; i < n; ++i) raw[i] = i % 20;
    const Data<20> data(n, 1, raw.data());
    const auto model = even<20>(0.8);
    const Tree large = tree(n);
    E reused(data), fresh(data);
    reused.set(tree(3), model);
    assert(reused.P.get());
    reused.set(large, model); fresh.set(large, model);
    assert(!reused.P.get() && reused.posterior() == fresh.posterior());
}
""")


def test_skipping_parts_of_the_tree_loses_no_candidate_cpp():
    """The parsimony scan passes over parts of the tree that cannot hold a useful target. Looking everywhere instead gives the same trees."""
    cpp = SETUP + r"""
int main() {
    std::mt19937_64 rg(21);
    auto show = [](const InferredTree& t) { std::printf("%.17g %d %d", t.ll, t.interchanges, t.regrafts); for (const auto& e : t.tree.edges) std::printf(" %d %d %.17g %.6f", e.u, e.v, e.length, e.support); std::printf("\n"); };
    show(infer<4>(150, 400, evolve(rg, 150, 400, 4, 4), even<4>(0.7)));
    show(infer<20>(120, 150, evolve(rg, 120, 150, 20, 8), even<20>(0.7)));
}
"""
    everywhere = _run_cpp(cpp, edit={"cladon_parsimony.hpp": [
        ("if (skip(y, bound)) continue;", ""),
        ("if ((!mem.wanted || f.many[k] > 1) && skip(a.edge, limit)) { k = a.end; continue; }", ""),
    ]})
    assert _run_cpp(cpp) == everywhere


def test_parts_of_two_trees_are_valued_like_whole_trees_cpp():
    """Two trees that differ by a few random regrafts are cut into the parts in which they differ. Putting one part into the other tree changes the
    double-precision likelihood by what the engine says, in both directions, and putting in all of them gives the other tree."""
    out = _run_cpp(SETUP + r"""
template<int S> void check(std::mt19937_64& rg, int N, int M, int percent, int& parts_seen, double& worst) {
    const auto aln = evolve(rg, N, M, S, percent);
    const auto m = even<S>(0.8);
    const Tree t = infer<S>(N, M, aln, m).tree;
    Tree other = t;
    for (int k = 0; k < 4; ++k) {
        const Graph g(other);
        int d;
        do d = rg() % (2 * g.E); while (g.src[d ^ 1] < N);
        std::vector<int> targets, stack = {g.child[d ^ 1][0], g.child[d ^ 1][1]};
        while (!stack.empty()) { const int y = stack.back(); stack.pop_back(); if (g.src[y] >= N) for (int z : g.child[y]) { targets.push_back(z); stack.push_back(z); } }
        if (targets.empty()) continue;
        Tree u = other;
        g.regraft(other, u, d, targets[rg() % targets.size()]);
        u.rebuild_adj();
        other = u;
    }
    for (auto& e : other.edges) e.length = 0.01 + (rg() % 100) * 0.002;
    other.rebuild_adj();
    const Data<S> data(N, M, aln.data());
    TreeEngine<S> engine(data);
    const Tree* tree[2] = {&t, &other};
    for (int k = 0; k < 2; ++k) {
        const Tree &host = *tree[k], &guest = *tree[1 - k];
        const Differences<S> parts(host, guest, 1e-7);
        std::vector<typename TreeEngine<S>::Patch> patch;
        for (const auto& p : parts.part) patch.push_back(p.patch[1]);
        engine.set(host, m);
        engine.posterior();
        const auto gain = engine.gains(patch);
        const double base = log_likelihood(data, host, m);
        Tree all = host;
        for (size_t i = 0; i < parts.part.size(); ++i) {
            Tree u = host;
            parts.replace(i, guest, u);
            parts.replace(i, guest, all);
            u.rebuild_adj();
            worst = std::max(worst, std::abs(log_likelihood(data, u, m) - base - gain[i]));
            ++parts_seen;
        }
        all.rebuild_adj();
        auto one = taxa_behind(Graph(all)), two = taxa_behind(Graph(guest));
        std::sort(one.begin(), one.end());
        std::sort(two.begin(), two.end());
        if (one != two) std::printf("DIFFERENT TREE\n");
    }
}
int main() {
    std::mt19937_64 rg(4);
    int parts = 0;
    double worst = 0.0;
    for (int rep = 0; rep < 12; ++rep) { check<4>(rg, 10 + 6 * rep, 300, 8, parts, worst); check<20>(rg, 10 + 3 * rep, 120, 15, parts, worst); }
    std::printf("%d %.6f\n", parts, worst);
}
""")
    assert len(out) == 1, out[0]
    parts, worst = out[0].split()
    assert int(parts) >= 60 and float(worst) < 0.02


def test_nothing_is_left_to_improve_at_the_end_of_a_climb_cpp():
    """A climb looks again only at what changed and at what it remembers. A search without any memory that looks at every rearrangement of the final
    tree finds none that raises the likelihood."""
    out = _run_cpp(SETUP + r"""
template<int S> void check(std::mt19937_64& rg, int N, int M, int percent) {
    const auto aln = evolve(rg, N, M, S, percent);
    const Data<S> data(N, M, aln.data());
    TreeSearch<S> search(data);
    Tree t = search.start();
    Model<S> m = even<S>(0.8);
    search.climb(t, m);
    const double before = log_likelihood(data, t, m);
    TreeSearch<S> fresh(data);
    const bool better = fresh.round(t, m, Scope::ALL);
    std::printf("%d %.4f\n", better, log_likelihood(data, t, m) - before);
}
int main() {
    std::mt19937_64 rg(17);
    for (int rep = 0; rep < 8; ++rep) { check<4>(rg, 60 + 20 * rep, 300, 4 + 4 * rep); check<20>(rg, 40 + 5 * rep, 120, 10 + 5 * rep); }
}
""")
    assert len(out) == 16
    assert all(line == "0 0.0000" for line in out), out


def test_escapes_only_improve_the_tree_cpp():
    """The search with and without the step that leaves local optima, on divergent sequences: never worse, and better on several of them."""
    cpp = SETUP + r"""
int main() {
    std::mt19937_64 rg(33);
    for (int rep = 0; rep < 10; ++rep) {
        std::printf("%.4f\n", infer<4>(60, 150, evolve(rg, 60, 150, 4, 35), even<4>(0.7)).ll);
        std::printf("%.4f\n", infer<20>(40, 60, evolve(rg, 40, 60, 20, 45), even<20>(0.7)).ll);
    }
}
"""
    alone = [float(x) for x in _run_cpp(cpp, edit={"cladon_tree_search.hpp": [("        if (escape(t, m)) climb(t, m);\n", "")]})]
    both = [float(x) for x in _run_cpp(cpp)]
    assert all(b >= a - 0.02 for a, b in zip(alone, both))
    assert sum(b > a + 0.1 for a, b in zip(alone, both)) >= 3, list(zip(alone, both))


def test_arranging_star_like_trees_ends_cpp():
    """Trees whose inner branches all have no length: choosing among the equally likely arrangements must end. Preferring the better slope at every
    branch alone goes round in circles on each of these alignments, because neighbouring branches change each other's slopes a little."""
    out = _run_cpp(SETUP + r"""
#include <unistd.h>
int main() {
    alarm(120);
    for (int seed : {3, 5, 6, 9, 10, 17, 18, 22}) {
        std::mt19937_64 rg(seed);
        const int N = 40 + rg() % 260, M = 200 + rg() % 1000, percent = 5 + rg() % 30, holes = rg() % 60;
        std::vector<uint8_t> aln((size_t)N * M), anc(M);
        for (auto& x : anc) x = rg() % 4;
        for (int i = 0; i < N; ++i) for (int j = 0; j < M; ++j) aln[(size_t)i * M + j] = (int)(rg() % 100) < holes ? 4 : (int)(rg() % 100) < percent ? rg() % 4 : anc[j];
        Tree t; t.N = N;
        for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, 0.02 + (rg() % 100) * 0.003, 0.0});
        for (int i = 3; i < N; ++i) {
            const int e = (int)(rg() % t.edges.size()), v = t.edges[e].v;
            const double length = t.edges[e].length;
            t.edges[e] = {t.edges[e].u, N + i - 2, t.edges[e].u < N ? length : 1e-7, 0.0};
            t.edges.push_back({v, N + i - 2, v < N ? length : 1e-7, 0.0});
            t.edges.push_back({i, N + i - 2, 0.02 + (rg() % 100) * 0.003, 0.0});
        }
        t.adj_node.assign((2 * N - 2) * 3, -1); t.adj_edge.assign((2 * N - 2) * 3, -1); t.rebuild_adj();
        auto m = even<4>(0.5 + (rg() % 10) * 0.2);
        const Data<4> data(N, M, aln.data());
        TreeSearch<4> search(data);
        const double before = log_likelihood(data, t, m);
        search.settle(t, m);
        std::printf("%d %.6f\n", seed, log_likelihood(data, t, m) - before);
    }
}
""")
    assert len(out) == 8
    assert all(float(line.split()[1]) > 0 for line in out), out


def test_default_tree_and_joint_support_do_not_depend_on_the_seed(monkeypatch):
    """Both a local-optimum escape and the support calculation see the same data, not a random draw."""
    rng = np.random.default_rng(652)
    ancestor = rng.choice(DNA, 320)
    groups = [_mutate(rng, ancestor, 0.12) for _ in range(5)]
    records = [(f"t{i:02d}", _mutate(rng, groups[i // 6], 0.17)) for i in range(30)]
    answers = []
    for seed in (0, 1, 101, 202, 303, 404, 505):
        monkeypatch.setenv("CLADON_SUPPORT_SEED", str(seed))
        tree = _tree(records, "dna")
        answers.append((tree.newick, tree.loglik))
    assert len(set(answers)) == 1
    supports = _splits(answers[0][0])
    assert len(supports) == len(records) - 3
    assert any(0.0 < z < 0.95 for z in supports.values())
    assert any(z >= 0.95 for z in supports.values())


def test_resampled_pattern_counts_conserve_the_alignment_length_cpp():
    """The count table must keep even the low bit of a multiplicity above the binary32 integer limit."""
    _run_cpp(r"""
#include <cassert>
#include <cstdint>
#include "cladon_branch_support.hpp"
using namespace cladon::pathml;
int main() {
    for (const auto& w : std::vector<std::vector<int>>{
        {7, 2, 1, 3}, {1, 65534}, {1, 65535}, {1, 65536}, {16777217},
        {24000001, 1, 1}, {1, 2, 24000003}, {2147483601, 1, 1}}) {
        Resampling rs(w);
        rs.hold(0);
        const int64_t length = std::accumulate(w.begin(), w.end(), int64_t{});
        for (int b = 0; b < DRAWS; ++b) {
            int64_t sum = 0;
            for (int k : rs.place) {
                sum += k < 0 ? int64_t(rs.frequent[(size_t)~k * rs.WIDTH + b])
                             : int64_t(rs.rare[(size_t)k * rs.WIDTH + b]);
            }
            assert(sum == length);
        }
    }
}
""")


def test_quadrature_of_rare_events_and_streamed_rival_resolution_cpp():
    """Compare to exact binomial absence probabilities and an independent full sort of all rivals."""
    _run_cpp(r"""
#include <cassert>
#include <random>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;
int main() {
    for (int m : {37, 65537, 24000001}) for (int k : {1, 2, 3, 4}) {
        const std::vector<int> w{k, m - k};
        Resampling rs(w);
        for (int panels : {1, 2, 4}) {
            int absent = 0;
            for (int j = 0; j < panels; ++j) {
                rs.panel(j, panels);
                rs.hold(0);
                assert(rs.place[0] >= 0);
                for (int b = 0; b < DRAWS; ++b) absent += rs.rare[(size_t)rs.place[0] * rs.WIDTH + b] == 0;
            }
            const double exact = std::exp(m * std::log1p(-double(k) / m));
            assert(std::abs(absent - panels * DRAWS * exact) <= 0.5);
        }
    }
    using Frontier = TreeSearch<4>::Frontier;
    const double last = std::sqrt(2.0 * std::log(double(DRAWS)));
    std::mt19937_64 rng(826);
    for (int trial = 0; trial < 40; ++trial) {
        std::vector<Frontier::Place> all;
        for (int k = 0; k < 1024; ++k) {
            const double z = trial == 0 ? 0.0 : trial == 1 ? (k < 8 ? 0.0 : last) : (int(rng() % 36) - 3) / 10.0;
            all.emplace_back(z, k);
        }
        std::shuffle(all.begin(), all.end(), rng);
        Frontier f;
        f.clear(last);
        for (auto [z, k] : all) f.offer(z, k);
        std::vector<int> chosen, reference;
        f.collect(chosen);
        std::sort(all.begin(), all.end());
        double amplitude = 1.0, mass = 1.0;
        for (auto [z, k] : all) {
            const double w = z <= 0.0 ? 1.0 : std::exp(-0.5 * z * z);
            amplitude += std::sqrt(w);
            mass += w;
            if (amplitude * amplitude / mass > 2.0 * std::sqrt(double(DRAWS))) break;
            reference.push_back(k);
        }
        assert(chosen == reference);
    }
}
""")


def test_weyl_cubic_quadrature_non_resonance_and_edge_guards_cpp():
    """Verify cubic Weyl quadrature eliminates near-square resonance (k=200 -> q=39999..40003),
    Frontier (-1.0, 49.0) reverse-edge tie invariance, Binomial(0,0), empty Resampling({}), and >INT_MAX overflow guard."""
    _run_cpp(r"""
#include <cassert>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;

int main() {
    // 1. Near-square Weyl non-resonance at k=200 (q = 39999, 40001 for 2-mut; q = 40001..40003 for 3-mut)
    {
        const int P = 40005;
        std::vector<int> w(P, 1);
        Resampling rs(w);
        rs.panel(0, 1);
        // Check joint absence probability of near-square pattern pair (39999, 40001) and triple (40001, 40002, 40003)
        // Expected independent absence probability = exp(-2) ~ 0.13534 (pair) and exp(-3) ~ 0.04979 (triple)
        std::vector<int> c_39999(DRAWS), c_40001(DRAWS), c_40002(DRAWS), c_40003(DRAWS);
        for (int first = 0; first < P; first += rs.window) {
            rs.hold(first);
            const int end = std::min(P, first + rs.window);
            auto grab = [&](int idx, std::vector<int>& dst) {
                if (idx >= first && idx < end) {
                    const int k = rs.place[idx];
                    for (int b = 0; b < DRAWS; ++b)
                        dst[b] = k < 0 ? rs.frequent[(size_t)~k * rs.WIDTH + b] : (int)rs.rare[(size_t)k * rs.WIDTH + b];
                }
            };
            grab(39999, c_39999); grab(40001, c_40001); grab(40002, c_40002); grab(40003, c_40003);
        }
        int z2 = 0, z3 = 0;
        for (int b = 0; b < DRAWS; ++b) {
            if (c_39999[b] == 0 && c_40001[b] == 0) ++z2;
            if (c_40001[b] == 0 && c_40002[b] == 0 && c_40003[b] == 0) ++z3;
        }
        const double p2 = (double)z2 / DRAWS, p3 = (double)z3 / DRAWS;
        assert(std::abs(p2 - std::exp(-2.0)) < 0.04);
        assert(std::abs(p3 - std::exp(-3.0)) < 0.04);
    }

    // 2. Frontier (-1.0, 49.0) reverse-edge 0.5-ULP tie invariance
    {
        using Frontier = TreeSearch<4>::Frontier;
        const double sum = -1.0, sd = 49.0;
        auto run_order = [&](const std::vector<int>& ids) {
            Frontier f;
            f.clear(std::sqrt(2.0 * std::log((double)DRAWS)));
            for (int id : ids) {
                if (sum >= 0.0) f.offer(sd > 0.0 ? -sum / sd : 0.0, id);
                else if (sd > 0.0) f.offer(-sum / sd, id);
            }
            std::vector<int> out;
            f.collect(out);
            return out;
        };
        std::vector<int> fwd(128), rev(128);
        for (int i = 0; i < 128; ++i) { fwd[i] = i; rev[i] = 127 - i; }
        assert(run_order(fwd) == run_order(rev));
    }

    // 3. Binomial(0, 0), empty Resampling({}), and > INT_MAX overflow guard
    {
        Binomial b0(0, 0);
        assert(std::isfinite(b0.odds) && std::isfinite(b0.log_zero));
        std::vector<double> m;
        assert(b0.quantile(0, 0.5, m) == 0);

        std::vector<int> empty_w;
        Resampling rs0(empty_w);
        AlignedArray<float> y;
        rs0.sum(nullptr, 2, y);
        for (int j = 0; j < 2 * Resampling::WIDTH; ++j) assert(y.get()[j] == 0.0f);

        bool threw = false;
        try {
            std::vector<int> big_w{std::numeric_limits<int>::max(), 1};
            Resampling rs_big(big_w);
        } catch (const std::exception&) {
            threw = true;
        }
        assert(threw);
    }
    return 0;
}
""")


def test_parsimony_and_tree_engine_compile_no_omp_werror():
    """Verify parsimony and tree-engine headers compile cleanly under -Wall -Wextra -Werror without -fopenmp."""
    import subprocess, tempfile
    from pathlib import Path
    nat = Path(cladon.__file__).resolve().parent / "_native"
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "check_noomp.cpp"
        src.write_text('#include "cladon_tree_search.hpp"\nint main() { return 0; }\n', encoding="utf-8")
        p = subprocess.run(
            ["g++", "-fsyntax-only", "-std=c++20", "-march=x86-64", "-Wall", "-Wextra", "-Werror", f"-I{nat}", str(src)],
            capture_output=True, text=True,
        )
        assert p.returncode == 0, f"no-OMP -Werror failed:\n{p.stderr}"


def test_tree_engine_retain_true_to_false_transition_clears_P_cpp():
    """Verify TreeEngine<20>::set transitioning retain true -> false clears P cleanly instead of leaving stale state."""
    _run_cpp(SETUP + r"""
#include <cassert>
static Tree make_chain(int N, double bl) {
    Tree t;
    t.N = N;
    for (int k = 0; k < 3; ++k) t.edges.push_back({k, N, bl, 0.0});
    for (int i = 3; i < N; ++i) {
        const int e = (int)t.edges.size() - 1, c = N + i - 2, v = t.edges[e].v;
        t.edges[e].v = c;
        t.edges.push_back({c, v, bl, 0.0});
        t.edges.push_back({i, c, bl, 0.0});
    }
    t.adj_node.assign((2 * N - 2) * 3, -1);
    t.adj_edge.assign((2 * N - 2) * 3, -1);
    t.rebuild_adj();
    return t;
}
int main() {
    std::mt19937_64 rg(77);
    const int N = 12, M = 32;
    std::vector<uint8_t> aln((size_t)N * M);
    for (auto& x : aln) x = (uint8_t)(rg() % 20);
    const Data<20> data(N, M, aln.data());
    Model<20> m = even<20>(1.0);
    TreeEngine<20> eng(data);
    Tree t1 = make_chain(N, 0.1);
    eng.set(t1, m);
    assert(std::isfinite(eng.posterior()));
    Tree t2 = make_chain(N, 0.25);
    eng.set(t2, m);
    assert(std::isfinite(eng.posterior()));
    return 0;
}
""")


def test_branch_fits_do_not_repeat_for_output_tiles():
    """An exactly stationary likelihood needs one evaluation per rival and one pass, even when the votes span tiles."""
    result = _run_cpp(r"""
#include <cstdio>
#include "cladon_branch_support.hpp"
using namespace cladon::pathml;

// The independent one-step oracle makes all branches eligible. The second
// rival ties the fitted tree on every other branch, including the last tile.
static int passes = 0;
static std::vector<int> fits, scores;
template<> void TreeEngine<4>::slopes_at_zero(const vector<int>& edges, float* row, int, const Receiver& emit) {
    std::fill_n(row, edges.size(), 1.0f);
    if (emit) emit(0, 1);
}
template<> void TreeEngine<4>::run(Pass& a, Pass& b) {
    ++passes;
    for (auto* p : {&a, &b}) {
        p->s.assign(p->swap.size(), {});  // zero gradient, zero gain
        for (int i : p->swap) ++fits[2 * swap[i].e + swap[i].which];
    }
}
template<> void TreeEngine<4>::sites(const Pass& p, float* row, int, const Receiver& emit) {
    for (int i : p.swap) {
        const auto& s = swap[i];
        ++scores[2 * s.e + s.which];
        *row++ = s.which && (s.e % 2) ? 0.0f : -1.0f;
    }
    if (emit) emit(0, 1);
}
int main() {
    const int n = 4 + Resampling::GROUP / (2 * Resampling::WIDTH);
    Tree t;
    t.N = n;
    vector<int> inner;
    for (int i = 0; i < n; ++i) t.edges.push_back({i, n + std::clamp(i - 1, 0, n - 3)});
    for (int i = 0; i < n - 3; ++i) {
        inner.push_back((int)t.edges.size());
        t.edges.push_back({n + i, n + i + 1});
    }
    t.rebuild_adj();
    const vector<uint8_t> column(n, 0);
    Data<4> d(n, 1, column.data());
    TreeEngine<4> engine(d);
    engine.g.reset(t);
    fits.resize(2 * t.edges.size());
    scores.resize(fits.size());
    Resampling draws(d.weight);
    vector<size_t> l(t.edges.size()), r(l.size());
    support_panel(engine, t, -1.0, {}, inner, draws, l, r);
    for (int e : inner) {
        for (int j : {0, 1}) if (fits[2*e+j] != 1 || scores[2*e+j] != 1) return 1;
        const size_t expected = e % 2 ? DRAWS / 2 : 0;
        if (l[e] != expected || r[e] != expected) return 2;
    }
    std::printf("%d\n", passes);
}
""")
    assert list(map(int, result)) == [1]


def test_cuda_resampling_spans_the_grid_limit():
    """Exercise the host dispatcher without a device: three grids, two windows, different input and output strides."""
    result = _run_cpp(r"""
#include "cladon_cuda.hpp"
#include <cstdio>
#include <cstring>
using namespace cladon::pathml::device;
namespace cladon::pathml::device {
void* allocate(size_t bytes) { return ::operator new(bytes); }
void release(void* p) noexcept { ::operator delete(p); }
void copy_to_device(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }
void copy_to_host(void* to, const void* from, size_t n) { std::memcpy(to, from, n); }

// A CPU stand-in for one legal kernel launch. The rows are distinguishable,
// and each draw records which row and window it received.
void launch_resample_sum(const float* x, int P, int first, int, int rows,
                         const int*, const uint8_t*, const int*, int width, int, bool add, float* y) {
    if (rows > 65535) throw std::length_error("oversized grid");
    for (int i = 0; i < rows; ++i) for (int j = 0; j < width; ++j) {
        float& cell = y[i * width + j];
        cell = (add ? cell : 0) + x[i * P + first] + j;
    }
}
}
struct Input {
    static constexpr int WIDTH = 2;
    int patterns = 3, window = 2;
    std::vector<int> place, frequent;
    std::vector<uint8_t> rare;
    void hold(int) {}
};
struct Output {
    std::vector<float> data;
    void size(size_t n) { data.resize(n); }
    float* get() { return data.data(); }
};
int main() {
    constexpr int n = 2 * 65535 + 1;
    Input in; Output out;
    std::vector<float> x(n * in.patterns);
    for (size_t i = 0; i < x.size(); ++i) x[i] = (float)i;
    try {
        Device<4> dev;
        dev.run_resample_sum(in, x.data(), n, in.WIDTH, out);
    } catch (const std::length_error& e) { std::puts(e.what()); return 0; }
    for (int i = 0; i < n; ++i) for (int j = 0; j < in.WIDTH; ++j)
        if (out.get()[i * in.WIDTH + j] != 6 * i + 2 + 2 * j) return 1;
    std::puts("ok");
}
""", "-Wall", "-Wextra", "-Werror")
    assert result == ["ok"]

def test_cuda_scratch_growth_uses_only_replacement_space():
    """A replacement fits on this device, but the replacement plus the old array does not."""
    result = _run_cpp(r"""
#include "cladon_cuda.hpp"
#include <cstdio>
#include <new>
using namespace cladon::pathml::device;
namespace cladon::pathml::device {
static void* live = nullptr;
static constexpr size_t device_bytes = 5 * sizeof(float);
void* allocate(size_t n) {
    if (live || n > device_bytes) throw std::bad_alloc();
    return live = ::operator new(n);
}
void release(void* p) noexcept {
    if (!p) return;
    if (p != live) std::terminate();
    ::operator delete(p);
    live = nullptr;
}
}
int main() {
    {
        Buffer<float> buf;
        float* p = buf.reserve(3);
        if (p != buf.reserve(2)) return 1;
        try { p = buf.reserve(5); }
        catch (const std::bad_alloc&) { std::puts("overlap"); return 0; }
        if (p != live || buf.capacity != 5) return 1;
        try { buf.reserve(6); return 1; }
        catch (const std::bad_alloc&) {}
        if (buf.data || buf.capacity || live) return 1;
        if (!buf.reserve(1)) return 1;
    }
    if (live) return 1;
    std::puts("ok");
}
    """, "-Wall", "-Wextra", "-Werror")
    assert result == ["ok"]


def test_file_inference_releases_parsed_sequences(tmp_path, monkeypatch):
    """File-owned sequence text is not part of the native alignment's lifetime."""
    import weakref
    import cladon.engine as engine

    class Text(str):
        pass

    path = tmp_path / "aligned.phy"
    path.write_text("4 4\na AACG\nb ACCG\nc TGGA\nd TTGA\n")
    read = engine.read_alignment_with_headers
    records = read(path)[0]
    model = cladon.Cladon(device="cpu")
    expected = model.infer_tree(records, alphabet="dna")
    native = model.lib
    refs, live = [], []

    def inspect_rows(path):
        rows, headers, fmt = read(path)
        rows = [(n, Text(s)) for n, s in rows]
        refs.extend(weakref.ref(s) for _, s in rows)
        return rows, headers, fmt

    class Probe:
        def __getattr__(self, name):
            return getattr(native, name)

        def cladon_infer_tree(self, *args):
            live.append(sum(ref() is not None for ref in refs))
            return native.cladon_infer_tree(*args)

    monkeypatch.setattr(engine, "read_alignment_with_headers", inspect_rows)
    model.lib = Probe()
    actual = model.infer_tree(path, alphabet="dna")
    assert actual.newick == expected.newick and actual.loglik == expected.loglik
    assert len(refs) == len(records)
    assert live == [0]


def test_two_observed_residues_share_the_unobserved_alphabet_cpp():
    """Store both directions and every union for the price of three bits per position per set."""
    used, allowed = map(int, _run_cpp(SETUP + r"""
#include <cassert>
int main() {
    using F = Fitch<20>;
    // Three possible bits: the two observed residues, and the remaining
    // states which occur together in a missing observation. Include one
    // partially filled word, every physical residue and repeated patterns.
    const int n = 24, capacity = 8 * (64 / 3), m = 2 * capacity + 1;
    std::vector<uint8_t> raw(n * m);
    for (int i = 0; i < n; ++i) for (int c = 0; c < m; ++c) {
        const int r = (i + 3 * c) % 11;
        raw[i * m + c] = r == 0 ? 255 : (c + (r <= 5 ? 0 : 7)) % 20;
    }
    const Data<20> data(n, m, raw.data());
    const Tree t = TreeSearch<20>(data).grow();
    F dense(data), small(data, nullptr, 0);
    dense.refresh(t); small.refresh(t);
    dense.survey(); small.survey();
    assert((int)small.informative.size() == m);
    assert(small.length() == dense.length());
    for (int e = 0; e < dense.g.E; ++e)
        assert((bool)small.changed[e] == (F::conflicts(dense.msg[2*e], dense.msg[2*e+1], dense.width) != 0));
    const size_t words = (m + capacity - 1) / capacity;
    const size_t payload = (n + 4 * (n - 2)) * words * sizeof(F::Word);
    std::printf("%zu %zu\n", small.release(), payload);
}
""")[0].split())
    assert 0 < used <= allowed


def test_windowed_pattern_sums_match_all_at_once_cpp():
    """Splitting site rows between any two patterns must preserve the floating-point sum for every draw."""
    _run_cpp(r"""
#include <cassert>
#include "cladon_branch_support.hpp"
using namespace cladon::pathml;
int main() {
    const int rows = 3, cols = Resampling::WINDOW + 1;
    vector<int> w(cols);
    vector<float> table(rows * cols);
    for (int i = 0; i < cols; ++i) w[i] = i % 127 == 0 ? 270 : i % 4;
    for (int j = 0; j < rows * cols; ++j)
        table[j] = std::ldexp((float)((j * 9349u) % 457u) - 213.f, j % 19 - 3);
    Resampling all(w), partial(w);
    AlignedArray<float> ref, sum;
    all.sum(table.data(), rows, ref);
    int start = 0;
    for (int end : {1, 17, cols / 2, cols - 2, cols}) {
        const int width = end - start;
        vector<float> tile(rows * width);
        for (int i = 0; i < rows; ++i)
            std::copy_n(table.data() + i * cols + start, width, tile.data() + i * width);
        partial.append(tile.data(), rows, sum, start, width);
        start = end;
    }
    assert(!std::memcmp(ref.get(), sum.get(), rows * Resampling::WIDTH * sizeof(float)));
}
""")


def test_reusing_a_likelihood_engine_clears_tip_slope_when_budget_exceeded_cpp():
    """Reusing a TreeEngine across a multi-block small tree (allocating tip_slope) and a larger
    tree where P fits in reusable() but P + tip_slope does not must clear tip_slope."""
    _run_cpp(SETUP + r"""
#include <cassert>
int main() {
    using E = TreeEngine<20>;
    auto tree = [](int n) {
        Tree t; t.init_star_or_empty(n);
        for (int i = 0; i < 3; ++i) t.edges.push_back({i, n, 0.5, 0.0});
        for (int i = 3; i < n; ++i) {
            const int parent = t.edges[i - 3].v, x = n + i - 2;
            t.edges[i - 3].v = x;
            t.edges.push_back({x, parent, 0.5, 0.0});
            t.edges.push_back({x, i, 0.5, 0.0});
        }
        t.rebuild_adj();
        return t;
    };
    const uint8_t three[] = {0, 1, 2};
    const Data<20> tiny(3, 1, three);
    const size_t limit = E(tiny).reusable() / (RATES * E::M);
    // Pick n so that E = 2n-3 <= limit < E + n = 3n-3 (retain P, do NOT retain tip_slope)
    const int n = (int)((limit + 4) / 3 + 2);
    assert((size_t)(2 * n - 3) <= limit && (size_t)(3 * n - 3) > limit);
    const int M_sites = 96; // > BLOCK (ensures blocks() > 1)
    std::vector<uint8_t> raw((size_t)n * M_sites);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < M_sites; ++j)
            raw[(size_t)i * M_sites + j] = (uint8_t)((i + j * 3) % 20);
    const Data<20> data(n, M_sites, raw.data());
    const auto model = even<20>(0.8);
    const Tree small = tree(4), mid = tree(n);
    E reused(data), fresh(data);
    assert(reused.blocks() > 1);
    reused.set(small, model);
    assert(reused.P.get() && reused.tip_slope.get());
    reused.set(mid, model);
    fresh.set(mid, model);
    assert(reused.P.get() && !reused.tip_slope.get());
    assert(reused.posterior() == fresh.posterior());
    return 0;
}
""")
