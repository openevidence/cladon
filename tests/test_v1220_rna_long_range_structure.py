"""RNA secondary structure without a limit on base-pair span: partition function, tile Pair-HMM engine, consensus structure."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest

import cladon

NATIVE = Path(cladon.__file__).resolve().parent / "_native"
WC = {"A": "U", "C": "G", "G": "C", "U": "A"}


def _run_cpp(source: str, *flags: str) -> str:
    cxx = shutil.which("g++") or shutil.which("clang++")
    if cxx is None:
        pytest.skip("no C++ compiler")
    with tempfile.TemporaryDirectory() as d:
        src, exe = Path(d) / "t.cpp", Path(d) / "t"
        src.write_text(source, encoding="utf-8")
        subprocess.run([cxx, "-O2", "-std=c++20", "-ffp-contract=off", *flags, f"-I{NATIVE}", str(src), "-o", str(exe)], check=True)
        return subprocess.run([str(exe)], check=True, capture_output=True, text=True, timeout=600).stdout


def _pairs(ss: str) -> set[tuple[int, int]]:
    stack, out = [], set()
    for i, c in enumerate(ss):
        if c == "(":
            stack.append(i)
        elif c == ")":
            out.add((stack.pop(), i))
    assert not stack
    return out


ENUMERATION = r"""
#include "cladon_rna_structure.hpp"
#include <cstdio>
#include <map>
#include <random>
using namespace std; using namespace cladon::rna_struct;
// Every nested structure of a short RNA, scored loop by loop with the published Turner 2004 rules.
static const double RT = 0.61632098;
static const double STACK[6][6] = {{-0.93,-1.10,-2.08,-2.24,-0.55,-1.36},{-1.33,-0.93,-2.11,-2.35,-1.00,-1.27},{-2.35,-2.24,-3.26,-3.42,-1.53,-2.51},
                                   {-2.11,-2.08,-2.36,-3.26,-1.41,-2.11},{-1.27,-1.36,-2.11,-2.51,-0.50,1.29},{-1.00,-0.55,-1.41,-1.53,0.30,-0.50}};
static double end_penalty(int t) { return (t == 2 || t == 3) ? 0.0 : 0.45; }
static double hairpin(int n) { static const double h[7] = {0,0,0,5.40,5.60,5.70,5.40}; return n <= 6 ? h[n] : 5.40 + 1.75*RT*log(n/3.0); }
static double loop(int a, int b) { const int n = a + b; if (a == 0 || b == 0) return n == 2 ? 2.80 : 3.20 + 1.75*RT*log(n/3.0); return 1.70 + 1.75*RT*log(n/2.0) + min(3.0, 0.6*abs(a - b)); }
struct All {
    vector<uint8_t> s; int L = 0; double agree = 0.0; map<pair<int,int>, double> prior, P; vector<int> to; double Z = 0.0; int multi = 0;
    double ratio(int i, int j) { auto it = prior.find({i, j}); return it == prior.end() ? 1.0 : it->second; }
    int type(int i, int j) { return rna_pair_type(s[i], s[j]); }
    double weight() {
        double E = 0.0, w = 1.0;
        for (int i = 0; i < L; ++i) {
            const int j = to[i]; if (j <= i) continue;
            vector<pair<int,int>> in; for (int k = i + 1; k < j; ++k) if (to[k] > k) { in.push_back({k, to[k]}); k = to[k]; }
            const bool stacked = in.size() == 1 && in[0].first == i + 1 && in[0].second == j - 1;
            w *= (1.0 - agree) + agree * max(1.0, ratio(i, j) / (stacked ? ratio(i + 1, j - 1) : 1.0));
            if (in.empty()) E += hairpin(j - i - 1) + end_penalty(type(i, j));
            else if (in.size() == 1) {
                const int p = in[0].first, q = in[0].second, a = p - i - 1, b = j - q - 1;
                if (a + b > 30) return 0.0;
                if (a + b == 0) E += STACK[type(i, j)][type(p, q)];
                else if (a + b == 1) E += 3.80 + STACK[type(i, j)][type(p, q)];
                else E += loop(a, b) + end_penalty(type(i, j)) + end_penalty(type(p, q));
            } else { ++multi; E += 3.40 + end_penalty(type(i, j)); for (auto& x : in) E += 0.40 + end_penalty(type(x.first, x.second)); }
        }
        for (int k = 0; k < L; ++k) if (to[k] > k) { E += end_penalty(type(k, to[k])); k = to[k]; }
        return w*exp(-E/RT);
    }
    void walk(int i) {
        while (i < L && to[i] != -1) ++i;
        if (i >= L) { const double b = weight(); Z += b; for (int k = 0; k < L; ++k) if (to[k] > k) P[{k, to[k]}] += b; return; }
        to[i] = -2; walk(i + 1); to[i] = -1;
        for (int j = i + 4; j < L; ++j) {
            if (to[j] != -1 || type(i, j) < 0) continue;
            bool nested = true;
            for (int k = 0; k < j && nested; ++k) if (to[k] >= 0 && k != i && (k > i ? (to[k] < i || to[k] > j) : (to[k] > i && to[k] < j))) nested = false;
            if (!nested) continue;
            to[i] = j; to[j] = i; walk(i + 1); to[i] = to[j] = -1;
        }
    }
};
int main() {
    mt19937 rg(3); double worst = 0.0; size_t n = 0; int multi = 0;
    for (int t = 0; t < 80; ++t) {
        All r; r.L = 12 + t % 10; r.s.resize(r.L); r.to.assign(r.L, -1);
        for (auto& c : r.s) { const int u = rg() % 100; c = u < 18 ? 0 : u < 48 ? 1 : u < 80 ? 2 : 3; }
        if (t % 9 == 0) r.s[rg() % r.L] = 4;
        r.agree = (t % 3) ? 0.2 + 0.2*(t % 4) : 0.0;
        PairPrior h; h.agree = (float)r.agree; h.at.assign(r.L + 1, 0);
        for (int j = 0; j < r.L; ++j) { for (int i = 0; i + 4 <= j; ++i) if (rg() % 5 == 0) { const float x = 1.0f + (float)(rg() % 1000)*0.3f; r.prior[{i, j}] = x; h.i.push_back(i); h.ratio.push_back(x); } h.at[j + 1] = (int)h.i.size(); }
        r.walk(0); multi += r.multi > 0;
        const RnaSeqFold f = fold_rna_mccaskill(r.s.data(), r.L, 0.0f, r.agree > 0.0 ? &h : nullptr);
        map<pair<int,int>, double> got; for (int i = 0; i < r.L; ++i) for (int k = f.arc_off[i]; k < f.arc_off[i + 1]; ++k) if (f.arcs[k].partner > i) got[{i, f.arcs[k].partner}] = f.arcs[k].p;
        for (auto& [k, v] : r.P) { worst = max(worst, fabs(got[k] - v/r.Z)); ++n; }
        for (auto& [k, v] : got) if (!r.P.count(k)) worst = max(worst, v);
    }
    printf("%zu %d %.3g\n", n, multi, worst);
}
"""


def test_partition_function_equals_full_enumeration():
    """Pair probabilities equal those of an exhaustive enumeration of all structures, with and without family evidence."""
    n, multi, worst = _run_cpp(ENUMERATION).split()
    assert int(n) > 2000 and int(multi) > 10
    assert float(worst) < 2e-6


def _stem(rng, n):
    s = "".join(rng.choice(list("GC"), size=n))
    return s, "".join(WC[c] for c in reversed(s))


@pytest.mark.parametrize("length", [600, 5000])
def test_closing_stem_of_any_span_is_recovered(length):
    """Sixteen closing base pairs of an otherwise unstructured RNA are found whatever they span, in the alignment of its homologs."""
    rng = np.random.default_rng(length)
    core = "".join(rng.choice(list("AC"), size=length - 32, p=[0.7, 0.3]))
    recs = []
    for k in range(4):
        five, three = _stem(rng, 16)
        body = list(core)
        for i in np.flatnonzero(rng.random(len(body)) < 0.05):
            body[i] = "A" if body[i] == "C" else "C"
        recs.append((f"r{k}", five + "".join(body) + three))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = cladon.align(recs, alphabet="rna", device="cpu", run_null_calibration=False)
    assert len(res.consensus_structure) == len(res.aligned_seqs[0]) == len(res.pair_probability)
    found = _pairs(res.consensus_structure)
    for row in res.aligned_seqs:
        column = [c for c, ch in enumerate(row) if ch != "-"]
        assert sum((column[i], column[length - 1 - i]) in found for i in range(16)) >= 12


def _family(rng, n, helices, loops, divergence):
    """Homologous RNAs whose helices keep pairing while their bases change."""
    nts, pairs = np.array(list("ACGU")), [("G", "C"), ("C", "G"), ("A", "U"), ("U", "A")]
    order = []  # nested arms: h0 h1 h1' h2 h2' ... h0'
    order.append((0, 0))
    for h in range(1, len(helices)):
        order += [(h, 0), (h, 1)]
    order.append((0, 1))
    base = [[pairs[k] for k in rng.integers(0, 4, size=w)] for w in helices]
    gaps = ["".join(nts[rng.integers(0, 4, size=w)]) for w in loops]
    recs, ref = [], []
    for k in range(n):
        hel = [[pairs[rng.integers(0, 4)] if rng.random() < divergence else p for p in h] for h in base]
        s = ""
        cols = []
        for a, (h, side) in enumerate(order):
            arm = "".join(p[0] for p in hel[h]) if side == 0 else "".join(p[1] for p in reversed(hel[h]))
            cols += [("h", a, i) for i in range(len(arm))]
            s += arm
            if a < len(gaps):
                g = "".join(nts[rng.integers(0, 4)] if rng.random() < divergence else c for c in gaps[a])
                cut = int(rng.integers(0, 6))
                s += g[cut:]
                cols += [("l", a, i) for i in range(cut, len(g))]
        recs.append((f"s{k}", s))
        ref.append(cols)
    return recs, ref


def _helix_recall(res, ref):
    names = {n: k for k, n in enumerate(res.names)}
    where = []
    for n in res.names:
        cols, out, p = ref[names[n]], {}, 0
        for c, ch in enumerate(res.aligned_seqs[names[n]]):
            if ch != "-":
                if cols[p][0] == "h":
                    out[cols[p]] = c
                p += 1
        where.append(out)
    hit = tot = 0
    for a in range(len(where)):
        for b in range(a):
            for key, c in where[a].items():
                tot += 1
                hit += where[b].get(key) == c
    return hit / tot


def test_structure_guides_alignment_above_two_thousand_nucleotides():
    """RNAs of ~2,400 nt whose helices diverged by compensatory changes align better with the structure model than without it."""
    rng = np.random.default_rng(20261230)
    helices, loops = [12] + [11] * 34, [22 + int(x) for x in rng.integers(0, 10, size=69)]
    recs, ref = _family(rng, 6, helices, loops, 0.45)
    assert min(len(s) for _, s in recs) ** 2 > 4_000_000
    rna = cladon.align(recs, alphabet="rna", device="cpu", run_null_calibration=False)
    dna = cladon.align([(n, s.replace("U", "T")) for n, s in recs], alphabet="dna", device="cpu", run_null_calibration=False)
    with_structure, without = _helix_recall(rna, ref), _helix_recall(dna, ref)
    assert with_structure > without + 0.02, (with_structure, without)


def test_structure_is_independent_of_order_and_threads():
    rng = np.random.default_rng(5)
    recs, _ = _family(rng, 7, [9, 8, 8, 8], [12, 7, 11, 6, 12, 7, 10], 0.25)
    a = cladon.align(recs, alphabet="rna", device="cpu", threads=1, run_null_calibration=False)
    b = cladon.align(recs, alphabet="rna", device="cpu", threads=4, run_null_calibration=False)
    c = cladon.align(recs[::-1], alphabet="rna", device="cpu", threads=4, run_null_calibration=False)
    assert a.aligned_seqs == b.aligned_seqs == c.aligned_seqs[::-1]
    assert a.consensus_structure == b.consensus_structure == c.consensus_structure
    assert np.array_equal(a.pair_probability, b.pair_probability) and np.array_equal(a.pair_probability, c.pair_probability)
    assert "(" in a.consensus_structure


def test_no_structure_without_homology():
    rng = np.random.default_rng(9)
    recs = [(f"n{k}", "".join(rng.choice(list("ACGU"), size=300))) for k in range(6)]
    res = cladon.align(recs, alphabet="rna", device="cpu")
    assert not res.homologous
    assert res.consensus_structure == "" and res.pair_probability is None


def test_structure_line_in_stockholm_output(tmp_path):
    rng = np.random.default_rng(6)
    recs, _ = _family(rng, 5, [9, 8, 8], [12, 7, 11, 6, 12], 0.2)
    res = cladon.align(recs, alphabet="rna", device="cpu", run_null_calibration=False)
    res.to_alignment(tmp_path / "a.sto")
    text = (tmp_path / "a.sto").read_text(encoding="utf-8")
    line = [ln.split()[-1] for ln in text.splitlines() if ln.startswith("#=GC SS_cons")]
    assert line == [res.consensus_structure]
    # The same structure from the alignment alone, and for alignments CLADON did not make.
    again, prob = cladon.rna_consensus_structure(res.aligned_seqs)
    assert again == res.consensus_structure and np.array_equal(prob, res.pair_probability)
    assert cladon.rna_consensus_structure(["GGGGAAAACCCC", "GGGGA-AACCCC", "GCGGAAAACCGC"])[0] == "((((....))))"
    assert cladon.rna_consensus_structure([]) [0] == "" and cladon.rna_consensus_structure(["---"])[0] == "..."


TILES = r"""
#include "cladon_tile_engine.hpp"
#include <cstdio>
#include <functional>
#include <random>
using namespace cladon; using namespace std;
static mt19937_64 rg(5); static double U() { return (double)(rg() >> 11)*0x1p-53; }
static const double NI = -1e300;
static double lsum(double a, double b) { if (b > a) swap(a, b); return (a <= NI/2) ? NI : a + log1p(exp(max(b - a, -745.0))); }
// Plain log-space forward-backward in which only the cells of the windows exist.
static double reference(int A, int B, const vector<float>& E, const pairs::Gaps& g, const tiles::Windows& w, vector<double>& P) {
    const double o1 = log(g.open1), o2 = log(g.open2), m1 = log(g.more1), m2 = log(g.more2), s1 = log(1 - g.more1), s2 = log(1 - g.more2), go = log(max(0.05, 1 - 2*(g.open1 + g.open2)));
    const size_t W = (size_t)B + 1, n = ((size_t)A + 1)*W; auto I = [&](int i, int j) { return (size_t)(i + 1)*W + (size_t)(j + 1); };
    auto on = [&](int i, int j) { return i < A && j < B && j/64 >= w.lo[i/64] && j/64 < w.hi[i/64]; }; auto le = [&](int i, int j) { return log((double)E[(size_t)i*B + j]); };
    vector<double> M(n, NI), X(n, NI), V(n, NI), Y(n, NI), H(n, NI), T(n, NI); T[I(-1, -1)] = 0.0;
    for (int j = 0; j < B; ++j) if (on(0, j)) T[I(-1, j)] = lsum(s1 + o1 + j*m1, s2 + o2 + j*m2);
    for (int i = 0; i < A; ++i) if (on(i, 0)) T[I(i, -1)] = lsum(s1 + o1 + i*m1, s2 + o2 + i*m2);
    for (int i = 0; i < A; ++i) for (int j = 0; j < B; ++j) if (on(i, j)) { const size_t k = I(i, j), u = I(i - 1, j), l = I(i, j - 1); M[k] = le(i, j) + T[I(i - 1, j - 1)]; X[k] = lsum(o1 + M[u], m1 + X[u]); V[k] = lsum(o2 + M[u], m2 + V[u]); Y[k] = lsum(o1 + M[l], m1 + Y[l]); H[k] = lsum(o2 + M[l], m2 + H[l]); T[k] = lsum(lsum(go + M[k], s1 + lsum(X[k], Y[k])), s2 + lsum(V[k], H[k])); }
    const size_t e = I(A - 1, B - 1); const double z = lsum(lsum(M[e], lsum(X[e], V[e])), lsum(Y[e], H[e])); P.assign((size_t)A*B, 0.0);
    vector<double> b0(n, NI), bx(n, NI), bv(n, NI), by(n, NI), bh(n, NI); auto at = [&](vector<double>& v, int i, int j) { return on(i, j) ? v[I(i, j)] : NI; };
    for (int i = A - 1; i >= 0; --i) for (int j = B - 1; j >= 0; --j) if (on(i, j)) { const size_t k = I(i, j); const double u = on(i + 1, j + 1) ? le(i + 1, j + 1) + b0[I(i + 1, j + 1)] : NI, en = (k == e) ? 0.0 : NI;
        bx[k] = lsum(lsum(s1 + u, m1 + at(bx, i + 1, j)), en); bv[k] = lsum(lsum(s2 + u, m2 + at(bv, i + 1, j)), en); by[k] = lsum(lsum(s1 + u, m1 + at(by, i, j + 1)), en); bh[k] = lsum(lsum(s2 + u, m2 + at(bh, i, j + 1)), en);
        b0[k] = lsum(lsum(go + u, en), lsum(o1 + lsum(at(bx, i + 1, j), at(by, i, j + 1)), o2 + lsum(at(bv, i + 1, j), at(bh, i, j + 1)))); P[(size_t)i*B + j] = exp(M[k] + b0[k] - z); }
    return z;
}
static void check(int A, int B, const vector<float>& E, const tiles::Windows& w, double* worst) {
    pairs::Gaps g; g.open1 = 0.01; g.open2 = 0.003; g.more1 = 0.6; g.more2 = 0.95; vector<double> P; const double z = reference(A, B, E, g, w, P);
    auto weights = [&](int i0, int rows, int j0, int cols, float* out, size_t wide) { for (int r = 0; r < rows; ++r) memcpy(out + (size_t)r*wide, E.data() + (size_t)(i0 + r)*B + j0, (size_t)cols*4); };
    for (int level : {pairs::isa_level(), 3, 1}) {
        if (level > pairs::isa_level()) continue;
        tiles::Work k; pairs::Sparse o; tiles::sum_pair(A, B, weights, g, w, 1e-9f, o, k, level); vector<double> Q((size_t)A*B, 0.0);
        for (int i = 0; i < A; ++i) for (int q = o.start[i]; q < o.start[i + 1]; ++q) Q[(size_t)i*B + o.col[q]] = o.p[q];
        for (size_t q = 0; q < Q.size(); ++q) worst[0] = max(worst[0], fabs(Q[q] - P[q]));
        worst[1] = max(worst[1], fabs(z - o.log_z)/max(1.0, fabs(z)));
    }
}
int main() {
    double worst[2] = {0.0, 0.0};
    for (int t = 0; t < 60; ++t) { // random scores in random windows
        const int A = 65 + (int)(rg() % 300), B = 65 + (int)(rg() % 300), ns = (A + 63)/64, nb = (B + 63)/64, off = (int)(rg() % 100) - 50; const double hi = 1 + 4*U(); vector<float> E((size_t)A*B);
        for (int i = 0; i < A; ++i) for (int j = 0; j < B; ++j) E[(size_t)i*B + j] = (float)exp((abs(j - i - off) < 2 && U() < 0.5) ? hi : -U());
        tiles::Windows w = tiles::Windows::full(A, B); int lo = 0, h = 1 + (int)(rg() % nb); for (int s = 0; s < ns; ++s) { if (s) { lo = min(h - 1, lo + (int)(rg() % 3)); h = min(nb, max(h, lo + 1) + (int)(rg() % 3)); } w.lo[s] = lo; w.hi[s] = h; } w.hi[ns - 1] = nb;
        check(A, B, E, w, worst);
    }
    for (int t = 0; t < 6; ++t) { // exchanged domains: two equally good, far apart paths with a dynamic range no single scale can hold
        const int p = 150 + (int)(rg() % 300), q = t % 2 ? p : 150 + (int)(rg() % 300), n = p + q; vector<float> E((size_t)n*n);
        for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) E[(size_t)i*n + j] = (float)exp(((i < p && j == i + q) || (i >= p && j == i - p)) ? 3.0 + t : -1.0 - U());
        check(n, n, E, tiles::Windows::full(n, n), worst);
    }
    printf("%.3g %.3g\n", worst[0], worst[1]);
}
"""


def test_tile_engine_equals_log_space_reference():
    """Tiles with their own exponents give the posteriors of a log-space recursion, in any window and on every instruction set."""
    p, z = map(float, _run_cpp(TILES).split())
    assert p < 1e-6 and z < 1e-11
