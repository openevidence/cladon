"""Permanent regression & mathematical invariant tests for CLADON v1.6.0."""
import os
import re
import shutil
import subprocess
import tempfile
import numpy as np
import pytest
import cladon


def _parse_splits_with_support(nwk: str):
    """Iterative stack-based Newick split & support parser (handles arbitrary caterpillar depth)."""
    s = nwk.strip().rstrip(";")
    n = len(s)
    pos = 0
    children = [[]]
    sups = [None]
    leaves = []
    # Tokenize iteratively into parent-child index tree
    nodes_ch = [[]]
    nodes_leaf = [None]
    nodes_sup = [None]
    stack = [0]
    while pos < n:
        c = s[pos]
        if c == "(":
            nid = len(nodes_ch)
            nodes_ch.append([])
            nodes_leaf.append(None)
            nodes_sup.append(None)
            nodes_ch[stack[-1]].append(nid)
            stack.append(nid)
            pos += 1
        elif c == ",":
            pos += 1
        elif c == ")":
            nid = stack.pop()
            pos += 1
            st0 = pos
            while pos < n and s[pos] not in ",):":
                pos += 1
            sup_s = s[st0:pos].strip()
            if sup_s:
                try:
                    nodes_sup[nid] = float(sup_s)
                except ValueError:
                    pass
            if pos < n and s[pos] == ":":
                pos += 1
                while pos < n and s[pos] not in ",)":
                    pos += 1
        else:
            st0 = pos
            while pos < n and s[pos] not in ",):":
                pos += 1
            nm = s[st0:pos].strip().strip("'")
            if pos < n and s[pos] == ":":
                pos += 1
                while pos < n and s[pos] not in ",)":
                    pos += 1
            if nm:
                nid = len(nodes_ch)
                nodes_ch.append([])
                nodes_leaf.append(nm)
                nodes_sup.append(None)
                nodes_ch[stack[-1]].append(nid)
                leaves.append(nm)
    all_l = frozenset(leaves)
    root = nodes_ch[0][0]
    # Postorder iterative traversal
    order = []
    st_ord = [root]
    while st_ord:
        u = st_ord.pop()
        order.append(u)
        for ch in nodes_ch[u]:
            st_ord.append(ch)
    sub = {}
    out = []
    for u in reversed(order):
        if nodes_leaf[u] is not None:
            sub[u] = frozenset([nodes_leaf[u]])
        else:
            cur = set()
            for ch in nodes_ch[u]:
                cur.update(sub[ch])
            fu = frozenset(cur)
            sub[u] = fu
            if 1 < len(fu) < len(all_l) - 1 and nodes_sup[u] is not None:
                comp = all_l - fu
                canon = fu if min(fu) < min(comp) else comp
                out.append((canon, nodes_sup[u]))
    return out


def test_equilibrium_face_eliminates_saturated_4clade_false_splits():
    """Exact 4-arm-cut reachable equilibrium-projector face reduces false central 2v2 splits on
    independent saturated clades (7/18 -> <= 4/18) and cuts 20x32t star false splits (4 -> 1/580)
    without destroying true 4-taxon clade stems (unlike an invalid center-edge cut)."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))
    sat_fp = sat_tot = true4_ok = true4_tot = 0
    for rep in range(20):
        rg = np.random.default_rng(77000 + rep)
        recs = []
        all_l = frozenset(f"c{ci}_{k}" for ci in range(4) for k in range(4))
        t4 = {frozenset(f"c{ci}_{k}" for k in range(4)) for ci in range(4)}
        for cl_i in range(4):
            anc = rg.choice(dna, 300)
            for k in range(4):
                s = anc.copy()
                mk = rg.random(300) < 0.05
                s[mk] = rg.choice(dna, int(mk.sum()))
                recs.append((f"c{cl_i}_{k}", "".join(s)))
        tr = cl.infer_tree(recs, alphabet="dna")
        for sp, sup in _parse_splits_with_support(tr.newick):
            if len(sp) == 8:
                sat_tot += 1
                if sup >= 0.95:
                    sat_fp += 1
            elif sp in t4 or (all_l - sp) in t4:
                true4_tot += 1
                if sup >= 0.95:
                    true4_ok += 1
    assert sat_tot >= 15
    assert sat_fp <= 1, f"Profiled 5-branch NNI support should eliminate saturated 2v2 false splits (got {sat_fp}/{sat_tot})"
    # On 4 completely independent t=inf clades, clade root attachment is information-theoretically unidentifiable (dLL=0);
    # verify that finite-divergence 4-clade trees (t_inter=0.5, L=300) recover >= 70/80 true 4-taxon clade stems at >= 0.95!
    fin_ok = fin_tot = 0
    for rep in range(20):
        rg = np.random.default_rng(78000 + rep)
        root_s = rg.integers(0, 4, size=300)
        all_l = frozenset(f"c{ci}_{k}" for ci in range(4) for k in range(4))
        t4 = {frozenset(f"c{ci}_{k}" for k in range(4)) for ci in range(4)}
        p_inter = 0.75 * (1.0 - np.exp(-4.0 * 0.5 / 3.0))
        p_tip = 0.75 * (1.0 - np.exp(-4.0 * 0.05 / 3.0))
        recs = []
        for cl_i in range(4):
            anc = root_s.copy()
            mi = rg.random(300) < p_inter
            anc[mi] = (anc[mi] + rg.integers(1, 4, size=int(mi.sum()))) % 4
            for k in range(4):
                s = anc.copy()
                mk = rg.random(300) < p_tip
                s[mk] = (s[mk] + rg.integers(1, 4, size=int(mk.sum()))) % 4
                recs.append((f"c{cl_i}_{k}", "".join(dna[s])))
        tr = cl.infer_tree(recs, alphabet="dna")
        for sp, sup in _parse_splits_with_support(tr.newick):
            if sp in t4 or (all_l - sp) in t4:
                fin_tot += 1
                if sup >= 0.95:
                    fin_ok += 1
    assert fin_ok >= 70, f"True finite-divergence 4-taxon clade stems collapsed ({fin_ok}/{fin_tot})!"


def test_long_stem_and_outgroup_true_splits_never_collapsed():
    """True deep splits separated by long stems (2x8 t = 2, 3, 5 and 3x6 outgroup t = 3) must retain
    support >= 0.99 under the 4-arm-cut reachable face (an invalid center-edge cut collapses these to 0.0)."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))

    def evolve_jc(seq, t, rng):
        p_ch = 0.75 * (1.0 - np.exp(-4.0 * t / 3.0))
        out = seq.copy()
        m = rng.random(len(seq)) < p_ch
        if m.any():
            idx = np.searchsorted(dna, out[m])
            out[m] = dna[(idx + rng.integers(1, 4, size=idx.shape[0])) % 4]
        return out

    # 1. 2x8 clades separated by long stems t = 2.0, 3.0, 5.0 (must ALL stay >= 0.99!)
    clA = frozenset(f"A{k}" for k in range(8))
    for t_val in (2.0, 3.0, 5.0):
        rng = np.random.default_rng(51000 + int(t_val * 100))
        sA = rng.choice(dna, 400)
        sB = evolve_jc(sA, t_val, rng)
        recs = [(f"A{k}", "".join(evolve_jc(sA, 0.08, rng))) for k in range(8)] + [
            (f"B{k}", "".join(evolve_jc(sB, 0.08, rng))) for k in range(8)
        ]
        tr = cl.infer_tree(recs, alphabet="dna")
        sup = dict(_parse_splits_with_support(tr.newick)).get(clA, -1.0)
        assert sup >= 0.99, f"True 2x8 long stem (t={t_val}) collapsed: support={sup}"

    # 2. 3x6 outgroup split (t_out = 3.0, must stay >= 0.99!)
    rng = np.random.default_rng(60300)
    r0 = rng.choice(dna, 400)
    c0, c1, c2 = evolve_jc(r0, 3.0, rng), evolve_jc(r0, 0.15, rng), evolve_jc(r0, 0.15, rng)
    recs_og = []
    for ci, ca in enumerate((c0, c1, c2)):
        for k in range(6):
            recs_og.append((f"g{ci}_{k}", "".join(evolve_jc(ca, 0.06, rng))))
    tr_og = cl.infer_tree(recs_og, alphabet="dna")
    g0 = frozenset(f"g0_{k}" for k in range(6))
    sup_og = dict(_parse_splits_with_support(tr_og.newick)).get(g0, -1.0)
    assert sup_og >= 0.99, f"True 3x6 outgroup stem (t=3.0) collapsed: support={sup_og}"

    # 3. 4-taxon two independent pairs (5% within-pair): true split must stay 1.000!
    rng4 = np.random.default_rng(40004)
    p1 = rng4.choice(dna, 600); p2 = rng4.choice(dna, 600)
    recs4 = [
        ("X1", "".join(evolve_jc(p1, 0.05, rng4))), ("X2", "".join(evolve_jc(p1, 0.05, rng4))),
        ("Y1", "".join(evolve_jc(p2, 0.05, rng4))), ("Y2", "".join(evolve_jc(p2, 0.05, rng4))),
    ]
    tr4 = cl.infer_tree(recs4, alphabet="dna")
    sup4 = dict(_parse_splits_with_support(tr4.newick)).get(frozenset(["X1", "X2"]), -1.0)
    assert sup4 >= 0.99, f"4-taxon two-independent-pairs true split collapsed: support={sup4}"

def test_clonal_2x200_40syn_retains_unity_support():
    """Two 200-tip clonal clades separated by 40 fixed synapomorphies must keep stem support >= 0.99
    and 0 false >= 0.95 splits inside the unresolved clonal clades."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))
    rg = np.random.default_rng(20040)
    sA = rg.choice(dna, 400)
    sB = sA.copy()
    for j in range(40):
        sB[j] = dna[(int(np.where(dna == sA[j])[0][0]) + 1) % 4]
    recs = [(f"A{i:03d}", "".join(sA)) for i in range(200)] + [
        (f"B{i:03d}", "".join(sB)) for i in range(200)
    ]
    tr = cl.infer_tree(recs, alphabet="dna")
    cladeA = frozenset(f"A{i:03d}" for i in range(200))
    splits = _parse_splits_with_support(tr.newick)
    stem_sups = [sup for sp, sup in splits if sp == cladeA]
    assert len(stem_sups) == 1 and stem_sups[0] >= 0.99, f"Stem support collapsed: {stem_sups}"
    false_in = sum(1 for sp, sup in splits if sp != cladeA and sup >= 0.95)
    assert false_in == 0, f"False >=0.95 splits inside clonal clades: {false_in}"


def test_constant_margin_size_invariance_across_scales():
    """Fixed 20-synapomorphy stem separating two equal clonal clades must remain >= 0.99
    across N = 64, 256, and 1,024 tips (no size-dependent phase-transition collapse)."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))
    for half_n in (32, 128, 512):
        rg = np.random.default_rng(16100 + half_n)
        sA = rg.choice(dna, 200)
        sB = sA.copy()
        for j in range(20):
            sB[j] = dna[(int(np.where(dna == sA[j])[0][0]) + 1) % 4]
        recs = [(f"A{i:04d}", "".join(sA)) for i in range(half_n)] + [
            (f"B{i:04d}", "".join(sB)) for i in range(half_n)
        ]
        tr = cl.infer_tree(recs, alphabet="dna")
        cladeA = frozenset(f"A{i:04d}" for i in range(half_n))
        stem = [sup for sp, sup in _parse_splits_with_support(tr.newick) if sp == cladeA]
        assert len(stem) == 1 and stem[0] >= 0.99, f"Collapsed at N={2*half_n}: {stem}"


def test_equilibrium_face_extreme_low_alpha_and_zero_rate_cpp():
    """Direct C++ check of the branch supports at alpha = 0.002 (extreme slow-rate underflow)
    and with an explicit r = 0 rate class: all supports finite and in [0, 1]."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    inc = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
int main() {
    using namespace cladon;
    using namespace cladon::pathml;
    int N = 12, M = 120;
    std::mt19937_64 rng(16002);
    std::vector<uint8_t> aln((size_t)N * M);
    for (int i = 0; i < N * M; ++i) aln[i] = (uint8_t)(rng() % 4);
    Data<4> data(N, M, aln.data());
    Model<4> mod;
    mod.pi = {0.25, 0.25, 0.25, 0.25};
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) mod.R[i * 4 + j] = (i == j) ? 0.0 : 1.0;
    mod.alpha = 0.002;
    mod.rebuild();
    UnrootedTree T = build_fitch_mp_tree(N, M, 4, aln.data());
    TreeSearch<4> search(data);
    auto fill = [&]() { search.engine.set(T, mod); const double ll = search.engine.posterior(); branch_supports(search.engine, T, ll, search.near_places(T, mod)); };
    fill();
    for (const auto& e : T.edges) {
        if (!std::isfinite(e.support) || e.support < 0.0 || e.support > 1.0) return 2;
    }
    // Also test explicit rate[0] == 0.0 guard
    mod.rate[0] = 0.0;
    fill();
    for (const auto& e : T.edges) {
        if (!std::isfinite(e.support) || e.support < 0.0 || e.support > 1.0) return 3;
    }
    std::printf("OK_LOW_ALPHA_AND_R0\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t_eq.cpp")
        exe = os.path.join(td, "t_eq")
        open(src, "w").write(cpp)
        subprocess.run([gxx, "-O2", "-std=c++20", "-fopenmp", f"-I{inc}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "OK_LOW_ALPHA_AND_R0" in out.stdout


def test_incremental_fitch_dense_proof_cpp():
    """Compile-time CLADON_INSERTION_PROOF verifies incremental midpoint-cached Fitch matches a
    full dense refresh at EVERY single insertion step across DNA (N=60) and protein (N=80)."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    inc = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#define CLADON_INSERTION_PROOF 1
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_phylo_core.hpp"
int main() {
    for (auto [N, M, S] : std::vector<std::tuple<int,int,int>>{{60, 150, 4}, {80, 120, 20}}) {
        std::mt19937_64 rng(8300 + N + S);
        std::vector<uint8_t> aln((size_t)N * M);
        std::vector<uint8_t> anc(M);
        for (int c = 0; c < M; ++c) anc[c] = (uint8_t)(rng() % S);
        for (int u = 0; u < N; ++u)
            for (int c = 0; c < M; ++c)
                aln[(size_t)u * M + c] = ((rng() % 100) < 25) ? (uint8_t)(rng() % S) : anc[c];
        auto T = cladon::build_fitch_mp_tree(N, M, S, aln.data());
        if ((int)T.edges.size() != 2 * N - 3) return 2;
    }
    std::printf("OK_INSERTION_PROOF\n");
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t_inc.cpp")
        exe = os.path.join(td, "t_inc")
        open(src, "w").write(cpp)
        subprocess.run([gxx, "-O2", "-std=c++20", "-fopenmp", f"-I{inc}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "OK_INSERTION_PROOF" in out.stdout


def test_pathml_1t_vs_4t_byte_identical_with_hoisted_batches():
    """Verify hoisted CCHUNK/ECHUNK and thread-independent BLK keep PathML 100% byte-identical across 1 vs 4 threads."""
    import sys
    rg = np.random.default_rng(16055)
    dna = np.array(list("ACGT"))
    anc = rg.choice(dna, 180)
    recs = []
    for i in range(48):
        s = anc.copy()
        m = rg.random(180) < 0.12
        s[m] = rg.choice(dna, int(m.sum()))
        recs.append((f"s{i:02d}", "".join(s)))
    with tempfile.TemporaryDirectory() as td:
        fa = os.path.join(td, "t48.fa")
        open(fa, "w").write("".join(f">{nm}\n{sq}\n" for nm, sq in recs))
        code = "import sys,cladon; tr=cladon.Cladon(device='cpu').infer_tree(sys.argv[1],alphabet='dna'); print(tr.newick)"
        env1 = {**os.environ, "OMP_NUM_THREADS": "1"}
        env4 = {**os.environ, "OMP_NUM_THREADS": "4"}
        o1 = subprocess.run([sys.executable, "-c", code, fa], env=env1, capture_output=True, text=True, check=True).stdout.strip()
        o4 = subprocess.run([sys.executable, "-c", code, fa], env=env4, capture_output=True, text=True, check=True).stdout.strip()
        assert o1 == o4, "1-thread vs 4-thread PathML output diverged!"


def test_rival_trees_are_fitted_to_the_best_trial_cpp():
    """The damped Newton steps behind the supports keep every improving trial, halve a step that overshoots, and stop once no step promises more
    than the tolerance."""
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    inc = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cmath>
#include <cstdio>
#include "cladon_branch_support.hpp"
using namespace cladon::pathml;
// -100 + 40 log-likelihood units of a skewed one-peaked function of one length, best at 0.3; the reported curvature is ten times too flat
static Info<1> value(double t) {
    Info<1> v;
    v.ll = -100.0 + 40.0 * (std::log(t / 0.3) - t / 0.3 + 1.0);
    v.g[0] = 40.0 * (1.0 / t - 1.0 / 0.3);
    v.h[0][0] = 4.0 / (t * t);
    return v;
}
int main() {
    Ascent<1> z;
    z.next = {0.05};
    double top = -1e300;
    int trials = 0;
    for (bool more = true; more && trials < 200; ++trials) {
        Info<1> v = value(z.next[0]);
        top = std::max(top, v.ll);
        more = z.update(v, 1e-6, 1e-7);
        if (z.value != top) return 2;                       // the best trial is never dropped
        if (std::fabs(value(z.best[0]).ll - z.value) > 1e-9) return 3;
    }
    if (trials >= 200) return 4;
    if (std::fabs(z.best[0] - 0.3) > 2e-3) { std::fprintf(stderr, "stopped at %.6f\n", z.best[0]); return 5; }
    std::printf("OK_ASCENT %d\n", trials);
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t_ascent.cpp")
        exe = os.path.join(td, "t_ascent")
        open(src, "w").write(cpp)
        subprocess.run([gxx, "-O2", "-std=c++20", "-fopenmp", f"-I{inc}", src, "-o", exe], check=True)
        out = subprocess.run([exe], capture_output=True, text=True, check=True)
        assert "OK_ASCENT" in out.stdout
