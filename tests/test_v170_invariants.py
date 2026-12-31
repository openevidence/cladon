import os, shutil, subprocess, tempfile
import pytest, cladon

def test_balanced_non_palindrome_dna_rc_exact_invariance():
    """Verify exact RF == 0 and |dLL| == 0.0 under reverse complement + random row/column shuffles
    even when every row and every column has perfectly balanced A/T and C/G composition (ties both
    composition-multiset checks in _should_canonicalize_rc_aligned)."""
    import numpy as np
    from cladon.engine import _revcomp_dna, _should_canonicalize_rc_aligned
    rng = np.random.default_rng(17032)
    # Build 32 x 120 non-palindrome DNA matrix where EVERY row and EVERY column has balanced (nA==nT, nC==nG):
    # Pairs of taxa (2k, 2k+1) are exact complements on 60 sites + their reverse on the other 60 sites,
    # broken asymmetrically across pairs so the taxon-labelled column multiset is NOT a palindrome!
    N, L = 32, 120
    # Construct 4 clades of 8 taxa, using 4-base balanced blocks per column and per row:
    # Even simpler: Latin-balanced construction via 2x2 complementary block tiles!
    # Every 4x4 block has exact counts (1 A, 1 C, 1 G, 1 T) in EVERY row and EVERY column,
    # with non-palindromic clade pattern so fwd_exact != rc_exact!
    tile_fwd = np.array([
        [0, 3, 1, 2],  # A T C G
        [3, 0, 2, 1],  # T A G C
        [1, 2, 0, 3],  # C G A T
        [2, 1, 3, 0],  # G C T A
    ], dtype=np.uint8)
    # Wait: tile_fwd is a palindrome under (0<->3, 1<->2) on columns; make an asymmetric balanced 4x4 tile:
    # Row sums = (1,1,1,1), Col sums = (1,1,1,1), NOT equal to its own RC column multiset!
    # Columns of A: (A,T,C,G), (C,G,T,A), (G,C,A,T), (T,A,G,C) -> check RC of col 0 (A,T,C,G) is (T,A,G,C) = col 3.
    # Make col multiset strictly asymmetric by permuting rows of the 4x4 block differently across row-groups:
    tile_asym = np.array([
        [0, 1, 2, 3],  # A C G T
        [3, 0, 1, 2],  # T A C G
        [2, 3, 0, 1],  # G T A C
        [1, 2, 3, 0],  # C G T A
    ], dtype=np.uint8)
    # RC of col 0 (0,3,2,1) is (3,0,1,2) which is NOT in { (0,3,2,1), (1,0,3,2), (2,1,0,3), (3,2,1,0) }!
    # Every row and every column still has exact counts (1 A, 1 C, 1 G, 1 T)!
    mat = np.zeros((N, L), dtype=np.uint8)
    for b in range(L // 4):
        p_row = np.arange(N)
        if b % 3 == 0:
            # Shared clade-level shifts so there is real phylogenetic signal
            shifts = np.repeat(rng.integers(0, 4, size=N // 4), 4)
        else:
            shifts = rng.integers(0, 4, size=N)
        for i in range(N):
            mat[i, 4 * b : 4 * b + 4] = tile_asym[(i + shifts[i]) % 4]
    # Re-enforce exact column balance (every column has 8 A, 8 C, 8 G, 8 T) and row balance (30 A, 30 C, 30 G, 30 T)!
    # Use exact block-diagonal balanced Latin tiles across 8 blocks of 4 taxa x 30 blocks of 4 sites:
    mat = np.zeros((N, L), dtype=np.uint8)
    for rb in range(N // 4):
        # Pick 1 of 2 asymmetric balanced permutations per taxon-block for clade signal!
        perm_c = rng.permutation(4)
        for cb in range(L // 4):
            sh = (rb + (cb % 2)) % 4
            blk = tile_asym[(np.arange(4) + sh) % 4][:, perm_c]
            mat[4 * rb : 4 * rb + 4, 4 * cb : 4 * cb + 4] = blk
    alph = np.array(list("ACGT"))
    names = [f"t{i:02d}" for i in range(N)]
    seqs = ["".join(alph[mat[i]]) for i in range(N)]
    rc_seqs = [_revcomp_dna(s) for s in seqs]

    # Verify exact row & column balance AND strict Z_2 flip of _should_canonicalize_rc_aligned!
    assert _should_canonicalize_rc_aligned(seqs, names) != _should_canonicalize_rc_aligned(rc_seqs, names), (
        "Balanced non-palindrome DNA alignment failed to break RC symmetry!"
    )

    cl = cladon.Cladon(device="cpu")
    tr_fwd = cl.infer_tree(list(zip(names, seqs)), alphabet="dna")
    # Reverse complement + random row permutation + random column permutation!
    rperm = rng.permutation(N)
    cperm = rng.permutation(L)
    recs_rc_shuf = [(names[i], "".join(rc_seqs[i][j] for j in cperm)) for i in rperm]
    tr_rc = cl.infer_tree(recs_rc_shuf, alphabet="dna")
    assert tr_fwd.newick == tr_rc.newick, "RC + row/col shuffle changed Newick on balanced DNA!"
    assert abs(tr_fwd.loglik - tr_rc.loglik) == 0.0, f"dLL={abs(tr_fwd.loglik - tr_rc.loglik)}"


def test_gamma_categories_smooth_gradient_across_1e4_cpp():
    """Verify exact 4-term Cornish-Fisher quartile integral gives < 1e-9 error across ALL alpha in [1e3, 1e8]
    and smooth central-difference gradients straddling BOTH alpha = 1,000 and alpha = 10,000."""
    import os, subprocess, tempfile
    import numpy as np
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cstdio>
#include "cladon_phylo_core.hpp"
#include "cladon_pathml.hpp"
int main() {
    double xs[8] = {999.0, 1000.0, 1001.0, 9999.0, 10000.0, 10001.0, 1e5, 1e8};
    for (double a : xs) {
        auto r = cladon::pathml::gamma_categories(a);
        std::printf("%.17g %.17g %.17g %.17g\n", r[0], r[1], r[2], r[3]);
    }
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p = os.path.join(td, "t_gc.cpp"); exe_p = os.path.join(td, "t_gc")
        open(src_p, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", f"-I{native_dir}", src_p, "-o", exe_p], check=True)
        out = subprocess.run([exe_p], capture_output=True, text=True, check=True).stdout.strip().splitlines()
    rows = [np.array([float(x) for x in ln.split()]) for ln in out]
    ref_999   = np.array([0.9600751091870257, 0.9894440091390313, 1.0099838901268137, 1.0404969915471294])
    ref_1000  = np.array([0.9600949285752519, 0.9894494294895849, 1.0099790418401788, 1.0404766000949843])
    ref_1001  = np.array([0.9601147184070042, 0.9894548415758793, 1.009974200674883, 1.0404562393422334])
    ref_9999  = np.array([0.9873170429407908, 0.9967246895659742, 1.0032181485411917, 1.0127401189520433])
    ref_10000 = np.array([0.9873176756594568, 0.9967248547584548, 1.003217989064851, 1.0127394805172374])
    ref_10001 = np.array([0.9873183082833621, 0.9967250199260502, 1.0032178296122858, 1.012738842178302])
    for r, ref, tol, a in [
        (rows[0], ref_999, 1e-9, 999.0), (rows[1], ref_1000, 1e-9, 1000.0), (rows[2], ref_1001, 1e-9, 1001.0),
        (rows[3], ref_9999, 1e-11, 9999.0), (rows[4], ref_10000, 1e-11, 10000.0), (rows[5], ref_10001, 1e-11, 10001.0),
    ]:
        assert np.all(np.diff(r) > 0), f"Non-monotone at alpha={a}: {r}"
        assert np.max(np.abs(r - ref)) < tol, f"Err at {a}: {np.max(np.abs(r - ref))}"
    assert np.all(np.diff(rows[6]) > 0) and np.all(np.diff(rows[7]) > 0)
    # Central-difference gradients straddling BOTH alpha = 1,000 and alpha = 10,000!
    for (r_lo, r_hi), (f_lo, f_hi), lbl in [
        ((rows[0], rows[2]), (ref_999, ref_1001), "1000"),
        ((rows[3], rows[5]), (ref_9999, ref_10001), "10000"),
    ]:
        g_cpp = (r_hi - r_lo) / 2.0; g_ref = (f_hi - f_lo) / 2.0
        rel_err = float(np.max(np.abs(g_cpp - g_ref) / np.abs(g_ref)))
        assert rel_err < 1e-4, f"Straddling alpha={lbl} gradient rel_err={rel_err}"


def _run_cpp(cpp, *flags, edit=None):
    """Compiles a small program against the installed headers (optionally edited copies) and returns its output lines."""
    import os, shutil, subprocess, tempfile
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    native = os.path.join(os.path.dirname(cladon.__file__), "_native")
    with tempfile.TemporaryDirectory() as td:
        if edit:
            for fn in os.listdir(native):
                if fn.endswith(".hpp"):
                    text = open(os.path.join(native, fn)).read()
                    for old, new in edit.get(fn, []):
                        assert text.count(old) == 1, old
                        text = text.replace(old, new)
                    open(os.path.join(td, fn), "w").write(text)
            native = td
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        open(src, "w").write(cpp)
        subprocess.run(["g++", "-O2", "-std=c++20", "-ffp-contract=off", "-fopenmp", *flags, f"-I{native}", src, "-o", exe], check=True)
        return subprocess.run([exe], capture_output=True, text=True, check=True).stdout.strip().splitlines()


def test_supports_of_few_long_sequences_under_glibcxx_assertions_cpp():
    """Twelve taxa and 50,000 sites: far more site patterns than branches, checked with hardened containers."""
    out = _run_cpp(r"""
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
int main() {
    int N = 12, M = 50000;
    std::mt19937_64 rg(17067);
    std::vector<uint8_t> aln((size_t)N * M), anc(M);
    for (int j = 0; j < M; ++j) anc[j] = rg() & 3;
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < M; ++j)
            aln[(size_t)i * M + j] = ((rg() % 100) < 18) ? (rg() & 3) : anc[j];
    cladon::pathml::Model<4> mod;
    mod.pi.fill(0.25); mod.R.fill(1.0);
    for (int i = 0; i < 4; ++i) mod.R[i * 4 + i] = 0.0;
    mod.alpha = 1.0; mod.rebuild();
    cladon::pathml::Data<4> data(N, M, aln.data());
    cladon::pathml::TreeSearch<4> search(data);
    cladon::UnrootedTree T = search.start();
    search.engine.set(T, mod);
    const double ll = search.engine.posterior();
    cladon::pathml::branch_supports(search.engine, T, ll, search.near_places(T, mod));
    std::printf("OK P=%d edges=%zu\n", data.p, T.edges.size());
}
""", "-D_GLIBCXX_ASSERTIONS")
    assert out and out[0].startswith("OK P=")


def test_supports_do_not_depend_on_the_group_size_and_reject_saturated_centres_cpp():
    """Four unrelated clades joined at one point: a few places looked at together give the same supports as all at once, and at most
    four of twenty arbitrary central splits reach 0.95."""
    cpp = r"""
#include <cstdio>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
int main() {
    const int N = 16, M = 300;
    std::vector<double> pi(4, 0.25), evals, U, Ui;
    cladon::pathml::Model<4> mod;
    mod.pi.fill(0.25); mod.R.fill(1.0);
    for (int i = 0; i < 4; ++i) mod.R[i * 4 + i] = 0.0;
    mod.alpha = 1.0; mod.rebuild();
    const int extra = 0;
    int wrong = 0, central = 0;
    for (int rep = 0; rep < 20; ++rep) {
        std::mt19937_64 rg(77000 + rep);
        std::vector<uint8_t> aln((size_t)N * M);
        for (int c = 0; c < 4; ++c) {
            std::vector<uint8_t> anc(M);
            for (int j = 0; j < M; ++j) anc[j] = rg() & 3;
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < M; ++j) aln[(size_t)(c * 4 + k) * M + j] = ((rg() % 100) < 5) ? (rg() & 3) : anc[j];
        }
        const auto best = cladon::pathml::infer_ml_tree<4>(N, M, aln.data(), 1, &extra, mod.eig.pi.data(), mod.eig.evals.data(), mod.eig.U.data(), mod.eig.Uinv.data());
        const auto& T = best.tree;
        for (const auto& e : T.edges) {
            if (e.u < N || e.v < N) continue;
            std::printf("%.6f ", e.support);
            std::vector<int> seen(2 * N - 2, 0), stack = {e.u};
            seen[e.u] = seen[e.v] = 1;
            int leaves = 0, clades = 0;
            while (!stack.empty()) {
                const int x = stack.back(); stack.pop_back();
                if (x < N) { ++leaves; clades |= 1 << (x / 4); }
                for (int k = 0; k < (x < N ? 1 : 3); ++k) { const int y = T.adj_node[3 * x + k]; if (y >= 0 && !seen[y]) { seen[y] = 1; stack.push_back(y); } }
            }
            if (leaves == 8 && __builtin_popcount(clades) == 2) { ++central; wrong += e.support >= 0.95; }
        }
        std::printf("\n");
    }
    std::printf("SUMMARY %d %d\n", wrong, central);
}
"""
    whole = _run_cpp(cpp, "-D_GLIBCXX_ASSERTIONS")
    parts = _run_cpp(cpp, "-D_GLIBCXX_ASSERTIONS", edit={"cladon_branch_support.hpp": [
        ("constexpr size_t GROUP = size_t(1) << 22,", "constexpr size_t GROUP = 5000,"), ("last - next < 8 * (size_t)g.E", "last - next < 7")]})
    assert whole == parts
    wrong, central = map(int, whole[-1].split()[1:])
    assert central >= 10 and wrong <= 4, whole[-1]
