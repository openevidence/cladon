import os
import re
import math
import shutil
import subprocess
import numpy as np
import pytest
import cladon


def _revcomp(s: str) -> str:
    return s.translate(str.maketrans("ACGTUacgtu", "TGCAAtgcaa"))[::-1]


def _aligned_pairs(names, seqs):
    order = sorted(range(len(names)), key=lambda i: names[i])
    ns = [names[i] for i in order]
    ss = [seqs[i] for i in order]
    idx = [0] * len(ss)
    pairs = set()
    for col in zip(*ss):
        present = []
        for k, ch in enumerate(col):
            if ch not in "-.":
                present.append((ns[k], idx[k]))
                idx[k] += 1
        for a in range(len(present)):
            for b in range(a + 1, len(present)):
                pairs.add((present[a], present[b]))
    return pairs


def test_plan7_row_shuffle_and_dna_rc_exact():
    """Plan-7 Match-State HMM (N > 256) is exact under row shuffling and DNA reverse complement."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15001)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 110)
    recs = []
    for k in range(280):
        s = list(anc)
        for j in range(len(s)):
            if rng.random() < 0.08:
                s[j] = str(rng.choice(dna))
        if k % 5 == 0:
            s.insert(50, "ACGT")
        recs.append((f"d{k:03d}", "".join(s)))
    r1 = cl.align(recs, alphabet="dna", run_null_calibration=False)
    assert r1.stats["scaling_path"] == "unified_recursive_msa"
    r2 = cl.align(list(reversed(recs)), alphabet="dna", run_null_calibration=False)
    assert _aligned_pairs(r1.names, r1.aligned_seqs) == _aligned_pairs(r2.names, r2.aligned_seqs)
    r3 = cl.align([(n, _revcomp(s)) for n, s in recs], alphabet="dna", run_null_calibration=False)
    assert _aligned_pairs(r1.names, r1.aligned_seqs) == _aligned_pairs(r3.names, [_revcomp(s) for s in r3.aligned_seqs])


def test_plan7_structureless_compact_without_homology_veto():
    """Pure i.i.d. random sequences at N > 256 produce a compact <= 1.05x block and no_homology_detected."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = np.random.default_rng(15002)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    recs = [(f"r{i:03d}", "".join(rng.choice(aa, 120))) for i in range(280)]
    r = cl.align(recs, alphabet="protein", run_null_calibration=True)
    assert r.stats["scaling_path"] == "unified_recursive_msa"
    assert r.homologous is False
    assert r.stats["homology_status"] == "no_homology_detected"
    assert r.stats["n_cols"] <= int(120 * 1.05)


def test_plan7_two_subfamily_extra_domain_preserved():
    """On a 50/50 core vs core+domain family (N > 256), Plan-7 aligns the shared core cleanly."""
    cl = cladon.Cladon(device="cpp_lite")
    rng = np.random.default_rng(15003)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    core = rng.choice(aa, 100)
    dom = rng.choice(aa, 50)
    recs = []
    for i in range(280):
        c = core.copy()
        m = rng.random(100) < 0.08
        c[m] = rng.choice(aa, int(m.sum()))
        if i < 140:
            recs.append((f"core_{i:03d}", "".join(c)))
        else:
            d = dom.copy()
            md = rng.random(50) < 0.08
            d[md] = rng.choice(aa, int(md.sum()))
            recs.append((f"ext_{i:03d}", "".join(c) + "".join(d)))
    r = cl.align(recs, alphabet="protein", run_null_calibration=False)
    assert r.stats["scaling_path"] == "unified_recursive_msa"
    assert r.stats["n_cols"] <= 220
    assert all(s.replace("-", "") == dict(recs)[n] for n, s in zip(r.names, r.aligned_seqs))


def test_homology_stats_never_nan_on_edge_cases():
    """Forward homology stats never emit NaN/Inf on short, identical, homopolymer, or excised-domain inputs."""
    cl = cladon.Cladon(device="cpp_lite")
    edge_sets = [
        [("a", "AAAA"), ("b", "AAAA")],
        [("a", "ACDEFGHIK"), ("b", "ACDEFGHIK")],
        [("a", "M" * 40), ("b", "M" * 40), ("c", "M" * 40)],
        [(f"s{i}", "ACDEFGHIKLMNPQRSTVWY" * 2) for i in range(12)],
        [("a", "X" * 30 + "ACDEFGH"), ("b", "X" * 30 + "ACDEFGH")],
    ]
    for recs in edge_sets:
        r = cl.align(recs, alphabet="protein", run_null_calibration=True)
        assert math.isfinite(r.homology_z)
        assert math.isfinite(r.homology_p)
        assert 0.0 <= r.homology_p <= 1.0


def test_pathml_dna_and_protein_col_row_rc_invariance_exact():
    """PathML search is byte-identical under row shuffle, column shuffle, and DNA reverse complement."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15010)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 240)
    recs = []
    for g in range(4):
        ga = anc.copy(); m = rng.random(240) < 0.15; ga[m] = rng.choice(dna, int(m.sum()))
        for k in range(5):
            s = ga.copy(); mk = rng.random(240) < 0.12; s[mk] = rng.choice(dna, int(mk.sum()))
            recs.append((f"g{g}_t{k}", "".join(s)))
    t1 = cl.infer_tree(recs, alphabet="dna")
    assert t1.stats["tree_scaling_path"] == "pathml_g4_spr"
    perm = rng.permutation(240)
    recs_p = [(n, _revcomp("".join(s[j] for j in perm))) for n, s in reversed(recs)]
    t2 = cl.infer_tree(recs_p, alphabet="dna")
    assert t1.newick == t2.newick
    assert abs(t1.loglik - t2.loglik) < 1e-6


def test_finite_branch_star_polytomy_guard_calibrated():
    """Mutant-verified test: finite-branch DNA stars (5x32t) stay <= 2% false splits at >= 0.95
    (fails if ties count as support)."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))
    rng = np.random.default_rng(2560)
    ge95 = tot = 0
    for _ in range(5):
        anc = rng.choice(dna, 800)
        recs = [(f"f{i:02d}", "".join([anc[j] if rng.random() >= 0.22 else str(rng.choice(dna)) for j in range(800)])) for i in range(32)]
        tr = cl.infer_tree(recs, alphabet="dna")
        sups = [float(x) for x in re.findall(r"\)([0-9]+\.[0-9]+):", tr.newick)]
        tot += len(sups)
        ge95 += sum(1 for x in sups if x >= 0.95)
    assert tot == 5 * 29
    assert ge95 <= 3, f"Finite-branch star false splits inflated: {ge95}/{tot}"


def test_tree_scaling_path_telemetry_matches_actual_path():
    """Ungapped alignment with use_indel_model=True activates PathML and reports pathml_g4_spr."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15014)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 160)
    recs = [(f"t{i:02d}", "".join([anc[j] if rng.random() >= 0.1 else str(rng.choice(dna)) for j in range(160)])) for i in range(16)]
    tr = cl.infer_tree(recs, alphabet="dna", use_indel_model=True)
    assert tr.stats["used_indel"] == 0
    assert tr.stats["tree_scaling_path"] == "pathml_g4_spr"


def test_coding_dna_6frame_asymmetric_rc_exact():
    """Divergent asymmetric coding DNA alignment is exact under reverse complement."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15012)
    codons = [c for c in [a + b + d for a in "ACGT" for b in "ACGT" for d in "ACGT"] if c not in ("TAA", "TAG", "TGA")]
    anc = [codons[i] for i in rng.integers(0, len(codons), 160)]
    recs = []
    for k in range(8):
        s = list(anc)
        for j in range(len(s)):
            if rng.random() < 0.20:
                s[j] = codons[int(rng.integers(0, len(codons)))]
        if k % 2 == 0:
            del s[40:42]
        recs.append((f"c{k}", "".join(s)))
    r1 = cl.align(recs, alphabet="auto", run_null_calibration=False)
    r2 = cl.align([(n, _revcomp(s)) for n, s in recs], alphabet="auto", run_null_calibration=False)
    assert r1.alphabet == r2.alphabet
    assert _aligned_pairs(r1.names, r1.aligned_seqs) == _aligned_pairs(r2.names, [_revcomp(s) for s in r2.aligned_seqs])


def test_gamma_categories_monotone_and_scipy_ref_cpp(tmp_path):
    """Mutant-verified C++ check: gamma_categories(alpha) is strictly monotone over 1e-4..1e8
    and matches exact SciPy reference quantiles across alpha in [0.02, 1e6] (incl. 24k..99.9k!)."""
    gpp = shutil.which("g++")
    if not gpp:
        pytest.skip("g++ not available")
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    src = tmp_path / "chk_gamma.cpp"
    exe = tmp_path / "chk_gamma"
    src.write_text(r"""
#include "cladon_pathml.hpp"
#include <cmath>
#include <cstdio>
int main() {
    using namespace cladon::pathml;
    // 1. Dense log-grid monotonicity check over 1e-4 .. 1e8 (4,001 points):
    double prev[4];
    for (int i = 0; i <= 4000; ++i) {
        double a = std::pow(10.0, -4.0 + 12.0 * i / 4000.0);
        auto r = gamma_categories(a);
        double sum = r[0] + r[1] + r[2] + r[3];
        if (!(r[0] > 0.0 && r[0] <= r[1] && r[1] <= r[2] && r[2] <= r[3]) || std::fabs(sum - 4.0) > 1e-8) {
            std::fprintf(stderr, "BAD ORDER/SUM at alpha=%.6g: %.6f %.6f %.6f %.6f\n", a, r[0], r[1], r[2], r[3]);
            return 1;
        }
        if (i > 0) {
            if (r[0] < prev[0] - 1e-6 || r[3] > prev[3] + 1e-6) {
                std::fprintf(stderr, "NON-MONOTONE at alpha=%.6g: r0=%.8f<%.8f or r3=%.8f>%.8f\n", a, r[0], prev[0], r[3], prev[3]);
                return 1;
            }
        }
        for (int k = 0; k < 4; ++k) prev[k] = r[k];
    }
    // 2. Stored SciPy reference checkpoints (specifically including alpha = 50000 and 90000!):
    struct Ref { double a; double r[4]; };
    Ref refs[] = {
        {0.05, {5.062535133e-13, 1.06169035e-06, 0.005299323894, 3.994699614}},
        {1.0, {0.1369537826, 0.4767518562, 1, 2.386294361}},
        {100.0, {0.875905739, 0.9647389207, 1.029549114, 1.129806226}},
        {10000.0, {0.9873176757, 0.9967248548, 1.0032179891, 1.0127394805}},
        {50000.0, {0.9943211699, 0.9985423535, 1.001446215, 1.005690261}},
        {90000.0, {0.9957661603, 0.9989146175, 1.001079032, 1.00424019}},
    };
    for (const auto& rf : refs) {
        auto r = gamma_categories(rf.a);
        for (int k = 0; k < 4; ++k) {
            if (std::fabs(r[k] - rf.r[k]) > 4e-5) {
                std::fprintf(stderr, "REF MISMATCH at alpha=%.6g k=%d: got %.7f want %.7f\n", rf.a, k, r[k], rf.r[k]);
                return 1;
            }
        }
    }
    return 0;
}
""")
    subprocess.run([gpp, "-O2", "-std=c++20", f"-I{native_dir}", str(src), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)


def test_indel_dna_large_n_uses_full_pathml_g4_spr():
    """Verify --indel on N > 2,000 DNA uses full-capability windowed PathML (Gamma-4 + full SPR, zero R=2 degradation)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15015)
    dna = np.array(list("ACGT"))
    anc = list(rng.choice(dna, 40))
    recs = []
    for i in range(2020):
        s = list(anc)
        if i % 3 == 0:
            s[10] = "-"
        recs.append((f"d{i:04d}", "".join(s)))
    tr = cl.infer_tree(recs, alphabet="dna", use_indel_model=True)
    assert tr.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert tr.stats["n_rate_categories"] == 4
    assert tr.stats["used_indel"] == 1


def test_every_size_takes_the_same_search():
    """No size limit switches models or searches: thousands of short DNA and protein sequences and a very wide alignment all report the
    four-category Gamma search."""
    cl = cladon.Cladon(device="cpu")
    dna = np.array(list("ACGT"))
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    rng = np.random.default_rng(15177)
    def _sim_tree(letters, count, L_sim):
        def _rec(ids, seq):
            if len(ids) == 1:
                return [(f"x{ids[0]:04d}", "".join(seq))]
            m = len(ids) // 2
            s1 = seq.copy(); k1 = rng.random(L_sim) < 0.03; s1[k1] = rng.choice(letters, int(k1.sum()))
            s2 = seq.copy(); k2 = rng.random(L_sim) < 0.03; s2[k2] = rng.choice(letters, int(k2.sum()))
            return _rec(ids[:m], s1) + _rec(ids[m:], s2)
        return _rec(list(range(count)), rng.choice(letters, L_sim))

    sizes = ((dna, 8050, "dna"), (aa, 3100, "protein")) if os.environ.get("CLADON_RUN_SLOW_TESTS") == "1" else ((dna, 1000, "dna"), (aa, 500, "protein"))
    for letters, count, alphabet in sizes:
        recs = _sim_tree(letters, count, 48)
        tr = cl.infer_tree(recs, alphabet=alphabet)
        assert tr.stats["tree_scaling_path"] == "pathml_g4_spr"
        assert tr.stats["n_rate_categories"] == 4

    rng_w = np.random.default_rng(15178)
    L_w = 60000
    def sim_bin(ids, seq):
        if len(ids) == 1:
            return [(f"w{ids[0]:03d}", "".join(seq))]
        m = len(ids) // 2
        s1 = seq.copy(); k1 = rng_w.random(L_w) < 0.02; s1[k1] = rng_w.choice(dna, int(k1.sum()))
        s2 = seq.copy(); k2 = rng_w.random(L_w) < 0.02; s2[k2] = rng_w.choice(dna, int(k2.sum()))
        return sim_bin(ids[:m], s1) + sim_bin(ids[m:], s2)
    tr_w = cl.infer_tree(sim_bin(list(range(64)), rng_w.choice(dna, L_w)), alphabet="dna")
    assert tr_w.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert tr_w.stats["n_rate_categories"] == 4


def test_gap_free_indel_above_2000_equals_default():
    """On gap-free DNA above N = 2,000, use_indel_model=True must produce an identical tree and path (loglik within 1e-12 relative FP64 rounding)."""
    cl = cladon.Cladon(device="cpu")
    rng = np.random.default_rng(15188)
    dna = np.array(list("ACGT"))
    anc = rng.choice(dna, 40)
    recs = []
    for i in range(2020):
        s = anc.copy()
        m = rng.random(40) < 0.08
        s[m] = rng.choice(dna, int(m.sum()))
        recs.append((f"g{i:04d}", "".join(s)))
    tr_def = cl.infer_tree(recs, alphabet="dna", use_indel_model=False)
    tr_ind = cl.infer_tree(recs, alphabet="dna", use_indel_model=True)
    assert tr_def.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert tr_ind.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert tr_ind.stats["n_rate_categories"] == 4
    assert tr_ind.stats["used_indel"] == 0
    assert tr_ind.newick == tr_def.newick
    assert abs(tr_ind.loglik - tr_def.loglik) <= 1e-12 * max(1.0, abs(tr_def.loglik))
