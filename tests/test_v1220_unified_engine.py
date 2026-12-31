"""One tree engine for every mode: partitions, codon positions, starting and constraint trees, copies of sequences, two taxa; and one
alphabet detector and one FASTA parser for files and strings."""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

import cladon
from cladon._phylo_ops import patristic_distances
from cladon.cli import main as cli_main
from cladon.io import detect_alphabet

NATIVE = Path(cladon.__file__).resolve().parent / "_native"


def test_public_functions_of_earlier_releases_are_still_there():
    for name in ("Cladon", "MSAResult", "PhyloResult", "align", "add_to_alignment", "infer_tree", "align_and_tree", "parse_fasta", "write_fasta",
                 "is_pbx_source", "PbxReader", "PbxError", "read_pbx_profiles", "select_expressed_from_pbx", "__version__"):
        assert hasattr(cladon, name) and name in cladon.__all__


def _family(seed: int, taxa: int = 8, sites: int = 160, rate: float = 0.25, letters: str = "ACGT"):
    rng = np.random.default_rng(seed)
    chars = np.array(list(letters))
    root = rng.choice(chars, sites)
    out = []
    for i in range(taxa):
        s = root.copy()
        m = rng.random(sites) < rate
        s[m] = rng.choice(chars, int(m.sum()))
        out.append((f"t{i}", "".join(s)))
    return out


@pytest.fixture(scope="module")
def cl():
    return cladon.Cladon(device="cpu", threads=2)


@pytest.mark.parametrize("alphabet,letters,indel", [("dna", "ACGT", False), ("protein", "ACDEFGHIKLMNPQRSTVWY", False), ("dna", "ACGT", True)])
def test_copies_of_sequences_stand_next_to_each_other_at_no_distance(cl, alphabet, letters, indel):
    """The search runs over distinct sequences; copies count for the state frequencies only, so the tree hardly moves, and their order in
    the input means nothing."""
    recs = _family(7, letters=letters)
    if indel:
        recs = [(nm, s[:30] + "-" * (5 + k) + s[35 + k:]) for k, (nm, s) in enumerate(recs)]
    more = recs + [("t0_a", recs[0][1]), ("t0_b", recs[0][1]), ("t0_c", recs[0][1]), ("t5_a", recs[5][1])]
    one = cl.infer_tree(recs, alphabet=alphabet, use_indel_model=indel)
    two = cl.infer_tree(more, alphabet=alphabet, use_indel_model=indel)
    three = cl.infer_tree(more[::-1], alphabet=alphabet, use_indel_model=indel)
    assert two.loglik == three.loglik and two.newick == three.newick and two.stats["n_taxa"] == len(more)
    a, b = patristic_distances(one.newick), patristic_distances(two.newick)
    assert max(abs(a[k] - b[k]) for k in a) < 0.1
    assert all(b[p] == 0.0 for p in (("t0", "t0_a"), ("t0", "t0_b"), ("t0_b", "t0_c"), ("t5", "t5_a")))


def _run(cpp: str, *flags: str) -> str:
    gxx = shutil.which("g++")
    if gxx is None:
        pytest.skip("g++ unavailable")
    with tempfile.TemporaryDirectory() as td:
        src, exe = os.path.join(td, "t.cpp"), os.path.join(td, "t")
        Path(src).write_text(cpp)
        subprocess.run([gxx, "-O1", "-std=c++20", "-fopenmp", "-ffp-contract=off", *flags, f"-I{NATIVE}", src, "-o", exe], check=True)
        done = subprocess.run([exe], capture_output=True, text=True)
        assert done.returncode == 0, done.stderr[-4000:]
        return done.stdout


def test_likelihood_of_distinct_sequences_is_that_of_the_whole_alignment_cpp():
    """To the last bit: the whole alignment on the tree with its copies at length zero, against distinct sequences on theirs."""
    _run(r"""
#include <cassert>
#include <random>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;
template<int S> void check(std::mt19937_64& rg, int n, int m, bool gaps = false) {
    std::vector<uint8_t> raw((size_t)n * m);
    for (int c = 0; c < m; ++c) for (int u = 0; u < n; ++u) {
        const int r = (int)(rg() % 20);
        raw[(size_t)u * m + c] = r == 0 ? S : r == 1 && S == 4 ? (uint8_t)(16 + 1 + rg() % 15) : (uint8_t)(r < 8 ? rg() % S : c % S);
    }
    if (gaps) for (auto& x : raw) x = x < S ? x % 2 : S;       // the channel of gaps: absent, present, unknown
    const Data<S> data(n, m, raw.data());
    TreeSearch<S> search(data);
    Tree t = search.start();
    for (auto& e : t.edges) e.length = 0.01 + (double)(rg() % 1000) / 2000.0;
    Model<S> model;
    double sum = 0.0;
    for (double& x : model.pi) sum += x = 1.0 + (double)(rg() % 100) / 50.0;
    for (double& x : model.pi) x /= sum;
    model.R.fill(0.0);
    for (int i = 0; i < S; ++i) for (int j = 0; j < i; ++j) model.R[i * S + j] = model.R[j * S + i] = 0.2 + (double)(rg() % 100) / 40.0;
    model.alpha = 0.7;
    model.rebuild();
    if constexpr (S == 4) if (gaps) model.init_binary_indel(0.83, 0.17, 0.4);
    const double value = log_likelihood(data, t, model);
    std::vector<int> of;
    for (int u = 0; u < n; u += 2) of.push_back(u);
    for (int round = 0; round < 3; ++round) {               // one copy, then copies of copies
        t = with_copies(t, of, 0.0);
        for (int u : of) for (int c = 0; c < m; ++c) raw.push_back(raw[(size_t)u * m + c]);
        const Data<S> all(t.N, m, raw.data());
        assert(log_likelihood(all, t, model) == value);
    }
}
int main() {
    std::mt19937_64 rg(3);
    for (int rep = 0; rep < 6; ++rep) { check<4>(rg, 5 + 7 * rep, 90 + rep); check<20>(rg, 5 + 4 * rep, 60 + rep); check<4>(rg, 5 + 7 * rep, 90 + rep, true); }
}
""", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")


def test_gap_sites_of_distinct_sequences_are_those_of_the_whole_alignment_cpp():
    """Which columns carry gaps to learn from, and how common gaps are, is counted over all rows of the alignment."""
    _run(r"""
#include <cassert>
#include <random>
#include "cladon_multichannel_pathml.hpp"
using namespace cladon::pathml;
int main() {
    std::mt19937_64 rg(12);
    for (int rep = 0; rep < 40; ++rep) {
        const int n = 4 + rep % 9, m = 60;
        std::vector<uint8_t> raw((size_t)n * m);
        for (auto& x : raw) { const int r = rg() % 10; x = r < 3 ? 4 : r == 3 ? 5 : rg() % 4; }
        std::vector<int> times(n);
        std::vector<uint8_t> all = raw;
        for (int u = 0; u < n; ++u) {
            times[u] = 1 + (int)(rg() % 4);
            for (int k = 1; k < times[u]; ++k) all.insert(all.end(), raw.begin() + (size_t)u * m, raw.begin() + (size_t)(u + 1) * m);
        }
        const auto few = extract_internal_indels(n, m, 4, raw.data(), times.data());
        const auto full = extract_internal_indels((int)(all.size() / m), m, 4, all.data());
        assert(few.p1 == full.p1 && few.M_ind == full.M_ind && few.M_ind > 0);
        assert(std::equal(few.raw.begin(), few.raw.end(), full.raw.begin()));
    }
}
""")


def test_several_channels_against_finite_differences_cpp():
    """Partitions of different speed: the slope of the likelihood along every branch, and what a rearrangement is said to change, agree with
    likelihoods computed anew; every read stays inside its array."""
    _run(r"""
#include <cassert>
#include <random>
#include "cladon_multichannel_pathml.hpp"
using namespace cladon::pathml;
int main() {
    std::mt19937_64 rg(8);
    const int n = 14, m = 200, parts = 3;
    std::vector<std::vector<uint8_t>> raw(parts, std::vector<uint8_t>((size_t)n * m));
    std::vector<uint8_t> all((size_t)n * m * parts);
    for (int k = 0; k < parts; ++k) for (int c = 0; c < m; ++c) for (int u = 0; u < n; ++u) {
        const uint8_t x = rg() % 100 < (unsigned)(8 + 12 * k) ? rg() % 4 : (c + (u >= n / 2 && c % 5 == 0)) % 4;
        raw[k][(size_t)u * m + c] = all[(size_t)u * m * parts + k * m + c] = x;
    }
    cladon::CTMCEigen eig;
    std::vector<double> pi(4, 0.25), R(16, 1.0);
    for (int i = 0; i < 4; ++i) R[5 * i] = 0.0;
    cladon::build_reversible_from_R_pi(4, R.data(), pi.data(), eig);
    const int extra = 0; const int64_t zero = 0;
    std::vector<PartitionInputDesc> desc(parts);
    for (int k = 0; k < parts; ++k) {
        auto& d = desc[k];
        d.M = m; d.S = 4; d.aln = raw[k].data(); d.n_cand = 1; d.fit_gtr = 1; d.cand_extra = &extra;
        d.cand_pi_off = &zero; d.cand_mat_off = &zero;
        d.cand_pi = pi.data(); d.cand_ev = eig.evals.data(); d.cand_U = eig.U.data(); d.cand_Uinv = eig.Uinv.data();
    }
    const auto best = infer_partitioned_ml_tree_impl<4>(n, desc, all.data(), m * parts, nullptr, nullptr, true);
    assert(std::isfinite(best.ll));
    const Data<4> proxy(n, m * parts, all.data());
    MultiChannelEngine<4> engine(proxy, n, desc);
    const double rate[3] = {0.4, 1.0, 1.9};
    Model<4> model;
    model.init_from_cladon_eigen(eig, 1.0);
    for (int k = 0; k < parts; ++k) { engine.ch4[k].rate = rate[k]; engine.ch4[k].model = model; }
    Tree t = best.tree;
    for (auto& e : t.edges) e.length = std::max(e.length, 0.02);
    Stats<4> z;
    engine.eval(t, model, z, false);
    for (int e = 0; e < (int)t.edges.size(); ++e) {
        const double keep = t.edges[e].length, h = 1e-4;
        t.edges[e].length = keep * std::exp(h);  const double up = engine.exact_log_likelihood(t);
        t.edges[e].length = keep * std::exp(-h); const double down = engine.exact_log_likelihood(t);
        t.edges[e].length = keep;
        double slope = z.ind_branch[e].num - z.ind_branch[e].haz;
        for (int r = 0; r < RATES && !z.branch.empty(); ++r) slope += z.branch[e][r].num - z.branch[e][r].haz;
        assert(std::abs(slope - (up - down) / (2 * h)) < 2e-3 * (1.0 + std::abs(slope)));
    }
}
""", "-fsanitize=address,undefined", "-fno-sanitize-recover=all")


def test_stem_of_copies_has_a_support_and_collapse_keeps_copies_together(cl):
    """The branch that sets copies apart is supported when many sites change on it, and not when none do; collapsing gives one multifurcation."""
    recs = _family(11, rate=0.12)
    far = "".join("ACGT"[("ACGT".index(c) + 1) % 4] if k % 4 == 0 else c for k, c in enumerate(recs[0][1]))
    recs[0] = ("t0", far)
    tree = cl.infer_tree(recs + [("t0_a", far), ("t0_b", far)], alphabet="dna").newick
    from cladon._phylo_ops import _UndirectedTree
    u = _UndirectedTree.from_newick(tree)
    stem = [float(sup) for a, b, _, sup in u.edges if sup and {"t0", "t0_a", "t0_b"} in (u.subtree_leaves(a, b), u.subtree_leaves(b, a))]
    assert len(stem) == 1 and stem[0] > 0.95
    flat = cl.infer_tree(recs + [("t0_a", far), ("t0_b", far), ("t0_c", far)], alphabet="dna", collapse_polytomies=True).newick
    from cladon._phylo_ops import _parse_newick_tree
    stack, group = [_parse_newick_tree(flat)], []
    while stack:
        node = stack.pop()
        stack.extend(node.children)
        if {"t0", "t0_a", "t0_b", "t0_c"} <= {c.label for c in node.children}:
            group.append(node)
    assert len(group) == 1


@pytest.mark.parametrize("groups", [[6], [3, 2], [4, 1], [2, 1]])
def test_fewer_than_three_distinct_sequences(cl, groups):
    recs = _family(3)
    names = [(f"g{g}_{k}", recs[g][1]) for g, size in enumerate(groups) for k in range(size)]
    tree = cl.infer_tree(names, alphabet="dna")
    d = patristic_distances(tree.newick)
    assert len(d) == len(names) * (len(names) - 1) // 2 and np.isfinite(tree.loglik)
    assert all(v < 1e-5 for (a, b), v in d.items() if a[:2] == b[:2])


def test_partition_likelihoods_add_up_and_every_mode_reports_the_same_engine(cl, tmp_path):
    dna, prot = _family(21, sites=120), _family(22, sites=80, letters="ACDEFGHIKLMNPQRSTVWY")
    recs = [(a, s + p) for (a, s), (_, p) in zip(dna, prot)]
    parts = tmp_path / "p.part"
    parts.write_text("GTR+G4, d = 1-120\nLG+F+G4, p = 121-200\n")
    report = tmp_path / "r.iqtree"
    tree = cl.infer_tree(recs, partitions=parts, report_path=report)
    assert tree.stats["tree_scaling_path"] == "pathml_g4_spr" and tree.stats["n_spr_moves"] >= 0
    assert abs(sum(p["loglik"] for p in tree.stats["partitions"]) - tree.loglik) < 1e-5
    weights = [120, 80]
    assert abs(sum(w * p["rate_multiplier"] for w, p in zip(weights, tree.stats["partitions"])) / 200 - 1.0) < 1e-5
    assert "Alphabet: mixed" in report.read_text()
    assert cl.infer_tree(dna, alphabet="codon").stats["tree_scaling_path"] == "pathml_g4_spr"


def test_partition_file_edge_cases_are_said_not_swallowed(cl, tmp_path):
    prot = _family(5, letters="ACDEFGHIKLMNPQRSTVWY")
    parts = tmp_path / "vt.part"
    parts.write_text("VT+G4, a = 1-80\nLG, b = 81-150\n")
    with pytest.warns(UserWarning) as seen:
        tree = cl.infer_tree(prot, partitions=parts)
    said = " ".join(str(w.message) for w in seen)
    assert "VT" in said and "10 of 160 alignment columns" in said
    assert tree.stats["partitions"][1]["model"] == "LG"
    nexus = tmp_path / "best.nex"
    nexus.write_text("#nexus\nbegin sets;\n charset g1 = 1-80;\n charset g2 = 81-160;\n"
                     " charpartition m = LG+F{0.1,0.2,0.7}+G4{0.5}: g1{0.9}, WAG+G4{1.1}: g2{1.1};\nend;\n")
    models = [p["model"] for p in cl.infer_tree(prot, partitions=nexus).stats["partitions"]]
    assert models == ["LG+F", "WAG"]


@pytest.mark.parametrize("flag", ["use_indel_model", "use_c20_model"])
def test_options_that_cannot_be_combined_are_refused(cl, flag):
    recs = _family(9)
    with pytest.raises(ValueError, match="cannot be combined"):
        cl.infer_tree(recs, alphabet="dna", constraint="((t0,t1),(t2,t3));", **{flag: True})


def test_unrelated_sequences_give_the_same_star_in_every_mode(cl, tmp_path):
    recs = _family(13, taxa=6, sites=90, rate=1.0)
    msa = cladon.MSAResult(
        names=[n for n, _ in recs], aligned_seqs=[s for _, s in recs], alphabet="dna", col_reliability=np.ones(90, np.float32),
        homologous=False, homology_z=0.0, homology_p=1.0,
    )
    report = tmp_path / "star.iqtree"
    plain = cl.infer_tree(msa, report_path=report)
    assert plain.newick.count("(") == 1 and "unresolved" in report.read_text()
    assert cl.infer_tree(msa, alphabet="codon").newick == plain.newick
    assert cl.infer_tree(msa, constraint="((t0,t1),(t2,t3));").newick == plain.newick


@pytest.mark.parametrize("alphabet,letters", [("dna", "ACGT"), ("protein", "ACDEFGHIKLMNPQRSTVWY")])
def test_neither_of_two_sequences_comes_first(cl, alphabet, letters):
    for seed in range(6):
        (_, x), (_, y) = _family(seed, taxa=2, sites=300, letters=letters)
        one, two = (cl.infer_tree([("a", p), ("b", q)], alphabet=alphabet) for p, q in ((x, y), (y, x)))
        assert one.newick == two.newick and one.loglik == two.loglik


def test_two_taxa_take_one_path(cl, tmp_path):
    """Length and likelihood of the only branch come from one fit; the model has no free parameters for proteins and eight for nucleotides."""
    pair = [("p1", "MKTAYIAKQRQISX-MKTAYIAKQRQIS"), ("p2", "MKTAYIAKQRQISW-MKTGYIAKERQIS")]
    report = tmp_path / "pair.iqtree"
    tree = cl.infer_tree(pair, report_path=report)
    text = report.read_text()
    assert "Alphabet: protein" in text and "Free parameters (branches + model): 1\n" in text
    d = tree.stats["pairwise_distance"]
    assert 0.02 < d < 0.3 and tree.loglik < 0.0
    assert abs(patristic_distances(tree.newick)[("p1", "p2")] - d) < 1e-6
    parts = tmp_path / "two.part"
    parts.write_text("LG, a = 1-10\nLG, b = 11-28\n")
    split = cl.infer_tree(pair, partitions=parts)
    assert abs(split.loglik - tree.loglik) < 1e-6 and abs(split.stats["pairwise_distance"] - d) < 1e-6
    grid = [cl.infer_tree([("a", "ACGT" * 50), ("b", "ACGT" * 50)], alphabet="dna").stats["pairwise_distance"]]
    assert grid[0] < 1e-4
    with pytest.raises(ValueError):
        cl.infer_tree(pair, start_tree="(p1:0.1,other:0.1);")


@pytest.mark.parametrize("text", ["", "   \n\t\n", "not a fasta\n12345 67890\n", ">a\n12345!!!\n>b\n67890???\n>c\n@@@###$$\n"])
def test_files_without_sequences_are_refused(cl, tmp_path, text, capsys):
    bad = tmp_path / "bad.fa"
    bad.write_text(text)
    with pytest.raises(ValueError):
        cl.infer_tree(bad)
    with pytest.raises(ValueError):
        cl.infer_tree(bad, alphabet="dna")
    out = tmp_path / "o.nwk"
    assert cli_main(["tree", str(bad), "-o", str(out)]) == 2 and not out.exists()
    assert "Traceback" not in capsys.readouterr().err


def test_trees_as_deep_as_they_have_taxa():
    from cladon._phylo_ops import reroot_midpoint, reroot_outgroup, scale_newick_supports
    n = 5000
    ladder = "(" * (n - 1) + "L0:0.1,L1:0.1" + "".join(f")0.9:0.01,L{k}:0.1" for k in range(2, n)) + ");"
    assert scale_newick_supports(ladder, 100).count(")90.00:") == n - 2
    assert reroot_outgroup(ladder, f"L{n - 1}").count("L") == n and reroot_midpoint(ladder).count("L") == n


def test_fasta_with_spaces_inside_sequences_reads_the_same_everywhere(cl, tmp_path):
    recs = _family(31)
    spaced = tmp_path / "s.fa"
    spaced.write_text("".join(f">{n}\n" + " ".join(s[k:k + 10] for k in range(0, len(s), 10)) + "\n" for n, s in recs))
    assert cladon.read_alignment(spaced) == recs
    a, b = cl.infer_tree(spaced, alphabet="auto"), cl.infer_tree(recs, alphabet="auto")
    assert a.newick == b.newick and a.loglik == b.loglik and a.stats["n_cols"] == 160


ALPHABETS = json.loads("""{
  "protein": ["MDPNCSCAAGDSCTCAGSCKCKECKCTSCKKSCCSCCPVGCAKCAQGCICKGASDKCSCCA", "GAGAGSGAGAGSGYGTGSGVGAGAGSGAGAGSGYGTGSGV",
    "GAGAGSCGAGAGSGYGTGSGVGAGAGSGAGAGSGYGTGSGV", "MGGYGGDRGGCGAGAGSGYGTGSGVMGGYGGDRGGCGAGAGSGYGTGSGV",
    "GGGGGGYGGGSGGGSSGGGYGGGSGGGSSGGGYGGGSGGG", "RGGGRGGGRGGSGGGRGGGRGGYGGGRGGGRGGSGGGC", "GSRGGSRGGAGSRGGSGSRGGSRGGAGSRGGS",
    "SRSRSRSRSRSRSRSRSRKSRKSRKSRKSRKS", "HHHHHHHHHHGGSSAAHHHHHHGGSSAAHHHH", "KWKWKWKWKWKWKWKWWKWKWKWKWKWKWKWK", "MKWVTFISAGVSYKWRDNHGRSTV"],
  "dna": ["ACGTACGTACGTACACGTACGTACGTACACGTACGTACGTACRYSWKMBDHVRYSWKMBDHV", "ATATWWATATWWATATWWATATWWATATWW", "GCGCSSGCGCSSGCGCSSGCGCSS",
    "AAAATTTTAAAATTTTACGTAAAATTTTAAAATTTTACGT", "GGGGCCCCGGGGCCCCACGTGGGGCCCCGGGGCCCCACGT", "ATATATATATATWWWWWWWW", "GCGCGCGCGCGCSSSSSSSS",
    "NNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNNACGTTGCA", "AAAAAAAAAAAAAAAAAAAA", "GAGAGAGAGAGAGAGAGAGA", "ACGT"],
  "rna": ["AAAAUUUUGGGAAAAUUUUGAAAAUUUUGGGAAAAUUUUGRYSWKMRYS", "GGGAAACUUCGGUUUCCC"]
}""")


@pytest.mark.parametrize("copies", [1, 7, 5000])
@pytest.mark.parametrize("expected", list(ALPHABETS))
def test_alphabet_depends_on_composition_and_is_the_same_for_files(cl, tmp_path, expected, copies):
    n, m, a = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
    for k, seq in enumerate(ALPHABETS[expected]):
        assert detect_alphabet([seq] * copies) == expected, seq
        assert detect_alphabet([seq.lower()] * copies) == expected, seq
        path = tmp_path / f"{k}.fa"
        path.write_text("".join(f">s{i}\n{seq}\n" for i in range(max(2, copies))))
        assert cl.lib.cladon_fast_scan_fasta(str(path).encode(), ctypes.byref(n), ctypes.byref(m), ctypes.byref(a)) == 0
        assert ("dna", "rna", "protein")[a.value] == expected, seq


def test_start_tree_growth_counts_sites_not_patterns_cpp():
    """Taxa enter the starting tree in the order of the sites they have; a pattern that occurs 8 times counts 8, although it takes one bit."""
    cpp = r"""
#include <cassert>
#include <random>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;
int main() {
    std::mt19937_64 rg(5);
    for (int rep = 0; rep < 30; ++rep) {
        const int n = 12 + rep, p = 40;
        std::vector<uint8_t> once((size_t)n * p);
        std::vector<int> weight(p);
        for (int c = 0; c < p; ++c) {
            weight[c] = 7 + (c & 1);
            for (int u = 0; u < n; ++u) once[(size_t)u * p + c] = rg() % 4 == 0 ? 4 : (uint8_t)((c + (u > n / 2) + (rg() % 5 == 0)) % 4);
        }
        int m = 0;
        for (int w : weight) m += w;
        const Data<4> grouped(n, m, p, once.data(), weight.data(), 0, false);
        TreeSearch<4> search(grouped);
        assert(search.fitch.has_lane_shift);
        for (int u = 0; u < n; ++u) {
            int64_t seen = 0, want = 0;
            std::vector<Fitch<4>::Word> row(search.fitch.width);
            search.fitch.fill_tip(u, row.data());
            const uint8_t* shift = search.fitch.lshift_ptr();
            for (int k = 0; k < search.fitch.width; ++k) seen += Fitch<4>::Sets::observed(row[k], shift + 8 * k);
            std::vector<uint8_t> informative(p, 0);
            for (int c : search.fitch.informative) informative[c] = 1;
            for (int c = 0; c < p; ++c) want += informative[c] && once[(size_t)u * p + c] < 4 ? weight[c] : 0;
            assert(seen == want);
        }
    }
    // 2^30 and more sites with one pattern: a gain of twice the saving minus the change stays within the type
    std::vector<uint8_t> four = {0, 0, 1, 1};
    const int big = 1100000000;
    const Data<4> many(4, big, 1, four.data(), &big, 0, false);
    TreeSearch<4> huge(many);
    const Tree t = huge.grow();
    huge.fitch.refresh(t);
    assert(huge.fitch.length() == (int64_t)big);
}
"""
    _run(cpp, "-fsanitize=undefined", "-fno-sanitize-recover=all")


def test_column_classes_keep_all_ambiguity_codes_apart(cl):
    """Every one of the sixteen base sets is a state of its own, also where columns are sorted by several threads."""
    codes = [0, 1, 2, 3, 4, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30]
    n, each = 512, 80
    aln = np.repeat(np.array(codes, dtype=np.uint8), each)[None, :].repeat(n, axis=0).copy()
    index, count = np.empty((2, aln.shape[1]), dtype=np.int32)
    as_p = lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
    big = cladon.Cladon(device="cpu", threads=4)
    p = big.lib.cladon_column_classes(n, aln.shape[1], as_p(aln, ctypes.c_uint8), as_p(index, ctypes.c_int32), as_p(count, ctypes.c_int32))
    assert p == len(codes) and set(count[:p].tolist()) == {each}
