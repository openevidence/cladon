"""Mathematical losslessness, 4-bit IUPAC round-trip, streaming FASTA, and quotient exactness tests."""
from __future__ import annotations

import gzip
import os
import shutil
import subprocess
import tempfile

import numpy as np
import pytest

import cladon

NATIVE = os.path.join(os.path.dirname(cladon.__file__), "_native")


def _run_cpp(cpp: str) -> list[str]:
    if shutil.which("g++") is None:
        pytest.skip("g++ unavailable")
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "t.cpp")
        exe = os.path.join(td, "t")
        with open(src, "w", encoding="utf-8") as f:
            f.write(cpp)
        subprocess.run(
            ["g++", "-O2", "-std=c++20", "-ffp-contract=off", "-fopenmp", f"-I{NATIVE}", src, "-o", exe],
            check=True,
        )
        p = subprocess.run([exe], capture_output=True, text=True)
        assert p.returncode == 0, f"C++ test failed (rc={p.returncode}):\n{p.stdout}\n{p.stderr}"
        out = p.stdout.strip()
        return out.splitlines() if out else []


def test_nucleotide_parsimony_compact_ribbon_and_4bit_nibble_lossless_cpp():
    """Fitch<4> compact Ribbon + Codes4 + Data<4> 4-bit nibble bijection must be 100% bit-exact across bases, gaps, and IUPAC masks."""
    _run_cpp(r"""
#include <cassert>
#include <cstring>
#include <random>
#include <vector>
#include "cladon_tree_search.hpp"
using namespace cladon::pathml;

int main() {
    // 1. Verify 1-to-1 bijection of 4-bit DNA/IUPAC nibbles across canonical bases, missing, and all 10 partial IUPAC masks
    static_assert(TreeEngine<4>::TIP_BYTES == 8);
    for (uint8_t b = 0; b < 4; ++b) {
        assert(Data<4>::nibble_to_code(Data<4>::to_dna_nibble(b)) == b);
    }
    assert(Data<4>::nibble_to_code(Data<4>::to_dna_nibble(4)) == 4);
    assert(Data<4>::nibble_to_code(Data<4>::to_dna_nibble(5)) == 4);
    assert(Data<4>::nibble_to_code(Data<4>::to_dna_nibble(31)) == 4);
    for (uint8_t m : {3, 5, 6, 7, 9, 10, 11, 12, 13, 14}) {
        const uint8_t code = (uint8_t)(16 + m);
        assert(Data<4>::nibble_to_code(Data<4>::to_dna_nibble(code)) == code);
    }

    // 2. Verify Fitch<4> compact Ribbon + Codes4 matches dense Fitch<4> bit-for-bit on random DNA + gaps + IUPAC!
    using F = Fitch<4>;
    using Word = F::Word;
    std::mt19937_64 rng(20261229);
    const uint8_t iupac_codes[10] = {19, 21, 22, 23, 25, 26, 27, 28, 29, 30};

    for (int with_iupac : {0, 1}) {
        for (int n : {4, 9, 67}) {
            for (int m : {1, 63, 64, 65, 513, 1025}) {
                std::vector<uint8_t> raw((size_t)n * m);
                std::vector<uint8_t> anc(m);
                for (int j = 0; j < m; ++j) anc[j] = (uint8_t)(rng() % 4);
                for (int i = 0; i < n; ++i) {
                    for (int j = 0; j < m; ++j) {
                        const uint64_t u = rng() % 100;
                        if (u < 18) raw[(size_t)i * m + j] = 4; // missing / gap
                        else if (with_iupac && u < 26) raw[(size_t)i * m + j] = iupac_codes[rng() % 10];
                        else if (u < 45) raw[(size_t)i * m + j] = (uint8_t)(rng() % 4);
                        else raw[(size_t)i * m + j] = anc[j];
                    }
                }
                const Data<4> data(n, m, raw.data(), with_iupac != 0);
                // Verify 4-bit IUPAC nibble quotient Data<4> (pack_mode=1) and Base-5 quotient Data<4> (pack_mode=2) round-trip bit-for-bit!
                {
                    const size_t rb4 = (size_t)((data.p + 1) / 2);
                    std::vector<uint8_t> pk4((size_t)n * rb4, 0);
                    for (int u = 0; u < n; ++u) {
                        for (int j = 0; j < data.p / 2; ++j) {
                            const uint8_t n0 = Data<4>::to_dna_nibble(data.code(u, 2*j), with_iupac != 0);
                            const uint8_t n1 = Data<4>::to_dna_nibble(data.code(u, 2*j+1), with_iupac != 0);
                            pk4[(size_t)u * rb4 + j] = (uint8_t)(n0 | (n1 << 4));
                        }
                        if (data.p & 1) pk4[(size_t)u * rb4 + data.p / 2] = (uint8_t)(Data<4>::to_dna_nibble(data.code(u, data.p - 1), with_iupac != 0) | 0xF0u);
                    }
                    const Data<4> dq4(n, m, data.p, pk4.data(), data.weight.data(), 1, data.has_iupac);
                    for (int u = 0; u < n; ++u)
                        for (int c = 0; c < data.p; ++c)
                            assert(dq4.code(u, c) == data.code(u, c) && dq4.get(u, c) == data.get(u, c));
                }
                if (!with_iupac) {
                    const size_t rb5 = (size_t)((data.p + 2) / 3);
                    std::vector<uint8_t> pk5((size_t)n * rb5, 0);
                    for (int u = 0; u < n; ++u) {
                        for (int j = 0; j < data.p / 3; ++j)
                            pk5[(size_t)u * rb5 + j] = (uint8_t)(data.code(u, 3*j) + 5u * data.code(u, 3*j+1) + 25u * data.code(u, 3*j+2));
                        const int tr = data.p / 3, rm = data.p - 3 * tr;
                        if (rm > 0) pk5[(size_t)u * rb5 + tr] = (uint8_t)(data.code(u, 3*tr) + 5u * (rm > 1 ? data.code(u, 3*tr+1) : 4u) + 100u);
                    }
                    const Data<4> dq5(n, m, data.p, pk5.data(), data.weight.data(), 2, false);
                    for (int u = 0; u < n; ++u)
                        for (int c = 0; c < data.p; ++c)
                            assert(dq5.code(u, c) == data.code(u, c) && dq5.get(u, c) == data.get(u, c));
                }
                // Verify exact Binary-Radix Multiplicity Quotienting (4x weights -> identical width, identical grow() tree, 4x length & 4x scan Hit gains/diffs!)
                {
                    std::vector<uint8_t> pr((size_t)n * data.p);
                    std::vector<int> w4(data.p);
                    for (int j = 0; j < data.p; ++j) {
                        w4[j] = 4 * data.weight[j];
                        for (int u = 0; u < n; ++u) pr[(size_t)u * data.p + j] = data.code(u, j);
                    }
                    const Data<4> data4x(n, 4 * m, data.p, pr.data(), w4.data(), 0, data.has_iupac);
                    TreeSearch<4> s_ref1(data), s_brq4(data4x);
                    assert(s_brq4.fitch.width == s_ref1.fitch.width);
                    const Tree t1 = s_ref1.grow(), t4 = s_brq4.grow();
                    assert(t1.edges.size() == t4.edges.size());
                    for (size_t i = 0; i < t1.edges.size(); ++i)
                        assert(t1.edges[i].u == t4.edges[i].u && t1.edges[i].v == t4.edges[i].v);
                    s_ref1.fitch.cache = 0; s_brq4.fitch.cache = 0;
                    s_ref1.fitch.arrange(nullptr); s_brq4.fitch.arrange(nullptr);
                    s_ref1.fitch.refresh(t1); s_brq4.fitch.refresh(t4);
                    assert(s_brq4.fitch.length() == 4 * s_ref1.fitch.length());
                    s_ref1.fitch.survey(); s_brq4.fitch.survey();
                    ParsimonyKernels<4>::Arena ar1, ar4;
                    auto ns = [](int, auto&&) { return false; };
                    std::vector<ParsimonyKernels<4>::Hit> hh1, hh4;
                    for (int d = 0; d < 2 * s_ref1.fitch.g.E; d += 7) {
                        if (s_ref1.fitch.g.src[d ^ 1] < n) continue;
                        hh1.clear(); hh4.clear();
                        ParsimonyKernels<4>::scan(s_ref1.fitch, d, ar1, ns, [&](const auto& h) { hh1.push_back(h); });
                        ParsimonyKernels<4>::scan(s_brq4.fitch, d, ar4, ns, [&](const auto& h) { hh4.push_back(h); });
                        assert(hh1.size() == hh4.size());
                        for (size_t k = 0; k < hh1.size(); ++k) {
                            assert(hh1[k].z == hh4[k].z && hh1[k].from == hh4[k].from);
                            for (int r = 0; r < 4; ++r)
                                assert(hh4[k].gain[r] == 4 * hh1[k].gain[r] && hh4[k].diff[r] == 4 * hh1[k].diff[r]);
                        }
                    }
                }
                TreeSearch<4> s_dense(data);
                const Tree before = s_dense.grow();

                TreeSearch<4> s_comp(data);
                auto& f = s_comp.fitch;
                f.release();
                f.cache = 0;
                f.arrange(nullptr);
                assert(f.compact());
                s_comp.begin_survey();
                const Tree after = s_comp.grow();
                assert(before.edges.size() == after.edges.size());
                for (size_t i = 0; i < before.edges.size(); ++i) {
                    assert(before.edges[i].u == after.edges[i].u);
                    assert(before.edges[i].v == after.edges[i].v);
                }

                F dense(data);
                dense.refresh(before);
                f.refresh(after);
                assert(f.compact() && f.length() == dense.length());
                dense.survey();
                f.survey();
                const size_t bytes = (size_t)f.width * sizeof(Word);
                std::vector<Word> tmp(f.width);
                for (int d = 0; d < 2 * f.g.E; ++d) {
                    assert(!std::memcmp(f.incoming(d, tmp.data()), dense.msg[d], bytes));
                }
                for (size_t k = 0; k < f.regions.size(); ++k) {
                    assert(!std::memcmp(f.envelope((int)k), dense.at((int)k, 0), bytes));
                }
                // Verify ParsimonyKernels<4>::scan matches dense scan bit-for-bit across all subtrees!
                using K = ParsimonyKernels<4>;
                K::Arena a1, a2;
                auto no_skip = [](int, auto&&) { return false; };
                for (int d = 0; d < 2 * f.g.E; d += 3) {
                    if (f.g.src[d ^ 1] < n) continue;
                    std::vector<K::Hit> h_dense, h_comp;
                    auto e1 = [&](const K::Hit& h) { h_dense.push_back(h); };
                    auto e2 = [&](const K::Hit& h) { h_comp.push_back(h); };
                    K::scan(dense, d, a1, no_skip, e1);
                    K::scan(f, d, a2, no_skip, e2);
                    assert(h_dense.size() == h_comp.size());
                    for (size_t hi = 0; hi < h_dense.size(); ++hi) {
                        assert(h_dense[hi].z == h_comp[hi].z && h_dense[hi].from == h_comp[hi].from);
                        for (int r = 0; r < 4; ++r) {
                            assert(h_dense[hi].gain[r] == h_comp[hi].gain[r]);
                            assert(h_dense[hi].diff[r] == h_comp[hi].diff[r]);
                        }
                    }
                }
                const auto released = f.fixed_rows.bytes() + f.scratch.bytes.room + f.terminal_bytes();
                s_comp.end_survey();
                assert(f.release() == released - std::min(released, s_comp.engine.tips.capacity()));
                assert(!f.release());
            }
        }
    }
    return 0;
}
""")


def test_quotient_4bit_and_streaming_fasta_exact_parity(tmp_path):
    """Streaming FASTA, gzipped FASTA, in-memory tuples, row/column shuffles, and RC must yield bit-identical trees and 0-ULP LL."""
    rng = np.random.default_rng(918273)
    bases = np.array(list("ACGT"))
    iupac = np.array(list("MRWSYKVHDB"))
    anc = rng.choice(bases, size=650)
    recs = []
    for i in range(28):
        s = anc.copy()
        mut = rng.random(650) < (0.08 + 0.03 * (i % 4))
        s[mut] = rng.choice(bases, size=int(mut.sum()))
        gap = rng.random(650) < 0.05
        s[gap] = "-"
        amb = rng.random(650) < 0.02
        s[amb] = rng.choice(iupac, size=int(amb.sum()))
        # Duplicate block of 150 columns to exercise P < M quotient compaction
        full_s = "".join(s) + "".join(s[:150])
        recs.append((f"taxon_{i:02d}", full_s))

    fa_path = tmp_path / "aln.fa"
    gz_path = tmp_path / "aln.fa.gz"
    cladon.io.write_fasta(fa_path, recs, wrap=70)
    with gzip.open(gz_path, "wt", encoding="utf-8") as gz:
        for nm, sq in recs:
            gz.write(f">{nm} extra_description_{nm}\n{sq}\n")

    eng = cladon.Cladon(device="cpu")
    r_mem = eng.infer_tree(recs, alphabet="auto")
    r_fa = eng.infer_tree(fa_path, alphabet="auto")
    r_gz = eng.infer_tree(gz_path, alphabet="auto")

    assert r_mem.newick == r_fa.newick == r_gz.newick
    assert r_mem.loglik == r_fa.loglik == r_gz.loglik

    # Permute rows and columns + reverse complement
    perm_rows = [recs[i] for i in rng.permutation(len(recs))]
    col_perm = rng.permutation(len(recs[0][1]))
    perm_both = [(nm, "".join(sq[c] for c in col_perm)) for nm, sq in perm_rows]
    rc_trans = str.maketrans("ACGTMRWSYKVHDB-", "TGCAKYWSRMBDHV-")
    rc_recs = [(nm, sq.translate(rc_trans)[::-1]) for nm, sq in perm_rows]

    r_perm = eng.infer_tree(perm_both, alphabet="dna")
    r_rc = eng.infer_tree(rc_recs, alphabet="dna")
    assert r_perm.newick == r_mem.newick
    assert r_perm.loglik == r_mem.loglik
    assert r_rc.newick == r_mem.newick
    assert r_rc.loglik == r_mem.loglik
