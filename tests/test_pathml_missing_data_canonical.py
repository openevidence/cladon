"""Regression tests for PathML missing/ambiguous state canonicalization and use_indel_model=False invariance."""
from __future__ import annotations

import os, shutil, subprocess, tempfile
import numpy as np
import pytest
import cladon
from cladon import Cladon
from cladon.engine import _revcomp_dna


def test_pathml_data_canonicalizes_missing_codes():
    """Data<S> must collapse all codes >= S to S before pattern compression, so gaps and other missing codes give the same patterns."""
    gxx = shutil.which("g++")
    if not gxx:
        pytest.skip("g++ unavailable")
    native_dir = os.path.join(os.path.dirname(cladon.__file__), "_native")
    cpp = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <omp.h>
#include <vector>
#include "cladon_tree_search.hpp"
template<int S> int check_alphabet() {
    const int N = 16, TPL = 25, REPS = 20, M = TPL * REPS;
    std::vector<uint8_t> gap((size_t)N * M), mix((size_t)N * M);
    uint64_t rng = (S == 4) ? 0x123456789abcdef0ULL : 0x0fedcba987654321ULL;
    auto nxt = [&]() -> uint64_t { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; };
    for (int c = 0; c < TPL; ++c) {
        std::vector<uint8_t> col(N);
        for (int u = 0; u < N; ++u) col[u] = (nxt() % 5 == 0) ? (uint8_t)S : (uint8_t)(nxt() % S);
        for (int r = 0; r < REPS; ++r)
            for (int u = 0; u < N; ++u) {
                uint8_t v = col[u];
                gap[(size_t)u * M + r * TPL + c] = v;
                mix[(size_t)u * M + r * TPL + c] = (v == S && (nxt() & 1)) ? (uint8_t)(S + 1 + (nxt() & 1)) : v;
            }
    }
    cladon::pathml::Data<S> d_gap(N, M, gap.data()), d_mix(N, M, mix.data());
    if (d_gap.p != TPL || d_mix.p != TPL) return 1;
    if (d_gap.weight != d_mix.weight) return 2;
    // Reducing a positive pattern weight changes the number of logical
    // sites, never the distance between the physical rows of the input.
    --d_mix.weight.front(); --d_mix.m;
    for (int u = 0; u < N; ++u)
        for (int c = 0; c < d_mix.p; ++c) {
            const auto v = d_mix.code(u, c);
            if (v > (uint8_t)S || v != d_gap.code(u, c)) return 3;
            if (v != gap[(size_t)u * M + d_mix.rep[c]]) return 5;
        }
    ++d_mix.weight.front(); ++d_mix.m;
    const cladon::UnrootedTree T = cladon::pathml::TreeSearch<S>(d_gap).start();
    cladon::CTMCEigen eig; std::vector<double> pi(S, 1.0 / S), R((size_t)S * S, 1.0);
    for (int i = 0; i < S; ++i) R[(size_t)i * S + i] = 0.0;
    cladon::build_reversible_from_R_pi(S, R.data(), pi.data(), eig);
    cladon::pathml::Model<S> mod; mod.init_from_cladon_eigen(eig, 1.0);
    omp_set_num_threads(1);
    double ll_g1 = cladon::pathml::log_likelihood(d_gap, T, mod), ll_m1 = cladon::pathml::log_likelihood(d_mix, T, mod);
    omp_set_num_threads(4);
    double ll_m4 = cladon::pathml::log_likelihood(d_mix, T, mod);
    return (ll_g1 == ll_m1 && ll_m1 == ll_m4 && std::isfinite(ll_m1)) ? 0 : 4;
}
int main() {
    int r4 = check_alphabet<4>(), r20 = check_alphabet<20>();
    if (r4 || r20) { std::printf("FAIL r4=%d r20=%d\n", r4, r20); return 1; }
    std::printf("OK\n"); return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src_p, bin_p = os.path.join(td, "test_data.cpp"), os.path.join(td, "test_data")
        with open(src_p, "w") as f:
            f.write(cpp)
        subprocess.run([gxx, "-O2", "-std=c++20", "-fopenmp", "-D_GLIBCXX_ASSERTIONS", f"-I{native_dir}", src_p, "-o", bin_p], check=True)
        assert subprocess.run([bin_p], check=True, capture_output=True, text=True).stdout.strip() == "OK"


def _make_repeated_aln(seed: int, n_taxa: int, alphabet: str, n_tpl: int = 30, reps: int = 12):
    rng = np.random.default_rng(seed)
    chars = np.array(list("ACGT" if alphabet == "dna" else "ACDEFGHIKLMNPQRSTVWY"))
    ambigs = ["N", "?", "."] if alphabet == "dna" else ["X", "?", ".", "*", "B"]
    gap_rows, mix_rows = [[] for _ in range(n_taxa)], [[] for _ in range(n_taxa)]
    for _ in range(n_tpl):
        col = [("-" if rng.random() < 0.22 else str(chars[rng.integers(0, len(chars))])) for _ in range(n_taxa)]
        for r in range(reps):
            for u in range(n_taxa):
                gap_rows[u].append(col[u])
                mix_rows[u].append(ambigs[(u + r) % len(ambigs)] if (col[u] == "-" and (u + r) % 2 == 0) else col[u])
    # Swap '-' vs ambiguity on two taxa with identical canonical bases to test taxon-sort invariance.
    pad_a = ["-" if i % 2 == 0 else str(chars[i % len(chars)]) for i in range(16)]
    pad_b = [ambigs[0] if c == "-" else c for c in pad_a]
    gap_rows[0].extend(pad_a); gap_rows[1].extend(pad_a)
    mix_rows[0].extend(pad_a); mix_rows[1].extend(pad_b)
    for u in range(2, n_taxa):
        pad_u = [str(chars[(u + i) % len(chars)]) for i in range(16)]
        gap_rows[u].extend(pad_u); mix_rows[u].extend(pad_u)
    return [(f"T{u:02d}", "".join(gap_rows[u])) for u in range(n_taxa)], [(f"T{u:02d}", "".join(mix_rows[u])) for u in range(n_taxa)]


def test_infer_tree_missing_data_invariance_dna_and_protein():
    """With use_indel_model=False, DNA and protein PathML inference is bit-identical across missing/gap codes."""
    cl = Cladon(device="cpu")
    dna_gap, dna_mix = _make_repeated_aln(20261, 16, "dna")
    rng = np.random.default_rng(20262)
    rp, cp = rng.permutation(len(dna_mix)), rng.permutation(len(dna_mix[0][1]))
    dna_rcp = [(dna_mix[i][0], _revcomp_dna("".join(dna_mix[i][1][j] for j in cp))) for i in rp]
    t_dg, t_dm, t_dr = (cl.infer_tree(x, alphabet="dna", use_indel_model=False) for x in (dna_gap, dna_mix, dna_rcp))
    assert t_dg.stats["tree_scaling_path"] == t_dm.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert t_dg.newick == t_dm.newick == t_dr.newick and t_dg.loglik == t_dm.loglik == t_dr.loglik

    aa_gap, aa_mix = _make_repeated_aln(20263, 12, "protein")
    t_pg, t_pm = cl.infer_tree(aa_gap, alphabet="protein", use_indel_model=False), cl.infer_tree(aa_mix, alphabet="protein", use_indel_model=False)
    assert t_pg.stats["tree_scaling_path"] == t_pm.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert t_pg.stats["selected_model"] == t_pm.stats["selected_model"]
    assert t_pg.newick == t_pm.newick and t_pg.loglik == t_pm.loglik


def test_pathml_uninformative_gaps_plus_ambiguity_with_indel_model():
    """When use_indel_model=True has single-taxon gaps + N (used_indel==0), PathML still canonicalizes >=S."""
    cl = Cladon(device="cpu")
    tpl = np.array(list("ACGT"))[np.random.default_rng(20264).integers(0, 4, size=(12, 24))]
    seqs = []
    for u in range(12):
        row = list("".join(tpl[u]) * 12)
        if u < 4:
            for k in range(u * 4, len(row), 24):
                row[k] = "-"
        for k in range(18, len(row), 24):
            if (u + k) % 3 == 0:
                row[k] = "N"
        seqs.append((f"S{u:02d}", "".join(row)))
    t_on, t_off = cl.infer_tree(seqs, alphabet="dna", use_indel_model=True), cl.infer_tree(seqs, alphabet="dna", use_indel_model=False)
    assert t_on.stats["used_indel"] == 0 and t_on.stats["tree_scaling_path"] == "pathml_g4_spr"
    assert t_on.newick == t_off.newick and t_on.loglik == t_off.loglik


def test_fp_contract_headers_do_not_leak_into_caller_tu(tmp_path):
    """Including cladon_pathml.hpp, cladon_phylo_core.hpp, or cladon_rna_structure.hpp
    must not suppress FMA contraction in caller functions defined afterwards."""
    from pathlib import Path
    import platform, shutil, subprocess
    if platform.machine().lower() not in ("x86_64", "amd64"):
        return
    import cladon
    nat = Path(cladon.__file__).resolve().parent / "_native"
    clang_bin = shutil.which("clang++") or shutil.which("clang++-19")
    compilers = [c for c in ("g++", clang_bin) if c and shutil.which(c)]
    assert compilers
    for comp in compilers:
        for hdr in ("cladon_pathml.hpp", "cladon_phylo_core.hpp", "cladon_rna_structure.hpp"):
            src = tmp_path / f"probe_{Path(comp).name}_{hdr}.cpp"
            asm_p = tmp_path / f"probe_{Path(comp).name}_{hdr}.s"
            src.write_text(
                f'#include "{hdr}"\n'
                'extern "C" float caller_fma(float a, float b, float c) { return a * b + c; }\n',
                encoding="utf-8",
            )
            p = subprocess.run(
                [comp, "-O3", "-std=c++20", "-march=x86-64-v3", "-S", f"-I{nat}", str(src), "-o", str(asm_p)],
                capture_output=True, text=True,
            )
            assert p.returncode == 0, f"{comp} {hdr}: {p.stderr}"
            in_fn = False
            has_fma = False
            for line in asm_p.read_text(encoding="utf-8").splitlines():
                if line.startswith("caller_fma:"):
                    in_fn = True
                elif in_fn and line.startswith("\t.size\tcaller_fma"):
                    break
                elif in_fn and any(k in line for k in ("vfmadd", "vfmsub", "vfnmadd", "vfnmsub")):
                    has_fma = True
            assert has_fma, f"{comp} leaked FP_CONTRACT OFF into caller TU after #include \"{hdr}\""
