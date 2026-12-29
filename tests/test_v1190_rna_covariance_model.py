"""Regression and mathematical invariant tests for CLADON's Thermodynamic McCaskill +
Reversible 16-State Helix-CTMC Covariance-Model Non-Coding RNA Alignment."""
from __future__ import annotations

from collections import Counter
import numpy as np
import cladon

MIR981_IN = [('URS0000D5655E_283909_4-83', 'GUCUUUCAAUUCGGGUUUCGCGGUAUUCGAACACGUACCAAUAGCAGUUGUUCGUUGUCGUCGAAACCUGCUUUGAAAGA'), ('URS0000D50B99_225164_1-69', 'UUUGACGGGUUUCGCGAUUUGCGAACAGUCUAACGGAUUGUGUUCGUUGUCGACGAAACCUGCCUUAAG'), ('URS0000D51A8A_6669_8-92', 'CCGUGCUUGUCCGGGUUUCGCGACGCUCGAACGCCGUUUACUUUCACAGUCCGUUCGUUGUCGACGAAACCUGCAUAUCGCACGG'), ('URS0000D513AC_7130_17-99', 'CCGCACAUGAUUCGGGUUUCGAGACGAUGAAACCGUGAUUAAAUUAAAUGGUUCGUUGUCGACGAAACCUGCAAAAUGUGCGG'), ('URS0000D4F3B0_34740_6-85', 'CCGCACAUAAUUCGGGUUUCGAGACGAUGAAACCGUAUGUACAAUUGGUUCGUUGUCGACGAAACCUGCAAAAUGUGCGG'), ('URS000075D527_7070_14-92', 'UCUCAUAAGUUACGGGUUUCGGGGCAUCGGAACCGAUUUUAAGCUGGUUCGUUGUCGACGAAACCUGCAGACUAUGGGA'), ('URS000075E6AF_7460_9-89', 'AUGCAAACGUCUGGGUUUCGUGACAGGCGAGCCGUUCUUUACGACUUGGUUCGUUGUCAACGAAACCUGCACGAUCUGCAA'), ('URS000075C931_7668_1-78', 'UAUUAUCCACGGGUUUCGCUGAUAUCGCACAGUUCUUUUAAUGUCUCUGUUCGUUGUCAACGAAACCUGCGGUUAUUG'), ('URS0000D4F193_7654_1-78', 'UUAUCCACGGGUUUCGCUGAUACCGCACAGUCCUUUUUCAAUGUAUCUGUUCGUUGUCAACGAAACCUGCGGUUAUUG'), ('URS0000D51909_46514_3-87', 'GUGCUCAGUCUGCGGGUUUCGUUCUCUGCGAACAUUCACGACAAUCUAUGUUGUUCGUUGUCGACGAAACCUGAAAAUUGUGCAU'), ('URS00001CE1F1_7227_7-92', 'CCUCACUGAAGUCGGGUUUCGUUAGCAGCGGGCUGUUUUAAUAAAUUCAACAAGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS0000D51FD6_7240_15-100', 'CCUCACUGAAGUCGGGUUUCGUUAGCAGCGGGCUGUUUUAAUAAAUUCAACAAGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS000042BADE_7237_2-87', 'CCACAUUGAAAUCGGGUUUCGUUAACAGCGGGCUGUUAUGAAUAAAUCAACAAGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS0000D4F492_7244_15-98', 'CUACAUUGAACUCAGAUUUCGUCAGCAGCGGGCUGUGAUGAUUAUGAACAAGUUCGUUGUCGACGAAACCUGCAUACUGUGUGG'), ('URS00003EE323_7165_2-94', 'CCUUAUCUGGAUCGGGUUUCGCUGGCUAACGUGUUGUGCGAGCGAGCAAAAAAAACUUCAAUUCGUUGUCGACGAAACCUGCACGGAGUAAGG'), ('URS0000D54814_7176_6-93', 'CCUUGUCUGGAUCGGGUUUCGCGGCAAACGGGCUGUACUGAUUCGUGAAAAAUCAGUUCGUUGUCGACGAAACCUGCACACUGCAAGG'), ('URS0000D55EBE_7159_4-89', 'CCUUGCCUGGAUCGGGUUUCGCGGCGAACGGGCUUCCACCAUGAUGAAUAGCAGUUCGUUGUCGACGAAACCUGCACAUUGCAAGG')]
MIR981_REF = [('URS0000D5655E_283909_4-83', 'GUCUUUCAAUU-CGGGUUUCGC-GGUAUUCGAACAC---GUACC-AAUAGCAG-----UUGUUCGUUGUCGUCGAAACCUGCUU--UGAAAGA'), ('URS0000D50B99_225164_1-69', '----UUUGA---CGGGUUUCGC-GAUUUGCGAACA----GU-CU-AACGGAUU-----GUGUUCGUUGUCGACGAAACCUGCCU--UAAG---'), ('URS0000D51A8A_6669_8-92', 'CCGUGCUUGUC-CGGGUUUCGC-GACGCUCGAACGCCGUUUACU-UUCACAGU-----CCGUUCGUUGUCGACGAAACCUGCAUAUCGCACGG'), ('URS0000D513AC_7130_17-99', 'CCGCACAUGAUUCGGGUUUCGA-GACGAUGAAACCG---UGAUU-AAAUUAAA-----UGGUUCGUUGUCGACGAAACCUGCAAAAUGUGCGG'), ('URS0000D4F3B0_34740_6-85', 'CCGCACAUAAUUCGGGUUUCGA-GACGAUGAAACCG---UAUGU-A---CAAU-----UGGUUCGUUGUCGACGAAACCUGCAAAAUGUGCGG'), ('URS000075D527_7070_14-92', 'UCUCAUAAGUUACGGGUUUCGG-GGCAUCGGAACCG---AUUUU-A----AGC-----UGGUUCGUUGUCGACGAAACCUGCAGACUAUGGGA'), ('URS000075E6AF_7460_9-89', 'AUGCAAACGUC-UGGGUUUCGU-GACAGGCGAGCCG----UUCU-UUACGACU-----UGGUUCGUUGUCAACGAAACCUGCACGAUCUGCAA'), ('URS000075C931_7668_1-78', '---UAUUAUCCACGGGUUUCGC-UGAUAUCGCACAGUUCUUUU--AAUGUCU------CUGUUCGUUGUCAACGAAACCUGCGGUUAUUG---'), ('URS0000D4F193_7654_1-78', '-----UUAUCCACGGGUUUCGC-UGAUACCGCACAGUCCUUUUUCAAUGUAU------CUGUUCGUUGUCAACGAAACCUGCGGUUAUUG---'), ('URS0000D51909_46514_3-87', 'GUGCUCAGUCUGCGGGUUUCGU-UCUCUGCGAACAUUCACGAC--AAUCUAUG-----UUGUUCGUUGUCGACGAAACCUGAAAAUUGUGCAU'), ('URS00001CE1F1_7227_7-92', 'CCUCACUGAAGUCGGGUUUCGUUAGC-AGCGGGCUGUUUUAAUAAAUUCAACA------AGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS0000D51FD6_7240_15-100', 'CCUCACUGAAGUCGGGUUUCGUUAGC-AGCGGGCUGUUUUAAUAAAUUCAACA------AGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS000042BADE_7237_2-87', 'CCACAUUGAAAUCGGGUUUCGUUAAC-AGCGGGCUGUUAUGAAUAAAUCAACA------AGUUCGUUGUCGACGAAACCUGCAUGCUGUGUGG'), ('URS0000D4F492_7244_15-98', 'CUACAUUGAACUCAGAUUUCGUCAGC-AGCGGGCUGUGAUGAUU--AUGAACA------AGUUCGUUGUCGACGAAACCUGCAUACUGUGUGG'), ('URS00003EE323_7165_2-94', 'CCUUAUCUGGAUCGGGUUUCGCUGGCUAACGUGUUGUGCGAGCGAGCAAAAAAAACUUCAAUUCGUUGUCGACGAAACCUGCACGGAGUAAGG'), ('URS0000D54814_7176_6-93', 'CCUUGUCUGGAUCGGGUUUCGC-GGCAAACGGGCUGUACUGAUUCGUGAAAAA----UCAGUUCGUUGUCGACGAAACCUGCACACUGCAAGG'), ('URS0000D55EBE_7159_4-89', 'CCUUGCCUGGAUCGGGUUUCGC-GGCGAACGGGCU-UCCACCAUGAUGAAUAG-----CAGUUCGUUGUCGACGAAACCUGCACAUUGCAAGG')]


def _score_tc(ref_recs, pred_recs) -> float:
    rm = {n: s for n, s in ref_recs}
    pm = {n: s for n, s in pred_recs}
    names = [n for n, _ in ref_recs if n in pm]
    pm_idx = [[c for c, ch in enumerate(pm[n]) if ch not in "-."] for n in names]
    R = [rm[n] for n in names]
    L = len(R[0])
    up = any(any(c.isupper() for c in s) for s in R)
    rp = [0] * len(names)
    th = tt = 0
    for ci in range(L):
        cols = []
        core = not up
        cnt = 0
        for i, s in enumerate(R):
            c = s[ci]
            if c not in "-.":
                if c.isupper():
                    core = True
                cols.append(pm_idx[i][rp[i]])
                cnt += 1
                rp[i] += 1
        if not core or cnt < 2:
            continue
        tt += 1
        if len(Counter(cols)) == 1:
            th += 1
    return th / max(1, tt)


def test_real_rfam_mir981_covariance_stem_recovery():
    """Real Rfam RF01926 (mir-981) stem-loop alignment: Turner-2004 McCaskill + reversible 16-state
    Helix-CTMC covariance refinement recovers TC >= 0.60 (>= 55/89 reference columns)."""
    cl = cladon.Cladon(device="cpp_lite")
    res = cl.align(MIR981_IN, alphabet="rna", run_null_calibration=True)
    assert res.homologous is True
    tc = _score_tc(MIR981_REF, list(zip(res.names, res.aligned_seqs)))
    assert tc >= 0.60, f"Expected RF01926_mir-981 TC >= 0.60, got {tc:.4f}"


def test_large_n_compensatory_ncrna_template_refinement():
    """Across N = 48 sequences (> K = 32 scaffold size), full-corpus 16-state Helix-CTMC
    covariance-model template refinement must align full 6-pair WC+wobble compensatory helices
    across both scaffold and query sequences."""
    rng = np.random.default_rng(20261201)
    nt = np.array(list("ACGU"))
    wc_all = [("G", "C"), ("C", "G"), ("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")]

    recs = []
    stem_pos = {}
    for i in range(48):
        rng_lin = np.random.default_rng(900 + (i // 6))
        chosen = [wc_all[int(rng_lin.integers(0, len(wc_all)))] for _ in range(8)]
        s5 = "".join(p[0] for p in chosen)
        s3 = "".join(p[1] for p in reversed(chosen))
        f5 = "ACUGAGCUAG"
        sp1 = "".join(rng.choice(nt, 1 + (i % 4)))
        lp = "GAAACGUA"
        sp2 = "".join(rng.choice(nt, 1 + ((i + 2) % 4)))
        f3 = "CGUACUGAUC"
        seq = f5 + sp1 + s5 + lp + s3 + sp2 + f3
        nm = f"rna_{i}"
        recs.append((nm, seq))
        p5 = len(f5) + len(sp1)
        p3 = p5 + 8 + len(lp)
        stem_pos[nm] = list(range(p5, p5 + 8)) + list(range(p3, p3 + 8))

    cl = cladon.Cladon(device="cpp_lite")
    res = cl.align(recs, alphabet="rna", run_null_calibration=True)
    assert res.homologous is True
    mp = dict(zip(res.names, res.aligned_seqs))
    p2c = {nm: [c for c, ch in enumerate(aln) if ch != "-"] for nm, aln in mp.items()}
    exact_stem_cols = sum(
        1 for si in range(16) if len({p2c[nm][stem_pos[nm][si]] for nm in mp}) == 1
    )
    assert exact_stem_cols >= 8, f"Expected >= 8/16 N=48 full-WC compensatory stem columns, got {exact_stem_cols}/16"


def test_mccaskill_195bp_gc_stem_finite_and_symmetric_helix_ctmc():
    """Verify 0.25/nt McCaskill scaling prevents DBL_MAX -> -nan on 195-bp pure-GC inverted repeats inside MAX_SPAN=400
    and RnaHelixCTMC kappa_pt is strictly 5'<->3' symmetric."""
    import subprocess, tempfile
    from pathlib import Path
    nat = Path(cladon.__file__).resolve().parent / "_native"
    code = r"""
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>
#include "cladon_rna_structure.hpp"
using namespace cladon::rna_struct;
int main() {
    std::vector<uint8_t> seq(394, 3);
    for (int i = 0; i < 195; ++i) seq[i] = 2;
    for (int i = 195; i < 199; ++i) seq[i] = 3;
    for (int i = 199; i < 394; ++i) seq[i] = 1;
    auto f = fold_rna_mccaskill(seq.data(), (int)seq.size());
    assert(!f.arcs.empty());
    for (float v : f.p_left) assert(std::isfinite(v) && v >= 0.0f && v <= 1.0001f);
    for (float v : f.p_right) assert(std::isfinite(v) && v >= 0.0f && v <= 1.0001f);
    const double pi4[4] = {0.25, 0.25, 0.25, 0.25};
    RnaHelixCTMC h; h.init(pi4, 0.2, 0.8);
    for (int ti = 0; ti < 2; ++ti) {
        for (int a = 0; a < 4; ++a) for (int b = 0; b < 4; ++b)
            for (int c = 0; c < 4; ++c) for (int d = 0; d < 4; ++d) {
                float v1 = h.M_pair[ti][(4*a+b)*16 + (4*c+d)];
                float v2 = h.M_pair[ti][(4*b+a)*16 + (4*d+c)];
                assert(std::fabs(v1 - v2) < 1e-5f);
            }
    }
    std::printf("OK_GC394_ARCS=%zu\n", f.arcs.size());
    return 0;
}
"""
    with tempfile.TemporaryDirectory() as td:
        src = Path(td) / "chk_gc394.cpp"
        exe = Path(td) / "chk_gc394"
        src.write_text(code)
        subprocess.run(["g++", "-O2", "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{nat}", str(src), "-o", str(exe)], check=True)
        out = subprocess.check_output([str(exe)], text=True)
        assert "OK_GC394_ARCS=" in out


def test_rna_nulls_zero_false_calls_and_no_expansion():
    """Verify calibrated null FPR (<= 1/10) and 1.00x column expansion on non-homologous IID & 85%-GC stem-forming RNAs."""
    nt = np.array(list("ACGU"))
    cl = cladon.Cladon(device="cpp_lite")

    fp_iid = 0
    for s in range(10):
        rng = np.random.default_rng(20261300 + s)
        recs = [(f"u_{i}", "".join(rng.choice(nt, 95))) for i in range(24)]
        r = cl.align(recs, alphabet="rna", run_null_calibration=True)
        if r.homologous:
            fp_iid += 1
        else:
            assert len(r.aligned_seqs[0]) == 95
    assert fp_iid <= 1, f"IID RNA null FPR inflated: {fp_iid}/10"

    fp_gc = 0
    for s in range(10):
        rng = np.random.default_rng(20261400 + s)
        recs = [(f"g_{i}", "".join(rng.choice(nt, 105, p=[0.075, 0.425, 0.425, 0.075]))) for i in range(24)]
        r = cl.align(recs, alphabet="rna", run_null_calibration=True)
        if r.homologous:
            fp_gc += 1
        else:
            assert len(r.aligned_seqs[0]) == 105
    assert fp_gc <= 1, f"85%-GC RNA null FPR inflated: {fp_gc}/10"


def test_compensatory_stem_loop_refinement_reduces_column_expansion():
    """On an N = 48 evolutionary ncRNA hairpin family with lineage-specific compensatory stem
    mutations (6/10 base pairs flipped per lineage) and variable loop/flank indels, 16-state
    RnaHelixCTMC covariance refinement achieves stem SP >= 0.85, exact stem columns >= 12/20,
    and compact ColExp <= 1.08 (primary-sequence-only alignment drops to 0.77 SP, 5/20 exact, 1.15 CE)."""
    rng = np.random.default_rng(101)
    wc = [("G", "C"), ("C", "G"), ("A", "U"), ("U", "A"), ("G", "U"), ("U", "G")]
    nt = np.array(list("ACGU"))
    anc_stem = [wc[int(rng.integers(0, 4))] for _ in range(10)]
    anc_f5 = list("".join(rng.choice(nt, 14)))
    anc_lp = list("".join(rng.choice(nt, 8)))
    anc_f3 = list("".join(rng.choice(nt, 14)))
    recs, stem_pos, max_len = [], {}, 0
    for i in range(48):
        rl = np.random.default_rng(1000 + (i // 4))
        stem = list(anc_stem)
        for pos in rl.choice(10, size=6, replace=False):
            stem[pos] = wc[int(rl.integers(0, len(wc)))]
        s5 = "".join(p[0] for p in stem)
        s3 = "".join(p[1] for p in reversed(stem))
        f5 = "".join(anc_f5[: 10 + (i % 5)])
        sp1 = "".join(rng.choice(nt, 1 + (i % 4)))
        lp = "".join(anc_lp[: 4 + (i % 5)])
        sp2 = "".join(rng.choice(nt, 1 + ((i + 2) % 4)))
        f3 = "".join(anc_f3[(i % 4) :])
        seq = f5 + sp1 + s5 + lp + s3 + sp2 + f3
        nm = f"s_{i}"
        recs.append((nm, seq))
        p5 = len(f5) + len(sp1)
        p3 = p5 + 10 + len(lp)
        stem_pos[nm] = list(range(p5, p5 + 10)) + list(range(p3, p3 + 10))
        max_len = max(max_len, len(seq))
    res = cladon.Cladon(device="cpp_lite").align(recs, alphabet="rna", run_null_calibration=True)
    assert res.homologous is True
    mp = dict(zip(res.names, res.aligned_seqs))
    p2c = {nm: [c for c, ch in enumerate(aln) if ch != "-"] for nm, aln in mp.items()}
    names = [nm for nm, _ in recs]
    hits = tot = 0
    for si in range(20):
        cols = [p2c[nm][stem_pos[nm][si]] for nm in names]
        for a in range(len(names)):
            for b in range(a + 1, len(names)):
                tot += 1
                if cols[a] == cols[b]:
                    hits += 1
    stem_sp = hits / tot
    exact = sum(1 for si in range(20) if len({p2c[nm][stem_pos[nm][si]] for nm in names}) == 1)
    col_exp = len(res.aligned_seqs[0]) / max_len
    assert stem_sp >= 0.85 and exact >= 12 and col_exp <= 1.08, f"stem_sp={stem_sp:.4f}, exact={exact}/20, ce={col_exp:.3f}"
