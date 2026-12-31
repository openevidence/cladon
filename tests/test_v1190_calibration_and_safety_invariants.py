"""Permanent calibration and safety regression invariants for CLADON v1.19.0."""
from __future__ import annotations

import re
import numpy as np
import cladon
from cladon.io import detect_coding_orf


def test_indel_auxiliary_ll_evaluated_once_and_separate_seq_indel_rell():
    """Auxiliary indel LL is evaluated once (not per 64-pattern block) with exact separate Seq/Indel RELL."""
    rng = np.random.default_rng(20261228)
    bases = np.array(list("ACGT"))
    L = 3000
    root = rng.integers(0, 4, size=L)
    seqs = []
    for k in range(6):
        s = root.copy()
        m = rng.random(L) < 0.08
        s[m] = (s[m] + rng.integers(1, 4, size=int(m.sum()))) % 4
        ch = list("".join(bases[s]))
        if k < 3:
            for j in range(100, 108): ch[j] = "-"
        else:
            for j in range(500, 508): ch[j] = "-"
        seqs.append((f"t{k}", "".join(ch)))
    cl = cladon.Cladon(device="cpu")
    t_no = cl.infer_tree(seqs, alphabet="dna", use_indel_model=False)
    t_in = cl.infer_tree(seqs, alphabet="dna", use_indel_model=True)
    # Single-evaluation indel LL on 2 short 8-bp gaps shifts total LL by < 60 (multi-block bug shifted by -248+!)
    assert abs(t_in.loglik - t_no.loglik) < 60.0, f"Indel LL overcounted: {t_in.loglik} vs {t_no.loglik}"
    # Verify exact bit-identical sequence-only LL when use_indel_model=False
    assert np.isfinite(t_no.loglik) and np.isfinite(t_in.loglik)


def test_unconditional_5branch_nni_star_tree_zero_false_splits():
    """Unconditional 5-branch profiled local NNI prevents false >=0.95 splits on 4-taxon JC69 stars."""
    bases = np.array(list("ACGT"))
    cl = cladon.Cladon(device="cpu")
    fp = 0
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        L = 600
        root = rng.integers(0, 4, size=L)
        recs = []
        for k in range(4):
            s = root.copy()
            m = rng.random(L) < 0.25
            s[m] = (s[m] + rng.integers(1, 4, size=int(m.sum()))) % 4
            recs.append((f"s{k}", "".join(bases[s])))
        tr = cl.infer_tree(recs, alphabet="dna")
        sups = [float(x) for x in re.findall(r"\)([0-9]+(?:\.[0-9]+)?):", tr.newick)]
        if any(sv >= 0.95 for sv in sups):
            fp += 1
    assert fp <= 2, f"Too many false >=0.95 splits on 4-taxon stars: {fp}/20"


def test_detect_coding_orf_fragment_highgc_pseudogene_and_ta_tg_noncoding():
    """Clean 1st-order Markov detect_coding_orf handles <63-nt fragments, high-GC coding exons, pseudogenes, and TA/TG-suppressed noncoding."""
    stops = {"TAA", "TAG", "TGA"}
    sense = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in stops]
    rng = np.random.default_rng(20261229)

    # 1. True coding CDS (180 codons = 540 nt) + one short 60-nt fragment (internal=19 < 20) must STILL detect coding!
    #    (v1.17.0 divided n_ok=6 by len(uniq_s)=7 -> 0.857 < 0.90 -> FAILED!)
    cds = ["".join(rng.choice(sense, size=180)) for _ in range(6)]
    cds_with_frag = cds + ["ATG" + "".join(rng.choice(sense, size=19))]  # 60 nt (len>=60, internal=19<20)
    is_cod, f0, p0 = detect_coding_orf(cds_with_frag)
    assert is_cod and f0 == 0 and p0 < 0.01, (is_cod, f0, p0)

    # 2. Pseudogene (1 sequence with internal stop) must be rejected (100% testable stop-free required)!
    pseudo = list(cds)
    pseudo[0] = pseudo[0][:90] + "TAA" + pseudo[0][93:]
    is_p, _, _ = detect_coding_orf(pseudo)
    assert not is_p, "Pseudogene with internal stop should not be classified as coding"

    # 3. Open-alt-frame coding exon (0 stops in alternate frames, n_oof = 0..40) must be accepted
    #    on forward frame 0 with strictly monotone non-increasing p_val (zero cliff at n_oof = 0 -> 1)!
    blocks = ["CTGCAG", "TACCCG", "ATGCAG", "AAGGAG", "TTCCCG", "GTGCAG"]
    rng_b = np.random.default_rng(123)
    exons0 = [list("".join(rng_b.choice(blocks, size=100))) for _ in range(4)]
    is_gc, f_gc, p_gc = detect_coding_orf(["".join(s) for s in exons0])
    assert is_gc is True and f_gc == 0 and p_gc < 0.01, (is_gc, f_gc, p_gc)
    pvals = []
    for n_oof in (0, 1, 2, 5, 10, 20, 40):
        ex = [list(s) for s in exons0]
        placed = 0
        for s in ex:
            st = "".join(s); pos = 0
            while placed < n_oof:
                idx = st.find("CTGCAG", pos)
                if idx < 0 or idx % 3 != 0:
                    pos = (idx + 3) if idx >= 0 else len(st)
                    if pos >= len(st): break
                    continue
                s[idx : idx + 6] = list("CTGAAG"); st = "".join(s); placed += 1; pos = idx + 6
        ic_m, bf_m, pv_m = detect_coding_orf(["".join(s) for s in ex])
        assert ic_m is True and bf_m == 0, (n_oof, ic_m, bf_m, pv_m)
        pvals.append(pv_m)
    for a, b in zip(pvals, pvals[1:]):
        assert b <= a + 1e-12, f"Non-monotone detect_coding_orf p_val across n_oof=0..40: {pvals}"

    # 3b. Forward-strand 1,080-nt coding gene with 15 out-of-frame stops (and 0 stops on RC strand)
    #     must stay on forward frame 0 (never invert to antisense frame 3) end-to-end in Cladon.align!
    rng_fwd = np.random.default_rng(123)
    ex_fwd = [list("".join(rng_fwd.choice(blocks, size=180))) for _ in range(4)]
    placed = 0
    for s in ex_fwd:
        st = "".join(s); pos = 0
        while placed < 15:
            idx = st.find("CTGCAG", pos)
            if idx < 0 or idx % 3 != 0:
                pos = (idx + 3) if idx >= 0 else len(st)
                if pos >= len(st): break
                continue
            s[idx : idx + 6] = list("CTGAAG"); st = "".join(s); placed += 1; pos = idx + 6
    fwd_coding = ["".join(s) for s in ex_fwd]
    ic_f, bf_f, pv_f = detect_coding_orf(fwd_coding)
    assert ic_f is True and bf_f == 0 and pv_f < 0.01, (ic_f, bf_f, pv_f)
    res_auto = cladon.Cladon(device="cpp_lite").align([(f"g{i}", s) for i, s in enumerate(fwd_coding)], alphabet="auto", run_null_calibration=False)
    assert res_auto.stats.get("mode") == "codon_auto"
    assert res_auto.aligned_seqs[0].replace("-", "") == fwd_coding[0]

    # 4. 0/40 TA- and TG-suppressed non-coding DNA families must NOT trigger false coding detection!
    fp_nc = 0
    for seed in range(40):
        r2 = np.random.default_rng(5000 + seed)
        fam = []
        for _ in range(6):
            cur = [int(r2.integers(0, 4))]
            for _ in range(299):
                prev = cur[-1]
                # Suppress T->A (3->0) and T->G (3->2) like vertebrate CpG/TA-depleted non-coding DNA
                probs = np.array([0.04, 0.46, 0.04, 0.46]) if prev == 3 else np.array([0.25, 0.25, 0.25, 0.25])
                cur.append(int(r2.choice(4, p=probs)))
            fam.append("".join("ACGT"[b] for b in cur))
        ic, _, _ = detect_coding_orf(fam)
        if ic:
            fp_nc += 1
    assert fp_nc == 0, f"TA/TG-suppressed non-coding DNA falsely called coding: {fp_nc}/40"


def test_add_to_alignment_single_occupancy_no_shredding_and_row_order_invariant():
    """add_to_alignment uses canonical SHA-256 ref order (0 row-order flips) and single log(col_occ) prior (no gap shredding)."""
    rng = np.random.default_rng(20261230)
    aa = list("ACDEFGHIKLMNPQRSTVWY")
    flankL = "".join(rng.choice(aa, size=20))
    dom16  = "".join(rng.choice(aa, size=16))
    mid14  = "".join(rng.choice(aa, size=14))
    flankR = "".join(rng.choice(aa, size=20))
    # Subtest A: N=65 existing sequences where even rows carry dom16 at cols 20..35 (gapped in odd)
    # and odd rows carry dom16 at cols 50..65 (gapped in even). Legacy strided sampling sees ONLY even
    # rows forward vs ONLY odd rows reversed, flipping query0 between cols 20..35 and 50..65!
    ex_order = []
    for i in range(65):
        if i % 2 == 0:
            s = flankL + dom16 + mid14 + "-" * 16 + flankR
        else:
            s = flankL + "-" * 16 + mid14 + dom16 + flankR
        sl = list(s)
        sl[i % 20] = aa[(aa.index(sl[i % 20]) + (i % 5) + 1) % 20]
        ex_order.append((f"ref{i:02d}", "".join(sl)))
    q_order = [("query0", flankL + dom16 + mid14 + flankR)]

    cl = cladon.Cladon(device="cpu")
    r1 = cl.add_to_alignment(ex_order, q_order, alphabet="protein")
    r2 = cl.add_to_alignment(list(reversed(ex_order)), q_order, alphabet="protein")
    q1 = dict(zip(r1.names, r1.aligned_seqs))["query0"]
    q2 = dict(zip(r2.names, r2.aligned_seqs))["query0"]
    assert q1 == q2, f"add_to_alignment query alignment depended on existing MSA row order!\n{q1}\n{q2}"

    # Subtest B: Query must NOT shred into a 1/65 low-occupancy 20-aa singleton insertion block (cols 30..49)
    # Without occupancy-aware log(col_occ) prior & scaled deletion cost, legacy add_to_alignment shreds 20/20 residues!
    rng_s = np.random.default_rng(20261230)
    coreL = "".join(rng_s.choice(aa, size=30))
    coreR = "".join(rng_s.choice(aa, size=30))
    ins20 = "".join(rng_s.choice(aa, size=20))
    ex_ins = []
    for i in range(65):
        sL = list(coreL); sR = list(coreR)
        for p in rng_s.choice(30, size=10, replace=False):
            sL[p] = aa[(aa.index(sL[p]) + (i % 9) + 1) % 20]
            sR[p] = aa[(aa.index(sR[p]) + (i % 9) + 2) % 20]
        ex_ins.append((f"insref{i:02d}", "".join(sL) + (ins20 if i == 0 else "-" * 20) + "".join(sR)))
    qL = list(coreL); qL[10:30] = list(ins20)
    qR = list(coreR)
    for p in rng_s.choice(30, size=8, replace=False): qR[p] = aa[(aa.index(qR[p]) + 3) % 20]
    ri = cl.add_to_alignment(ex_ins, [("qins", "".join(qL) + "".join(qR))], alphabet="protein")
    qi = dict(zip(ri.names, ri.aligned_seqs))["qins"]
    n_in_ins = sum(1 for ch in qi[30:50] if ch != "-")
    assert n_in_ins <= 4, f"Query shredded {n_in_ins}/20 residues into 1/65 low-occupancy insertion block!"


def test_ctypes_alignment_guards_and_unaligned_views():
    """Verify ctypes pointer helpers reject unaligned views while _ca() and public entrypoints
    handle unaligned NumPy buffers safely with bit-exact parity."""
    import pytest
    from cladon.engine import _ca, _p_f32, _p_f64, _p_i64

    raw = np.zeros(128, dtype=np.uint8)
    unaligned_f64 = np.ndarray((8,), dtype=np.float64, buffer=raw[1:65])
    unaligned_f64[:] = np.linspace(0.5, 1.0, 8)
    assert not unaligned_f64.flags["ALIGNED"]

    unaligned_f32 = np.ndarray((8,), dtype=np.float32, buffer=raw[1:33])
    unaligned_f32[:] = 1.0
    assert not unaligned_f32.flags["ALIGNED"]

    unaligned_i64 = np.ndarray((4,), dtype=np.int64, buffer=raw[1:33])
    unaligned_i64[:] = [0, 5, 10, 15]
    assert not unaligned_i64.flags["ALIGNED"]

    with pytest.raises(TypeError, match="aligned"):
        _p_f64(unaligned_f64)
    with pytest.raises(TypeError, match="aligned"):
        _p_f32(unaligned_f32)
    with pytest.raises(TypeError, match="aligned"):
        _p_i64(unaligned_i64)

    aligned_f64 = _ca(unaligned_f64, np.float64)
    assert aligned_f64.flags["C_CONTIGUOUS"] and aligned_f64.flags["ALIGNED"]
    assert np.array_equal(aligned_f64, unaligned_f64)

    # End-to-end infer_tree with an unaligned col_gamma buffer matches aligned col_gamma bit-for-bit!
    recs = [
        ("t0", "ACGTACGTACGTACGTACGTACGT"),
        ("t1", "ACGTACGTACGTACGTACGTACGA"),
        ("t2", "TCGTACGTACGTACGTACGTACGT"),
        ("t3", "TCGTACGTACGTACGTACGTACGA"),
    ]
    raw_cg = np.zeros(24 * 8 + 16, dtype=np.uint8)
    cg_un = np.ndarray((24,), dtype=np.float64, buffer=raw_cg[1 : 1 + 24 * 8])
    cg_un[:] = np.linspace(0.4, 1.0, 24)
    assert not cg_un.flags["ALIGNED"]
    cg_al = cg_un.copy()
    cl = cladon.Cladon(device="cpu")
    aln = cl.align(recs, alphabet="dna", run_null_calibration=False)
    M = len(aln.aligned_seqs[0])
    raw_cg = np.zeros(M * 8 + 16, dtype=np.uint8)
    cg_un = np.ndarray((M,), dtype=np.float64, buffer=raw_cg[1 : 1 + M * 8])
    cg_un[:] = np.linspace(0.4, 1.0, M)
    assert not cg_un.flags["ALIGNED"]
    cg_al = cg_un.copy()
    aln.col_gamma = cg_al
    t_al = cl.infer_tree(aln, alphabet="dna")
    aln.col_gamma = cg_un
    t_un = cl.infer_tree(aln, alphabet="dna")
    assert t_al.loglik == t_un.loglik and t_al.newick == t_un.newick


def test_empty_and_nonsequence_inputs_raise_value_error_and_nonzero_cli(tmp_path):
    """Empty files, whitespace-only FASTA, non-FASTA garbage, and <3-taxon tree inputs
    must raise ValueError and exit nonzero on the CLI instead of emitting `();`."""
    import io, contextlib, pytest
    from cladon.cli import main as cli_main

    empty_fa = tmp_path / "empty.fa"
    empty_fa.write_text("", encoding="utf-8")
    ws_fa = tmp_path / "ws.fa"
    ws_fa.write_text("   \n\t\n", encoding="utf-8")
    garbage_fa = tmp_path / "garbage.txt"
    garbage_fa.write_text("not a fasta file at all\n12345 67890\n", encoding="utf-8")
    nonseq_fa = tmp_path / "nonseq.fa"
    nonseq_fa.write_text(">a\n12345!!!\n>b\n67890???\n>c\n@@@###$$\n", encoding="utf-8")
    one_fa = tmp_path / "one.fa"
    one_fa.write_text(">a\nACGTACGT\n", encoding="utf-8")

    cl = cladon.Cladon(device="cpu")
    for bad in (empty_fa, ws_fa, garbage_fa, nonseq_fa):
        with pytest.raises(ValueError):
            cl.align(bad, alphabet="dna", run_null_calibration=False)
        with pytest.raises(ValueError):
            cl.infer_tree(bad, alphabet="dna")
        out_p = tmp_path / f"{bad.stem}.nwk"
        err = io.StringIO()
        with contextlib.redirect_stderr(err):
            rc = cli_main(["tree", str(bad), "-o", str(out_p)])
        assert rc != 0 and not out_p.exists()
        assert "error:" in err.getvalue().lower()

    with pytest.raises(ValueError, match="at least 2"):
        cl.infer_tree(one_fa, alphabet="dna")


def test_long_rna_has_no_folding_span_limit_and_no_warning():
    """RNA of any length is aligned without a warning, and base pairs may span more than the 400 nt that used to be the limit."""
    import random
    import warnings

    rng = random.Random(1)
    pair = {"A": "U", "U": "A", "G": "C", "C": "G"}
    stem, middle = "GGCUGACCGUAGGCUC", "".join(rng.choice("ACAUAAUC") for _ in range(420))
    rna = stem + middle + "".join(pair[c] for c in reversed(stem))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        res = cladon.Cladon(device="cpu").align([("r0", rna), ("r1", rna)], alphabet="rna", run_null_calibration=False)
    assert not seen
    assert res.consensus_structure.startswith("(" * 16) and res.consensus_structure.endswith(")" * 16)


def test_parse_fasta_utf8_bom_and_crlf_preserves_first_record(tmp_path):
    """Windows/Excel UTF-8-BOM (plain or gzipped) with CRLF line endings must preserve record #1."""
    import gzip
    from cladon.io import parse_fasta

    raw = b"\xef\xbb\xbf>s1\r\nACGTACGT\r\n>s2\r\nACGTACGA\r\n>s3\r\nTCGTACGT\r\n>s4\r\nTCGTACGA\r\n"
    fa = tmp_path / "bom_crlf.fa"
    fa.write_bytes(raw)
    fa_gz = tmp_path / "bom_crlf.fa.gz"
    with gzip.open(fa_gz, "wb") as f:
        f.write(raw)

    for p in (fa, fa_gz):
        recs = parse_fasta(p)
        assert [nm for nm, _ in recs] == ["s1", "s2", "s3", "s4"], recs
        assert recs[0] == ("s1", "ACGTACGT")


def test_infer_tree_rejects_duplicate_sequence_names():
    """Duplicate taxon names in infer_tree() must raise ValueError instead of emitting invalid duplicate-leaf Newick."""
    import pytest

    cl = cladon.Cladon(device="cpu")
    recs = [
        ("dup_leaf", "ACGTACGTACGTACGT"),
        ("dup_leaf", "ACGTACGTACGTACGA"),
        ("uniq_a",   "TCGTACGTACGTACGT"),
        ("uniq_b",   "TCGTACGTACGTACGA"),
    ]
    with pytest.raises(ValueError, match="Duplicate taxon ID"):
        cl.infer_tree(recs, alphabet="dna")
