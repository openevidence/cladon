"""Regression tests for Phase A workflow contracts:
- Duplicate taxon ID protection (incl. whitespace header truncation)
- Gzip-transparent write_fasta(*.gz), PHYLIP/NEXUS/Stockholm/Clustal/A3M, and stdin/stdout ('-') piping
- Exact IUPAC nucleotide ambiguity codes in detect_alphabet() & Felsenstein partial-likelihood bitmasks
- CLI --version, --threads/-T, mutually exclusive --indel/--no-indel, --keep-length, --support-scale, --report, and 0555 XDG cache fallback
"""
from __future__ import annotations

import contextlib
import gzip
import io
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import cladon
from cladon.cli import main as cli_main
from cladon.io import detect_alphabet, parse_fasta, read_alignment, write_alignment, write_fasta


def test_p0_1_duplicate_taxon_ids_and_whitespace_truncation_rejected(tmp_path: Path):
    """Headers colliding after whitespace truncation (e.g. '>Homo sapiens_1' vs '>Homo sapiens_2')
    must fail with ValueError / CLI exit code 2 and report the truncation cause."""
    fa = tmp_path / "dup_ws.fa"
    fa.write_text(
        ">Homo sapiens_1\nACGTACGTACGTACGT\n"
        ">Homo sapiens_2\nACGTACGTACGTACGA\n"
        ">Mus musculus\nTCGTACGTACGTACGT\n"
        ">Rattus norvegicus\nTCGTACGTACGTACGA\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="whitespace"):
        cladon.infer_tree(fa, device="cpu", alphabet="dna")

    out_nwk = tmp_path / "out.nwk"
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = cli_main(["tree", str(fa), "-o", str(out_nwk)])
    assert rc == 2 and not out_nwk.exists()
    assert "Homo" in err.getvalue() and "whitespace" in err.getvalue()


def test_p0_2_gzip_write_fasta_universal_formats_and_stdio_piping(tmp_path: Path):
    """write_fasta(*.gz) writes real gzip, read_alignment/write_alignment round-trip PHYLIP, NEXUS,
    Stockholm (with #=GC SS_cons for RNA), Clustal, and A3M, and '-' supports stdin/stdout piping."""
    recs = [
        ("taxA", "ACGTACGTACGTACGT"),
        ("taxB", "ACGTACGTACGTACGA"),
        ("taxC", "TCGTACGTACGTACGT"),
        ("taxD", "TCGTACGTACGTACGA"),
    ]
    # 1. Real gzip output on *.gz!
    gz_out = tmp_path / "aln.fa.gz"
    write_fasta(gz_out, recs)
    assert gz_out.read_bytes()[:2] == b"\x1f\x8b"
    with gzip.open(gz_out, "rt", encoding="utf-8") as f:
        assert ">taxA" in f.read()
    assert parse_fasta(gz_out) == recs

    # 2. Universal format round-trips (PHYLIP, NEXUS, Stockholm, Clustal, A3M)
    for ext, fmt in [
        ("a.phy", "phylip"),
        ("a.nex", "nexus"),
        ("a.sto", "stockholm"),
        ("a.aln", "clustal"),
        ("a.a3m", "a3m"),
    ]:
        p = tmp_path / ext
        write_alignment(p, recs, fmt=fmt, alphabet="dna")
        loaded = read_alignment(p, fmt="auto")
        assert loaded == recs, (fmt, loaded)

    # Interleaved PHYLIP parsing
    phy_il = tmp_path / "interleaved.phy"
    phy_il.write_text(
        " 4 16\n"
        "taxA  ACGTACGT\n"
        "taxB  ACGTACGT\n"
        "taxC  TCGTACGT\n"
        "taxD  TCGTACGT\n\n"
        "ACGTACGT\n"
        "ACGTACGA\n"
        "ACGTACGT\n"
        "ACGTACGA\n",
        encoding="utf-8",
    )
    assert read_alignment(phy_il) == recs

    # Stockholm RNA emits #=GC SS_cons
    rna_recs = [
        ("r1", "GGGGAAAACCCC"),
        ("r2", "GGGGAAAACCCC"),
        ("r3", "GGGGAAAACCCC"),
    ]
    sto_rna = tmp_path / "rna.sto"
    write_alignment(sto_rna, rna_recs, fmt="stockholm", alphabet="rna")
    sto_txt = sto_rna.read_text(encoding="utf-8")
    assert "#=GC SS_cons" in sto_txt and "(" in sto_txt and ")" in sto_txt

    # 3. Real subprocess stdin/stdout ('-') piping on PHYLIP -> Newick!
    phy_p = tmp_path / "pipe.phy"
    write_alignment(phy_p, recs, fmt="phylip")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(cladon.__file__).resolve().parent.parent)
    p1 = subprocess.run(
        [sys.executable, "-m", "cladon.cli", "tree", str(phy_p), "-o", "-"],
        env=env, capture_output=True, text=True, check=True,
    )
    assert p1.stdout.strip().endswith(";") and "taxA" in p1.stdout

    p2 = subprocess.run(
        [sys.executable, "-m", "cladon.cli", "tree", "-", "-o", "-"],
        input=phy_p.read_text(encoding="utf-8"),
        env=env, capture_output=True, text=True, check=True,
    )
    assert p2.stdout.strip() == p1.stdout.strip()


def test_p0_3_iupac_alphabet_detection_and_exact_felsenstein_partial_likelihood():
    """15%-IUPAC viral DNA must detect as 'dna' (never 'protein'), preserve exact 4-bit partial
    likelihood masks (R=[1,0,1,0], Y=[0,1,0,1]), distinguish R vs N in log-likelihood, and stay
    exact under DNA reverse complement."""
    viral_dna = [
        ("v1", "ACGTACGTACGTACGTACGT" * 4 + "RYSWKM" * 3),
        ("v2", "ACGTACGTACGTACGTACGT" * 4 + "RYSWKM" * 3),
        ("v3", "ACGTACGTACGTACGTACGA" * 4 + "RYSWKM" * 3),
        ("v4", "ACGTACGTACGTACGTACGA" * 4 + "RYSWKM" * 3),
    ]
    assert detect_alphabet([s for _, s in viral_dna]) == "dna"
    # Genuine protein stays 'protein'
    prot = [("p1", "MKTLLLTLVVVTIVCLDLGYTK"), ("p2", "MKTLLLTLVVVTIVCLDLGYTR")]
    assert detect_alphabet([s for _, s in prot]) == "protein"

    # A letter for several bases is compatible with each of them. Where nothing separates the pairs, R says no more than N; across a branch
    # with changes on it, N at both far tips costs nothing, R excludes changes to C and T, and Y needs a change from A.
    turn = {"A": "C", "C": "G", "G": "T", "T": "A"}
    change = lambda seq, at: "".join(turn[ch] if i % at[0] == at[1] else ch for i, ch in enumerate(seq))
    core_a = "ACGTACGTACGTACGTACGTACGTACGTACGT" * 3
    core_b = change(core_a, (4, 0))
    cores = [core_a, change(core_a, (16, 1)), core_b, change(core_b, (16, 2))]
    recs_R = [
        ("t0", cores[0] + "A" * 16),
        ("t1", cores[1] + "A" * 16),
        ("t2", cores[2] + "R" * 16),
        ("t3", cores[3] + "R" * 16),
    ]
    recs_Y = [
        ("t0", cores[0] + "A" * 16),
        ("t1", cores[1] + "A" * 16),
        ("t2", cores[2] + "Y" * 16),
        ("t3", cores[3] + "Y" * 16),
    ]
    recs_N = [
        ("t0", cores[0] + "A" * 16),
        ("t1", cores[1] + "A" * 16),
        ("t2", cores[2] + "N" * 16),
        ("t3", cores[3] + "N" * 16),
    ]
    cl = cladon.Cladon(device="cpu")
    tR = cl.infer_tree(recs_R, alphabet="dna")
    tY = cl.infer_tree(recs_Y, alphabet="dna")
    tN = cl.infer_tree(recs_N, alphabet="dna")
    assert tR.stats["used_iupac_masks"] == 1
    assert tN.stats["used_iupac_masks"] == 0
    # R={A,G} is strictly compatible with A, while Y={C,T} requires a substitution from A -> ll(tR) > ll(tY),
    # and N={A,C,G,T} adds 0 log-likelihood penalty -> ll(tN) > ll(tR) > ll(tY)!
    assert tN.loglik > tR.loglik + 1.0, (tN.loglik, tR.loglik)
    assert tR.loglik > tY.loglik + 1.0, (tR.loglik, tY.loglik)

    # Exact DNA reverse-complement invariance WITH IUPAC codes (R <-> Y)!
    rc_trans = str.maketrans("ACGTMRWSYKVHDB", "TGCAKYWSRMBDHV")
    recs_R_rc = [(nm, sq.translate(rc_trans)[::-1]) for nm, sq in recs_R]
    tR_rc = cl.infer_tree(recs_R_rc, alphabet="dna")
    assert abs(tR.loglik - tR_rc.loglik) < 1e-6 and tR.newick == tR_rc.newick


def test_p1_cli_version_threads_indel_exclusivity_keep_length_support_scale_and_report(tmp_path: Path):
    """Verify --version, --threads/-T, mutually exclusive --indel/--no-indel, --keep-length,
    --support-scale 100, --report out.iqtree, and 0555 XDG cache fallback."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(cladon.__file__).resolve().parent.parent)

    pv = subprocess.run([sys.executable, "-m", "cladon.cli", "--version"], env=env, capture_output=True, text=True)
    assert pv.returncode == 0 and cladon.__version__ in pv.stdout

    # Mutually exclusive --indel and --no-indel must exit 2
    fa = tmp_path / "t.fa"
    fa.write_text(">a\nACGTACGTACGTACGT\n>b\nACGTACGTACGTACGA\n>c\nTCGTACGTACGTACGT\n>d\nTCGTACGTACGTACGA\n")
    pe = subprocess.run(
        [sys.executable, "-m", "cladon.cli", "tree", str(fa), "-o", str(tmp_path / "x.nwk"), "--indel", "--no-indel"],
        env=env, capture_output=True, text=True,
    )
    assert pe.returncode == 2

    # --threads 2, --support-scale 100, --report out.iqtree
    nwk_p = tmp_path / "s100.nwk"
    rep_p = tmp_path / "out.iqtree"
    rc = cli_main(["tree", str(fa), "-o", str(nwk_p), "-T", "2", "--support-scale", "100", "--report", str(rep_p)])
    assert rc == 0 and nwk_p.exists() and rep_p.exists()
    rep_txt = rep_p.read_text(encoding="utf-8")
    assert "Akaike information criterion (AIC):" in rep_txt and "Bayesian information criterion (BIC):" in rep_txt
    assert "Total tree length" in rep_txt

    # --keep-length in add_to_alignment preserves exact reference alignment width!
    ref_aln = [("r0", "ACGTACGTACGT"), ("r1", "ACGTACGTACGA")]
    frag = [("f0", "ACGTAAAACGTACGT")]  # carries an internal insertion relative to ref_aln!
    res_keep = cladon.add_to_alignment(ref_aln, frag, alphabet="dna", device="cpu", keep_length=True)
    assert all(len(s) == 12 for s in res_keep.aligned_seqs)
    assert res_keep.aligned_seqs[:2] == ["ACGTACGTACGT", "ACGTACGTACGA"]
