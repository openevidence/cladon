"""Regression tests for Phase B & Phase C workflow contracts:
- Lock-free O(1)-RAM TreeEngine::whole()/visit() exact thread determinism (1t == 2t == 4t == 8t) & --threads/-T enforcement
- Partitioned-model phylogenomics (-p NEXUS & RAxML, mixed DNA+protein, --alphabet codon)
- Outgroup & midpoint rooting (--outgroup, --midpoint) preserving exact patristic distances & missing-taxon rejection
- User starting tree (-t) and full/partial topological constraint tree (-g) enforcement
"""
from __future__ import annotations

import contextlib
import io
from pathlib import Path

import numpy as np
import pytest

import cladon
from cladon._phylo_ops import (
    check_tree_satisfies_constraints,
    extract_constraint_splits,
    patristic_distances,
)
from cladon.cli import main as cli_main


def _sim_alignment(seed: int, n_taxa: int = 8, n_sites: int = 180, rate: float = 0.08, alphabet: str = "dna"):
    rng = np.random.default_rng(seed)
    chars = np.array(list("ACGT" if alphabet == "dna" else "ACDEFGHIKLMNPQRSTVWY"))
    S = len(chars)
    root = rng.integers(0, S, size=n_sites)

    def mut(seq, p):
        out = seq.copy()
        m = rng.random(n_sites) < p
        k = int(m.sum())
        if k:
            out[m] = (out[m] + rng.integers(1, S, size=k)) % S
        return out

    a = mut(root, rate * 1.5); b = mut(root, rate * 1.5)
    a0 = mut(a, rate); a1 = mut(a, rate)
    b0 = mut(b, rate); b1 = mut(b, rate)
    seqs = [
        mut(a0, rate * 0.6), mut(a0, rate * 0.6),
        mut(a1, rate * 0.6), mut(a1, rate * 0.6),
        mut(b0, rate * 0.6), mut(b0, rate * 0.6),
        mut(b1, rate * 0.6), mut(b1, rate * 0.6),
    ]
    return [(f"t{i}", "".join(chars[seqs[i]])) for i in range(n_taxa)]


def test_p0_4_threads_control_and_lockfree_whole_thread_determinism():
    """Lock-free O(1)-RAM TreeEngine::whole()/visit() produces bit-exact LL & Newick across 1, 2, 4, and 8 threads."""
    recs = _sim_alignment(20261229, n_taxa=8, n_sites=320, rate=0.06, alphabet="dna")
    res_by_t = {}
    for nt in (1, 2, 4, 8):
        cl = cladon.Cladon(device="cpu", threads=nt)
        res_by_t[nt] = cl.infer_tree(recs, alphabet="dna")
    ll0 = res_by_t[1].loglik
    nwk0 = res_by_t[1].newick
    for nt in (2, 4, 8):
        assert abs(res_by_t[nt].loglik - ll0) < 1e-6, (nt, res_by_t[nt].loglik, ll0)
        assert res_by_t[nt].newick == nwk0


def test_p0_5_partitioned_ml_nexus_raxml_and_codon_improve_heterogeneous_fit(tmp_path: Path):
    """Edge-proportional partitioned ML (-p NEXUS/RAxML & --alphabet codon) learns distinct partition
    rate multipliers (fast vs slow gene / 3rd vs 1st+2nd codon pos) and strictly beats unpartitioned ML."""
    slow = _sim_alignment(101, n_taxa=8, n_sites=150, rate=0.02, alphabet="dna")
    fast = _sim_alignment(202, n_taxa=8, n_sites=150, rate=0.22, alphabet="dna")
    supermat = [(nm, s1 + s2) for (nm, s1), (_, s2) in zip(slow, fast)]
    fa = tmp_path / "super.fa"
    cladon.write_fasta(fa, supermat)

    p_nex = tmp_path / "parts.nex"
    p_nex.write_text(
        "#NEXUS\nBEGIN SETS;\n  CHARSET slow_gene = 1-150;\n  CHARSET fast_gene = 151-300;\nEND;\n",
        encoding="utf-8",
    )
    tr_unpart = cladon.infer_tree(fa, alphabet="dna", device="cpu")
    tr_part   = cladon.infer_tree(fa, alphabet="dna", device="cpu", partitions=p_nex, outgroup="t0")
    assert tr_part.stats["n_partitions"] == 2
    r_slow = tr_part.stats["partitions"][0]["rate_multiplier"]
    r_fast = tr_part.stats["partitions"][1]["rate_multiplier"]
    assert r_fast > 2.5 * r_slow, (r_slow, r_fast)
    assert tr_part.loglik > tr_unpart.loglik + 5.0, (tr_part.loglik, tr_unpart.loglik)
    assert tr_part.stats["rooted"] == "outgroup" and "t0:" in tr_part.newick

    # Mixed DNA + protein RAxML partition file!
    prot = _sim_alignment(303, n_taxa=8, n_sites=90, rate=0.10, alphabet="protein")
    mixed = [(nm, s_dna + s_aa) for (nm, s_dna), (_, s_aa) in zip(slow, prot)]
    fa_mix = tmp_path / "mixed.fa"
    cladon.write_fasta(fa_mix, mixed)
    p_raxml = tmp_path / "mixed.part"
    p_raxml.write_text("DNA, locus_dna = 1-150\nLG, locus_aa = 151-240\n", encoding="utf-8")
    tr_mix = cladon.infer_tree(fa_mix, device="cpu", partitions=p_raxml)
    assert tr_mix.stats["n_partitions"] == 2
    assert tr_mix.stats["partitions"][0]["model"] == "GTR+G4"
    assert tr_mix.stats["partitions"][1]["model"].startswith("LG")

    # `--alphabet codon` auto-builds 3 codon-position partitions via CLI!
    cod_out = tmp_path / "codon.nwk"
    rc = cli_main(["tree", str(fa), "--alphabet", "codon", "--midpoint", "-o", str(cod_out)])
    assert rc == 0 and cod_out.read_text(encoding="utf-8").strip().endswith(";")


def test_p0_5_outgroup_midpoint_start_tree_and_constraint_enforcement(tmp_path: Path):
    """Outgroup/midpoint rooting preserves exact patristic distances, missing outgroup fails cleanly,
    starting tree (-t) initializes search cleanly, and constraint tree (-g) is 100% satisfied."""
    recs = _sim_alignment(404, n_taxa=8, n_sites=200, rate=0.07, alphabet="dna")
    taxa = [nm for nm, _ in recs]
    fa = tmp_path / "aln.fa"
    cladon.write_fasta(fa, recs)

    tr_u  = cladon.infer_tree(fa, alphabet="dna", device="cpu")
    tr_og = cladon.infer_tree(fa, alphabet="dna", device="cpu", outgroup="t0")
    tr_mp = cladon.infer_tree(fa, alphabet="dna", device="cpu", midpoint=True)

    d_u  = patristic_distances(tr_u.newick)
    d_og = patristic_distances(tr_og.newick)
    d_mp = patristic_distances(tr_mp.newick)
    assert max(abs(d_u[k] - d_og[k]) for k in d_u) < 1e-5
    assert max(abs(d_u[k] - d_mp[k]) for k in d_u) < 1e-5

    with pytest.raises(ValueError, match="Outgroup taxon"):
        cladon.infer_tree(fa, alphabet="dna", device="cpu", outgroup="NONEXISTENT_TAXON")
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        rc = cli_main(["tree", str(fa), "--outgroup", "NONEXISTENT_TAXON", "-o", str(tmp_path / "bad.nwk")])
    assert rc == 2

    st_p = tmp_path / "start.nwk"
    st_p.write_text("(((t0:0.1,t2:0.1):0.1,(t1:0.1,t3:0.1):0.1):0.1,((t4:0.1,t6:0.1):0.1,(t5:0.1,t7:0.1):0.1):0.1);\n")
    tr_st = cladon.infer_tree(fa, alphabet="dna", device="cpu", start_tree=st_p)
    assert tr_st.stats["used_start_tree"] == 1 and tr_st.newick.endswith(";")

    con_p = tmp_path / "constr.nwk"
    con_p.write_text("((t0,t4),(t2,t6));\n")
    tr_con = cladon.infer_tree(fa, alphabet="dna", device="cpu", constraint=con_p)
    cs = extract_constraint_splits(con_p, sorted(taxa))
    assert tr_con.stats["n_constraints"] == 1
    assert check_tree_satisfies_constraints(tr_con.newick, cs, sorted(taxa))


def test_phylip_interleaved_trap_strict10_and_truncation(tmp_path):
    """Interleaved blank-line PHYLIP never swallows taxon names; strict 10-char PHYLIP parses; truncated raises."""
    from cladon.io import read_alignment
    p1 = tmp_path / "il_trap2.phy"
    p1.write_text(
        "4 20\n"
        "taxA ACGTACGT\n"
        "taxB ACGTACGT\n"
        "taxC TCGTACGT\n"
        "taxD TCGTACGT\n"
        "\n"
        "ACGT ACGT ACGT\n"
        "ACGT ACGT ACGA\n"
        "ACGT ACGT ACGG\n"
        "ACGT ACGT ACGC\n"
    )
    recs = read_alignment(p1, fmt="phylip")
    assert [n for n, _ in recs] == ["taxA", "taxB", "taxC", "taxD"]
    assert recs[0][1] == "ACGTACGTACGTACGTACGT"
    assert recs[1][1] == "ACGTACGTACGTACGTACGA"

    p2 = tmp_path / "strict10.phy"
    p2.write_text(
        "4 16\n"
        "TaxonName1ACGTACGTACGTACGT\n"
        "TaxonName2ACGTACGTACGTACGA\n"
        "TaxonName3TCGTACGTACGTACGG\n"
        "TaxonName4TCGTACGTACGTACGC\n"
    )
    recs10 = read_alignment(p2, fmt="phylip")
    assert [n for n, _ in recs10] == ["TaxonName1", "TaxonName2", "TaxonName3", "TaxonName4"]
    assert all(len(s) == 16 for _, s in recs10)

    p3 = tmp_path / "trunc.phy"
    p3.write_text("2 20\ntaxA ACGTACGT\ntaxB ACGTACGT\n")
    with pytest.raises(ValueError):
        read_alignment(p3, fmt="phylip")


def test_detect_alphabet_silk_fibroin_rgg_and_iupac_dna():
    """Silk-fibroin and RGG-rich peptides stay protein; 15%-30% IUPAC viral DNA and AT+W stay dna."""
    from cladon.io import detect_alphabet
    silk = ["GAGAGSGAGAGSYTGAGAGSGAGAGSVT" * 4, "GAGAGSGAGAGSYTGAGAGSGAGAGSVT" * 4]
    rgg  = ["MGGYGGDRGGRGGATSNMGGYGGDRGG" * 4, "MGGYGGDRGGRGGATSNMGGYGGDRGG" * 4]
    assert detect_alphabet(silk) == "protein"
    assert detect_alphabet(rgg) == "protein"
    rng = np.random.default_rng(77)
    dna = np.array(list("ACGT")); amb = np.array(list("RYSWKMBDHV"))
    vseqs = []
    for _ in range(6):
        a = dna[rng.integers(0, 4, size=400)]
        m = rng.random(400) < 0.25
        a[m] = rng.choice(amb, size=int(m.sum()))
        vseqs.append("".join(a))
    assert detect_alphabet(vseqs) == "dna"
    assert detect_alphabet(["ATATATATWWATATATATWW" * 5, "TATATATAWWTATATATAWW" * 5]) == "dna"


def test_iqtree_report_colon_taxa_n2_partitioned_and_unary_start_tree(tmp_path):
    """write_iqtree_report sums true branch lengths even on colon-containing taxa; N=2 & unary -t work; dup leaf rejected."""
    import cladon
    cl = cladon.Cladon(device="cpu", threads=2)
    aln = [
        ("Tax:1", "ACGTACGTACGTACGTACGTACGTACGTACGT" * 4),
        ("Tax:2", "ACGTACGTACGTACGAACGTACGTACGTACGT" * 4),
        ("Tax:3", "TCGTACGTACGTACGGTCGTACGTACGTACGG" * 4),
        ("Tax:4", "TCGTACGTACGTACGCTCGTACGTACGTACGC" * 4),
    ]
    rep = tmp_path / "out.iqtree"
    tr = cl.infer_tree(aln, alphabet="dna", report_path=str(rep))
    from cladon._phylo_ops import _UndirectedTree
    true_len = sum(bl for _, _, bl, _ in _UndirectedTree.from_newick(tr.newick).edges)
    txt = rep.read_text()
    m_len = [l for l in txt.splitlines() if l.startswith("Total tree length")][0]
    reported_len = float(m_len.split(":")[-1].strip())
    assert abs(reported_len - true_len) < 1e-4

    tr2 = cl.infer_tree([("A", "ATGGCCATTGTAATGGGCCGCTGAAAGGGTGCCCGATAG" * 3), ("B", "ATGGCCATTGTAATGGGCCGTTGAAAGGGTGCCCGATAG" * 3)], alphabet="codon")
    assert tr2.newick.endswith(";") and np.isfinite(tr2.loglik)

    tr_u = cl.infer_tree(aln, alphabet="dna", start_tree="((('Tax:1':0.1,'Tax:2':0.1):0.2):0.3,('Tax:3':0.1,'Tax:4':0.1):0.2);")
    assert tr_u.newick.endswith(";")
    with pytest.raises(ValueError, match="Duplicate leaf"):
        cl.infer_tree(aln, alphabet="dna", start_tree="(('Tax:1':0.1,'Tax:1':0.1):0.2,('Tax:3':0.1,'Tax:4':0.1):0.2);")


def test_partitioned_star_tree_null_above_65536_sites_and_rc_invariance_with_constraint(tmp_path):
    """Partitioned RELL > 65536 sites uses Poisson/Normal bootstrap (0 false >=95% clades); DNA -g is RC-invariant."""
    import cladon, re
    cl = cladon.Cladon(device="cpu", threads=4)
    rng = np.random.default_rng(20261229)
    bases = np.array(list("ACGT"))
    root = rng.integers(0, 4, size=70000, dtype=np.uint8)
    seqs = []
    for u in range(6):
        r1 = root.copy(); m1 = rng.random(70000) < 0.08
        r1[m1] = (r1[m1] + rng.integers(1, 4, size=int(m1.sum()), dtype=np.uint8)) % 4
        r2 = root.copy(); m2 = rng.random(70000) < 0.12
        r2[m2] = (r2[m2] + rng.integers(1, 4, size=int(m2.sum()), dtype=np.uint8)) % 4
        seqs.append((f"S{u}", "".join(bases[r1]) + "".join(bases[r2])))
    pfile = tmp_path / "star.part"
    pfile.write_text("DNA, p1 = 1-70000\nDNA, p2 = 70001-140000\n")
    tr = cl.infer_tree(seqs, alphabet="dna", partitions=str(pfile))
    sups = [float(m.group(1)) for m in re.finditer(r"\)([0-9]+(?:\.[0-9]+)?)(?=:)", tr.newick)]
    assert sum(1 for s in sups if s >= 0.95) == 0, f"False >=95% branch on 140k-site star null: {sups}"

    aln = [
        ("A", "ACGTACGTACGTACGTACGTACGTACGTACGT" * 6),
        ("B", "ACGTACGTACGTACGRACGTACGTACGTACGT" * 6),
        ("C", "TCGTACGTACGTACGYTCGTACGTACGTACGG" * 6),
        ("D", "TCGTACGTACGTACGWTCGTACGTACGTACGC" * 6),
        ("E", "GCGTACGTACGTACGSTCGTACGTACGTACGC" * 6),
    ]
    tr_f = cl.infer_tree(aln, alphabet="dna", constraint="((A,B),(C,D,E));")
    rc_t = str.maketrans("ACGTURYSWKMBDHV", "TGCAAYRSWMKVHDB")
    aln_rc = [(n, s.translate(rc_t)[::-1]) for n, s in aln]
    tr_r = cl.infer_tree(aln_rc, alphabet="dna", constraint="((A,B),(C,D,E));")
    assert tr_f.newick == tr_r.newick and abs(tr_f.loglik - tr_r.loglik) < 1e-6


def test_r3_n2_start_and_constraint_tree_and_report_auto_and_phylip_and_silk_cys(tmp_path):
    """Regression tests for 2-taxon start/constraint trees, PHYLIP parsing, partitioned report defaults, and Chargaff alphabet detection."""
    import cladon
    from cladon.io import detect_alphabet, read_alignment

    # 1. N == 2 with -t start_tree AND -g constraint must not crash on missing _UndirectedTree / read_newick_text
    cl = cladon.Cladon(device="cpu")
    aln2 = [("TaxA", "ACGTACGTACGTACGTACGT"), ("TaxB", "ACGTACGTACGTACGAACGA")]
    tr_s = cl.infer_tree(aln2, alphabet="dna", start_tree="(TaxA:0.1,TaxB:0.1);")
    tr_c = cl.infer_tree(aln2, alphabet="dna", constraint="(TaxA,TaxB);")
    assert tr_s.newick.endswith(";") and tr_c.newick.endswith(";")

    # 2. Textbook 60-col BioPython/EMBOSS phylip-sequential (pure-alpha 10-letter names, no blank lines)
    #    + space-grouped sequential + strict 10-char space-grouped + blank-line interleaved + truncated rejection
    s_a = "ACGTACGTAC" * 11
    s_b = "TGCATGCATG" * 11
    s_c = "GGGGCCCCAA" * 11
    s_d = "AAAATTTTCC" * 11
    phy_biopy = (
        "4 110\n"
        f"HumanAlpha {s_a[:50]}\n{s_a[50:]}\n"
        f"MouseAlpha {s_b[:50]}\n{s_b[50:]}\n"
        f"RatAlphaAA {s_c[:50]}\n{s_c[50:]}\n"
        f"ChimpAlpha {s_d[:50]}\n{s_d[50:]}\n"
    )
    p_bp = tmp_path / "biopy_seq.phy"; p_bp.write_text(phy_biopy)
    recs_bp = read_alignment(p_bp)
    assert [nm for nm, _ in recs_bp] == ["HumanAlpha", "MouseAlpha", "RatAlphaAA", "ChimpAlpha"]
    assert [sq for _, sq in recs_bp] == [s_a, s_b, s_c, s_d]

    phy_sg_seq = (
        "4 30\n"
        "tax1 ACGTACGTAC GTACGTACGT\nACGTACGTAC\n"
        "tax2 TGCATGCATG CATGCATGCA\nTGCATGCATG\n"
        "tax3 GGGGCCCCAA GGGGCCCCAA\nGGGGCCCCAA\n"
        "tax4 AAAATTTTCC AAAATTTTCC\nAAAATTTTCC\n"
    )
    p_sg = tmp_path / "sg_seq.phy"; p_sg.write_text(phy_sg_seq)
    recs_sg = read_alignment(p_sg)
    assert [nm for nm, _ in recs_sg] == ["tax1", "tax2", "tax3", "tax4"]
    assert all(len(sq) == 30 for _, sq in recs_sg)

    phy_strict10_sg = (
        "4 20\n"
        "Homo_sapieACGTACGTAC GTACGTACGT\n"
        "Mus_musculTGCATGCATG CATGCATGCA\n"
        "Pan_trogloGGGGCCCCAA GGGGCCCCAA\n"
        "Danio_reriAAAATTTTCC AAAATTTTCC\n"
    )
    p_s10 = tmp_path / "strict10_sg.phy"; p_s10.write_text(phy_strict10_sg)
    recs_s10 = read_alignment(p_s10)
    assert [nm for nm, _ in recs_s10] == ["Homo_sapie", "Mus_muscul", "Pan_troglo", "Danio_reri"]
    assert recs_s10[0][1] == "ACGTACGTACGTACGTACGT"

    # 3. write_iqtree_report with default alphabet="auto" must match explicit alphabet="dna" on partitioned DNA
    aln4 = [
        ("t1", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT"),
        ("t2", "ACGTACGTACGTACGTACGTACGTACGTACGTACGTACGA"),
        ("t3", "TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCA"),
        ("t4", "TGCATGCATGCATGCATGCATGCATGCATGCATGCATGCG"),
    ]
    pf = tmp_path / "p2.txt"
    pf.write_text("DNA, g1 = 1-20\nDNA, g2 = 21-40\n")
    rep_auto = tmp_path / "r_auto.iqtree"
    rep_dna  = tmp_path / "r_dna.iqtree"
    cl.infer_tree(aln4, alphabet="auto", partitions=pf, report_path=rep_auto)
    cl.infer_tree(aln4, alphabet="dna",  partitions=pf, report_path=rep_dna)
    txt_auto, txt_dna = rep_auto.read_text(), rep_dna.read_text()
    assert txt_auto == txt_dna, f"auto != dna report:\n{txt_auto}\nvs\n{txt_dna}"
    assert "Alphabet: dna" in txt_auto
    assert "Free parameters (branches + model): 24" in txt_auto

    # 2b. BioPython 4 x 170 sequential (HomoSapien/PanTroglod/GorillaGor/PongoAbeli) + ALL-UPPERCASE 10-char sequential + 4x24 space-grouped
    s170 = ["ACGTACGTAC" * 17, "TGCATGCATG" * 17, "GGGGCCCCAA" * 17, "AAAATTTTCC" * 17]
    nm170 = ["HomoSapien", "PanTroglod", "GorillaGor", "PongoAbeli"]
    phy_170 = "4 170\n" + "".join(f"{nm} {sq[:50]}\n{sq[50:110]}\n{sq[110:]}\n" for nm, sq in zip(nm170, s170))
    p170 = tmp_path / "biopy170.phy"; p170.write_text(phy_170)
    r170 = read_alignment(p170)
    assert [x[0] for x in r170] == nm170 and [x[1] for x in r170] == s170

    nm_up = ["GALLUSGALL", "PANPANISCU", "MUSMUSCULU", "RATTUSNORV"]
    phy_up = "4 110\n" + "".join(f"{nm} {sq[:50]}\n{sq[50:]}\n" for nm, sq in zip(nm_up, [s_a, s_b, s_c, s_d]))
    pup = tmp_path / "upper_seq.phy"; pup.write_text(phy_up)
    rup = read_alignment(pup)
    assert [x[0] for x in rup] == nm_up and [x[1] for x in rup] == [s_a, s_b, s_c, s_d]

    phy_24 = (
        "4 24\n"
        "t1 ACGTACGT ACGT\nACGTACGT ACGT\n"
        "t2 TGCATGCA TGCA\nTGCATGCA TGCA\n"
        "t3 GGGGCCCC AAAA\nGGGGCCCC AAAA\n"
        "t4 AAAATTTT CCCC\nAAAATTTT CCCC\n"
    )
    p24 = tmp_path / "sg24.phy"; p24.write_text(phy_24)
    assert len(read_alignment(p24)) == 4 and all(len(sq) == 24 for _, sq in read_alignment(p24))

    # 4. Single-law Chargaff purine/pyrimidine parity: Silk/RGG (0 or 1 Cys) & Ser-LCD -> protein;
    #    15-30% IUPAC viral DNA, 85%-AT Plasmodium, 80%-GC Streptomyces, ATATWW, GCGCSS -> dna
    assert detect_alphabet(["GAGAGSGAGAGSGYGTGSGV" * 2]) == "protein"
    assert detect_alphabet(["GAGAGSCGAGAGSGYGTGSGVGAGAGSGAGAGSGYGTGSGV"]) == "protein"
    assert detect_alphabet(["GAGAGSC" + "GAGAGS" * 25 + "TYV"]) == "protein"
    assert detect_alphabet(["MGGYGGDRGGCGAGAGSGYGTGSGV" * 3]) == "protein"
    assert detect_alphabet(["GSRGGSRGGAGSRGGS" * 4]) == "protein"
    assert detect_alphabet(["ACGTACGTACGTACGTACGT" * 3 + "RYSWKMBDHV" * 2]) == "dna"
    assert detect_alphabet(["ACGTACGTACGTAC" * 5 + "RYSWKMBDHV" * 3]) == "dna"  # 30% IUPAC viral
    assert detect_alphabet(["AAAATTTTAAAATTTTCCGG" * 4 + "RYSWKMBDHV"]) == "dna"  # 80-85% AT Plasmodium
    assert detect_alphabet(["GGGGCCCCGGGGCCCCAATT" * 4 + "RYSWKMBDHV"]) == "dna"  # 80% GC Streptomyces
    assert detect_alphabet(["ATATATATATATWWWWWWWW"]) == "dna"
    assert detect_alphabet(["GCGCGCGCGCGCSSSSSSSS"]) == "dna"
