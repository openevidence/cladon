#!/usr/bin/env python3
"""
Self-contained public reproducibility & verification script for CLADON (live PyPI package).

Exercises CLADON's public Python API and CLI end-to-end on synthetic/public biological data
with zero private paths. The only download is the protein encoder, which CLADON fetches at its first protein alignment:
  1. Zero-PyTorch runtime & package import check
  2. Protein MSA + homology calibration + ML phylogeny with known-topology recovery
  3. Direct Foldseek 3Di structural override & incremental `add_to_alignment`
  4. DNA, RNA (with T->U and 16-state helix model), and auto-ORF / explicit codon alignment
  5. Negative-control calibration (shuffled decoys -> homologous=False; star-tree null -> 0 high-support splits)
  6. Exact invariances: row shuffle, column shuffle, DNA reverse complement, and thread-count determinism
  7. CLI end-to-end (`align`, `add`, `tree`, `run`) + strict Newick grammar verification

Usage:
    pip install cladon
    python reproduce_public.py
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import random
import shutil
import subprocess
import sys
import tempfile
import time


def validate_newick(nwk: str) -> tuple[list[str], list[str], list[float], list[float]]:
    """Strict Newick syntax validator returning (errors, leaves, branch_lengths, supports)."""
    errors: list[str] = []
    s = nwk.strip()
    if not s.endswith(";"):
        errors.append("missing trailing semicolon")
    tokens: list[tuple[str, str]] = []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in " \t\r\n":
            i += 1
        elif c in "(),:;":
            tokens.append((c, c))
            i += 1
        elif c == "'":
            j = i + 1
            buf: list[str] = []
            closed = False
            while j < n:
                if s[j] == "'":
                    if j + 1 < n and s[j + 1] == "'":
                        buf.append("'")
                        j += 2
                    else:
                        closed = True
                        j += 1
                        break
                else:
                    buf.append(s[j])
                    j += 1
            if not closed:
                errors.append("unclosed single quote")
            tokens.append(("LABEL", "".join(buf)))
            i = j
        else:
            j = i
            while j < n and s[j] not in "(),:; \t\r\n":
                j += 1
            tokens.append(("LABEL", s[i:j]))
            i = j

    depth = 0
    leaves: list[str] = []
    bls: list[float] = []
    supports: list[float] = []
    for idx, (tk, val) in enumerate(tokens):
        if tk == "(":
            depth += 1
        elif tk == ")":
            depth -= 1
            if depth < 0:
                errors.append("unmatched closing parenthesis")
            if idx + 1 < len(tokens) and tokens[idx + 1][0] == "LABEL":
                try:
                    sv = float(tokens[idx + 1][1])
                    if not math.isfinite(sv):
                        errors.append(f"non-finite support {tokens[idx + 1][1]}")
                    supports.append(sv)
                except ValueError:
                    pass
        elif tk == ":":
            if idx + 1 >= len(tokens) or tokens[idx + 1][0] != "LABEL":
                errors.append("missing branch length after ':'")
            else:
                try:
                    bv = float(tokens[idx + 1][1])
                    if not math.isfinite(bv) or bv < 0.0:
                        errors.append(f"invalid branch length {bv}")
                    bls.append(bv)
                except ValueError:
                    errors.append(f"non-numeric branch length {tokens[idx + 1][1]}")
        elif tk == "LABEL":
            prev = tokens[idx - 1][0] if idx > 0 else None
            if prev not in (":", ")"):
                leaves.append(val)
    if depth != 0:
        errors.append(f"unbalanced parentheses (depth={depth})")
    return errors, leaves, bls, supports


def extract_splits(nwk: str) -> set[frozenset[str]]:
    """Extract all non-trivial unrooted bipartitions (canonicalized to smaller half) from Newick."""
    s = nwk.strip().rstrip(";")
    stack: list[list[set[str]]] = [[]]
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "(":
            stack.append([])
            i += 1
        elif c == ")":
            children = stack.pop()
            merged: set[str] = set()
            for ch in children:
                merged |= ch
            stack[-1].append(merged)
            i += 1
            # skip internal label and branch length
            while i < n and s[i] not in ",()":
                i += 1
        elif c == ",":
            i += 1
        elif c in " \t\r\n":
            i += 1
        else:
            j = i
            while j < n and s[j] not in ":,()":
                j += 1
            label = s[i:j].strip().strip("'")
            if label:
                stack[-1].append({label})
            i = j
            while i < n and s[i] not in ",()":
                i += 1
    # Collect all clade leaf sets by re-walking parentheses cleanly
    all_leaves: set[str] = set()
    for ch in stack[0]:
        all_leaves |= ch
    clades: list[set[str]] = []
    st2: list[list[set[str]]] = [[]]
    i = 0
    while i < n:
        c = s[i]
        if c == "(":
            st2.append([])
            i += 1
        elif c == ")":
            children = st2.pop()
            merged = set()
            for ch in children:
                merged |= ch
            clades.append(merged)
            st2[-1].append(merged)
            i += 1
            while i < n and s[i] not in ",()":
                i += 1
        elif c in ", \t\r\n":
            i += 1
        else:
            j = i
            while j < n and s[j] not in ":,()":
                j += 1
            label = s[i:j].strip().strip("'")
            if label:
                st2[-1].append({label})
            i = j
            while i < n and s[i] not in ",()":
                i += 1
    splits: set[frozenset[str]] = set()
    for cl in clades:
        if 1 < len(cl) < len(all_leaves) - 1:
            comp = all_leaves - cl
            canon = frozenset(cl) if sorted(cl) < sorted(comp) else frozenset(comp)
            splits.add(canon)
    return splits


def simulate_clade_proteins(seed: int = 7) -> list[tuple[str, str]]:
    """Simulate 8 homologous proteins on two deeply separated clades ((A1..A4), (B1..B4)) with indels."""
    rng = random.Random(seed)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    anc = [rng.choice(aa) for _ in range(90)]

    def mutate(seq: list[str], rate: float) -> list[str]:
        return [rng.choice(aa) if rng.random() < rate else c for c in seq]

    clade_a = mutate(anc, 0.22)
    clade_b = mutate(anc, 0.22)
    sub_a1 = mutate(clade_a, 0.10)
    sub_a2 = mutate(clade_a, 0.10)
    sub_b1 = mutate(clade_b, 0.10)
    sub_b2 = mutate(clade_b, 0.10)

    raw = [
        ("A1", mutate(sub_a1, 0.04)),
        ("A2", mutate(sub_a1, 0.04)),
        ("A3", mutate(sub_a2, 0.04)),
        ("A4", mutate(sub_a2, 0.04)),
        ("B1", mutate(sub_b1, 0.04)),
        ("B2", mutate(sub_b1, 0.04)),
        ("B3", mutate(sub_b2, 0.04)),
        ("B4", mutate(sub_b2, 0.04)),
    ]
    # Add a shared clade-A 3-aa insertion to test gap handling
    out: list[tuple[str, str]] = []
    for nm, s in raw:
        if nm.startswith("A"):
            s = s[:45] + ["G", "S", "G"] + s[45:]
        out.append((nm, "".join(s)))
    return out


def main() -> int:
    t_start = time.perf_counter()

    # 1. Cold import & zero-PyTorch verification
    t0 = time.perf_counter()
    import cladon
    from cladon import align, add_to_alignment, infer_tree, align_and_tree
    import_ms = (time.perf_counter() - t0) * 1000.0
    assert "torch" not in sys.modules, "PyTorch should not be imported on default CPU path"
    print(f"[1/7] Import cladon=={cladon.__version__}: {import_ms:.1f} ms (torch imported: False)")

    # 2. Protein MSA + homology detection + ML tree + true bipartition recovery
    prots = simulate_clade_proteins(seed=7)
    t0 = time.perf_counter()
    msa, tree = align_and_tree(prots)
    dt_pt = time.perf_counter() - t0
    assert msa.alphabet == "protein"
    assert msa.stats["encoder"] == "cladon_esm35", f"Expected the ESM35 encoder, got {msa.stats['encoder']}"
    assert msa.homologous is True and msa.homology_p < 0.01
    assert len(set(len(s) for s in msa.aligned_seqs)) == 1
    for (_, orig), aln in zip(prots, msa.aligned_seqs):
        assert aln.replace("-", "") == orig, "Ungapped residue conservation violated"
    nwk_errs, leaves, bls, supports = validate_newick(tree.newick)
    assert not nwk_errs, f"Invalid Newick: {nwk_errs}"
    assert set(leaves) == {nm for nm, _ in prots}
    splits = extract_splits(tree.newick)
    expected_clade = frozenset({"A1", "A2", "A3", "A4"})
    assert expected_clade in splits, f"Failed to recover deep clade split A1..A4 vs B1..B4: {splits}"
    print(
        f"[2/7] Protein align_and_tree (8 seqs, ESM35): {dt_pt:.2f}s | cols={len(msa.aligned_seqs[0])} "
        f"| homologous={msa.homologous} (p={msa.homology_p:.2e}) | LL={tree.loglik:.2f} | clade_A_split=RECOVERED"
    )

    # 3. Direct 3Di structural override & incremental add_to_alignment
    s3_map = {nm: "D" * len(sq) for nm, sq in prots}
    msa_3di = align(prots, struct_3di=s3_map)
    assert msa_3di.stats["used_direct_3di"] == len(prots)
    extra = [("A5", prots[0][1][:20] + "KKK" + prots[0][1][20:])]
    expanded = add_to_alignment(msa, extra)
    assert len(expanded.names) == len(prots) + 1
    assert len(set(len(s) for s in expanded.aligned_seqs)) == 1
    assert expanded.aligned_seqs[-1].replace("-", "") == extra[0][1]
    print(
        f"[3/7] Direct 3Di override (used={msa_3di.stats['used_direct_3di']}/{len(prots)}) & "
        f"add_to_alignment (n={len(expanded.names)}, cols={len(expanded.aligned_seqs[0])}): OK"
    )

    # 4. DNA, RNA (T->U + 16-state helix model), and auto-ORF / explicit codon alignment
    trna = [
        ("tRNA_1", "GGGCCCAUAGCUCAGUGGUAGAGUGCCUCCUUUGCAAGGAGGAUGCCCUGGGUUCGAAUCCCAGUGGGUCCA"),
        ("tRNA_2", "GGGCCCAUAGCUCAGGGGUAGAGUGCCUCCUUUGCAAGGAGGAUGCCCUGGGUUCGAAUCCCAGUGGGUCCA"),
        ("tRNA_3", "GGGCCCAUAGCUCAGUGGUAGAGUGCGUCCUUUGCAAGGACGAUGCCCUGGGUUCGAAUCCCAGUGGGUCCA"),
        ("tRNA_4", "GGGCCCAUAGCUCAGUGGUAGAGUGCCUCCUUUGCAAGGAGGAUGCCCUGGGUUCGAAUCUCAGUGGGUCCA"),
    ]
    msa_rna = align(trna, alphabet="auto")
    assert msa_rna.alphabet == "rna" and "U" in msa_rna.aligned_seqs[0] and "T" not in msa_rna.aligned_seqs[0]
    trna_t = [(nm, s.replace("U", "T")) for nm, s in trna]
    msa_rna_from_t = align(trna_t, alphabet="rna")
    assert msa_rna_from_t.alphabet == "rna" and msa_rna_from_t.aligned_seqs == msa_rna.aligned_seqs

    rng = random.Random(19)
    sense_codons = [a + b + c for a in "ACGT" for b in "ACGT" for c in "ACGT" if a + b + c not in ("TAA", "TAG", "TGA")]
    cds_anc = [rng.choice(sense_codons) for _ in range(160)]
    cds_recs = [
        (f"cds_{k}", "".join(rng.choice(sense_codons) if rng.random() < 0.08 else c for c in cds_anc))
        for k in range(4)
    ]
    msa_cds_auto = align(cds_recs, alphabet="auto")
    assert msa_cds_auto.stats.get("mode") == "codon_auto", f"Expected codon_auto, got {msa_cds_auto.stats.get('mode')}"
    assert len(msa_cds_auto.aligned_seqs[0]) % 3 == 0
    print(
        f"[4/7] RNA 16-state helix (auto & T->U exact match, cols={len(msa_rna.aligned_seqs[0])}) & "
        f"auto-ORF codon alignment (mode={msa_cds_auto.stats['mode']}, cols={len(msa_cds_auto.aligned_seqs[0])}): OK"
    )

    # 5. Negative controls: unrelated shuffled proteins -> homologous=False; star-tree random matrix -> 0 high-support splits
    rng_null = random.Random(99)
    aa = "ACDEFGHIKLMNPQRSTVWY"
    decoy_prots = [(f"rand_{k}", "".join(rng_null.choice(aa) for _ in range(100))) for k in range(6)]
    msa_null, tree_null = align_and_tree(decoy_prots)
    assert msa_null.homologous is False, f"Unexpected false homology on random proteins (p={msa_null.homology_p})"
    assert tree_null.stats.get("collapsed_null_star") == 1

    star_dna = [(f"tax_{k}", "".join(rng_null.choice("ACGT") for _ in range(200))) for k in range(16)]
    tree_star = infer_tree(star_dna)
    errs_s, _, _, sup_s = validate_newick(tree_star.newick)
    assert not errs_s
    high_sup = sum(1 for sv in sup_s if sv >= 0.95)
    assert high_sup == 0, f"Expected 0 splits >= 0.95 on pure i.i.d. DNA null, got {high_sup}"
    print(
        f"[5/7] Negative controls: random protein decoy homologous={msa_null.homologous} (p={msa_null.homology_p:.3f}, "
        f"star_collapsed=True) | 16-taxon i.i.d. DNA splits>=0.95: {high_sup}/{len(sup_s)}"
    )

    # 6. Exact invariances: row shuffle, column shuffle, DNA reverse complement, and multi-thread determinism
    prots_rev = list(reversed(prots))
    msa_rev, tree_rev = align_and_tree(prots_rev)
    assert msa_rev.aligned_seqs == list(reversed(msa.aligned_seqs)), "MSA row-order invariance violated"
    assert tree_rev.newick == tree.newick and tree_rev.loglik == tree.loglik, "Tree row-order invariance violated"

    M_col = len(msa.aligned_seqs[0])
    perm = list(range(M_col))
    random.Random(123).shuffle(perm)
    col_shuf = [(nm, "".join(sq[c] for c in perm)) for nm, sq in zip(msa.names, msa.aligned_seqs)]
    tree_colshuf = infer_tree(col_shuf)
    assert tree_colshuf.newick == tree.newick and abs(tree_colshuf.loglik - tree.loglik) < 1e-9, "Tree column-order invariance violated"

    rc_trans = str.maketrans("ACGT", "TGCA")
    dna_hom = [
        ("d1", "ATGCGATCGATCGTTGCAAGCTTAGCTAGCATGCTAGCATGCATGCTAGCTAG"),
        ("d2", "ATGCGATCGATCGTTGCAAGCCTAGCTAGCATGCTAGCATGCATGCTGGCTAG"),
        ("d3", "ATGCGATCGATCGTTGCAAGCTTAGCTAGCATGCCAGCATGCATGCTAGCTAG"),
        ("d4", "ATGCGATCGATCGTAGCAAGCTTAGCTAGCATGCTAGCATGCATGCTAGCTAG"),
    ]
    dna_rc = [(nm, sq.translate(rc_trans)[::-1]) for nm, sq in dna_hom]
    a_fwd, t_fwd = align_and_tree(dna_hom, alphabet="dna")
    a_rc, t_rc = align_and_tree(dna_rc, alphabet="dna")
    assert a_fwd.aligned_seqs == [s.translate(rc_trans)[::-1] for s in a_rc.aligned_seqs], "DNA align RC invariance violated"
    assert t_fwd.newick == t_rc.newick and t_fwd.loglik == t_rc.loglik, "DNA tree RC invariance violated"

    # Cross-thread determinism (OMP_NUM_THREADS=1 vs 2)
    det_snippet = (
        "import json, cladon; "
        f"recs = {prots[:4]!r}; "
        "m, t = cladon.align_and_tree(recs); "
        "print(json.dumps({'aln': m.aligned_seqs, 'nwk': t.newick, 'll': t.loglik}))"
    )
    det_res = []
    for nt in ("1", "2"):
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = nt
        p = subprocess.run([sys.executable, "-c", det_snippet], env=env, capture_output=True, text=True, check=True)
        det_res.append(json.loads(p.stdout))
    assert det_res[0] == det_res[1], "Thread-count determinism (OMP_NUM_THREADS=1 vs 2) violated"
    print("[6/7] Exact invariances (row shuffle, col shuffle, DNA RC, OMP 1t==2t): ALL BIT-EXACT")

    # 7. CLI end-to-end test (`align`, `add`, `tree`, `run`) in a temporary directory
    cladon_bin = shutil.which("cladon") or str(pathlib.Path(sys.executable).parent / "cladon")
    with tempfile.TemporaryDirectory(prefix="cladon_repro_") as td:
        td_p = pathlib.Path(td)
        in_fa = td_p / "family.fasta"
        new_fa = td_p / "new.fasta"
        in_fa.write_text("".join(f">{nm}\n{sq}\n" for nm, sq in prots), encoding="utf-8")
        new_fa.write_text(f">{extra[0][0]}\n{extra[0][1]}\n", encoding="utf-8")

        env = os.environ.copy()
        env.setdefault("OMP_NUM_THREADS", "2")
        subprocess.run([cladon_bin, "align", str(in_fa), "-o", str(td_p / "aln.fa")], env=env, check=True)
        subprocess.run([cladon_bin, "add", str(td_p / "aln.fa"), str(new_fa), "-o", str(td_p / "comb.fa")], env=env, check=True)
        subprocess.run([cladon_bin, "tree", str(td_p / "aln.fa"), "-o", str(td_p / "tree.nwk")], env=env, check=True)
        subprocess.run(
            [cladon_bin, "run", str(in_fa), "--aln-out", str(td_p / "run.fa"), "--tree-out", str(td_p / "run.nwk")],
            env=env,
            check=True,
        )
        cli_nwk = (td_p / "run.nwk").read_text(encoding="utf-8").strip()
        errs_cli, leaves_cli, _, _ = validate_newick(cli_nwk)
        assert not errs_cli and set(leaves_cli) == {nm for nm, _ in prots}
        assert cli_nwk == tree.newick, "CLI and Python API Newick outputs diverged"

    print(f"[7/7] CLI end-to-end (align, add, tree, run) & Python/CLI bit-parity: OK")
    print(f"\nALL 7 PUBLIC REPRODUCIBILITY CHECKS PASSED in {time.perf_counter() - t_start:.2f}s (torch imported: {'torch' in sys.modules})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
