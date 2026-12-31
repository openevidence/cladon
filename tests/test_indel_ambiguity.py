"""Regression tests ensuring ambiguous/missing characters (N, X, B, Z, ?, IUPAC) are not scored as biological deletions by the auxiliary indel CTMC."""
from __future__ import annotations
import math
import numpy as np

from cladon import Cladon
from cladon.io import encode_aligned_matrix_uint8


def _splits_from_newick(nwk: str, all_names: frozenset[str]) -> set[frozenset[str]]:
    s = nwk.strip().rstrip(";")
    idx = 0
    n = len(s)
    splits: set[frozenset[str]] = set()
    n_tot = len(all_names)

    def read_lbl() -> str:
        nonlocal idx
        if idx < n and s[idx] == "'":
            idx += 1
            buf = []
            while idx < n:
                if s[idx] == "'":
                    if idx + 1 < n and s[idx + 1] == "'":
                        buf.append("'")
                        idx += 2
                    else:
                        idx += 1
                        break
                else:
                    buf.append(s[idx])
                    idx += 1
            return "".join(buf)
        st = idx
        while idx < n and s[idx] not in "(),:;":
            idx += 1
        return s[st:idx]

    def skip_bl() -> None:
        nonlocal idx
        if idx < n and s[idx] == ":":
            idx += 1
            while idx < n and s[idx] not in "(),;":
                idx += 1

    def parse() -> set[str]:
        nonlocal idx
        if idx < n and s[idx] == "(":
            idx += 1
            leaves: set[str] = set()
            while True:
                leaves |= parse()
                if idx < n and s[idx] == ",":
                    idx += 1
                elif idx < n and s[idx] == ")":
                    idx += 1
                    break
                else:
                    raise ValueError(f"Malformed Newick at index {idx}: {s[idx:idx+20]!r}")
            read_lbl()
            skip_bl()
            if 1 < len(leaves) < n_tot - 1:
                cf = frozenset(leaves)
                comp = all_names - cf
                splits.add(min(cf, comp, key=lambda x: (len(x), sorted(x))))
            return leaves
        lbl = read_lbl()
        skip_bl()
        return {lbl}

    parse()
    return splits


def test_encode_aligned_matrix_distinguishes_gaps_and_ambiguity():
    dna = encode_aligned_matrix_uint8(["ACGT-.NR?"], "dna", distinguish_ambiguous=True)
    assert dna.tolist() == [[0, 1, 2, 3, 4, 4, 5, 5, 5]]

    # Backward-compatible default still collapses gaps and ambiguity to S
    dna_legacy = encode_aligned_matrix_uint8(["ACGT-.NR?"], "dna")
    assert dna_legacy.tolist() == [[0, 1, 2, 3, 4, 4, 4, 4, 4]]

    prot = encode_aligned_matrix_uint8(["AC-.XBZU?"], "protein", distinguish_ambiguous=True)
    assert prot.tolist() == [[0, 1, 20, 20, 21, 21, 21, 21, 21]]


def test_gap_only_encoding_identical_with_distinguish_ambiguous():
    """For clean alignments containing only canonical residues and explicit gaps, encoding is byte-identical."""
    dna_seqs = ["ACGT--TGCA", "AC.TGGTG-A"]
    assert np.array_equal(
        encode_aligned_matrix_uint8(dna_seqs, "dna", distinguish_ambiguous=True),
        encode_aligned_matrix_uint8(dna_seqs, "dna", distinguish_ambiguous=False),
    )
    prot_seqs = ["ACDEFG--HIK", "AC.EFG--HIK"]
    assert np.array_equal(
        encode_aligned_matrix_uint8(prot_seqs, "protein", distinguish_ambiguous=True),
        encode_aligned_matrix_uint8(prot_seqs, "protein", distinguish_ambiguous=False),
    )


def test_gap_free_internal_dna_ambiguity_does_not_activate_indel_model():
    cl = Cladon(device="cpu")
    rng = np.random.default_rng(1234)
    bases = np.array(list("ACGT"))
    root = rng.integers(0, 4, size=600)

    def mut(seq, rate):
        out = seq.copy()
        m = rng.random(len(out)) < rate
        out[m] = (out[m] + rng.integers(1, 4, size=int(m.sum()))) % 4
        return out

    # True split: ((A, B), (C, D)) with weak substitution signal, zero real gaps
    n_ab = mut(root, 0.004)
    n_cd = mut(root, 0.004)
    sA = list("".join(bases[mut(n_ab, 0.015)]))
    sB = list("".join(bases[mut(n_ab, 0.015)]))
    sC = list("".join(bases[mut(n_cd, 0.015)]))
    sD = list("".join(bases[mut(n_cd, 0.015)]))
    # Non-sisters A and C share internal N / IUPAC / ? masked windows (sequencing dropout, NOT deletions)
    for k, ch in enumerate(["N", "N", "?", "N", "?", "N", "N", "N", "?", "N", "N", "N"]):
        pos = 40 + k * 40
        sA[pos : pos + 3] = [ch] * 3
        sC[pos : pos + 3] = [ch] * 3
    aln = [("A", "".join(sA)), ("B", "".join(sB)), ("C", "".join(sC)), ("D", "".join(sD))]

    t_on = cl.infer_tree(aln, alphabet="dna", use_indel_model=True)
    t_off = cl.infer_tree(aln, alphabet="dna", use_indel_model=False)
    assert t_on.stats["used_indel"] == 0
    assert t_on.newick == t_off.newick
    assert math.isclose(t_on.loglik, t_off.loglik, rel_tol=1e-12, abs_tol=1e-9)
    assert _splits_from_newick(t_on.newick, frozenset({"A", "B", "C", "D"})) == {frozenset({"A", "B"})}


def test_gap_free_internal_protein_ambiguity_does_not_activate_indel_model():
    cl = Cladon(device="cpu")
    rng = np.random.default_rng(5678)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWY"))
    root = rng.integers(0, 20, size=250)

    def mut(seq, rate):
        out = seq.copy()
        m = rng.random(len(out)) < rate
        out[m] = (out[m] + rng.integers(1, 20, size=int(m.sum()))) % 20
        return out

    n_ab = mut(root, 0.02)
    n_cd = mut(root, 0.02)
    sA = list("".join(aa[mut(n_ab, 0.08)]))
    sB = list("".join(aa[mut(n_ab, 0.08)]))
    sC = list("".join(aa[mut(n_cd, 0.08)]))
    sD = list("".join(aa[mut(n_cd, 0.08)]))
    for k, ch in enumerate(["X", "B", "Z", "U", "X", "?", "X", "X"]):
        pos = 20 + k * 25
        sA[pos : pos + 2] = [ch] * 2
        sC[pos : pos + 2] = [ch] * 2
    aln = [("A", "".join(sA)), ("B", "".join(sB)), ("C", "".join(sC)), ("D", "".join(sD))]

    t_on = cl.infer_tree(aln, alphabet="protein", use_indel_model=True)
    t_off = cl.infer_tree(aln, alphabet="protein", use_indel_model=False)
    assert t_on.stats["used_indel"] == 0
    assert t_on.newick == t_off.newick
    assert math.isclose(t_on.loglik, t_off.loglik, rel_tol=1e-12, abs_tol=1e-9)


def test_mixed_real_indels_and_internal_ambiguity_preserves_true_indel_signal():
    """Positive control (fails on main): real shared deletions in (A, B) still drive topology while shared N masks in (A, C) do not."""
    cl = Cladon(device="cpu")
    rng = np.random.default_rng(9012)
    bases = np.array(list("ACGT"))
    root = rng.integers(0, 4, size=400)
    # Identical substitution sequences so topology depends strictly on true deletions in (A, B)
    sA = list("".join(bases[root]))
    sB = list("".join(bases[root]))
    sC = list("".join(bases[root]))
    sD = list("".join(bases[root]))
    # 3 real shared biological deletions in sister pair (A, B)
    for pos in (30, 80, 130):
        sA[pos : pos + 2] = ["-"] * 2
        sB[pos : pos + 2] = ["-"] * 2
    # 10 non-phylogenetic shared N-masked windows in non-sisters (A, C)
    for k in range(10):
        pos = 170 + k * 20
        sA[pos : pos + 2] = ["N"] * 2
        sC[pos : pos + 2] = ["N"] * 2
    aln = [("A", "".join(sA)), ("B", "".join(sB)), ("C", "".join(sC)), ("D", "".join(sD))]

    tr = cl.infer_tree(aln, alphabet="dna", use_indel_model=True)
    assert tr.stats["used_indel"] == 1
    assert _splits_from_newick(tr.newick, frozenset({"A", "B", "C", "D"})) == {frozenset({"A", "B"})}


def test_mixed_column_with_gaps_and_ambiguity_codes_n_as_missing():
    """Mixed columns containing canonical bases, explicit '-', and 'N' treat 'N' identically to '?' (missing, state 2)."""
    cl = Cladon(device="cpu")
    rng = np.random.default_rng(31415)
    bases = np.array(list("ACGT"))
    root = rng.integers(0, 4, size=300)

    def mut(seq, rate):
        out = seq.copy()
        m = rng.random(len(out)) < rate
        out[m] = (out[m] + rng.integers(1, 4, size=int(m.sum()))) % 4
        return out

    n_ab = mut(root, 0.01)
    n_cd = mut(root, 0.01)
    seqs = [
        list("".join(bases[mut(n_ab, 0.03)])),
        list("".join(bases[mut(n_ab, 0.03)])),
        list("".join(bases[mut(n_cd, 0.03)])),
        list("".join(bases[mut(n_cd, 0.03)])),
        list("".join(bases[mut(n_cd, 0.03)])),
    ]
    # Shared columns mixing real deletions in taxa 0,1 and N/missing in taxon 2, with taxa 3,4 present
    for pos in (40, 90, 140, 190):
        seqs[0][pos : pos + 3] = ["-"] * 3
        seqs[1][pos : pos + 3] = ["-"] * 3
        seqs[2][pos : pos + 3] = ["N"] * 3
    # Pure ambiguity column (no gaps, one N)
    seqs[2][240:245] = ["N"] * 5

    aln_n = [(f"T{i}", "".join(seqs[i])) for i in range(5)]
    aln_q = [(nm, s.replace("N", "?")) for nm, s in aln_n]

    tr_n = cl.infer_tree(aln_n, alphabet="dna", use_indel_model=True)
    tr_q = cl.infer_tree(aln_q, alphabet="dna", use_indel_model=True)
    assert tr_n.stats["used_indel"] == 1
    assert tr_n.newick == tr_q.newick
    assert math.isclose(tr_n.loglik, tr_q.loglik, rel_tol=1e-12, abs_tol=1e-9)
