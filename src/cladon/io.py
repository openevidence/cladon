"""Canonical sequence I/O, SHA-256 deduplication, 64-bit vectorized encoding, ORF detection, and Eulerian decoys."""
from __future__ import annotations
import contextlib
import hashlib
import io
import math
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
AA_TO_IDX = {c: i for i, c in enumerate(AA_ALPHABET)}
DNA_ALPHABET = "ACGT"
DNA_TO_IDX = {"A": 0, "C": 1, "G": 2, "T": 3, "U": 3}

# Precomputed 256-entry ASCII lookup tables for vectorized C-speed sequence encoding (zero Python char loops!)
_AA_LUT = np.full(256, 20, dtype=np.uint8)
for _ch, _idx in AA_TO_IDX.items():
    _AA_LUT[ord(_ch)] = _idx
    _AA_LUT[ord(_ch.lower())] = _idx

_DNA_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _idx in DNA_TO_IDX.items():
    _DNA_LUT[ord(_ch)] = _idx
    _DNA_LUT[ord(_ch.lower())] = _idx

# Aligned-matrix lookup tables separating explicit gaps ('-', '.' -> S) from ambiguous/missing characters (-> S + 1)
_AA_ALN_LUT = _AA_LUT.copy()
_AA_ALN_LUT[_AA_ALN_LUT == 20] = 21
_AA_ALN_LUT[ord("-")] = 20
_AA_ALN_LUT[ord(".")] = 20

_DNA_ALN_LUT = _DNA_LUT.copy()
_DNA_ALN_LUT[_DNA_ALN_LUT == 4] = 5
_DNA_ALN_LUT[ord("-")] = 4
_DNA_ALN_LUT[ord(".")] = 4

# Standard 3Di alphabet (matches Foldseek alphabetical ACDEFGHIKLMNPQRSTVWY order)
_3DI_LUT = _AA_LUT


class _PrefixReader(io.RawIOBase):
    """Prepend sniffed header bytes ahead of an open binary stream (e.g. short-read pipe)."""

    def __init__(self, prefix: bytes, stream: io.BufferedIOBase) -> None:
        self._prefix = prefix
        self._pos = 0
        self._stream = stream

    def readable(self) -> bool:
        return True

    def readinto(self, b: bytearray | memoryview) -> int:
        mv = memoryview(b).cast("B")
        if self._pos < len(self._prefix):
            n = min(len(mv), len(self._prefix) - self._pos)
            mv[:n] = self._prefix[self._pos : self._pos + n]
            self._pos += n
            return n
        data = self._stream.read(len(mv))
        if not data:
            return 0
        n = len(data)
        mv[:n] = data
        return n


def parse_fasta(path: str | os.PathLike[str]) -> List[Tuple[str, str]]:
    records: List[Tuple[str, str]] = []
    cur_name = None
    buf: List[str] = []
    with contextlib.ExitStack() as stack:
        fb = stack.enter_context(open(path, "rb"))
        head = fb.peek(2)[:2]
        stream: io.BufferedIOBase = fb
        if len(head) < 2:
            head = fb.read(2)
            while len(head) < 2:
                more = fb.read(2 - len(head))
                if not more:
                    break
                head += more
            stream = io.BufferedReader(_PrefixReader(head, fb))
        if head == b"\x1f\x8b":
            import gzip

            bin_stream = stack.enter_context(gzip.GzipFile(fileobj=stream, mode="rb"))
        else:
            bin_stream = stream
        f = stack.enter_context(io.TextIOWrapper(bin_stream, encoding="utf-8", errors="replace"))
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(buf)))
                parts = line[1:].strip().split()
                cur_name = parts[0] if parts else ""
                buf = []
            else:
                buf.append(line)
        if cur_name is not None:
            records.append((cur_name, "".join(buf)))
    return records


def write_fasta(path: str | os.PathLike[str], records: Sequence[Tuple[str, str]], wrap: int = 80) -> None:
    """Write FASTA records as plain UTF-8 text (including for *.gz output paths)."""
    with open(path, "w", encoding="utf-8") as f:
        for name, seq in records:
            f.write(f">{name}\n")
            if wrap > 0:
                for i in range(0, len(seq), wrap):
                    f.write(seq[i : i + wrap] + "\n")
            else:
                f.write(seq + "\n")


def detect_alphabet(seqs: Sequence[str]) -> str:
    """Detect whether sequences are 'dna', 'rna', or 'protein' from full-input character composition.
    Scans all sequences and positions (exact row- and column-order invariance), excludes gap and
    unknown symbols ('-', '.', '*', '?', whitespace, 'X') from the denominator, and classifies as
    DNA/RNA iff canonical nucleotide bases (A/C/G/T/U/N) comprise >= 90% of remaining letters
    (so X-masked DNA is detected as 'dna' while peptides lacking E/F/I/L/P/Q remain 'protein')."""
    nuc = 0
    u_cnt = 0
    t_cnt = 0
    tot = 0
    for s in seqs:
        u = s.upper()
        n_a = u.count("A")
        n_c = u.count("C")
        n_g = u.count("G")
        n_t = u.count("T")
        n_u = u.count("U")
        n_n = u.count("N")
        nuc += n_a + n_c + n_g + n_t + n_u + n_n
        u_cnt += n_u
        t_cnt += n_t
        skip = (
            u.count("-") + u.count(".") + u.count("*") + u.count("?")
            + u.count(" ") + u.count("\t") + u.count("\r") + u.count("\n")
            + u.count("X")
        )
        tot += len(u) - skip
    if tot <= 0:
        return "protein"
    if nuc / tot >= 0.90:
        return "rna" if u_cnt > t_cnt else "dna"
    return "protein"

def _revcomp_clean_dna(seq: str) -> str:
    return seq.translate(str.maketrans("ACGTUacgtuMRWSYKVHDBmrwsykvhdb", "TGCAAtgcaaKYWSRMBDHVkywsrmbdhv"))[::-1]


def detect_coding_orf(seqs: Sequence[str], alpha: float = 0.01) -> Tuple[bool, int, float]:
    """
    Single-law non-coding ORF null test across all 6 reading frames
    (forward frames 0, 1, 2 and reverse-complement frames 3, 4, 5 representing RC + 0, 1, 2):
    Combines the 1st-order Markov dinucleotide stop rate p_stop with the empirical out-of-frame
    stop rate p_other via p_eff = min(0.5, max(p_stop, p_other)) and applies the 6-frame union
    bound p = min(1, 6 * (1 - p_eff)^m_med) across the median length of all testable unique
    sequences (>= 20 internal codons), requiring 100% of testable sequences to be stop-free.
    Returns (is_coding, best_frame_0_to_5, p_value), where frame >= 3 denotes reverse-complement frame (frame - 3).
    """
    cleaned = [s.replace("-", "").replace(".", "").upper().replace("U", "T") for s in seqs]
    uniq_fwd = sorted({s for s in cleaned if len(s) >= 60})
    if len(uniq_fwd) < 2:
        return False, 0, 1.0
    uniq_rc = sorted(_revcomp_clean_dna(s) for s in uniq_fwd)
    rc_canon = (uniq_rc < uniq_fwd)
    stops = {"TAA", "TAG", "TGA"}

    def eval_strand(uniq_s, frame_offset: int):
        # 1st-order Markov dinucleotide model (captures TA/TG/CpG suppression in vertebrate non-coding DNA!)
        bidx = {"A": 0, "C": 1, "G": 2, "T": 3}
        mono = [0, 0, 0, 0]
        di = [[0, 0, 0, 0] for _ in range(4)]
        for s in uniq_s:
            prev = -1
            for ch in s:
                cur = bidx.get(ch, -1)
                if cur >= 0:
                    mono[cur] += 1
                    if prev >= 0:
                        di[prev][cur] += 1
                prev = cur
        tot = sum(mono)
        if tot < 120:
            return []
        pT = mono[3] / tot
        def trans(a: int, b: int) -> float:
            sa = sum(di[a])
            return (di[a][b] / sa) if sa > 0 else 0.0
        p_stop = pT * (trans(3, 0) * (trans(0, 0) + trans(0, 2)) + trans(3, 2) * trans(2, 0))
        if p_stop <= 1e-4 or p_stop >= 0.5:
            return []


        cands = []
        for f in (0, 1, 2):
            # Collect testable sequences (internal >= 20 codons) FIRST so short <63-nt fragments never break the denominator!
            n_testable = 0
            n_ok = 0
            lens_ok = []
            other_stops = 0
            other_codons = 0
            for s in uniq_s:
                sub = s[f:]
                nc = len(sub) // 3
                internal = max(0, nc - 1)
                if internal < 20:
                    continue
                n_testable += 1
                has_stop = False
                for i in range(internal):
                    if sub[3 * i : 3 * i + 3] in stops:
                        has_stop = True
                        break
                if has_stop:
                    continue
                n_ok += 1
                lens_ok.append(internal)
                for fo in (0, 1, 2):
                    if fo == f:
                        continue
                    sub_o = s[fo:]
                    int_o = max(0, (len(sub_o) // 3) - 1)
                    other_codons += int_o
                    for i in range(int_o):
                        if sub_o[3 * i : 3 * i + 3] in stops:
                            other_stops += 1
            if n_testable < 1 or n_ok < n_testable or not lens_ok:
                continue
            lens_ok.sort()
            m_med = lens_ok[len(lens_ok) // 2]
            p_other = (other_stops / other_codons) if other_codons > 0 else 0.0
            p_eff = min(0.5, max(p_stop, p_other))
            p_val = min(1.0, 6.0 * math.exp(m_med * math.log(max(1e-12, 1.0 - p_eff))))
            frac = n_ok / n_testable
            is_canon_strand = (frame_offset == 3) if rc_canon else (frame_offset == 0)
            cands.append((p_val, -other_stops, -frac, -m_med, 0 if is_canon_strand else 1, f, frame_offset + f))
        return cands

    all_cands = eval_strand(uniq_fwd, 0) + eval_strand(uniq_rc, 3)
    if not all_cands:
        return False, 0, 1.0
    all_cands.sort()
    best_p, _, _, _, _, _, best_f = all_cands[0]
    return (best_p <= alpha), best_f, best_p

@dataclass
class CanonicalDataset:
    alphabet: str                     # 'protein', 'dna', or 'rna'
    orig_names: List[str]
    orig_seqs: List[str]              # ungapped uppercase (canonicalized to T internally for dna/rna)
    unique_seqs: List[str]            # canonically sorted unique ungapped sequences
    unique_names: List[str]           # canonical representative name per unique seq
    unique_hashes: List[bytes]        # SHA-256 digest per unique seq
    orig_to_unique: List[int]         # maps original index -> unique index
    unique_to_origs: List[List[int]]  # maps unique index -> list of original indices (sorted by name)


def canonicalize_sequences(records: Sequence[Tuple[str, str]], alphabet: str = "auto") -> CanonicalDataset:
    orig_names = [r[0] for r in records]
    orig_seqs = [r[1].replace("-", "").replace(".", "").upper() for r in records]
    if alphabet == "auto":
        alphabet = detect_alphabet(orig_seqs)
    if alphabet in ("dna", "rna"):
        orig_seqs = [s.replace("U", "T") for s in orig_seqs]

    groups: Dict[str, List[int]] = {}
    for idx, s in enumerate(orig_seqs):
        groups.setdefault(s, []).append(idx)

    items = []
    for s, idxs in groups.items():
        h = hashlib.sha256(s.encode("ascii", errors="replace")).digest()
        idxs_sorted = sorted(idxs, key=lambda i: (orig_names[i], i))
        items.append((h, len(s), s, idxs_sorted))
    items.sort(key=lambda x: (x[0], x[1], x[2]))

    unique_seqs = [x[2] for x in items]
    unique_hashes = [x[0] for x in items]
    unique_to_origs = [x[3] for x in items]
    unique_names = [orig_names[idxs[0]] for idxs in unique_to_origs]

    orig_to_unique = [0] * len(orig_seqs)
    for uid, idxs in enumerate(unique_to_origs):
        for oi in idxs:
            orig_to_unique[oi] = uid

    return CanonicalDataset(
        alphabet=alphabet,
        orig_names=orig_names,
        orig_seqs=orig_seqs,
        unique_seqs=unique_seqs,
        unique_names=unique_names,
        unique_hashes=unique_hashes,
        orig_to_unique=orig_to_unique,
        unique_to_origs=unique_to_origs,
    )


def encode_flat_uint8(seqs: Sequence[str], alphabet: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized C-speed sequence encoding into contiguous uint8 array with 64-bit offsets
    (eliminating signed 32-bit overflow past 2.14B residues and O(N*L) Python loops).
    """
    is_nuc = alphabet in ("dna", "rna")
    lut = _DNA_LUT if is_nuc else _AA_LUT
    n = len(seqs)
    offsets = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        return offsets, np.zeros(0, dtype=np.uint8)
    lens = np.fromiter((len(s) for s in seqs), dtype=np.int64, count=n)
    np.cumsum(lens, out=offsets[1:])
    tot = int(offsets[-1])
    if tot == 0:
        return offsets, np.zeros(0, dtype=np.uint8)
    joined = "".join(seqs).encode("ascii", errors="replace")
    raw = np.frombuffer(joined, dtype=np.uint8)
    flat = np.ascontiguousarray(lut[raw], dtype=np.uint8)
    return offsets, flat


def encode_aligned_matrix_uint8(
    seqs: Sequence[str], alphabet: str, distinguish_ambiguous: bool = False
) -> np.ndarray:
    """Vectorized [N, M] aligned uint8 state encoding (0..S-1 canonical; S=gap; S+1=ambiguous if requested)."""
    N = len(seqs)
    M = len(seqs[0]) if N > 0 else 0
    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=np.uint8)
    is_nuc = alphabet in ("dna", "rna")
    if distinguish_ambiguous:
        lut = _DNA_ALN_LUT if is_nuc else _AA_ALN_LUT
    else:
        lut = _DNA_LUT if is_nuc else _AA_LUT
    out = np.empty((N, M), dtype=np.uint8)
    table = lut.tobytes()
    for i, s in enumerate(seqs):
        if len(s) != M:
            raise ValueError("Aligned sequences must have equal length")
        out[i] = np.frombuffer(s.encode("ascii", errors="replace").translate(table), dtype=np.uint8)
    return out


def encode_struct_3di_flat(
    unique_names: Sequence[str],
    unique_seqs: Sequence[str],
    offsets: np.ndarray,
    struct_3di: Dict[str, str],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build sharp structural 3Di probability rows [tot, 20] + per-sequence mask [N] from
    user-supplied experimental/AlphaFold 3Di sequences (Foldseek 20-letter 3Di alphabet).
    Sequences present in `struct_3di` (matching length) receive sharp 0.99 one-hot rows;
    absent sequences are marked False so the encoder supplies predicted soft 3Di for them.
    """
    N = len(unique_seqs)
    tot = int(offsets[-1])
    q3_override = np.zeros((tot, 20), dtype=np.float32)
    has_override = np.zeros(N, dtype=bool)
    for u, (nm, sq) in enumerate(zip(unique_names, unique_seqs)):
        s3 = struct_3di.get(nm)
        if s3 is None:
            continue
        s3_clean = s3.replace("-", "").replace(".", "").upper()
        if len(s3_clean) != len(sq):
            raise ValueError(
                f"3Di sequence length mismatch for '{nm}': expected {len(sq)}, got {len(s3_clean)}."
            )
        st, en = int(offsets[u]), int(offsets[u + 1])
        idx = _3DI_LUT[np.frombuffer(s3_clean.encode("ascii", errors="replace"), dtype=np.uint8)]
        rows = np.full((en - st, 20), 0.01 / 20.0, dtype=np.float32)
        valid = idx < 20
        rows[valid, idx[valid]] += 0.99
        rows[~valid] = 0.05
        q3_override[st:en] = rows
        has_override[u] = True
    return q3_override, has_override


def diresidue_euler_shuffle(seq: str, seed_bytes: bytes) -> str:
    """
    Deterministic Altschul-Erickson (1985) exact di-residue / dinucleotide-preserving Eulerian shuffle,
    seeded strictly by SHA-256(seq).
    """
    n = len(seq)
    if n <= 3:
        return seq[::-1]
    seed = int.from_bytes(seed_bytes[:8], "little")
    rng = np.random.default_rng(seed)

    adj: Dict[str, List[str]] = {}
    for i in range(n - 1):
        adj.setdefault(seq[i], []).append(seq[i + 1])

    last_char = seq[-1]
    rev_adj: Dict[str, set] = {}
    for u, nbrs in adj.items():
        for v in nbrs:
            rev_adj.setdefault(v, set()).add(u)

    tree_edge: Dict[str, str] = {}
    visited = {last_char}
    queue = [last_char]
    while queue:
        v = queue.pop(0)
        preds = sorted(rev_adj.get(v, ()))
        rng.shuffle(preds)
        for u in preds:
            if u not in visited:
                visited.add(u)
                tree_edge[u] = v
                queue.append(u)

    ordered: Dict[str, List[str]] = {}
    for u, nbrs in adj.items():
        rem = list(nbrs)
        te = tree_edge.get(u)
        if te is not None and te in rem:
            rem.remove(te)
            rng.shuffle(rem)
            rem.append(te)
        else:
            rng.shuffle(rem)
        ordered[u] = rem

    out = [seq[0]]
    cur = seq[0]
    pos = {u: 0 for u in ordered}
    while cur in ordered and pos[cur] < len(ordered[cur]):
        nxt = ordered[cur][pos[cur]]
        pos[cur] += 1
        out.append(nxt)
        cur = nxt
    if len(out) == n:
        return "".join(out)

    rem_edges = {u: list(v) for u, v in adj.items()}
    for u in rem_edges:
        rng.shuffle(rem_edges[u])
    stk = [seq[0]]
    path: List[str] = []
    while stk:
        u = stk[-1]
        if rem_edges.get(u):
            stk.append(rem_edges[u].pop())
        else:
            path.append(stk.pop())
    path.reverse()
    return "".join(path)
