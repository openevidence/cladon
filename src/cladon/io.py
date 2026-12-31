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

# Exact 4-bit IUPAC nucleotide bitmasks encoded as 16 + mask (A=1, C=2, G=4, T/U=8)
_DNA_IUPAC_MASK = {
    "M": 3,   # A|C
    "R": 5,   # A|G
    "S": 6,   # C|G
    "V": 7,   # A|C|G
    "W": 9,   # A|T
    "Y": 10,  # C|T
    "H": 11,  # A|C|T
    "K": 12,  # G|T
    "D": 13,  # A|G|T
    "B": 14,  # C|G|T
}
_DNA_IUPAC_LUT = _DNA_LUT.copy()
for _ch, _mk in _DNA_IUPAC_MASK.items():
    _DNA_IUPAC_LUT[ord(_ch)] = 16 + _mk
    _DNA_IUPAC_LUT[ord(_ch.lower())] = 16 + _mk

_DNA_ALN_LUT = _DNA_LUT.copy()
_DNA_ALN_LUT[_DNA_ALN_LUT == 4] = 5
_DNA_ALN_LUT[ord("-")] = 4
_DNA_ALN_LUT[ord(".")] = 4

_DNA_IUPAC_ALN_LUT = _DNA_ALN_LUT.copy()
for _ch, _mk in _DNA_IUPAC_MASK.items():
    _DNA_IUPAC_ALN_LUT[ord(_ch)] = 16 + _mk
    _DNA_IUPAC_ALN_LUT[ord(_ch.lower())] = 16 + _mk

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


def _open_text_input(path: str | os.PathLike[str], stack: contextlib.ExitStack) -> io.TextIOBase:
    """Open a local path, gzipped file/FIFO, or '-' stdin as UTF-8-SIG text (lazy gzip import)."""
    import sys
    if str(path) == "-":
        raw_in = sys.stdin.buffer
        head = raw_in.read(2)
        while len(head) < 2:
            more = raw_in.read(2 - len(head))
            if not more:
                break
            head += more
        stream: io.BufferedIOBase = io.BufferedReader(_PrefixReader(head, raw_in))
        if head == b"\x1f\x8b":
            import gzip
            bin_stream = stack.enter_context(gzip.GzipFile(fileobj=stream, mode="rb"))
        else:
            bin_stream = stream
        # Detach TextIOWrapper before exit so sys.stdin.buffer is never closed!
        wrapper = io.TextIOWrapper(bin_stream, encoding="utf-8-sig", errors="replace")
        stack.callback(wrapper.detach)
        return wrapper

    fb = stack.enter_context(open(path, "rb"))
    head = fb.peek(2)[:2]
    stream = fb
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
    return stack.enter_context(io.TextIOWrapper(bin_stream, encoding="utf-8-sig", errors="replace"))


def _open_text_output(path: str | os.PathLike[str], stack: contextlib.ExitStack):
    """Open a local path, real gzip (*.gz), or '-' stdout for UTF-8 text writing."""
    import sys
    s = str(path)
    if s == "-":
        return sys.stdout
    if s.lower().endswith(".gz"):
        import gzip
        return stack.enter_context(gzip.open(path, "wt", encoding="utf-8"))
    return stack.enter_context(open(path, "w", encoding="utf-8"))


ALPHABETS = ("auto", "protein", "dna", "rna", "codon")


def check_alphabet(alphabet: str, allowed: Sequence[str] = ALPHABETS) -> str:
    if alphabet not in allowed:
        raise ValueError(f"Unknown alphabet {alphabet!r}; choose from {', '.join(allowed)}.")
    return alphabet


def check_device(device: str) -> str:
    """auto, cpu, cuda, cuda:<index> or cpp_lite."""
    if device in ("auto", "cpu", "cuda", "cpp_lite") or (device.startswith("cuda:") and device[5:].isdigit()):
        return device
    raise ValueError(f"Unknown device {device!r}; choose auto, cpu, cuda, cuda:<index> or cpp_lite.")


def write_json(path: str | os.PathLike[str], value: object) -> None:
    """Standard JSON (numbers that are not finite become null) to a file, real gzip for *.gz, or stdout for '-'."""
    import json

    def clean(x: object) -> object:
        if isinstance(x, dict):
            return {str(k): clean(v) for k, v in x.items()}
        if isinstance(x, (list, tuple)):
            return [clean(v) for v in x]
        if isinstance(x, np.generic):
            x = x.item()
        return None if isinstance(x, float) and not math.isfinite(x) else x

    text = json.dumps(clean(value), indent=2, allow_nan=False)
    with contextlib.ExitStack() as stack:
        _open_text_output(path, stack).write(text + "\n")


def write_text(path: str | os.PathLike[str], text: str) -> None:
    with contextlib.ExitStack() as stack:
        _open_text_output(path, stack).write(text)


def _parse_fasta_lines(lines: Sequence[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Unified FASTA line parser preserving exact full headers, leading-space headers, and UTF-8 BOM safety."""
    records: List[Tuple[str, str]] = []
    full_headers: List[str] = []
    name: Optional[str] = None
    full_hdr: Optional[str] = None
    seq_parts: List[str] = []
    for raw in lines:
        line = raw.lstrip("\ufeff").strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                records.append((name, "".join(seq_parts)))
                full_headers.append(full_hdr if full_hdr is not None else name)
            hdr = line[1:].strip()
            full_hdr = hdr
            name = hdr.split()[0] if hdr else ""
            seq_parts = []
        elif name is not None:
            seq_parts.append("".join(line.split()))
        elif not line.startswith(";"):
            hint = " This looks like FASTQ; convert it to FASTA first." if line.startswith("@") else ""
            raise ValueError(f"Not FASTA: text before the first '>' header: {line[:40]!r}.{hint}")
    if name is not None:
        records.append((name, "".join(seq_parts)))
        full_headers.append(full_hdr if full_hdr is not None else name)
    return records, full_headers


def parse_fasta_with_headers(path: str | os.PathLike[str]) -> Tuple[List[Tuple[str, str]], List[str]]:
    """Parse FASTA (plain, .gz, or '-' stdin) returning (records, full_headers_before_whitespace)."""
    with contextlib.ExitStack() as stack:
        f = _open_text_input(path, stack)
        return _parse_fasta_lines(f.readlines())


def parse_fasta(path: str | os.PathLike[str]) -> List[Tuple[str, str]]:
    """Parse a FASTA file (plain, .gz, or '-' stdin) into a list of (name, sequence) tuples."""
    return parse_fasta_with_headers(path)[0]


def write_fasta(path: str | os.PathLike[str], records: Sequence[Tuple[str, str]], wrap: int = 80) -> None:
    """Write FASTA records as UTF-8 text, real gzip when path ends with .gz, or stdout for '-'."""
    with contextlib.ExitStack() as stack:
        f = _open_text_output(path, stack)
        for name, seq in records:
            f.write(f">{name}\n")
            if wrap > 0:
                for i in range(0, len(seq), wrap):
                    f.write(seq[i : i + wrap] + "\n")
            else:
                f.write(seq + "\n")


def _detect_alignment_format(path: str | os.PathLike[str], lines: Sequence[str]) -> str:
    s = str(path).lower()
    if s.endswith(".gz"):
        s = s[:-3]
    for ext, fmt in (
        (".phy", "phylip"), (".phylip", "phylip"),
        (".nex", "nexus"), (".nexus", "nexus"), (".nxs", "nexus"),
        (".sto", "stockholm"), (".sth", "stockholm"), (".stockholm", "stockholm"),
        (".aln", "clustal"), (".clustal", "clustal"), (".clustalw", "clustal"),
        (".a3m", "a3m"),
    ):
        if s.endswith(ext):
            return fmt
    for raw in lines:
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith(">"):
            return "fasta"
        up = ln.upper()
        if up.startswith("#NEXUS"):
            return "nexus"
        if ln.startswith("# STOCKHOLM"):
            return "stockholm"
        if up.startswith("CLUSTAL") or up.startswith("MUSCLE"):
            return "clustal"
        parts = ln.split()
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return "phylip"
        break
    return "fasta"


def _parse_phylip_lines(lines: Sequence[str]) -> List[Tuple[str, str]]:
    import re
    raw = [ln.rstrip("\r\n") for ln in lines]
    h_idx = next((i for i, ln in enumerate(raw) if ln.strip()), None)
    if h_idx is None:
        return []
    hdr = raw[h_idx].strip().split()
    if len(hdr) < 2 or not (hdr[0].isdigit() and hdr[1].isdigit()):
        raise ValueError("Invalid PHYLIP header (expected '<n_taxa> <n_sites>')")
    n_taxa, n_sites = int(hdr[0]), int(hdr[1])
    if n_taxa <= 0 or n_sites < 0:
        raise ValueError(f"Invalid PHYLIP dimensions: {n_taxa} {n_sites}")

    blocks: List[List[str]] = []
    cur_blk: List[str] = []
    for ln in raw[h_idx + 1:]:
        if ln.strip():
            cur_blk.append(ln)
        elif cur_blk:
            blocks.append(cur_blk)
            cur_blk = []
    if cur_blk:
        blocks.append(cur_blk)

    non_empty = [ln for blk in blocks for ln in blk]
    if len(non_empty) < n_taxa:
        raise ValueError(f"Truncated PHYLIP alignment (header declared {n_taxa} taxa, found {len(non_empty)} lines)")

    _SEQ_ONLY_RE = re.compile(r"^[A-Za-z\-\.\*\?]+$")
    _ACGT_RE = re.compile(r"^[ACGTUNacgtun\-\.]+$")

    def _split_taxon_line(ln: str, strict10: bool = False) -> Tuple[str, str]:
        if strict10:
            if len(ln) > 10 and not ln[:10].isspace():
                nm10 = ln[:10].strip()
                sq10 = "".join(ln[10:].split())
                if nm10 and sq10 and _SEQ_ONLY_RE.match(sq10):
                    return nm10, sq10
            return "", ""
        stripped = ln.strip()
        parts = stripped.split(None, 1)
        if len(parts) == 2:
            return parts[0], "".join(parts[1].split())
        if len(ln) > 10 and not ln[:10].isspace():
            nm10 = ln[:10].strip()
            sq10 = "".join(ln[10:].split())
            if nm10 and sq10 and _SEQ_ONLY_RE.match(sq10):
                return nm10, sq10
        return parts[0], ""

    def _try_interleaved(all_lines: List[str], strict10: bool = False) -> Optional[List[Tuple[str, str]]]:
        if len(all_lines) < n_taxa or (len(all_lines) % n_taxa) != 0:
            return None
        first = [_split_taxon_line(ln, strict10=strict10) for ln in all_lines[:n_taxa]]
        if any((not nm) or (not sq) or (not _SEQ_ONLY_RE.match(sq)) for nm, sq in first):
            return None
        if len({len(sq) for _, sq in first}) != 1:
            return None
        names = [nm for nm, _ in first]
        seqs: List[List[str]] = [[sq] for _, sq in first]
        idx = n_taxa
        while idx < len(all_lines):
            if idx + n_taxa > len(all_lines):
                return None
            blk_lines = [all_lines[idx + t].strip() for t in range(n_taxa)]
            idx += n_taxa
            tok_rows = [ln.split() for ln in blk_lines]
            all_repeat_names = all(
                len(toks) > 1 and toks[0] == names[t] and _SEQ_ONLY_RE.match("".join(toks[1:]))
                for t, toks in enumerate(tok_rows)
            )
            full_pieces = ["".join(toks) for toks in tok_rows]
            full_ok = all(p and _SEQ_ONLY_RE.match(p) for p in full_pieces) and len({len(p) for p in full_pieces}) == 1
            if all_repeat_names:
                strip_pieces = ["".join(toks[1:]) for toks in tok_rows]
                strip_ok = all(p and _SEQ_ONLY_RE.match(p) for p in strip_pieces) and len({len(p) for p in strip_pieces}) == 1
                rem_sites = n_sites - sum(len(x) for x in seqs[0])
                rem_blks = (len(all_lines) - idx) // n_taxa + 1
                if strip_ok and (not full_ok or (len(strip_pieces[0]) * rem_blks == rem_sites and len(full_pieces[0]) * rem_blks != rem_sites)):
                    pieces = strip_pieces
                elif full_ok and (len(full_pieces[0]) * rem_blks == rem_sites):
                    pieces = full_pieces
                elif strip_ok and not all(_ACGT_RE.match(nm) for nm in names):
                    pieces = strip_pieces
                elif full_ok:
                    pieces = full_pieces
                else:
                    return None
            elif full_ok:
                pieces = full_pieces
            else:
                return None
            for t in range(n_taxa):
                seqs[t].append(pieces[t])
        out = [(nm, "".join(buf)) for nm, buf in zip(names, seqs)]
        if all(len(sq) == n_sites for _, sq in out):
            return out
        return None

    def _try_sequential(all_lines: List[str], strict10: bool = False) -> Optional[List[Tuple[str, str]]]:
        out_names: List[str] = []
        out_seqs: List[str] = []
        cur_nm: Optional[str] = None
        cur_buf: List[str] = []
        cur_len = 0
        for ln in all_lines:
            if cur_nm is None:
                nm, piece = _split_taxon_line(ln, strict10=strict10)
                if not nm or (piece and not _SEQ_ONLY_RE.match(piece)):
                    return None
                cur_nm = nm
                cur_buf = [piece]
                cur_len = len(piece)
            else:
                piece = "".join(ln.strip().split())
                if not piece or not _SEQ_ONLY_RE.match(piece):
                    return None
                cur_buf.append(piece)
                cur_len += len(piece)
            if cur_len == n_sites:
                out_names.append(cur_nm)
                out_seqs.append("".join(cur_buf))
                cur_nm = None
                cur_buf = []
                cur_len = 0
            elif cur_len > n_sites:
                return None
        if cur_nm is None and len(out_names) == n_taxa:
            return list(zip(out_names, out_seqs))
        return None

    def _score_candidate(recs: List[Tuple[str, str]], pref_rank: int) -> Tuple[int, int, int, int, int]:
        names = [nm for nm, _ in recs]
        seqs = [sq for _, sq in recs]
        n_uniq = len(set(names))
        n_lower = sum(1 for sq in seqs for ch in sq if "a" <= ch <= "z")
        alpha = detect_alphabet(seqs)
        if alpha in ("dna", "rna"):
            _iup = set("ACGTUNRYSWKMBDHV-.*?acgtunryswkmbdhv")
            n_non_iup = sum(1 for sq in seqs for ch in sq if ch not in _iup)
        else:
            n_non_iup = 0
        n_seq_names = sum(1 for nm in names if len(nm) >= 8 and _ACGT_RE.match(nm))
        return (n_uniq, -n_lower, -n_non_iup, -n_seq_names, -pref_rank)

    if len(blocks) >= 2 and len(blocks[0]) == n_taxa:
        order_fns = (
            (_try_interleaved, False),
            (_try_interleaved, True),
            (_try_sequential, False),
            (_try_sequential, True),
        )
        for fn, s10 in order_fns:
            res_p = fn(non_empty, strict10=s10)
            if res_p is not None:
                return res_p
    else:
        order_fns = (
            (_try_sequential, False),
            (_try_sequential, True),
            (_try_interleaved, False),
            (_try_interleaved, True),
        )
        cands = []
        for rank, (fn, s10) in enumerate(order_fns):
            res_p = fn(non_empty, strict10=s10)
            if res_p is not None:
                cands.append((_score_candidate(res_p, rank), res_p))
        if cands:
            cands.sort(key=lambda x: x[0], reverse=True)
            return cands[0][1]

    raise ValueError(
        f"Malformed or truncated PHYLIP alignment (declared {n_taxa} taxa x {n_sites} sites; "
        f"could not parse as valid interleaved or sequential PHYLIP of length {n_sites})."
    )


def _parse_nexus_lines(lines: Sequence[str]) -> List[Tuple[str, str]]:
    import re
    in_matrix = False
    order: List[str] = []
    seqs: Dict[str, List[str]] = {}
    comment_depth = 0
    matchchar: Optional[str] = None
    for raw in lines:
        out_chars = []
        for ch in raw:
            if ch == "[":
                comment_depth += 1
            elif ch == "]":
                if comment_depth > 0:
                    comment_depth -= 1
            elif comment_depth == 0:
                out_chars.append(ch)
        ln = "".join(out_chars).strip()
        if not ln:
            continue
        up = ln.upper()
        if not in_matrix:
            m_mc = re.search(r"\bMATCHCHAR\s*=\s*(\S)", ln, flags=re.IGNORECASE)
            if m_mc:
                mc_tok = m_mc.group(1).strip("'\"")
                if mc_tok and mc_tok != ";":
                    matchchar = mc_tok[0]
            if re.match(r"^MATRIX\b", up):
                in_matrix = True
                rest = ln[6:].strip()
                if rest and rest != ";":
                    ln = rest
                else:
                    continue
            else:
                continue
        if ln == ";" or up.startswith("END;") or up.startswith("ENDBLOCK;"):
            break
        end_here = False
        if ln.endswith(";"):
            ln = ln[:-1].strip()
            end_here = True
        if ln:
            if ln.startswith("'"):
                m = re.match(r"^'((?:[^']|'')*)'\s+(.+)$", ln)
                if m:
                    nm = m.group(1).replace("''", "'")
                    sq = "".join(m.group(2).split())
                else:
                    continue
            else:
                parts = ln.split(None, 1)
                if len(parts) < 2:
                    continue
                nm, sq = parts[0], "".join(parts[1].split())
            if nm not in seqs:
                order.append(nm)
                seqs[nm] = []
            seqs[nm].append(sq)
        if end_here:
            break
    out = [(nm, "".join(seqs[nm])) for nm in order]
    if matchchar is not None and len(out) >= 2:
        ref_seq = out[0][1]
        expanded: List[Tuple[str, str]] = [out[0]]
        for nm, sq in out[1:]:
            if matchchar in sq and len(sq) == len(ref_seq):
                sq = "".join(ref_seq[i] if ch == matchchar else ch for i, ch in enumerate(sq))
            expanded.append((nm, sq))
        return expanded
    return out


def _parse_stockholm_lines(lines: Sequence[str]) -> List[Tuple[str, str]]:
    order: List[str] = []
    seqs: Dict[str, List[str]] = {}
    for raw in lines:
        ln = raw.strip()
        if not ln or ln.startswith("#"):
            continue
        if ln == "//":
            break
        parts = ln.split(None, 1)
        if len(parts) < 2:
            continue
        nm, sq = parts[0], parts[1].strip().replace(".", "-")
        if nm not in seqs:
            order.append(nm)
            seqs[nm] = []
        seqs[nm].append(sq)
    return [(nm, "".join(seqs[nm])) for nm in order]


def _parse_clustal_lines(lines: Sequence[str]) -> List[Tuple[str, str]]:
    order: List[str] = []
    seqs: Dict[str, List[str]] = {}
    first = True
    for raw in lines:
        ln = raw.rstrip("\r\n")
        st = ln.strip()
        if not st:
            continue
        if first:
            first = False
            if st.upper().startswith(("CLUSTAL", "MUSCLE")):
                continue
        if ln[0].isspace():
            continue
        parts = st.split()
        if len(parts) < 2:
            continue
        nm, sq = parts[0], parts[1]
        if nm not in seqs:
            order.append(nm)
            seqs[nm] = []
        seqs[nm].append(sq)
    return [(nm, "".join(seqs[nm])) for nm in order]


def _a3m_to_aligned(records: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
    """Expand A3M lowercase insertion columns into equal-length uppercase aligned columns."""
    if not records:
        return []
    # Split each sequence into match/deletion tokens ('A'-'Z', '-') and preceding lowercase inserts
    parsed = []
    n_match = None
    for nm, sq in records:
        ins_buckets: List[str] = []
        match_chars: List[str] = []
        cur_ins: List[str] = []
        for ch in sq:
            if ch.islower():
                cur_ins.append(ch.upper())
            elif ch == ".":
                continue
            else:
                ins_buckets.append("".join(cur_ins))
                cur_ins = []
                match_chars.append(ch)
        ins_buckets.append("".join(cur_ins))
        if n_match is None:
            n_match = len(match_chars)
        elif len(match_chars) != n_match:
            raise ValueError("A3M sequences have inconsistent match-column counts")
        parsed.append((nm, match_chars, ins_buckets))
    assert n_match is not None
    max_ins = [max(len(p[2][k]) for p in parsed) for k in range(n_match + 1)]
    out: List[Tuple[str, str]] = []
    for nm, mchars, buckets in parsed:
        pieces: List[str] = []
        for k in range(n_match):
            b = buckets[k]
            pieces.append(b + "-" * (max_ins[k] - len(b)))
            pieces.append(mchars[k])
        b_end = buckets[n_match]
        pieces.append(b_end + "-" * (max_ins[n_match] - len(b_end)))
        out.append((nm, "".join(pieces)))
    return out


def read_alignment_with_headers(
    path: str | os.PathLike[str], fmt: str = "auto"
) -> Tuple[List[Tuple[str, str]], List[str], str]:
    """Read FASTA, PHYLIP, NEXUS, Stockholm, Clustal, or A3M (plain, .gz, FIFO, or '-' stdin)."""
    fmt_l = fmt.lower()
    if fmt_l == "fasta":
        recs, hdrs = parse_fasta_with_headers(path)
        return recs, hdrs, "fasta"
    with contextlib.ExitStack() as stack:
        f = _open_text_input(path, stack)
        lines = f.readlines()
    det = _detect_alignment_format(path, lines) if fmt_l == "auto" else fmt_l
    if det == "fasta":
        recs, hdrs = _parse_fasta_lines(lines)
        return recs, hdrs, "fasta"
    if det == "a3m":
        raw_recs, hdrs = _parse_fasta_lines(lines)
        return _a3m_to_aligned(raw_recs), hdrs, "a3m"
    if det == "phylip":
        recs = _parse_phylip_lines(lines)
        return recs, [r[0] for r in recs], "phylip"
    if det == "nexus":
        recs = _parse_nexus_lines(lines)
        return recs, [r[0] for r in recs], "nexus"
    if det == "stockholm":
        recs = _parse_stockholm_lines(lines)
        return recs, [r[0] for r in recs], "stockholm"
    if det == "clustal":
        recs = _parse_clustal_lines(lines)
        return recs, [r[0] for r in recs], "clustal"
    raise ValueError(f"Unsupported alignment format: {fmt!r}")


def read_alignment(path: str | os.PathLike[str], fmt: str = "auto") -> List[Tuple[str, str]]:
    recs, _, _ = read_alignment_with_headers(path, fmt=fmt)
    return recs


def _infer_output_format(path: str | os.PathLike[str], fmt: str) -> str:
    if fmt != "auto":
        return fmt.lower()
    s = str(path).lower()
    if s.endswith(".gz"):
        s = s[:-3]
    for ext, name in (
        (".phy", "phylip"), (".phylip", "phylip"),
        (".nex", "nexus"), (".nexus", "nexus"), (".nxs", "nexus"),
        (".sto", "stockholm"), (".sth", "stockholm"), (".stockholm", "stockholm"),
        (".aln", "clustal"), (".clustal", "clustal"),
        (".a3m", "a3m"),
    ):
        if s.endswith(ext):
            return name
    return "fasta"


def write_alignment(
    path: str | os.PathLike[str],
    records: Sequence[Tuple[str, str]],
    fmt: str = "auto",
    wrap: int = 80,
    alphabet: str = "dna",
    ss_cons: Optional[str] = None,
) -> None:
    """Write alignment in FASTA, PHYLIP, NEXUS, Stockholm, Clustal, or A3M (plain, .gz, or '-' stdout)."""
    out_fmt = _infer_output_format(path, fmt)
    if out_fmt == "fasta":
        write_fasta(path, records, wrap=wrap)
        return
    with contextlib.ExitStack() as stack:
        f = _open_text_output(path, stack)
        n = len(records)
        m = len(records[0][1]) if n else 0
        if out_fmt == "phylip":
            f.write(f" {n} {m}\n")
            for nm, sq in records:
                f.write(f"{nm}  {sq}\n")
        elif out_fmt == "nexus":
            dt = "PROTEIN" if alphabet == "protein" else ("RNA" if alphabet == "rna" else "DNA")
            f.write("#NEXUS\nBEGIN DATA;\n")
            f.write(f"  DIMENSIONS NTAX={n} NCHAR={m};\n")
            f.write(f"  FORMAT DATATYPE={dt} GAP=- MISSING=?;\n")
            f.write("  MATRIX\n")
            for nm, sq in records:
                qnm = "'" + nm.replace("'", "''") + "'" if any(c.isspace() or c in "(),;:'[]" for c in nm) else nm
                f.write(f"    {qnm} {sq}\n")
            f.write("  ;\nEND;\n")
        elif out_fmt == "stockholm":
            f.write("# STOCKHOLM 1.0\n")
            w = max((len(nm) for nm, _ in records), default=1)
            w = max(w, len("#=GC SS_cons"))
            for nm, sq in records:
                f.write(f"{nm.ljust(w)} {sq}\n")
            if alphabet == "rna" or ss_cons is not None:
                ss = ss_cons
                if ss is None:
                    from .engine import rna_consensus_structure

                    ss = rna_consensus_structure([sq for _, sq in records])[0]
                if len(ss) == m:
                    f.write(f"{'#=GC SS_cons'.ljust(w)} {ss}\n")
            f.write("//\n")
        elif out_fmt == "clustal":
            f.write("CLUSTAL W (CLADON) multiple sequence alignment\n\n")
            w = max((len(nm) for nm, _ in records), default=1) + 2
            step = wrap if wrap > 0 else 60
            for pos in range(0, m, step):
                for nm, sq in records:
                    f.write(f"{nm.ljust(w)}{sq[pos:pos+step]}\n")
                f.write("\n")
        elif out_fmt == "a3m":
            if n == 0:
                return
            ref = records[0][1]
            keep = [c for c, ch in enumerate(ref) if ch not in "-."]
            for nm, sq in records:
                pieces = []
                keep_set = set(keep)
                for c, ch in enumerate(sq):
                    if c in keep_set:
                        pieces.append(ch.upper())
                    elif ch not in "-.":
                        pieces.append(ch.lower())
                f.write(f">{nm}\n{''.join(pieces)}\n")
        else:
            raise ValueError(f"Unsupported output alignment format: {out_fmt!r}")


def _alphabet_from_counts(letters: np.ndarray) -> str:
    """'dna', 'rna' or 'protein' from the counts of A..Z (see cladon_detect_alphabet in cladon_native.cpp, which file streaming uses too)."""
    import ctypes
    from .engine import _load_native

    letters = np.ascontiguousarray(letters, dtype=np.int64)
    return ("dna", "rna", "protein")[_load_native().cladon_detect_alphabet(letters.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)))]


def _letter_counts(text: str) -> np.ndarray:
    codes = np.frombuffer(text.encode("ascii", errors="replace"), dtype=np.uint8)
    byte = np.bincount(codes, minlength=256)
    return byte[65:91] + byte[97:123]


def detect_alphabet(seqs: Sequence[str]) -> str:
    """Detect 'dna', 'rna', or 'protein' by comparing the evidence for a nucleotide and an amino-acid reading of the letters."""
    return _alphabet_from_counts(sum((_letter_counts(s) for s in seqs), np.zeros(26, dtype=np.int64)))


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
    if alphabet in ("dna", "rna", "codon"):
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
    is_nuc = alphabet in ("dna", "rna", "codon")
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




def stream_fasta_aligned_uint8(
    path: str | os.PathLike[str],
    alphabet: str = "auto",
    distinguish_ambiguous: bool = False,
    native_lib=None,
    preserve_iupac: bool = True,
) -> Optional[Tuple[List[str], int, str, np.ndarray]]:
    """
    O(1)-RAM C++ binary fread FASTA reader (with Python gzip/UTF-8 fallback) for regular FASTA files.
    Returns None whenever the input is stdin ('-'), non-regular/FIFO, non-FASTA, N < 2, or has duplicate taxon IDs,
    so callers cleanly fall back to full `read_alignment_with_headers()` with full format & diagnostic coverage.
    """
    import stat as _stat
    if str(path) == "-":
        return None
    try:
        st_m = os.stat(path).st_mode
        if not _stat.S_ISREG(st_m):
            return None
    except OSError:
        return None

    try:
        with contextlib.ExitStack() as stack:
            f0 = _open_text_input(path, stack)
            first_nonempty = ""
            for raw0 in f0:
                s0 = raw0.strip()
                if s0:
                    first_nonempty = s0
                    break
            if not first_nonempty.startswith(">"):
                return None
    except Exception:
        return None

    if native_lib is not None and hasattr(native_lib, "cladon_fast_scan_fasta"):
        import ctypes
        p_bytes = os.fsencode(path)
        out_N = np.zeros(1, dtype=np.int32)
        out_M = np.zeros(1, dtype=np.int32)
        out_a = np.zeros(1, dtype=np.int32)
        rc_s = int(native_lib.cladon_fast_scan_fasta(
            p_bytes,
            out_N.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_M.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out_a.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ))
        if rc_s == -1:
            raise ValueError("Input sequences to infer_tree() must be aligned to equal length; run align() first.")
        if rc_s == 0:
            N_c, M_c = int(out_N[0]), int(out_M[0])
            alpha_c = ("dna", "rna", "protein")[int(out_a[0])] if alphabet == "auto" else alphabet
            if N_c >= 2 and M_c > 0:
                is_nuc_c = alpha_c in ("dna", "rna")
                if distinguish_ambiguous:
                    lut_c = (_DNA_IUPAC_ALN_LUT if preserve_iupac else _DNA_ALN_LUT) if is_nuc_c else _AA_ALN_LUT
                else:
                    lut_c = (_DNA_IUPAC_LUT if preserve_iupac else _DNA_LUT) if is_nuc_c else _AA_LUT
                out_mat = np.empty((N_c, M_c), dtype=np.uint8)
                nm_cap = max(4096, N_c * 64)
                nm_buf = ctypes.create_string_buffer(nm_cap)
                nm_off = np.zeros(N_c + 1, dtype=np.int64)
                rc_f = int(native_lib.cladon_fast_fill_fasta(
                    p_bytes, N_c, M_c,
                    lut_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    out_mat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
                    nm_buf, nm_cap,
                    nm_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ))
                if rc_f == 0:
                    raw_nm = nm_buf.raw
                    names_c = [raw_nm[int(nm_off[i]) : int(nm_off[i + 1])].decode("ascii") for i in range(N_c)]
                    if len(set(names_c)) != len(names_c):
                        del out_mat
                        return None
                    return names_c, M_c, alpha_c, out_mat
                del out_mat

    names_raw: List[str] = []
    lens_seen: set[int] = set()
    need_auto = (alphabet == "auto")
    has_letters = False
    letters = np.zeros(26, dtype=np.int64)

    def _acc_seq_meta(seq_chunks: List[str]) -> None:
        nonlocal has_letters, letters
        sq = "".join(seq_chunks)
        lens_seen.add(len(sq))
        found = _letter_counts(sq)
        letters += found
        has_letters = has_letters or any(ch.isalpha() for ch in sq)

    with contextlib.ExitStack() as stack:
        f1 = _open_text_input(path, stack)
        cur_name: Optional[str] = None
        buf: List[str] = []
        for raw in f1:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    _acc_seq_meta(buf)
                parts = line[1:].split()
                cur_name = parts[0] if parts else ""
                names_raw.append(cur_name)
                buf = []
            elif cur_name is not None:
                buf.append("".join(line.split()))
        if cur_name is not None:
            _acc_seq_meta(buf)

    N = len(names_raw)
    if N < 2 or len(set(names_raw)) != N or not has_letters:
        return None
    if len(lens_seen) != 1:
        raise ValueError(
            f"Input sequences to infer_tree() must be aligned to equal length (found lengths {sorted(lens_seen)[:5]}); run align() first."
        )
    M = next(iter(lens_seen))
    if M <= 0:
        return None
    if need_auto:
        alphabet = _alphabet_from_counts(letters)

    is_nuc = alphabet in ("dna", "rna", "codon")
    if distinguish_ambiguous:
        lut = (_DNA_IUPAC_ALN_LUT if preserve_iupac else _DNA_ALN_LUT) if is_nuc else _AA_ALN_LUT
    else:
        lut = (_DNA_IUPAC_LUT if preserve_iupac else _DNA_LUT) if is_nuc else _AA_LUT
    lut_bytes = lut.tobytes()

    out = np.empty((N, M), dtype=np.uint8)
    with contextlib.ExitStack() as stack:
        f2 = _open_text_input(path, stack)
        row_idx = -1
        col_pos = 0
        for raw in f2:
            line = raw.strip()
            if not line:
                continue
            if line.startswith(">"):
                row_idx += 1
                col_pos = 0
            else:
                if row_idx < 0:
                    continue
                b = "".join(line.split()).encode("ascii", errors="replace").translate(lut_bytes)
                nb = len(b)
                if col_pos + nb > M:
                    return None
                out[row_idx, col_pos : col_pos + nb] = np.frombuffer(b, dtype=np.uint8)
                col_pos += nb
    return names_raw, M, alphabet, out

def encode_aligned_matrix_uint8(
    seqs: Sequence[str], alphabet: str, distinguish_ambiguous: bool = False, preserve_iupac: bool = False
) -> np.ndarray:
    """Vectorized [N, M] aligned uint8 state encoding (0..S-1 canonical; S=gap; S+1=ambiguous if requested; 16+mask for DNA/RNA IUPAC)."""
    N = len(seqs)
    M = len(seqs[0]) if N > 0 else 0
    if N == 0 or M == 0:
        return np.zeros((N, M), dtype=np.uint8)
    is_nuc = alphabet in ("dna", "rna", "codon")
    if distinguish_ambiguous:
        lut = (_DNA_IUPAC_ALN_LUT if preserve_iupac else _DNA_ALN_LUT) if is_nuc else _AA_ALN_LUT
    else:
        lut = (_DNA_IUPAC_LUT if preserve_iupac else _DNA_LUT) if is_nuc else _AA_LUT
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
