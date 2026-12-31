"""Unified CLADON v1.2.0 structure-aware MSA & phylogenetic tree engine (C++20/OpenMP + optional CUDA)."""
from __future__ import annotations
import ctypes
import functools
import hashlib
import math
import os
from pathlib import Path
import threading
import platform
import time
import warnings
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple
import numpy as np

from .io import (
    AA_ALPHABET, CanonicalDataset, check_alphabet, check_device,
    canonicalize_sequences, detect_alphabet, detect_coding_orf,
    encode_aligned_matrix_uint8, encode_flat_uint8, encode_struct_3di_flat,
    parse_fasta, read_alignment, read_alignment_with_headers,
    stream_fasta_aligned_uint8, write_alignment, write_fasta,
)
from ._pbx import is_pbx_source, pbx_profiles_to_dna_records, select_expressed_from_pbx
from .evo import (
    DATA_DIR, build_reversible_dna_gtr, fit_pair_distance,
    get_protein_model_candidates, load_ctmc_tables,
)

if TYPE_CHECKING:
    from ._phylo_ops import PartitionSpec

_LIB = None
_LIB_LOCK = threading.Lock()
_CUDA_TREE_LOCK = threading.Lock()


def _load_native():
    global _LIB
    if _LIB is not None:
        return _LIB
    with _LIB_LOCK:
        if _LIB is not None:
            return _LIB
        return _load_native_locked()


def _load_native_locked():
    global _LIB
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    pkg_so = os.path.join(os.path.dirname(__file__), "_native", f"libcladon_native{ext}")
    from .build_native import cached_native_library
    cached = cached_native_library()
    if cached is not None:
        so_path = str(cached)
    elif os.path.exists(pkg_so):
        so_path = pkg_so
    else:
        raise RuntimeError(f"CLADON native library not found at {pkg_so}. Run `cladon build-native`.")
    lib = ctypes.CDLL(so_path)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_f64_p = ctypes.POINTER(ctypes.c_double)
    c_i32_p = ctypes.POINTER(ctypes.c_int32)
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p  = ctypes.POINTER(ctypes.c_uint8)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    lib.cladon_load_encoder.argtypes = [ctypes.c_char_p]
    lib.cladon_load_encoder.restype = ctypes.c_int

    lib.cladon_encode_batch.argtypes = [ctypes.c_int, c_i64_p, c_u8_p, c_f32_p, c_f32_p, c_f32_p]
    lib.cladon_encode_batch.restype = ctypes.c_int

    lib.cladon_score_forward_block_null.argtypes = [
        ctypes.c_int, c_i32_p, c_i32_p, c_i64_p, c_u8_p,
        c_f32_p, c_f32_p, ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        c_f32_p, c_f32_p, c_f64_p,
    ]
    lib.cladon_score_forward_block_null.restype = ctypes.c_int

    lib.cladon_run_unified_msa.argtypes = [
        ctypes.c_int, c_i64_p, c_u8_p,
        c_f32_p, c_f32_p, c_u16_p, c_f32_p,
        c_f32_p, ctypes.c_int,
        ctypes.c_int,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_i32_p, c_f32_p,
    ]
    lib.cladon_run_unified_msa.restype = ctypes.c_int

    lib.cladon_msa_copy_gamma.argtypes = [c_f32_p, ctypes.c_int]
    lib.cladon_msa_copy_gamma.restype = ctypes.c_int

    lib.cladon_msa_copy_structure.argtypes = [c_i32_p, c_f32_p, ctypes.c_int]
    lib.cladon_msa_copy_structure.restype = ctypes.c_int
    lib.cladon_rna_consensus_structure.argtypes = [ctypes.c_int, c_i64_p, c_u8_p, c_i32_p, ctypes.c_int, c_i32_p, c_f32_p]
    lib.cladon_rna_consensus_structure.restype = ctypes.c_int

    if hasattr(lib, "cladon_set_num_threads"):
        lib.cladon_set_num_threads.argtypes = [ctypes.c_int]
        lib.cladon_set_num_threads.restype = ctypes.c_int

    lib.cladon_detect_alphabet.argtypes = [c_i64_p]
    lib.cladon_detect_alphabet.restype = ctypes.c_int

    if hasattr(lib, "cladon_fast_scan_fasta"):
        lib.cladon_fast_scan_fasta.argtypes = [ctypes.c_char_p, c_i32_p, c_i32_p, c_i32_p]
        lib.cladon_fast_scan_fasta.restype = ctypes.c_int

    if hasattr(lib, "cladon_fast_fill_fasta"):
        lib.cladon_fast_fill_fasta.argtypes = [
            ctypes.c_char_p, ctypes.c_int, ctypes.c_int, c_u8_p,
            c_u8_p, ctypes.c_char_p, ctypes.c_int64, c_i64_p,
        ]
        lib.cladon_fast_fill_fasta.restype = ctypes.c_int
    lib.cladon_column_classes.argtypes = [ctypes.c_int, ctypes.c_int, c_u8_p, c_i32_p, c_i32_p]
    lib.cladon_column_classes.restype = ctypes.c_int

    if hasattr(lib, "cladon_pattern_stats"):
        lib.cladon_pattern_stats.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u8_p,
            ctypes.c_int, c_i32_p, c_i32_p, ctypes.c_int,
            c_i64_p, c_i32_p,
        ]
        lib.cladon_pattern_stats.restype = ctypes.c_int

    if hasattr(lib, "cladon_compact_and_pack"):
        lib.cladon_compact_and_pack.argtypes = [
            ctypes.c_int, ctypes.c_int, c_u8_p,
            c_i32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_i32_p, c_i32_p,
            c_i32_p, c_i32_p, ctypes.c_int,
        ]
        lib.cladon_compact_and_pack.restype = ctypes.c_int64

    if hasattr(lib, "cladon_infer_tree_quotient"):
        lib.cladon_infer_tree_quotient.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            c_u8_p, c_i32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, c_i32_p,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int, ctypes.c_double, c_i32_p, ctypes.c_int, c_i32_p,
        ]
        lib.cladon_infer_tree_quotient.restype = ctypes.c_int

    lib.cladon_infer_tree.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        c_u8_p, c_i32_p,
        ctypes.c_int, c_i32_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        c_f64_p, c_f64_p, c_f64_p, c_f64_p,
        ctypes.POINTER(ctypes.c_char_p),
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_double, c_i32_p, ctypes.c_int, c_i32_p,
    ]
    lib.cladon_infer_tree.restype = ctypes.c_int

    c_u64_p = ctypes.POINTER(ctypes.c_uint64)
    if hasattr(lib, "cladon_infer_partitioned_tree"):
        lib.cladon_infer_partitioned_tree.argtypes = [
            ctypes.c_int, ctypes.c_int,
            c_i32_p, c_i32_p, c_i64_p, c_u8_p,
            c_i32_p, c_i32_p, c_i32_p, c_i64_p, c_i64_p,
            c_f64_p, c_f64_p, c_f64_p, c_f64_p,
            c_i32_p,
            ctypes.c_int, c_i32_p, c_i32_p, c_f64_p,
            ctypes.c_int, ctypes.c_int, c_u64_p, c_u64_p,
            ctypes.POINTER(ctypes.c_char_p),
            ctypes.c_int, ctypes.c_double,
            c_f64_p,
        ]
        lib.cladon_infer_partitioned_tree.restype = ctypes.c_int
    lib.cladon_phylo_get_newick.argtypes = [c_f64_p, c_i32_p]
    lib.cladon_phylo_get_newick.restype = ctypes.c_char_p

    lib.cladon_esm35_init.argtypes = [c_f32_p, ctypes.c_int64, c_u16_p, ctypes.c_int64]
    lib.cladon_esm35_init.restype = ctypes.c_int

    lib.cladon_esm35_encode_batch.argtypes = [
        ctypes.c_int, c_i64_p, c_u8_p, c_f32_p, c_f32_p, c_u16_p, c_f32_p, ctypes.c_int
    ]
    lib.cladon_esm35_encode_batch.restype = ctypes.c_int

    lib.cladon_esm35_isa_level.argtypes = []
    lib.cladon_esm35_isa_level.restype = ctypes.c_int

    if hasattr(lib, "cladon_cuda_driver_diag"):
        lib.cladon_cuda_driver_diag.argtypes = [c_i32_p, c_i32_p, c_i32_p]
        lib.cladon_cuda_driver_diag.restype = ctypes.c_int

    lib.cladon_esm35_cuda_available.argtypes = [ctypes.c_char_p]
    lib.cladon_esm35_cuda_available.restype = ctypes.c_int

    lib.cladon_esm35_cuda_init.argtypes = [ctypes.c_char_p, c_f32_p, ctypes.c_int64, c_u16_p, ctypes.c_int64]
    lib.cladon_esm35_cuda_init.restype = ctypes.c_int

    lib.cladon_esm35_cuda_encode_batch.argtypes = [
        ctypes.c_int, c_i64_p, c_u8_p, c_f32_p, c_f32_p, c_u16_p, c_f32_p
    ]
    lib.cladon_esm35_cuda_encode_batch.restype = ctypes.c_int

    lib.cladon_esm35_cuda_vram_bytes.argtypes = []
    lib.cladon_esm35_cuda_vram_bytes.restype = ctypes.c_int64

    lib.cladon_msa_cuda_init.argtypes = [ctypes.c_char_p]
    lib.cladon_msa_cuda_init.restype = ctypes.c_int

    lib.cladon_msa_cuda_vram_bytes.argtypes = []
    lib.cladon_msa_cuda_vram_bytes.restype = ctypes.c_int64

    _LIB = lib
    return lib


def _has_cuda_driver() -> bool:
    if os.name != "posix" or not os.path.exists("/dev/nvidiactl"):
        return False
    try:
        ctypes.CDLL("libcuda.so.1")
        return True
    except OSError:
        return False


def _load_cuda_tree():
    """Load (or compile once with g++ on editable checkouts when a GPU driver is present) the CUDA tree companion."""
    from .build_native import build_cuda_tree, tree_library

    pkg_dir = Path(__file__).resolve().parent
    path = tree_library()
    if not path.is_file():
        with _CUDA_TREE_LOCK:
            path = tree_library()
            if not path.is_file():
                fb = pkg_dir / "data" / "cladon_phylo_cuda.fatbin"
                if path.resolve().parent == (pkg_dir / "_native") and fb.is_file() and _has_cuda_driver():
                    try:
                        build_cuda_tree(verbose=False)
                    except Exception:
                        return None
    return _cuda_symbols(path) if path.is_file() else None


@functools.lru_cache(maxsize=1)
def _cuda_symbols(path):
    if not os.environ.get("CLADON_PHYLO_FATBIN"):
        _fb = Path(__file__).resolve().parent / "data" / "cladon_phylo_cuda.fatbin"
        if _fb.is_file():
            os.environ["CLADON_PHYLO_FATBIN"] = str(_fb)
    lib = ctypes.CDLL(str(path))
    cpu = _load_native()
    for symbol in ("cladon_infer_tree", "cladon_infer_tree_quotient", "cladon_infer_partitioned_tree", "cladon_phylo_get_newick"):
        if not hasattr(lib, symbol) or not hasattr(cpu, symbol):
            return None
        fn, reference = getattr(lib, symbol), getattr(cpu, symbol)
        fn.argtypes = reference.argtypes
        fn.restype = reference.restype
    return lib


_FALLBACK_LOADED = False
_FALLBACK_LOCK = threading.Lock()


def _ensure_fallback_encoder(lib: ctypes.CDLL) -> None:
    global _FALLBACK_LOADED
    if _FALLBACK_LOADED:
        return
    with _FALLBACK_LOCK:
        if _FALLBACK_LOADED:
            return
        cldn_path = os.path.join(DATA_DIR, "cladon_hybrid.cldn").encode("utf-8")
        if lib.cladon_load_encoder(cldn_path) != 0:
            raise RuntimeError(f"Failed to load CLADON fallback encoder weights from {cldn_path}")
        _FALLBACK_LOADED = True


def _ca(arr, dtype=None) -> np.ndarray:
    """Return a C-contiguous, naturally aligned NumPy array safe for ctypes handoff."""
    return np.require(arr, dtype=dtype, requirements=["C", "A"])


def _p_f32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_float)()
    if arr.dtype != np.float32 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned float32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _p_f64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_double)()
    if arr.dtype != np.float64 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned float64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))


def _p_i32(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int32)()
    if arr.dtype != np.int32 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned int32 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))


def _p_u64(arr: Optional[np.ndarray]):
    if arr is None:
        return None
    if not (arr.dtype == np.uint64 and arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected aligned C-contiguous uint64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64))


def _p_i64(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_int64)()
    if arr.dtype != np.int64 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned int64 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_int64))


def _p_u8(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint8)()
    if arr.dtype != np.uint8 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned uint8 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))


def _p_u16(arr: Optional[np.ndarray]):
    if arr is None:
        return ctypes.POINTER(ctypes.c_uint16)()
    if arr.dtype != np.uint16 or not (arr.flags["C_CONTIGUOUS"] and arr.flags["ALIGNED"]):
        raise TypeError("Expected C-contiguous aligned uint16 array")
    return arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))


_HOMOLOGY_BLOCKS = 5
_HOMOLOGY_MAX_PAIRS = 32


def _is_homology_testable(offsets: np.ndarray, aa_flat: np.ndarray, u: int, A_dim: int) -> bool:
    """Return True iff sequence u has >= 5 canonical residues and is not a homopolymer."""
    st, en = int(offsets[u]), int(offsets[u + 1])
    if en - st < _HOMOLOGY_BLOCKS:
        return False
    seg = aa_flat[st:en]
    valid = seg[seg < A_dim]
    if valid.size < _HOMOLOGY_BLOCKS:
        return False
    return bool(np.any(valid != valid[0]))


def _build_multiscale_sketches(
    N: int, offsets: np.ndarray, aa_flat: np.ndarray,
    q3di: Optional[np.ndarray], z_emb: Optional[np.ndarray], alphabet: str
) -> np.ndarray:
    """
    Full-channel L2-normalized sequence sketches:
      - DNA/RNA: centered 3-mer (64-dim) composition vector.
      - Protein: unit-normalized AA composition (20) + unit-normalized 3Di mean (20) +
        unit-normalized full mean-pooled pLM embedding (D_emb), concatenated with equal unit weight!
    """
    is_nuc = alphabet in ("dna", "rna")
    A_dim = 4 if is_nuc else 20
    if is_nuc:
        dim = 64
        sk = np.zeros((N, dim), dtype=np.float32)
        for u in range(N):
            st, en = int(offsets[u]), int(offsets[u + 1])
            if en - st < 3:
                continue
            a = aa_flat[st:en]
            valid = (a[:-2] < 4) & (a[1:-1] < 4) & (a[2:] < 4)
            if np.any(valid):
                k3 = a[:-2][valid].astype(np.int32) * 16 + a[1:-1][valid].astype(np.int32) * 4 + a[2:][valid].astype(np.int32)
                c3 = np.bincount(k3, minlength=64).astype(np.float32)
                c3 = c3 / max(1.0, c3.sum()) - (1.0 / 64.0)
                nrm = float(np.linalg.norm(c3))
                if nrm > 1e-8:
                    sk[u] = c3 / nrm
        return sk

    d_emb = int(z_emb.shape[1]) if z_emb is not None else 0
    has_struct = (q3di is not None and z_emb is not None)
    # Compact full-embedding sketch: AA(20) + 3Di(20) + full mean-pooled pLM(d_emb)
    dim = A_dim + (20 + d_emb if has_struct else 0)
    sk = np.zeros((N, dim), dtype=np.float32)
    for u in range(N):
        st, en = int(offsets[u]), int(offsets[u + 1])
        if en <= st:
            continue
        a_all = aa_flat[st:en]
        c_all = np.bincount(a_all[a_all < A_dim], minlength=A_dim).astype(np.float32)
        c_nrm = float(np.linalg.norm(c_all))
        if c_nrm > 1e-8:
            sk[u, 0:A_dim] = c_all / c_nrm
        if has_struct:
            q_mean = q3di[st:en].mean(axis=0)
            qn = float(np.linalg.norm(q_mean))
            if qn > 1e-8:
                sk[u, A_dim : A_dim + 20] = q_mean / qn
            z_mean = z_emb[st:en].astype(np.float32, copy=False).mean(axis=0)
            zn = float(np.linalg.norm(z_mean))
            if zn > 1e-8:
                sk[u, A_dim + 20 : A_dim + 20 + d_emb] = z_mean / zn
        nrm = float(np.linalg.norm(sk[u]))
        if nrm > 1e-8:
            sk[u] /= nrm
    return sk


@dataclass
class MSAResult:
    names: List[str]
    aligned_seqs: List[str]
    alphabet: str
    col_reliability: np.ndarray
    homologous: Optional[bool]
    homology_z: float
    homology_p: float
    stats: Dict[str, object] = field(default_factory=dict)
    # RNA only: nested consensus base pairs in dot-bracket notation, one character per column, and the probability that each paired
    # column pairs with its partner. Empty for other alphabets and when no homology was found.
    consensus_structure: str = ""
    pair_probability: Optional[np.ndarray] = None

    def to_fasta(self, path: str | os.PathLike[str]) -> None:
        write_fasta(path, list(zip(self.names, self.aligned_seqs)))

    def to_alignment(self, path: str | os.PathLike[str], fmt: str = "auto") -> None:
        write_alignment(
            path, list(zip(self.names, self.aligned_seqs)), fmt=fmt, alphabet=self.alphabet,
            ss_cons=self.consensus_structure if self.alphabet == "rna" else None,
        )


@dataclass
class PhyloResult:
    newick: str
    loglik: float
    c_hac: float  # Retained at 1.0 for backwards compatibility (v1.4.0 uses nonparametric RELL support)
    gamma_alpha: float
    homologous: Optional[bool]
    stats: Dict[str, object] = field(default_factory=dict)


_CODON_TABLE = {
    "TTT":"F","TTC":"F","TTA":"L","TTG":"L","CTT":"L","CTC":"L","CTA":"L","CTG":"L",
    "ATT":"I","ATC":"I","ATA":"I","ATG":"M","GTT":"V","GTC":"V","GTA":"V","GTG":"V",
    "TCT":"S","TCC":"S","TCA":"S","TCG":"S","CCT":"P","CCC":"P","CCA":"P","CCG":"P",
    "ACT":"T","ACC":"T","ACA":"T","ACG":"T","GCT":"A","GCC":"A","GCA":"A","GCG":"A",
    "TAT":"Y","TAC":"Y","TAA":"X","TAG":"X","CAT":"H","CAC":"H","CAA":"Q","CAG":"Q",
    "AAT":"N","AAC":"N","AAA":"K","AAG":"K","GAT":"D","GAC":"D","GAA":"E","GAG":"E",
    "TGT":"C","TGC":"C","TGA":"X","TGG":"W","CGT":"R","CGC":"R","CGA":"R","CGG":"R",
    "AGT":"S","AGC":"S","AGA":"R","AGG":"R","GGT":"G","GGC":"G","GGA":"G","GGG":"G",
}


def _translate_codon_seq(dna: str, frame: int = 0) -> Tuple[str, List[str], str, str]:
    s = dna.replace("-", "").replace(".", "").upper()
    lead = s[:frame]
    body = s[frame:]
    n_cod = len(body) // 3
    codons = [body[3*i:3*i+3] for i in range(n_cod)]
    tail = body[3 * n_cod:]
    prot = "".join(_CODON_TABLE.get(c.replace("U", "T"), "X") for c in codons)
    return prot, codons, lead, tail



_DNA_RC_TRANS = str.maketrans("ACGTUacgtuMRWSYKVHDBmrwsykvhdb", "TGCAAtgcaaKYWSRMBDHVkywsrmbdhv")


def _revcomp_dna(seq: str) -> str:
    return seq.translate(_DNA_RC_TRANS)[::-1]


def _should_canonicalize_rc(seqs: Sequence[str]) -> bool:
    """Return True iff the multiset of reverse-complemented sequences strictly precedes the forward multiset."""
    fwd = sorted(s.upper().replace("U", "T") for s in seqs)
    rc = sorted(_revcomp_dna(s.upper().replace("U", "T")) for s in seqs)
    return rc < fwd




def _build_dna_complement_u8() -> np.ndarray:
    arr = np.arange(32, dtype=np.uint8)
    arr[0], arr[1], arr[2], arr[3], arr[4], arr[5] = 3, 2, 1, 0, 4, 5
    for m in range(16):
        rm = ((m & 1) << 3) | ((m & 2) << 1) | ((m & 4) >> 1) | ((m & 8) >> 3)
        arr[16 + m] = 16 + rm
    return arr


_DNA_COMPLEMENT_U8 = _build_dna_complement_u8()


def format_newick_support_scale(newick: str, scale: int = 1) -> str:
    """Structurally scale internal branch support values between [0,1] and [0,100] (safe on quoted taxon labels)."""
    from ._phylo_ops import scale_newick_supports
    return scale_newick_supports(newick, scale=scale)


def write_iqtree_report(
    path: str | os.PathLike[str],
    tree: PhyloResult,
    *,
    n_taxa: int,
    n_sites: int,
    alphabet: str,
    model_name: str,
    pi: Optional[np.ndarray] = None,
    support_scale: int = 1,
) -> None:
    """Write a standard `.iqtree`-style model, parameter, AIC/BIC, and tree-length report."""
    from ._phylo_ops import _UndirectedTree
    ut = _UndirectedTree.from_newick(tree.newick)
    tree_len = sum(float(bl) for _, _, bl, _ in ut.edges)
    k_branches = max(0, 2 * n_taxa - 3) if n_taxa >= 3 else (1 if n_taxa == 2 else 0)
    part_list = tree.stats.get("partitions")
    mn_up = str(model_name or "").upper()
    if "n_model_params" in tree.stats:
        k_model = int(tree.stats["n_model_params"])
    elif isinstance(part_list, list) and len(part_list) > 0:
        k_model = 0
        for pinfo in part_list:
            pm = str(pinfo.get("model", "")).upper()
            if "GTR" in pm or "DNA" in pm or "RNA" in pm:
                k_model += 9
            elif "+F" in pm:
                k_model += 20
            else:
                k_model += 1
        k_model += max(0, len(part_list) - 1)
    else:
        if alphabet in ("dna", "rna"):
            k_model = 9
        elif "+F" in mn_up:
            k_model = 20
        else:
            k_model = 1
        if int(tree.stats.get("used_indel", 0)):
            k_model += 1
        if int(tree.stats.get("used_c20", 0)):
            k_model += 19
    k_total = k_branches + k_model
    aic = 2.0 * k_total - 2.0 * float(tree.loglik)
    bic = k_total * math.log(max(n_sites, 1)) - 2.0 * float(tree.loglik)
    lines = [
        "CLADON Phylogenetic Model & Tree Report",
        "=======================================",
        f"Alphabet: {alphabet}",
        f"Number of taxa: {n_taxa}",
        f"Number of sites: {n_sites}",
        f"Selected substitution model: {model_name}",
        f"Gamma shape alpha: {tree.gamma_alpha:.6f}" if math.isfinite(tree.gamma_alpha) else "Gamma shape alpha: N/A",
        f"Log-likelihood of the tree: {tree.loglik:.6f}",
        f"Free parameters (branches + model): {k_total}",
        f"Akaike information criterion (AIC): {aic:.6f}",
        f"Bayesian information criterion (BIC): {bic:.6f}",
        f"Total tree length (sum of branch lengths): {tree_len:.6f}",
        f"Branch support scale: 0-{support_scale}",
    ]
    if pi is not None and len(pi) > 0:
        states = list("ACGT") if len(pi) == 4 else list(AA_ALPHABET)
        freq_str = "  ".join(f"{st}={float(v):.5f}" for st, v in zip(states, pi))
        lines.append(f"State frequencies: {freq_str}")
    lines.append("")
    lines.append("Newick tree:")
    lines.append(tree.newick)
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _joint_alphabet(asked: str, of_partitions: Sequence[str]) -> str:
    found = set(of_partitions)
    return "codon" if asked == "codon" else found.pop() if len(found) == 1 else "mixed"


def _column_pattern_indices(aln: np.ndarray, lib) -> Tuple[np.ndarray, np.ndarray]:
    """Group identical columns in-place, returning (rep_col_indices[P], weights[P]) with ZERO O(N*P) table copy."""
    n, m = aln.shape
    if max(n, m) > np.iinfo(np.int32).max:
        raise ValueError("Alignment dimensions exceed the native 32-bit index range")
    if not m:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)
    index, count = np.empty((2, m), dtype=np.int32)
    p = lib.cladon_column_classes(n, m, _p_u8(aln), _p_i32(index), _p_i32(count))
    if not 0 < p <= m or int(count[:p].sum(dtype=np.int64)) != m:
        raise RuntimeError("Unable to index alignment columns")
    return _ca(index[:p].copy(), dtype=np.int32), _ca(count[:p].copy(), dtype=np.int32)


def _reverse_precedes_indexed(
    aln: np.ndarray,
    rep_idx: np.ndarray,
    weights: np.ndarray,
    col_totals4_i32: np.ndarray,
    names: Optional[Sequence[str]],
    counts: List[Tuple[int, ...]],
) -> bool:
    """Exact row- and column-order invariant strand comparison without materializing a dense [N, P] copy."""
    n = aln.shape[0]
    totals = col_totals4_i32.astype(np.min_scalar_type(n).newbyteorder(">"))
    d = _compare_weighted_bags(((x.tobytes(), x[::-1].tobytes()) for x in totals), weights)
    if d:
        return d > 0
    rows = [c[:4] for c in counts]
    fwd, rev = sorted(rows), sorted(c[::-1] for c in rows)
    if fwd != rev:
        return rev < fwd
    row_ord = sorted(range(n), key=names.__getitem__) if (names is not None and len(names) == n) else None
    def _col_pairs():
        for c_idx in rep_idx:
            col = aln[row_ord, int(c_idx)] if row_ord is not None else aln[:, int(c_idx)]
            yield (col.tobytes(), _DNA_COMPLEMENT_U8[col].tobytes())
    return _compare_weighted_bags(_col_pairs(), weights) > 0


def _canonical_taxon_order_indexed(
    aln: np.ndarray,
    rep_idx: np.ndarray,
    weights: np.ndarray,
    names: Sequence[str],
    counts: List[Tuple[int, ...]],
    rc: bool = False,
) -> List[int]:
    """Zero-table-copy canonical taxon ordering; evaluates anchor distances only for composition ties."""
    ids = sorted(range(len(counts)), key=lambda i: (counts[i], names[i]))
    tied = {k for a, b in zip(ids, ids[1:]) if counts[a] == counts[b] for k in (a, b)}
    if not tied:
        return ids
    rows = sorted(tied)
    anchors = ids[:64]
    dist = np.zeros((len(rows), len(anchors)), dtype=np.int32)
    P = len(rep_idx)
    width = max(1, min(4096, (1 << 20) // max(1, len(anchors))))
    for start in range(0, P, width):
        cols = rep_idx[start : start + width]
        anc = aln[anchors][:, cols]
        if rc:
            anc = _DNA_COMPLEMENT_U8[anc]
        w_sl = weights[start : start + width]
        for i, k in enumerate(rows):
            rk = _DNA_COMPLEMENT_U8[aln[k, cols]] if rc else aln[k, cols]
            dist[i] += (anc != rk) @ w_sl
    dist.sort(axis=1)
    sig = {k: hashlib.sha256(d.tobytes()).digest() for k, d in zip(rows, dist)}
    return sorted(ids, key=lambda i: (counts[i], sig.get(i), names[i]))


def _column_patterns(aln: np.ndarray, lib) -> Tuple[np.ndarray, np.ndarray]:
    """Group identical columns via native prefix radix sort into distinct patterns and integer multiplicities."""
    n, m = aln.shape
    if max(n, m) > np.iinfo(np.int32).max:
        raise ValueError("Alignment dimensions exceed the native 32-bit index range")
    if not m:
        return aln, np.empty(0, dtype=np.int32)
    index, count = np.empty((2, m), dtype=np.int32)
    p = lib.cladon_column_classes(n, m, _p_u8(aln), _p_i32(index), _p_i32(count))
    if not 0 < p <= m or int(count[:p].sum(dtype=np.int64)) != m:
        raise RuntimeError("Unable to index alignment columns")
    table = aln if p == m else _ca(aln[:, index[:p]])
    return table, count[:p].copy()


def _compare_weighted_bags(key_pairs, weights: np.ndarray) -> int:
    """Compare two weighted multisets without expansion; positive means reverse sorts before forward."""
    diff: Dict[bytes, int] = {}
    for (a, b), w in zip(key_pairs, weights):
        wi = int(w)
        diff[a] = diff.get(a, 0) - wi
        diff[b] = diff.get(b, 0) + wi
    first = min((k for k, v in diff.items() if v), default=None)
    return 0 if first is None else diff[first]


def _reverse_precedes(table: np.ndarray, weights: np.ndarray, names: Optional[Sequence[str]], counts: List[Tuple[int, ...]]) -> bool:
    """Exact row- and column-order invariant strand comparison using weighted column patterns."""
    n, p = table.shape
    totals = np.empty((p, 4), dtype=np.min_scalar_type(n).newbyteorder(">"))
    for k in range(4):
        totals[:, k] = np.count_nonzero(table == k, axis=0)
    d = _compare_weighted_bags(((x.tobytes(), x[::-1].tobytes()) for x in totals), weights)
    if d:
        return d > 0
    rows = [c[:4] for c in counts]
    fwd, rev = sorted(rows), sorted(c[::-1] for c in rows)
    if fwd != rev:
        return rev < fwd
    if names is not None and len(names) == n:
        table = table[sorted(range(n), key=names.__getitem__)]
    return _compare_weighted_bags(((c.tobytes(), _DNA_COMPLEMENT_U8[c].tobytes()) for c in table.T), weights) > 0


def _should_canonicalize_rc_aligned(
    seqs: Sequence[str], names: Optional[Sequence[str]] = None, *, distinguish_ambiguous: bool = True
) -> bool:
    """Exact row- and column-order invariant strand choice for aligned DNA."""
    if not seqs:
        return False
    aln = encode_aligned_matrix_uint8(list(seqs), "dna", distinguish_ambiguous=distinguish_ambiguous)
    counts = [tuple(int(c) for c in np.bincount(row, minlength=4)) for row in aln]
    return _reverse_precedes(aln, np.ones(aln.shape[1], dtype=np.int32), names, counts)


def _dot_bracket(partner: np.ndarray) -> str:
    idx = np.arange(len(partner))
    return np.where(partner < 0, ".", np.where(partner > idx, "(", ")")).astype("U1").tobytes().decode("utf-32-le") if len(partner) else ""


def rna_consensus_structure(aligned: Sequence[str]) -> Tuple[str, np.ndarray]:
    """Consensus secondary structure of aligned RNA sequences (gaps '-' or '.'), as nested base pairs in dot-bracket notation, and the
    probability that each paired column pairs with its partner. Every sequence is folded without a limit on the span of a base pair."""
    m = max((len(s) for s in aligned), default=0)
    if any(len(s) != m for s in aligned):
        raise ValueError("rna_consensus_structure needs aligned sequences of equal length")
    rows = [np.flatnonzero([c not in "-." for c in s]).astype(np.int32) for s in aligned]
    keep = [k for k, r in enumerate(rows) if len(r)]
    if m == 0 or not keep:
        return "." * m, np.zeros(m, dtype=np.float32)
    offsets, flat = encode_flat_uint8([aligned[k].replace("-", "").replace(".", "") for k in keep], "rna")
    partner, prob = np.empty(m, dtype=np.int32), np.zeros(m, dtype=np.float32)
    col = _ca(np.concatenate([rows[k] for k in keep]), dtype=np.int32)
    if _load_native().cladon_rna_consensus_structure(len(keep), _p_i64(offsets), _p_u8(flat), _p_i32(col), m, _p_i32(partner), _p_f32(prob)) != m:
        raise RuntimeError("Native RNA consensus structure failed")
    return _dot_bracket(partner), prob


def _canonical_taxon_order(
    table: np.ndarray, weights: np.ndarray, names: Sequence[str], counts: List[Tuple[int, ...]]
) -> List[int]:
    """Row- and column-order invariant taxon ordering; computes anchor distances only for composition ties."""
    ids = sorted(range(len(counts)), key=lambda i: (counts[i], names[i]))
    tied = {k for a, b in zip(ids, ids[1:]) if counts[a] == counts[b] for k in (a, b)}
    if not tied:
        return ids
    rows = sorted(tied)
    anchors = ids[:64]
    dist = np.zeros((len(rows), len(anchors)), dtype=np.int32)
    width = max(1, (1 << 20) // len(anchors))
    for start in range(0, table.shape[1], width):
        part = table[:, start:start + width]
        anc = part[anchors]
        w_sl = weights[start:start + width]
        for i, k in enumerate(rows):
            dist[i] += (anc != part[k]) @ w_sl
    dist.sort(axis=1)
    sig = {k: hashlib.sha256(d.tobytes()).digest() for k, d in zip(rows, dist)}
    return sorted(ids, key=lambda i: (counts[i], sig.get(i), names[i]))



def _attach_copies(newick: str, copies: Dict[str, List[str]], flat: bool) -> str:
    """Put further copies of a sequence next to the one in the tree, at length zero: as a balanced binary subtree with support 0, or
    (flat) as one multifurcation."""
    from ._phylo_ops import _NwkNode, _format_newick, _parse_newick_tree
    root = _parse_newick_tree(newick)

    def balanced(labels: List[str]) -> _NwkNode:
        if len(labels) == 1:
            return _NwkNode(label=labels[0], length=0.0)
        mid = len(labels) // 2
        return _NwkNode(label="0.000000", length=0.0, children=[balanced(labels[:mid]), balanced(labels[mid:])])

    stack = [root]
    while stack:
        node = stack.pop()
        children: List[_NwkNode] = []
        for child in node.children:
            children.append(child)
            if child.children:
                stack.append(child)
                continue
            more = copies.get(child.label)
            if not more:
                continue
            if flat:
                children.extend(_NwkNode(label=nm, length=child.length) for nm in more)
            else:
                top = balanced([child.label, *more])
                top.length = child.length
                children[-1] = top
        node.children = children
    return _format_newick(root)


def _reorder_alignment_inplace(aln: np.ndarray, order: Sequence[int], rc: bool) -> None:
    """Apply row permutation in cycles (one-row scratch) and optional in-place DNA reverse complement."""
    seen = set()
    for i, k in enumerate(order):
        if i in seen or k == i:
            continue
        saved = aln[i].copy()
        j = i
        while order[j] != i:
            aln[j] = aln[order[j]]
            seen.add(j)
            j = order[j]
        aln[j] = saved
        seen.add(j)
    if rc:
        lut = _DNA_COMPLEMENT_U8.tobytes().ljust(256, b"\x00")
        for row in aln:
            row[:] = np.frombuffer(row.tobytes().translate(lut)[::-1], dtype=np.uint8)


class Cladon:
    """
    CLADON: Structure-Aware Multiple Sequence Alignment & Phylogenetic Tree Inference Engine
    with no dataset-specific tuning.
    """
    _W_SEQ = 1.0
    _W_3DI = 1.0
    _W_PSSM = 1.0
    _RHO_3DI = 1.0
    _CONSISTENCY_ROUNDS = 2
    _REFINE_ROUNDS = 2
    _NULL_ALPHA = 0.01

    def __init__(self, device: str = "auto", threads: Optional[int] = None):
        self.lib = _load_native()
        self.ctmc = load_ctmc_tables()
        self.device = check_device(device)
        self.threads = threads
        self._warned_fallback = False
        if threads is not None:
            if int(threads) < 1:
                raise ValueError(f"threads must be >= 1 (got {threads!r})")
            if hasattr(self.lib, "cladon_set_num_threads"):
                self.lib.cladon_set_num_threads(int(threads))

    def _encode_proteins(
        self, offsets: np.ndarray, aa_flat: np.ndarray
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray], np.ndarray, str, Optional[str]]:
        """
        Encode proteins returning (q3, zp_f32, zp_f16_u16view, qp, encoder_name, mmap_path_to_cleanup).
        For large corpora (tot > 500k residues), zp is returned as a memory-mapped float16 uint16 view (zp_f16)
        to avoid holding a full float32 480-dim embedding array in RAM!
        """
        if self.device != "cpp_lite":
            from .encoder import encode_proteins_esm35, weights_problem

            res = encode_proteins_esm35(offsets, aa_flat, device=self.device)
            if res is not None:
                q3, h, qp, mmap_path = res
                q3_c = _ca(q3, dtype=np.float32)
                qp_c = _ca(qp, dtype=np.float32)
                if h.dtype == np.float16:
                    # Keep memory-mapped FP16 view directly (zero RAM copy!)
                    h_u16 = h.view(np.uint16)
                    return q3_c, None, h_u16, qp_c, "cladon_esm35", mmap_path
                return q3_c, _ca(h, dtype=np.float32), None, qp_c, "cladon_esm35", None
            if not self._warned_fallback:
                warnings.warn(
                    f"{weights_problem() or 'The protein encoder could not run.'} Using the small built-in encoder instead, which is less "
                    "accurate on distant relatives.",
                    UserWarning,
                    stacklevel=2,
                )
                self._warned_fallback = True

        N = len(offsets) - 1
        tot = int(offsets[-1])
        q3 = np.empty((tot, 20), dtype=np.float32)
        zp = np.empty((tot, 32), dtype=np.float32)
        qp = np.empty((tot, 20), dtype=np.float32)
        _ensure_fallback_encoder(self.lib)
        rc = self.lib.cladon_encode_batch(
            N, _p_i64(offsets), _p_u8(aa_flat), _p_f32(q3), _p_f32(zp), _p_f32(qp)
        )
        if rc != 0:
            raise RuntimeError("Native C++ fallback encoder failed")
        return q3, zp, None, qp, "cladon_hybrid_cpp", None

    def _run_forward_homology_test(
        self,
        ds: CanonicalDataset,
        nonempty_unique: List[int],
        eu: np.ndarray,
        ev: np.ndarray,
        offsets: np.ndarray,
        aa_flat: np.ndarray,
        q3: Optional[np.ndarray],
        zp_f32: Optional[np.ndarray],
        zp_f16: Optional[np.ndarray],
        qp: Optional[np.ndarray],
        is_prot: bool,
        A_dim: int,
        D_emb: int,
        pi_seq, ev_seq, U_seq, Uinv_seq,
        pi_3di, ev_3di, U_3di, Uinv_3di,
        em_d1: float, em_e1: float, em_d2: float, em_e2: float,
    ) -> Tuple[bool, float, float, float, float]:
        """
        Unified Orientation-Preserving Product-Group S_6^K Homology Calibration (Zero Re-Encoding):
          - Orders testable sequences by canonical RC-invariant SHA-256 digest (preventing lexicographic
            N-terminal prefix pairing bias at large N) and pairs consecutive disjoint entries (capped at 32).
          - Reuses already-encoded forward residue features (AA, 3Di, PSSM) with per-sequence 1D degree-3
            Legendre log-probability detrending, off-diagonal Karlin-Altschul lambda calibration, and a
            single unified banded Pair-HMM (H = 256) with zero-frameshift phase-matched domain-seam resets
            across the 5 block boundaries of v (un-cut u).
          - Evaluates ONE exact finite product-group G = S_6^K permutation test across all N >= 2 and all
            sequence lengths (zero k=3->4 cliff, zero 4M discontinuity, zero moment-matching, exact struct_3di
            and DNA reverse-complement invariance).
        """
        w0 = self._W_SEQ
        w1 = self._W_3DI if is_prot else 0.0
        w3 = self._W_PSSM if is_prot else 0.0

        # ds.unique_seqs is already canonically sorted by SHA-256 in canonicalize_sequences() (and strand-canonicalized
        # for DNA/RNA), so scanning nonempty_unique in order is O(64), row-shuffle invariant, and prefix-unbiased.
        max_testable = 2 * _HOMOLOGY_MAX_PAIRS
        testable: List[int] = []
        for u in nonempty_unique:
            if _is_homology_testable(offsets, aa_flat, u, A_dim):
                testable.append(u)
                if len(testable) >= max_testable:
                    break
        if not testable:
            return False, 0.0, 1.0, 0.0, 0.0
        if len(testable) == 1:
            if len(ds.unique_to_origs[testable[0]]) < 2:
                return False, 0.0, 1.0, 0.0, 0.0
            u_list = [testable[0]]
            v_list = [testable[0]]
        else:
            k_pairs = min(_HOMOLOGY_MAX_PAIRS, len(testable) // 2)
            u_list = [testable[2 * i] for i in range(k_pairs)]
            v_list = [testable[2 * i + 1] for i in range(k_pairs)]

        u_arr = _ca(u_list, dtype=np.int32)
        v_arr = _ca(v_list, dtype=np.int32)
        r_sc = np.zeros(len(u_list), dtype=np.float32)
        n_sc = np.zeros(len(u_list), dtype=np.float32)
        stats4 = np.zeros(4, dtype=np.float64)
        self.lib.cladon_score_forward_block_null(
            len(u_list), _p_i32(u_arr), _p_i32(v_arr), _p_i64(offsets), _p_u8(aa_flat),
            _p_f32(q3), _p_f32(qp), A_dim,
            _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
            _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
            self._RHO_3DI, w0, w1, w3,
            em_d1, em_e1, em_d2, em_e2,
            _p_f32(r_sc), _p_f32(n_sc), _p_f64(stats4),
        )
        p_val = float(stats4[0]) if math.isfinite(float(stats4[0])) else 1.0
        z_val = float(stats4[1]) if math.isfinite(float(stats4[1])) else 0.0
        n_mu  = float(stats4[2]) if math.isfinite(float(stats4[2])) else 0.0
        n_sd  = float(stats4[3]) if math.isfinite(float(stats4[3])) else 0.0
        return (p_val < self._NULL_ALPHA), z_val, p_val, n_mu, n_sd

    def _align_codon_mode(
        self,
        records: Sequence[Tuple[str, str]],
        frame: int,
        run_null_calibration: bool,
        auto_detected: bool,
        orf_p: Optional[float] = None,
    ) -> MSAResult:
        prot_recs, codon_lists, leads, tails = [], [], [], []
        n_u = sum(sq.upper().count("U") for _, sq in records)
        n_t = sum(sq.upper().count("T") for _, sq in records)
        out_alpha = "rna" if n_u > n_t else "dna"
        for nm, sq in records:
            raw_clean = sq.replace("-", "").replace(".", "").upper()
            raw_clean = raw_clean.replace("T", "U") if out_alpha == "rna" else raw_clean.replace("U", "T")
            prot, codons, lead, tail = _translate_codon_seq(raw_clean, frame=frame)
            prot_recs.append((nm, prot))
            codon_lists.append(codons)
            leads.append(lead)
            tails.append(tail)

        p_res = self.align(prot_recs, alphabet="protein", run_null_calibration=run_null_calibration)
        max_lead = max((len(x) for x in leads), default=0)
        max_tail = max((len(x) for x in tails), default=0)
        nuc_aligned = []
        for aln_p, codons, lead, tail in zip(p_res.aligned_seqs, codon_lists, leads, tails):
            out_c = []
            if max_lead > 0:
                out_c.append("-" * (max_lead - len(lead)) + lead)
            ci = 0
            for ch in aln_p:
                if ch == "-":
                    out_c.append("---")
                else:
                    out_c.append(codons[ci] if ci < len(codons) else "---")
                    ci += 1
            if max_tail > 0:
                out_c.append(tail + "-" * (max_tail - len(tail)))
            nuc_aligned.append("".join(out_c))

        col_rel = np.repeat(p_res.col_reliability, 3)
        if max_lead > 0:
            col_rel = np.concatenate([np.zeros(max_lead, dtype=np.float32), col_rel])
        if max_tail > 0:
            col_rel = np.concatenate([col_rel, np.zeros(max_tail, dtype=np.float32)])
        st = {**p_res.stats, "mode": "codon_auto" if auto_detected else "codon", "orf_frame": frame}
        if orf_p is not None:
            st["orf_p"] = float(orf_p)
        return MSAResult(
            names=p_res.names, aligned_seqs=nuc_aligned, alphabet=out_alpha,
            col_reliability=col_rel, homologous=p_res.homologous,
            homology_z=p_res.homology_z, homology_p=p_res.homology_p,
            stats=st,
        )

    def align(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
        struct_3di: Optional[Dict[str, str] | str] = None,
        pbx_filter: Optional[object] = None,
        pbx_min_cells: int = 1,
    ) -> MSAResult:
        t0 = time.perf_counter()
        check_alphabet(alphabet)
        if isinstance(records, (str, os.PathLike)):
            records = read_alignment(records)
        else:
            records = list(records)
        if len(records) == 0:
            raise ValueError("No FASTA sequences found in input (expected >= 1 non-empty sequence).")
        if not any(ch.isalpha() for _, s in records for ch in s):
            raise ValueError("Input contains no valid nucleotide or amino-acid sequence characters.")
        if pbx_filter is not None:
            records = select_expressed_from_pbx(records, pbx_filter, min_cells=int(pbx_min_cells))
            if len(records) < 2:
                raise ValueError(
                    f"pbx_filter matched only {len(records)} expressed sequence(s) (need >= 2 for alignment)"
                )

        if alphabet == "codon":
            return self._align_codon_mode(records, frame=0, run_null_calibration=run_null_calibration, auto_detected=False)

        # Automatic Frame-Aware Codon Alignment via Exact Non-Coding ORF Null Test when alphabet == "auto"
        auto_orf_p: Optional[float] = None
        if alphabet == "auto":
            raw_seqs = [r[1] for r in records]
            det = detect_alphabet(raw_seqs)
            if det in ("dna", "rna"):
                is_coding, best_frame, orf_p = detect_coding_orf(raw_seqs, alpha=self._NULL_ALPHA)
                auto_orf_p = float(orf_p)
                if is_coding:
                    if best_frame >= 3:
                        rc_recs = [(nm, _revcomp_dna(sq)) for nm, sq in records]
                        rc_res = self._align_codon_mode(
                            rc_recs, frame=best_frame - 3, run_null_calibration=run_null_calibration,
                            auto_detected=True, orf_p=orf_p,
                        )
                        st_rc = dict(rc_res.stats)
                        st_rc["orf_strand"] = "-"
                        aligned = [_revcomp_dna(s) for s in rc_res.aligned_seqs]
                        if det == "rna":  # _revcomp_dna() always emits T
                            aligned = [s.replace("T", "U") for s in aligned]
                        return MSAResult(
                            names=rc_res.names,
                            aligned_seqs=aligned,
                            alphabet=det,
                            col_reliability=rc_res.col_reliability[::-1].copy(),
                            homologous=rc_res.homologous,
                            homology_z=rc_res.homology_z,
                            homology_p=rc_res.homology_p,
                            stats=st_rc,
                        )
                    return self._align_codon_mode(
                        records, frame=best_frame, run_null_calibration=run_null_calibration,
                        auto_detected=True, orf_p=orf_p,
                    )
            alphabet = det

        # Exact Z_2 canonical-strand symmetry for unstranded non-coding DNA:
        # Both X and revcomp(X) map to the identical canonical multiset min(X, revcomp(X)),
        # yielding exact 0 differing residue pairs (Jaccard == 1.0) and identical homology_p!
        if alphabet == "dna" and len(records) >= 2 and _should_canonicalize_rc([r[1] for r in records]):
            rc_records = [(nm, _revcomp_dna(sq)) for nm, sq in records]
            rc_res = self.align(rc_records, alphabet="dna", run_null_calibration=run_null_calibration, struct_3di=struct_3di)
            return MSAResult(
                names=rc_res.names,
                aligned_seqs=[_revcomp_dna(s) for s in rc_res.aligned_seqs],
                alphabet=rc_res.alphabet,
                col_reliability=rc_res.col_reliability[::-1].copy(),
                homologous=rc_res.homologous,
                homology_z=rc_res.homology_z,
                homology_p=rc_res.homology_p,
                stats=rc_res.stats,
            )

        ds = canonicalize_sequences(records, alphabet=alphabet)
        N = len(ds.unique_seqs)
        is_prot = (ds.alphabet == "protein")
        A_dim = 20 if is_prot else 4

        offsets, aa_flat = encode_flat_uint8(ds.unique_seqs, ds.alphabet)
        encoder_used = "nucleotide_gtr"
        q3 = zp_f32 = zp_f16 = qp = None
        mmap_path: Optional[str] = None
        used_direct_3di = 0

        try:
            if is_prot:
                q3, zp_f32, zp_f16, qp, encoder_used, mmap_path = self._encode_proteins(offsets, aa_flat)
                # Direct experimental/AlphaFold 3Di structure input override!
                if struct_3di is not None:
                    s3_map = dict(parse_fasta(struct_3di)) if isinstance(struct_3di, (str, os.PathLike)) else dict(struct_3di)
                    # Map by any original name matching each unique representative
                    rep_map: Dict[str, str] = {}
                    for uid, orig_idxs in enumerate(ds.unique_to_origs):
                        for oi in orig_idxs:
                            nm = ds.orig_names[oi]
                            if nm in s3_map:
                                rep_map[ds.unique_names[uid]] = s3_map[nm]
                                break
                    if rep_map:
                        q3_ov, has_ov = encode_struct_3di_flat(ds.unique_names, ds.unique_seqs, offsets, rep_map)
                        if q3 is None:
                            q3 = np.full((int(offsets[-1]), 20), 0.05, dtype=np.float32)
                        for u in range(N):
                            if has_ov[u]:
                                st, en = int(offsets[u]), int(offsets[u + 1])
                                q3[st:en] = q3_ov[st:en]
                                used_direct_3di += 1
                    if used_direct_3di == 0:
                        warnings.warn(
                            f"None of the {len(s3_map)} sequences given as struct_3di has the name of an input sequence "
                            f"(e.g. {next(iter(s3_map), '')!r} and {ds.orig_names[0]!r}); they are not used.",
                            UserWarning, stacklevel=2,
                        )

                pi_seq = _ca(self.ctmc["pi_lg"], dtype=np.float64)
                ev_seq = _ca(self.ctmc["ev_lg"], dtype=np.float64)
                U_seq  = _ca(self.ctmc["U_lg"], dtype=np.float64)
                Uinv_seq = _ca(self.ctmc["Uinv_lg"], dtype=np.float64)
                pi_3di = _ca(self.ctmc["pi_3di"], dtype=np.float64)
                ev_3di = _ca(self.ctmc["ev_3di"], dtype=np.float64)
                U_3di  = _ca(self.ctmc["U_3di"], dtype=np.float64)
                Uinv_3di = _ca(self.ctmc["Uinv_3di"], dtype=np.float64)
            else:
                pi_seq, ev_seq, U_seq, Uinv_seq = build_reversible_dna_gtr(None, aa_flat)
                pi_3di = ev_3di = U_3di = Uinv_3di = None

            z_for_sketch = zp_f32 if zp_f32 is not None else (zp_f16.view(np.float16) if zp_f16 is not None else None)
            sketches = _ca(_build_multiscale_sketches(N, offsets, aa_flat, q3, z_for_sketch, ds.alphabet), dtype=np.float32)
            D_emb = int(zp_f32.shape[1]) if zp_f32 is not None else (int(zp_f16.shape[1]) if zp_f16 is not None else 0)
            tot_res = int(offsets[-1])
            use_gpu_msa = 0
            if self.device in ("auto", "cuda", "cuda:0"):
                env_msa_fb = os.environ.get("CLADON_MSA_CUDA_FATBIN")
                if env_msa_fb is not None:
                    msa_fb = Path(env_msa_fb) if env_msa_fb.strip() else None
                else:
                    msa_fb = Path(__file__).resolve().parent / "data" / "cladon_msa_cuda.fatbin"
                if msa_fb is not None and msa_fb.is_file() and int(self.lib.cladon_msa_cuda_init(os.fsencode(msa_fb))) == 1:
                    use_gpu_msa = 1
            out_col = np.empty(max(1, tot_res), dtype=np.int32)
            stats6 = np.zeros(6, dtype=np.float32)
            M = int(self.lib.cladon_run_unified_msa(
                N, _p_i64(offsets), _p_u8(aa_flat),
                _p_f32(q3), _p_f32(zp_f32), _p_u16(zp_f16), _p_f32(qp),
                _p_f32(sketches), int(sketches.shape[1]),
                A_dim,
                _p_f64(pi_seq), _p_f64(ev_seq), _p_f64(U_seq), _p_f64(Uinv_seq),
                _p_f64(pi_3di), _p_f64(ev_3di), _p_f64(U_3di), _p_f64(Uinv_3di),
                D_emb,
                self._RHO_3DI, self._W_SEQ, self._W_3DI if is_prot else 0.0,
                1.0 if is_prot else 0.0, self._W_PSSM if is_prot else 0.0,
                self._CONSISTENCY_ROUNDS, self._REFINE_ROUNDS, 1 | (2 if alphabet == "rna" else 0), use_gpu_msa,
                _p_i32(out_col), _p_f32(stats6),
            ))
            if M < 0:
                raise RuntimeError("Native CLADON unified MSA failed")

            col_gamma = np.zeros(M, dtype=np.float32)
            if M > 0 and N > 0:
                self.lib.cladon_msa_copy_gamma(_p_f32(col_gamma), int(M))
            structure, pair_prob = "", None
            if ds.alphabet == "rna" and M > 0:
                partner, prob = np.empty(M, dtype=np.int32), np.zeros(M, dtype=np.float32)
                if int(self.lib.cladon_msa_copy_structure(_p_i32(partner), _p_f32(prob), M)) == M:
                    structure, pair_prob = _dot_bracket(partner), prob
                elif N == 1:
                    structure, pair_prob = rna_consensus_structure(ds.unique_seqs)
                else:
                    structure, pair_prob = "." * M, np.zeros(M, dtype=np.float32)

            unique_aligned = []
            gap_byte = ord("-")
            row_buf = np.empty(M, dtype=np.uint8)
            for u in range(N):
                o0, o1 = int(offsets[u]), int(offsets[u + 1])
                seq_u = ds.unique_seqs[u]
                if ds.alphabet == "rna":
                    seq_u = seq_u.replace("T", "U")
                if seq_u.isascii():
                    row_buf.fill(gap_byte)
                    if o1 > o0:
                        row_buf[out_col[o0:o1]] = np.frombuffer(seq_u.encode("ascii"), dtype=np.uint8)
                    unique_aligned.append(row_buf.tobytes().decode("ascii"))
                else:
                    uch = np.full(M, "-", dtype="<U1")
                    if o1 > o0:
                        uch[out_col[o0:o1]] = list(seq_u)
                    unique_aligned.append("".join(uch))
            eu = np.zeros(0, dtype=np.int32)
            ev = np.zeros(0, dtype=np.int32)
            spanner_mode = "trivial" if N <= 1 else "unified_recursive_msa"

            orig_aligned = [unique_aligned[ds.orig_to_unique[i]] for i in range(len(ds.orig_names))]

            mean_gamma = float(np.mean(col_gamma)) if M > 0 else 0.0
            homologous: Optional[bool] = None
            hom_z = float("nan")
            hom_p = float("nan")
            null_mu = float("nan")
            null_sigma = float("nan")

            lens_arr = offsets[1:] - offsets[:-1]
            nonempty_unique = [u for u in range(N) if int(lens_arr[u]) > 0]
            nonempty_orig_count = sum(len(ds.unique_to_origs[u]) for u in nonempty_unique)

            if run_null_calibration and nonempty_orig_count >= 2:
                # Use canonical evolutionary Pair-HMM gap parameters (independent of MSA-fitted EM!)
                # so ungapped conserved families never collapse em_d1 -> 1e-4 across block seams.
                em_d1, em_e1, em_d2, em_e2 = (0.04, 0.72, 0.004, 0.92) if is_prot else (0.025, 0.75, 0.003, 0.96)
                homologous, hom_z, hom_p, null_mu, null_sigma = self._run_forward_homology_test(
                    ds, nonempty_unique, eu, ev, offsets, aa_flat,
                    q3, zp_f32, zp_f16, qp, is_prot, A_dim, D_emb,
                    pi_seq, ev_seq, U_seq, Uinv_seq, pi_3di, ev_3di, U_3di, Uinv_3di,
                    em_d1, em_e1, em_d2, em_e2,
                )
                if not homologous:
                    col_gamma[:] = 0.0
                    structure, pair_prob = "", None
        finally:
            # Release memory-mapped FP16 embedding file cleanly!
            z_for_sketch = None
            zp_f16 = None
            if mmap_path and os.path.exists(mmap_path):
                try:
                    os.unlink(mmap_path)
                except OSError:
                    pass

        dt = time.perf_counter() - t0
        return MSAResult(
            names=ds.orig_names,
            aligned_seqs=orig_aligned,
            alphabet=ds.alphabet,
            col_reliability=col_gamma,
            homologous=homologous,
            homology_z=float(hom_z),
            homology_p=float(hom_p),
            consensus_structure=structure,
            pair_probability=pair_prob,
            stats={
                "time_s": round(dt, 4),
                "encoder": encoder_used,
                "used_fp16_mmap": int(mmap_path is not None),
                "used_direct_3di": used_direct_3di,
                "scaling_path": spanner_mode,
                "n_seqs": len(ds.orig_names),
                "n_unique": N, "homology_status": ("no_homology_detected" if homologous is False else ("homologous" if homologous is True else "not_tested")),
                "n_cols": M,
                "n_spanner_edges": len(eu),
                "mean_col_reliability": round(mean_gamma, 4),
                "em_delta1": round(float(stats6[0]), 5),
                "em_eps1": round(float(stats6[1]), 4),
                "em_delta2": round(float(stats6[2]), 5),
                "em_eps2": round(float(stats6[3]), 4),
                "mean_beta_ka": round(float(stats6[4]), 4),
                "rejected_rearr_frac": round(float(stats6[5]), 4),
                "null_mu": round(null_mu, 4) if not math.isnan(null_mu) else None,
                "null_sigma": round(null_sigma, 4) if not math.isnan(null_sigma) else None,
                **({"orf_p": float(auto_orf_p)} if auto_orf_p is not None else {}),
            },
        )

    def add_to_alignment(
        self,
        existing: MSAResult | Sequence[Tuple[str, str]] | str,
        new_records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        keep_length: bool = False,
    ) -> MSAResult:
        """
        Incremental `--add` alignment mode:
        Aligns `new_records` onto an existing MSA without altering the existing alignment's column homology,
        inserting new gap columns cleanly where added sequences carry insertions.
        """
        t0 = time.perf_counter()
        check_alphabet(alphabet, ("auto", "protein", "dna", "rna"))
        if isinstance(existing, MSAResult):
            ex_recs = list(zip(existing.names, existing.aligned_seqs))
            if alphabet == "auto":
                alphabet = existing.alphabet
        elif isinstance(existing, (str, os.PathLike)):
            ex_recs = read_alignment(existing)
        else:
            ex_recs = list(existing)

        if isinstance(new_records, (str, os.PathLike)):
            new_recs = read_alignment(new_records)
        else:
            new_recs = list(new_records)

        if not ex_recs:
            return self.align(new_recs, alphabet=alphabet, run_null_calibration=False)
        M_ex = len(ex_recs[0][1])
        if any(len(s) != M_ex for _, s in ex_recs):
            raise ValueError("Existing alignment sequences must have equal length.")
        if not new_recs:
            ex_seqs = [r[1] for r in ex_recs]
            det_a = alphabet if alphabet != "auto" else detect_alphabet(ex_seqs)
            cs0, pp0 = ("", None)
            if det_a == "rna":
                if isinstance(existing, MSAResult) and existing.consensus_structure:
                    cs0 = existing.consensus_structure
                    pp0 = existing.pair_probability
                else:
                    cs0, pp0 = rna_consensus_structure(ex_seqs)
            return MSAResult(
                names=[r[0] for r in ex_recs], aligned_seqs=ex_seqs,
                alphabet=det_a,
                col_reliability=np.ones(M_ex, dtype=np.float32),
                homologous=(existing.homologous if isinstance(existing, MSAResult) else None),
                homology_z=float("nan"), homology_p=float("nan"),
                stats={"time_s": round(time.perf_counter() - t0, 4), "mode": "add", "n_added": 0},
                consensus_structure=cs0,
                pair_probability=pp0,
            )

        if alphabet == "auto":
            alphabet = detect_alphabet([r[1] for r in ex_recs])
        is_prot = (alphabet == "protein")
        S_dim = 20 if is_prot else 4

        # Build occupancy-aware column profile of existing MSA (canonical SHA-256 ref selection -> 100% row-order invariant!)
        aln_u8 = encode_aligned_matrix_uint8([r[1].upper() for r in ex_recs], alphabet)
        prof_seq = np.zeros((M_ex, S_dim), dtype=np.float32)
        for s in range(S_dim):
            prof_seq[:, s] = (aln_u8 == s).sum(axis=0)
        col_cnt = prof_seq.sum(axis=1)
        col_occ = np.clip(col_cnt / max(1.0, float(len(ex_recs))), 1e-4, 1.0).astype(np.float32)
        rs = np.maximum(col_cnt[:, None], 1.0)
        prof_seq /= rs

        # Compute log-odds scoring matrix against profile using exact CTMC M_ratio(t=1.0)
        if is_prot:
            pi_s, ev_s, U_s, Uinv_s = self.ctmc["pi_lg"], self.ctmc["ev_lg"], self.ctmc["U_lg"], self.ctmc["Uinv_lg"]
            P1 = (U_s * np.exp(1.0 * ev_s)[None, :]) @ Uinv_s
            M_mat = (P1 / np.maximum(pi_s[None, :], 1e-12)).astype(np.float32)
            prof_score = np.log(np.maximum(prof_seq @ M_mat.T, 1e-6))
            # Canonical SHA-256 sorted reference selection (row-order invariant for any N!)
            canon_ex = sorted(
                ex_recs,
                key=lambda r: hashlib.sha256(r[1].upper().encode("utf-8")).digest(),
            )
            step_r = max(1, len(canon_ex) // 32)
            ref_sub = canon_ex[::step_r]
            ug_ref = [s.replace("-", "").replace(".", "").upper() for _, s in ref_sub]
            off_r, flat_r = encode_flat_uint8(ug_ref, "protein")
            q3_r, _, _, _, _, mmp_r = self._encode_proteins(off_r, flat_r)
            if mmp_r and os.path.exists(mmp_r):
                try: os.unlink(mmp_r)
                except OSError: pass
            prof_3di = np.zeros((M_ex, 20), dtype=np.float32)
            cnt_3di = np.zeros(M_ex, dtype=np.float32)
            for idx_r, (_, sq) in enumerate(ref_sub):
                st = int(off_r[idx_r]); pos_r = 0
                for c, ch in enumerate(sq):
                    if ch not in ("-", "."):
                        if st + pos_r < len(q3_r):
                            prof_3di[c] += q3_r[st + pos_r]
                            cnt_3di[c] += 1.0
                        pos_r += 1
            prof_3di /= np.maximum(cnt_3di[:, None], 1.0)
            pi_3, ev_3, U_3, Uinv_3 = self.ctmc["pi_3di"], self.ctmc["ev_3di"], self.ctmc["U_3di"], self.ctmc["Uinv_3di"]
            P3 = (U_3 * np.exp(1.0 * ev_3)[None, :]) @ Uinv_3
            M3 = (P3 / np.maximum(pi_3[None, :], 1e-12)).astype(np.float32)
            prof_3di_M = prof_3di @ M3.T
        else:
            pi_s, ev_s, U_s, Uinv_s = build_reversible_dna_gtr(aln_u8)
            P1 = (U_s * np.exp(0.5 * ev_s)[None, :]) @ Uinv_s
            M_mat = (P1 / np.maximum(pi_s[None, :], 1e-12)).astype(np.float32)
            prof_score = np.log(np.maximum(prof_seq @ M_mat.T, 1e-6))
            prof_3di_M = None

        # Encode new sequences once
        new_clean = [s.replace("-", "").replace(".", "").upper() for _, s in new_recs]
        if alphabet == "rna":
            new_clean = [s.replace("T", "U") for s in new_clean]
        elif alphabet == "dna":
            new_clean = [s.replace("U", "T") for s in new_clean]
        off_n, flat_n = encode_flat_uint8(new_clean, alphabet)
        q3_n = None
        if is_prot:
            q3_n, _, _, _, _, mmp_n = self._encode_proteins(off_n, flat_n)
            if mmp_n and os.path.exists(mmp_n):
                try: os.unlink(mmp_n)
                except OSError: pass

        # Align each new sequence to the existing profile via exact affine Needleman-Wunsch (keeping existing cols fixed!)
        # Track max insertion length before each existing column c in 0..M_ex (slot M_ex = trailing insertion)
        gap_open = -2.5 if is_prot else -2.0
        gap_ext  = -0.35 if is_prot else -0.30
        max_ins = np.zeros(M_ex + 1, dtype=np.int32)
        new_mappings: List[Tuple[Dict[int, str], Dict[int, str]]] = []

        for k, seq_k in enumerate(new_clean):
            st, en = int(off_n[k]), int(off_n[k + 1])
            L = en - st
            if L == 0:
                new_mappings.append(({}, {}))
                continue
            a_k = flat_n[st:en]
            # Score matrix S[L, M_ex]
            S_mat = np.zeros((L, M_ex), dtype=np.float32)
            valid_a = a_k < S_dim
            if np.any(valid_a):
                S_mat[valid_a] = prof_score[:, a_k[valid_a]].T
            if is_prot and q3_n is not None and prof_3di_M is not None:
                S_mat += np.log(np.maximum(q3_n[st:en] @ prof_3di_M.T, 1e-6))

            # Occupancy-aware Profile-HMM affine-gap DP (single log(col_occ) match-entry prior, no double emission scaling!):
            occ_log_m = np.log(col_occ).astype(np.float32)
            del_open_c = (gap_open * col_occ).astype(np.float32)
            del_ext_c  = (gap_ext  * col_occ).astype(np.float32)
            S_mat = S_mat + occ_log_m[None, :]

            NEG = -1e20
            dpM = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            dpX = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            dpY = np.full((L + 1, M_ex + 1), NEG, dtype=np.float32)
            tbM = np.zeros((L + 1, M_ex + 1), dtype=np.uint8)
            dpM[0, 0] = 0.0
            for j in range(1, M_ex + 1):
                dpX[0, j] = (del_open_c[0] if j == 1 else dpX[0, j - 1] + del_ext_c[j - 1])
            for i in range(1, L + 1):
                dpY[i, 0] = gap_open + (i - 1) * gap_ext

            for i in range(1, L + 1):
                srow = S_mat[i - 1]
                for j in range(1, M_ex + 1):
                    m0 = dpM[i - 1, j - 1]; x0 = dpX[i - 1, j - 1]; y0 = dpY[i - 1, j - 1]
                    best_p = m0; st_p = 0
                    if x0 > best_p: best_p = x0; st_p = 1
                    if y0 > best_p: best_p = y0; st_p = 2
                    dpM[i, j] = best_p + srow[j - 1]
                    tbM[i, j] = st_p
                    dpX[i, j] = max(dpM[i, j - 1] + del_open_c[j - 1], dpX[i, j - 1] + del_ext_c[j - 1])
                    dpY[i, j] = max(dpM[i - 1, j] + gap_open, dpY[i - 1, j] + gap_ext)

            # Backtrack
            i, j = L, M_ex
            state = int(np.argmax([dpM[i, j], dpX[i, j], dpY[i, j]]))
            col_char: Dict[int, str] = {}
            ins_buf: Dict[int, List[str]] = {}
            while i > 0 or j > 0:
                if state == 0 and i > 0 and j > 0:
                    col_char[j - 1] = seq_k[i - 1]
                    state = int(tbM[i, j])
                    i -= 1; j -= 1
                elif state == 1 and j > 0:
                    # Gap in new sequence (advance existing column j)
                    state = 0 if (dpM[i, j - 1] + del_open_c[j - 1] >= dpX[i, j - 1] + del_ext_c[j - 1]) else 1
                    j -= 1
                elif i > 0:
                    # Insertion in new sequence before column j
                    ins_buf.setdefault(j, []).append(seq_k[i - 1])
                    state = 0 if (dpM[i - 1, j] + gap_open >= dpY[i - 1, j] + gap_ext) else 2
                    i -= 1
                else:
                    j -= 1
            ins_str = {c: "".join(reversed(v)) for c, v in ins_buf.items()}
            for c, s_ins in ins_str.items():
                if len(s_ins) > max_ins[c]:
                    max_ins[c] = len(s_ins)
            new_mappings.append((col_char, ins_str))

        if keep_length:
            max_ins[:] = 0

        # Assemble combined alignment preserving all existing columns (+ gap columns for insertions unless keep_length=True)
        out_names = [r[0] for r in ex_recs] + [r[0] for r in new_recs]
        out_seqs: List[str] = []
        for _, sq in ex_recs:
            parts = []
            for c in range(M_ex):
                if max_ins[c] > 0:
                    parts.append("-" * int(max_ins[c]))
                parts.append(sq[c])
            if max_ins[M_ex] > 0:
                parts.append("-" * int(max_ins[M_ex]))
            out_seqs.append("".join(parts))

        for col_char, ins_str in new_mappings:
            parts = []
            for c in range(M_ex):
                mi = int(max_ins[c])
                if mi > 0:
                    ins = ins_str.get(c, "")
                    parts.append(ins + "-" * (mi - len(ins)))
                parts.append(col_char.get(c, "-"))
            mi_end = int(max_ins[M_ex])
            if mi_end > 0:
                ins = ins_str.get(M_ex, "")
                parts.append(ins + "-" * (mi_end - len(ins)))
            out_seqs.append("".join(parts))

        M_tot = len(out_seqs[0]) if out_seqs else 0
        structure, pair_prob = rna_consensus_structure(out_seqs) if alphabet == "rna" else ("", None)
        return MSAResult(
            names=out_names, aligned_seqs=out_seqs, alphabet=alphabet, consensus_structure=structure, pair_probability=pair_prob,
            col_reliability=np.array([sum(1 for s in out_seqs if s[c] != '-') / max(1, len(out_seqs)) for c in range(M_tot)], dtype=np.float32),
            homologous=None, homology_z=float("nan"), homology_p=float("nan"),
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "mode": "add",
                "n_existing": len(ex_recs),
                "n_added": len(new_recs),
                "n_cols": M_tot,
            },
        )

    def _run_tree(self, N: int, M: int, call) -> Tuple[object, int]:
        """call(library) on the GPU where that is asked for or worth it, else (or if the GPU is out of memory) on the CPU."""
        lib = self.lib
        wants_gpu = self.device.startswith("cuda")
        if wants_gpu and self.device not in ("cuda", "cuda:0"):
            warnings.warn(
                f"Trees use the first visible GPU only, not {self.device!r}: set CUDA_VISIBLE_DEVICES={self.device[5:]} and device='cuda'. Using the CPU.",
                UserWarning, stacklevel=4,
            )
        elif wants_gpu or (self.device == "auto" and N * M >= 16384):
            cuda_lib = _load_cuda_tree()
            if cuda_lib is not None:
                lib = cuda_lib
                if self.threads is not None and hasattr(cuda_lib, "cladon_set_num_threads"):
                    cuda_lib.cladon_set_num_threads(int(self.threads))
            elif wants_gpu:
                warnings.warn(
                    "The GPU tree library is not installed (it comes with the Linux wheels; from source: `cladon build-native --cuda-tree`); using the CPU.",
                    UserWarning,
                    stacklevel=4,
                )
        rc = int(call(lib))
        if rc == 2 and lib is not self.lib:
            if wants_gpu:
                warnings.warn(
                    "CUDA tree backend unavailable or out of GPU memory for device='cuda'; falling back to CPU.",
                    UserWarning,
                    stacklevel=4,
                )
            lib = self.lib
            rc = int(call(lib))
        return lib, rc

    @staticmethod
    def _partition_rows(
        seqs: Sequence[str], alphabet: str, partitions: Optional[str | os.PathLike[str]]
    ) -> Tuple[List["PartitionSpec"], List[str], List[np.ndarray]]:
        """The partitions of an alignment (one where none are given; codon positions for coding sequences), with alphabet and encoded rows."""
        from ._phylo_ops import PartitionSpec, build_codon_partitions, normalize_partition_model, parse_partition_file

        M = len(seqs[0])
        if partitions is not None:
            specs = parse_partition_file(partitions, M)
        elif alphabet == "codon":
            specs = build_codon_partitions(M)
        else:
            whole = detect_alphabet(seqs) if alphabet == "auto" else alphabet
            specs = [PartitionSpec(name="all", model={"protein": "PROTEIN", "rna": "RNA"}.get(whole, "DNA"), sites=list(range(M)))]
        unused = M - sum(len(sp.sites) for sp in specs)
        if unused > 0 and partitions is not None:
            warnings.warn(f"{unused} of {M} alignment columns are in no partition and are left out.", UserWarning, stacklevel=5)
        alphabets, rows = [], []
        for sp in specs:
            sub = ["".join(s[c] for c in sp.sites) for s in seqs]
            alpha = normalize_partition_model(sp.model)[0]
            if alpha == "auto":
                alpha = detect_alphabet(sub) if alphabet in ("auto", "codon") else alphabet
            alphabets.append(alpha)
            rows.append(encode_aligned_matrix_uint8(sub, alpha, distinguish_ambiguous=False, preserve_iupac=True))
        return specs, alphabets, rows

    def _infer_pair(
        self,
        names: Sequence[str],
        alphabets: Sequence[str],
        rows: Sequence[np.ndarray],
        *,
        alphabet: str,
        n_cols: int,
        start_tree: Optional[str | os.PathLike[str]],
        constraint: Optional[str | os.PathLike[str]],
        support_scale: int,
        report_path: Optional[str | os.PathLike[str]],
        outgroup: Optional[Sequence[str] | str],
        midpoint: bool,
        homologous: Optional[bool],
        t0: float,
    ) -> PhyloResult:
        """The tree of two taxa: one branch, of maximum-likelihood length under LG (protein) or the reversible model of the pair (nucleotides)."""
        from ._phylo_ops import _UndirectedTree, _length_text, _quote_newick_label, read_newick_text, reroot_midpoint, reroot_outgroup

        taxa = set(names)
        if start_tree is not None and set(_UndirectedTree.from_newick(read_newick_text(start_tree)).leaf_names.values()) != taxa:
            raise ValueError("Starting tree taxon set does not match alignment.")
        if constraint is not None and not set(_UndirectedTree.from_newick(read_newick_text(constraint)).leaf_names.values()) <= taxa:
            raise ValueError("Constraint tree contains taxa absent from alignment.")
        blocks, n_model = [], 0
        for alpha, pair in zip(alphabets, rows):
            S = 20 if alpha == "protein" else 4
            if S == 20:
                model = get_protein_model_candidates(self.ctmc, pair)[0][2:6]
            else:
                model = build_reversible_dna_gtr(pair)
                n_model += 8
            both = (pair[0] < S) & (pair[1] < S)
            codes = pair[0][both].astype(np.int64) * S + pair[1][both]
            blocks.append((np.bincount(codes, minlength=S * S).reshape(S, S).astype(np.float64), model))
        distance, loglik = fit_pair_distance(blocks)
        first, second = sorted(names)
        nwk = f"({_quote_newick_label(first)}:{_length_text(distance / 2)},{_quote_newick_label(second)}:{_length_text(distance / 2)});"
        if outgroup is not None:
            nwk = reroot_outgroup(nwk, outgroup)
        elif midpoint:
            nwk = reroot_midpoint(nwk)
        result = PhyloResult(
            newick=nwk, loglik=loglik, c_hac=1.0, gamma_alpha=1.0, homologous=homologous,
            stats={
                "time_s": round(time.perf_counter() - t0, 4), "n_taxa": 2, "n_cols": n_cols, "n_partitions": len(rows),
                "selected_model": "PAIRWISE", "pairwise_distance": float(distance), "n_model_params": n_model,
                "n_nni_swaps": 0, "n_spr_moves": 0, "used_c20": 0, "used_indel": 0, "support_scale": int(support_scale),
                "tree_scaling_path": "pairwise_2taxon", "tree_device": "cpu",
            },
        )
        if report_path is not None:
            write_iqtree_report(
                report_path, result, n_taxa=2, n_sites=sum(int(r.shape[1]) for r in rows), alphabet=_joint_alphabet(alphabet, alphabets),
                model_name="PAIRWISE", support_scale=int(support_scale),
            )
        return result

    def _infer_partitioned_or_constrained_tree(
        self,
        names_raw: Sequence[str],
        seqs_raw: Sequence[str],
        *,
        alphabet: str,
        partitions: Optional[str | os.PathLike[str]] = None,
        start_tree: Optional[str | os.PathLike[str]] = None,
        constraint: Optional[str | os.PathLike[str]] = None,
        collapse_polytomies: bool = False,
        min_support_collapse: float = 0.95,
        support_scale: int = 1,
        report_path: Optional[str | os.PathLike[str]] = None,
        outgroup: Optional[Sequence[str] | str] = None,
        midpoint: bool = False,
        homologous: Optional[bool] = None,
        t0: float = 0.0,
    ) -> PhyloResult:
        from ._phylo_ops import (
            build_constrained_starting_edges, check_tree_satisfies_constraints, extract_constraint_splits,
            newick_to_unrooted_edges, normalize_partition_model, read_newick_text, reroot_midpoint, reroot_outgroup,
        )

        N = len(names_raw)
        M = len(seqs_raw[0])
        order = sorted(range(N), key=lambda i: names_raw[i])
        canon_names = [names_raw[i] for i in order]
        specs, part_alpha_list, part_u8 = self._partition_rows([seqs_raw[i] for i in order], alphabet, partitions)

        part_M_list: List[int] = []
        part_S_list: List[int] = []
        part_aln_chunks: List[np.ndarray] = []
        part_aln_off: List[int] = []
        part_n_cand: List[int] = []
        part_cand_off: List[int] = []
        part_fit_gtr: List[int] = []
        part_cand_names: List[List[str]] = []
        cand_extra_all: List[int] = []
        cand_pi_chunks: List[np.ndarray] = []
        cand_ev_chunks: List[np.ndarray] = []
        cand_U_chunks: List[np.ndarray] = []
        cand_Uinv_chunks: List[np.ndarray] = []
        cand_pi_off: List[int] = []
        cand_mat_off: List[int] = []
        aln_cursor = 0
        pi_cursor = 0
        mat_cursor = 0

        for sp, p_alpha, sub_u8 in zip(specs, part_alpha_list, part_u8):
            mod_u = normalize_partition_model(sp.model)[1]
            is_p = (p_alpha == "protein")
            Sp = 20 if is_p else 4
            Mp = len(sp.sites)
            if p_alpha == "dna" and alphabet != "codon":
                rep_p, w_p = _column_pattern_indices(sub_u8, self.lib)
                sub_has_iup = bool(np.any(sub_u8 >= 16))
                sub_nc = 32 if sub_has_iup else 5
                sub_rc_i64 = np.zeros((N, sub_nc), dtype=np.int64)
                sub_ct4 = np.zeros((len(rep_p), 4), dtype=np.int32)
                if hasattr(self.lib, "cladon_pattern_stats"):
                    self.lib.cladon_pattern_stats(N, Mp, _p_u8(sub_u8), len(rep_p), _p_i32(rep_p), _p_i32(w_p), sub_nc, _p_i64(sub_rc_i64), _p_i32(sub_ct4))
                else:
                    tbl = sub_u8[:, rep_p]
                    for u_i in range(N): sub_rc_i64[u_i] = np.bincount(tbl[u_i], weights=w_p, minlength=sub_nc)
                    for s_i in range(4): sub_ct4[:, s_i] = (tbl == s_i).sum(axis=0)
                sub_cnts = [tuple(int(v) for v in row) for row in sub_rc_i64]
                if _reverse_precedes_indexed(sub_u8, rep_p, w_p, sub_ct4, canon_names, sub_cnts):
                    lut_b = _DNA_COMPLEMENT_U8.tobytes().ljust(256, b"\x00")
                    for row in sub_u8:
                        row[:] = np.frombuffer(row.tobytes().translate(lut_b)[::-1], dtype=np.uint8)
            part_M_list.append(Mp)
            part_S_list.append(Sp)
            part_aln_off.append(aln_cursor)
            flat_sub = _ca(sub_u8.ravel(), dtype=np.uint8)
            part_aln_chunks.append(flat_sub)
            aln_cursor += int(flat_sub.size)
            part_cand_off.append(len(cand_extra_all))

            if is_p:
                cands = get_protein_model_candidates(self.ctmc, sub_u8)
                req_match = [c for c in cands if c[0].upper() == mod_u]
                if req_match:
                    cands = req_match
                elif mod_u != "AUTO":
                    warnings.warn(
                        f"Partition {sp.name!r} asks for {sp.model}, which CLADON does not have; the best of {', '.join(c[0] for c in cands)} by BIC is used.",
                        UserWarning, stacklevel=3,
                    )
                part_n_cand.append(len(cands))
                part_fit_gtr.append(0)
                part_cand_names.append([c[0] for c in cands])
                for c in cands:
                    cand_extra_all.append(int(c[1]))
                    cand_pi_off.append(pi_cursor); pi_cursor += 20
                    cand_mat_off.append(mat_cursor); mat_cursor += 400
                    cand_pi_chunks.append(_ca(c[2], dtype=np.float64))
                    cand_ev_chunks.append(_ca(c[3], dtype=np.float64))
                    cand_U_chunks.append(_ca(c[4].ravel(), dtype=np.float64))
                    cand_Uinv_chunks.append(_ca(c[5].ravel(), dtype=np.float64))
            else:
                pi0, ev0, U0, Ui0 = build_reversible_dna_gtr(sub_u8)
                part_n_cand.append(1)
                part_fit_gtr.append(1)
                part_cand_names.append(["GTR+G4"])
                cand_extra_all.append(0)
                cand_pi_off.append(pi_cursor); pi_cursor += 4
                cand_mat_off.append(mat_cursor); mat_cursor += 16
                cand_pi_chunks.append(_ca(pi0, dtype=np.float64))
                cand_ev_chunks.append(_ca(ev0, dtype=np.float64))
                cand_U_chunks.append(_ca(U0.ravel(), dtype=np.float64))
                cand_Uinv_chunks.append(_ca(Ui0.ravel(), dtype=np.float64))

        constr_splits = extract_constraint_splits(constraint, canon_names) if constraint is not None else []
        n_constr = len(constr_splits)
        n_words = (N + 63) // 64
        c_mask_arr = None
        c_side_arr = None
        if n_constr > 0:
            cm = np.zeros((n_constr, n_words), dtype=np.uint64)
            cs = np.zeros((n_constr, n_words), dtype=np.uint64)
            for k, (mk, sd) in enumerate(constr_splits):
                for w in range(n_words):
                    cm[k, w] = (mk >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
                    cs[k, w] = (sd >> (64 * w)) & 0xFFFFFFFFFFFFFFFF
            c_mask_arr = _ca(cm.ravel(), dtype=np.uint64)
            c_side_arr = _ca(cs.ravel(), dtype=np.uint64)

        init_edges = None
        if start_tree is not None:
            if n_constr > 0:
                if not check_tree_satisfies_constraints(read_newick_text(start_tree), constr_splits, canon_names):
                    raise ValueError("Provided starting tree (-t) violates one or more splits in constraint tree (-g).")
            init_edges = newick_to_unrooted_edges(start_tree, canon_names)
        elif n_constr > 0:
            def nearest(taxon: int, present: List[int]) -> int:
                """The taxon that differs at the smallest share of the sites seen in both."""
                differ = np.zeros(len(present), dtype=np.int64)
                shared = np.zeros(len(present), dtype=np.int64)
                for rows, states in zip(part_u8, part_S_list):
                    a, b = rows[taxon], rows[present]
                    both = (a < states) & (b < states)
                    shared += both.sum(axis=1)
                    differ += (both & (a != b)).sum(axis=1)
                return present[int(np.argmin((differ + 1.0) / (shared + 1.0)))]
            init_edges = build_constrained_starting_edges(canon_names, constr_splits, nearest)

        init_u = init_v = init_bl = None
        has_init = 0
        if init_edges is not None:
            has_init = 1
            init_u  = _ca([e[0] for e in init_edges], dtype=np.int32)
            init_v  = _ca([e[1] for e in init_edges], dtype=np.int32)
            init_bl = _ca([e[2] for e in init_edges], dtype=np.float64)

        p_M    = _ca(part_M_list, dtype=np.int32)
        p_S    = _ca(part_S_list, dtype=np.int32)
        p_aoff = _ca(part_aln_off, dtype=np.int64)
        p_aln  = _ca(np.concatenate(part_aln_chunks), dtype=np.uint8)
        p_nc   = _ca(part_n_cand, dtype=np.int32)
        p_coff = _ca(part_cand_off, dtype=np.int32)
        c_ext  = _ca(cand_extra_all, dtype=np.int32)
        c_poff = _ca(cand_pi_off, dtype=np.int64)
        c_moff = _ca(cand_mat_off, dtype=np.int64)
        c_pi   = _ca(np.concatenate(cand_pi_chunks), dtype=np.float64)
        c_ev   = _ca(np.concatenate(cand_ev_chunks), dtype=np.float64)
        c_U    = _ca(np.concatenate(cand_U_chunks), dtype=np.float64)
        c_Ui   = _ca(np.concatenate(cand_Uinv_chunks), dtype=np.float64)
        p_gtr  = _ca(part_fit_gtr, dtype=np.int32)
        out_ps = np.zeros(4 * len(specs), dtype=np.float64)
        c_names = (ctypes.c_char_p * N)(*[nm.encode("utf-8") for nm in canon_names])

        args = (
            N, len(specs),
            _p_i32(p_M), _p_i32(p_S), _p_i64(p_aoff), _p_u8(p_aln),
            _p_i32(p_nc), _p_i32(p_coff), _p_i32(c_ext), _p_i64(c_poff), _p_i64(c_moff),
            _p_f64(c_pi), _p_f64(c_ev), _p_f64(c_U), _p_f64(c_Ui),
            _p_i32(p_gtr),
            has_init, _p_i32(init_u), _p_i32(init_v), _p_f64(init_bl),
            n_constr, n_words, _p_u64(c_mask_arr), _p_u64(c_side_arr),
            c_names,
            1 if collapse_polytomies else 0, float(min_support_collapse),
            _p_f64(out_ps),
        )
        lib, rc = self._run_tree(N, M, lambda lib: lib.cladon_infer_partitioned_tree(*args))
        if rc != 0:
            raise RuntimeError("Native CLADON partitioned/constrained tree inference failed")

        stats4 = np.zeros(4, dtype=np.float64)
        counts7 = np.zeros(7, dtype=np.int32)
        nwk_b = lib.cladon_phylo_get_newick(_p_f64(stats4), _p_i32(counts7))
        nwk = nwk_b.decode("utf-8")
        if outgroup is not None:
            nwk = reroot_outgroup(nwk, outgroup)
        elif midpoint:
            nwk = reroot_midpoint(nwk)
        nwk = format_newick_support_scale(nwk, scale=int(support_scale))

        part_summary = []
        for p_i, sp in enumerate(specs):
            cid = int(round(out_ps[4 * p_i + 3]))
            m_nm = part_cand_names[p_i][cid] if 0 <= cid < len(part_cand_names[p_i]) else part_cand_names[p_i][0]
            part_summary.append({
                "name": sp.name,
                "n_sites": len(sp.sites),
                "model": m_nm,
                "rate_multiplier": round(float(out_ps[4 * p_i + 0]), 6),
                "gamma_alpha": round(float(out_ps[4 * p_i + 1]), 6),
                "loglik": round(float(out_ps[4 * p_i + 2]), 6),
            })

        sel_model = f"Partitioned({len(specs)})" if len(specs) > 1 else part_summary[0]["model"]
        tr_res = PhyloResult(
            newick=nwk,
            loglik=float(stats4[0]),
            c_hac=float(stats4[1]),
            gamma_alpha=float(stats4[2]),
            homologous=homologous,
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "n_taxa": N,
                "n_cols": M,
                "n_partitions": len(specs),
                "partitions": part_summary,
                "selected_model": sel_model,
                "n_nni_swaps": int(counts7[0]),
                "n_spr_moves": int(counts7[1]),
                "n_constraints": n_constr,
                "used_start_tree": int(start_tree is not None),
                "rooted": ("outgroup" if outgroup is not None else ("midpoint" if midpoint else "unrooted")),
                "support_scale": int(support_scale),
                "tree_scaling_path": "pathml_g4_spr",
                "tree_device": "cuda" if lib is not self.lib else "cpu",
            },
        )
        if report_path is not None:
            write_iqtree_report(
                report_path, tr_res, n_taxa=N, n_sites=sum(part_M_list), alphabet=_joint_alphabet(alphabet, part_alpha_list),
                model_name=sel_model, pi=None, support_scale=int(support_scale),
            )
        return tr_res

    def infer_tree(
        self,
        aligned: MSAResult | Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        use_indel_model: bool = False,
        use_c20_model: bool = False,
        collapse_polytomies: bool = False,
        min_support_collapse: float = 0.95,
        pbx_group_by: str = "cluster",
        support_scale: int = 1,
        report_path: Optional[str | os.PathLike[str]] = None,
        partitions: Optional[str | os.PathLike[str]] = None,
        outgroup: Optional[Sequence[str] | str] = None,
        midpoint: bool = False,
        start_tree: Optional[str | os.PathLike[str]] = None,
        constraint: Optional[str | os.PathLike[str]] = None,
    ) -> PhyloResult:
        t0 = time.perf_counter()
        check_alphabet(alphabet)
        homologous: Optional[bool] = None
        pbx_meta: Optional[Dict[str, object]] = None
        if outgroup is not None and midpoint:
            raise ValueError("Cannot specify both --outgroup and --midpoint rooting simultaneously.")
        full_headers: Optional[List[str]] = None
        distinguish_ambig = bool(use_indel_model)
        aln_u8: Optional[np.ndarray] = None
        seqs_raw: Optional[List[str]] = None
        names_raw: List[str] = []

        can_stream = (
            isinstance(aligned, (str, os.PathLike))
            and not is_pbx_source(aligned)
            and not use_c20_model
            and partitions is None
            and start_tree is None
            and constraint is None
            and alphabet != "codon"
        )
        streamed = None
        if can_stream:
            streamed = stream_fasta_aligned_uint8(
                aligned, alphabet=alphabet, distinguish_ambiguous=distinguish_ambig,
                native_lib=self.lib, preserve_iupac=True,
            )

        if streamed is not None:
            names_raw, M_st, alphabet, aln_u8 = streamed
            del M_st
        else:
            if isinstance(aligned, MSAResult):
                records = list(zip(aligned.names, aligned.aligned_seqs))
                if alphabet == "auto":
                    alphabet = aligned.alphabet
                homologous = aligned.homologous
            elif isinstance(aligned, (str, os.PathLike)):
                if is_pbx_source(aligned):
                    records, pbx_meta = pbx_profiles_to_dna_records(aligned, group_by=pbx_group_by)
                    if alphabet == "auto":
                        alphabet = "dna"
                else:
                    records, full_headers, _ = read_alignment_with_headers(aligned)
            else:
                records = list(aligned)

            if not records:
                raise ValueError("Input contains no sequences.")
            names_raw = [r[0] for r in records]
            seqs_raw = [r[1] for r in records]
            del records
            if len(names_raw) < 2:
                raise ValueError(f"Tree inference requires at least 2 taxa (got {len(names_raw)}).")
            seen_ids: Dict[str, int] = {}
            dup_ids: List[str] = []
            ws_trunc = False
            for idx_n, nm in enumerate(names_raw):
                if nm in seen_ids:
                    dup_ids.append(nm)
                    if full_headers is not None and full_headers[seen_ids[nm]] != full_headers[idx_n]:
                        ws_trunc = True
                else:
                    seen_ids[nm] = idx_n
            if dup_ids:
                uniq_dups = sorted(set(dup_ids))
                hint = (
                    " (NOTE: FASTA headers were truncated at whitespace; full headers differed before truncation — replace spaces with '_'.)"
                    if ws_trunc else ""
                )
                raise ValueError(
                    f"Duplicate taxon IDs in infer_tree(): {len(dup_ids)} duplicate(s), e.g. {uniq_dups[:5]}{hint}"
                )
            lens = {len(s) for s in seqs_raw}
            if len(lens) != 1:
                raise ValueError(
                    f"Input sequences to infer_tree() must be aligned to equal length (found lengths {sorted(lens)[:5]}); run align() first."
                )
            if not any(ch.isalpha() for s in seqs_raw for ch in s):
                raise ValueError("The alignment holds no residues (it is empty, or gaps only).")

        if not all(nm.strip() for nm in names_raw):
            raise ValueError("Every sequence needs a name (an empty FASTA header was found).")
        N = len(names_raw)
        M = int(aln_u8.shape[1]) if aln_u8 is not None else len(seqs_raw[0])

        def _star(flag: str) -> PhyloResult:
            """Unresolved tree for alignments that carry no information about it."""
            from ._phylo_ops import _quote_newick_label
            star = PhyloResult(
                newick="(" + ",".join(f"{_quote_newick_label(nm)}:0.000001" for nm in sorted(names_raw)) + ");",
                loglik=0.0, c_hac=1.0, gamma_alpha=float("nan"), homologous=homologous,
                stats={"time_s": round(time.perf_counter() - t0, 4), "n_taxa": N, "n_cols": M, "n_model_params": 0, flag: 1},
            )
            if report_path is not None:
                write_iqtree_report(report_path, star, n_taxa=N, n_sites=M, alphabet=alphabet, model_name="none (unresolved)", support_scale=int(support_scale))
            return star

        if homologous is False:
            return _star("collapsed_null_star")

        guided = partitions is not None or start_tree is not None or constraint is not None or alphabet == "codon"
        if guided and (use_indel_model or use_c20_model):
            raise ValueError("--indel and --c20 cannot be combined with -p, -t, -g or --alphabet codon.")
        if N == 2:
            if aln_u8 is not None:
                alphabets, rows = [alphabet], [aln_u8]
            else:
                _, alphabets, rows = self._partition_rows(seqs_raw, alphabet, partitions)
            return self._infer_pair(
                names_raw, alphabets, rows, alphabet=alphabet, n_cols=M, start_tree=start_tree, constraint=constraint,
                support_scale=support_scale, report_path=report_path, outgroup=outgroup, midpoint=midpoint, homologous=homologous, t0=t0,
            )
        if guided:
            return self._infer_partitioned_or_constrained_tree(
                names_raw, seqs_raw, alphabet=alphabet,
                partitions=partitions, start_tree=start_tree, constraint=constraint,
                collapse_polytomies=collapse_polytomies, min_support_collapse=min_support_collapse,
                support_scale=support_scale, report_path=report_path,
                outgroup=outgroup, midpoint=midpoint, homologous=homologous, t0=t0,
            )
        if aln_u8 is None:
            if alphabet == "auto":
                alphabet = detect_alphabet(seqs_raw)
            aln_u8 = encode_aligned_matrix_uint8(
                seqs_raw, alphabet, distinguish_ambiguous=distinguish_ambig, preserve_iupac=True,
            )

        # Identical sequences. The search runs over distinct sequences: a copy at length zero multiplies the likelihood of no tree by anything
        # but one. State frequencies are those of the whole alignment, copies included. One copy goes along for the support of the branch that
        # sets the group apart (see infer_ml_tree_on_data), and any further ones are put next to it afterwards. With fewer than three distinct
        # sequences there is nothing to search; just enough copies stay in.
        orig_n_taxa = N
        twin: Dict[str, str] = {}
        copies: Dict[str, List[str]] = {}
        if N >= 4 and not use_c20_model:
            groups: Dict[bytes, List[int]] = {}
            for k in sorted(range(N), key=names_raw.__getitem__):
                groups.setdefault(hashlib.sha256(aln_u8[k].data).digest(), []).append(k)
            if len(groups) < N:
                distinct = len(groups) >= 3
                own = 1 if distinct else max(2, -(-3 // len(groups)))
                keep: List[int] = []
                for members in groups.values():
                    keep.extend(members[:own])
                    first = names_raw[members[0]]
                    if distinct and len(members) > 1:
                        twin[first] = names_raw[members[1]]
                    if len(members) > max(2, own):
                        copies[first] = [names_raw[k] for k in members[max(2, own):]]
                keep.sort()
                for row, k in enumerate(keep):
                    if row != k:
                        aln_u8[row] = aln_u8[k]
                N = len(keep)
                names_raw = [names_raw[k] for k in keep]
                if seqs_raw is not None:
                    seqs_raw = [seqs_raw[k] for k in keep]
                if aln_u8.flags["OWNDATA"]:
                    aln_u8.resize((N, M), refcheck=False)
                else:
                    aln_u8 = np.ascontiguousarray(aln_u8[:N])
            del groups

        is_prot = (alphabet == "protein")
        S_dim = 20 if is_prot else 4
        has_iupac = (not is_prot) and bool(np.any(aln_u8 >= 16))
        n_codes = 32 if has_iupac else (S_dim + 1 + int(distinguish_ambig))

        rep_idx, weights = _column_pattern_indices(aln_u8, self.lib)
        P_pat = int(len(rep_idx))
        row_counts_i64 = np.zeros((N, n_codes), dtype=np.int64)
        col_totals4_i32 = np.zeros((P_pat, 4), dtype=np.int32) if alphabet == "dna" else None
        if hasattr(self.lib, "cladon_pattern_stats"):
            rc_ps = int(self.lib.cladon_pattern_stats(
                N, M, _p_u8(aln_u8), P_pat, _p_i32(rep_idx), _p_i32(weights),
                n_codes, _p_i64(row_counts_i64), _p_i32(col_totals4_i32),
            ))
            if rc_ps != 0:
                raise RuntimeError("Native CLADON pattern statistics failed")
        else:
            table = aln_u8[:, rep_idx]
            for u_i in range(N):
                row_counts_i64[u_i] = np.bincount(table[u_i], weights=weights, minlength=n_codes)
            if col_totals4_i32 is not None:
                for s_i in range(4):
                    col_totals4_i32[:, s_i] = (table == s_i).sum(axis=0)
            del table

        counts = [tuple(int(v) for v in row) for row in row_counts_i64]
        rc = (
            alphabet == "dna"
            and N >= 2
            and _reverse_precedes_indexed(aln_u8, rep_idx, weights, col_totals4_i32, names_raw, counts)
        )
        del col_totals4_i32
        occurs = np.array([1 + len(copies.get(nm, ())) + (nm in twin) for nm in names_raw], dtype=np.int64)
        state_totals = occurs @ row_counts_i64
        del row_counts_i64
        if rc:
            if has_iupac:
                counts = [tuple(c[int(_DNA_COMPLEMENT_U8[k])] for k in range(len(c))) for c in counts]
                state_totals = np.array([state_totals[int(_DNA_COMPLEMENT_U8[k])] for k in range(len(state_totals))], dtype=np.int64)
            else:
                counts = [c[:4][::-1] + c[4:] for c in counts]
                state_totals = np.concatenate([state_totals[:4][::-1], state_totals[4:]])

        order = _canonical_taxon_order_indexed(aln_u8, rep_idx, weights, names_raw, counts, rc=rc)
        canon_names = [names_raw[i] for i in order]
        times = _ca(occurs[order], dtype=np.int32)
        copy_of = _ca([k for k, nm in enumerate(canon_names) if nm in twin], dtype=np.int32)
        T = len(copy_of)
        canon_names += [twin[canon_names[k]] for k in copy_of]
        del counts

        cand_names: List[str] = []
        if is_prot:
            cands = get_protein_model_candidates(self.ctmc, state_counts=state_totals)
            cand_names = [c[0] for c in cands]
            cand_extra = _ca([c[1] for c in cands], dtype=np.int32)
            cand_pi    = _ca(np.vstack([c[2] for c in cands]), dtype=np.float64)
            cand_ev    = _ca(np.vstack([c[3] for c in cands]), dtype=np.float64)
            cand_U     = _ca(np.vstack([c[4].ravel() for c in cands]), dtype=np.float64)
            cand_Uinv  = _ca(np.vstack([c[5].ravel() for c in cands]), dtype=np.float64)
            c20_pi = _ca(self.ctmc["c20_pi"], dtype=np.float64)
            c20_ev = _ca(self.ctmc["c20_ev"], dtype=np.float64)
            c20_U  = _ca(self.ctmc["c20_U"], dtype=np.float64)
            c20_Uinv = _ca(self.ctmc["c20_Uinv"], dtype=np.float64)
        else:
            step = max(1, N // 16)
            samp_rows = np.empty((len(range(0, N, step)), P_pat), dtype=np.uint8)
            for out_r, canon_r in enumerate(range(0, N, step)):
                raw_r = aln_u8[order[canon_r], rep_idx]
                samp_rows[out_r] = _DNA_COMPLEMENT_U8[raw_r] if rc else raw_r
            pi_d, ev_d, U_d, Uinv_d = build_reversible_dna_gtr(
                samp_rows, weights=weights, state_counts=state_totals
            )
            del samp_rows
            cand_names = ["GTR"]
            cand_extra = _ca([0], dtype=np.int32)
            cand_pi    = _ca(pi_d[None, :], dtype=np.float64)
            cand_ev    = _ca(ev_d[None, :], dtype=np.float64)
            cand_U     = _ca(U_d.ravel()[None, :], dtype=np.float64)
            cand_Uinv  = _ca(Uinv_d.ravel()[None, :], dtype=np.float64)
            c20_pi = c20_ev = c20_U = c20_Uinv = None

        use_quotient_fast = (
            N >= 3
            and not use_indel_model
            and not use_c20_model
            and isinstance(self.lib, ctypes.CDLL)
            and hasattr(self.lib, "cladon_infer_tree_quotient")
            and hasattr(self.lib, "cladon_compact_and_pack")
            and hasattr(self.lib, "cladon_pattern_stats")
        )
        col_struct_cls = None
        pack_dna4 = (1 if has_iupac else 2) if S_dim == 4 else 0

        if use_quotient_fast:
            order_i32 = _ca(order, dtype=np.int32)
            out_p_arr = np.zeros(1, dtype=np.int32)
            weights_full = np.empty(P_pat, dtype=np.int32)
            dst_rb = int(self.lib.cladon_compact_and_pack(
                N, M, _p_u8(aln_u8), _p_i32(order_i32), 1 if rc else 0,
                S_dim, 1 if has_iupac else 0,
                P_pat, _p_i32(rep_idx), _p_i32(weights),
                _p_i32(out_p_arr), _p_i32(weights_full), pack_dna4,
            ))
            del rep_idx, weights
            if dst_rb <= 0:
                raise RuntimeError("Native alignment quotient compaction failed")
            P_pat = int(out_p_arr[0])
            weights = _ca(weights_full[:P_pat].copy(), dtype=np.int32)
            del order_i32, weights_full, seqs_raw, order
            if aln_u8.flags["OWNDATA"] and aln_u8.flags["C_CONTIGUOUS"]:
                aln_u8.resize((N * dst_rb,), refcheck=False)
            else:
                aln_u8 = np.ascontiguousarray(aln_u8.reshape(-1)[: N * dst_rb])
        else:
            del rep_idx, weights
            _reorder_alignment_inplace(aln_u8, order, rc)
            if is_prot and use_c20_model and N > 0 and M > 0 and seqs_raw is not None:
                canon_seqs = [seqs_raw[i] for i in order]
                ug_seqs = [s.replace("-", "").replace(".", "") for s in canon_seqs]
                off, flat = encode_flat_uint8(ug_seqs, "protein")
                q3, _, _, _, _, mmp = self._encode_proteins(off, flat)
                if mmp and os.path.exists(mmp):
                    try: os.unlink(mmp)
                    except OSError: pass
                col_q3 = np.zeros((M, 20), dtype=np.float64)
                for u in range(N):
                    st = int(off[u])
                    r = 0
                    for c, ch in enumerate(canon_seqs[u]):
                        if ch not in ("-", "."):
                            if st + r < len(q3):
                                col_q3[c] += q3[st + r]
                            r += 1
                col_struct_cls = _ca(np.argmax(np.round(col_q3, 4), axis=1), dtype=np.int32)
                del canon_seqs, ug_seqs, flat, q3, col_q3
            del seqs_raw, order

        if T:      # the copies' rows follow the others
            pitch = aln_u8.size // N
            flat = aln_u8.reshape(-1)
            del aln_u8
            full = np.empty((N + T) * pitch, dtype=np.uint8)
            full[: N * pitch] = flat
            del flat
            aln_u8 = full
            for k, u in enumerate(copy_of):
                aln_u8[(N + k) * pitch : (N + k + 1) * pitch] = aln_u8[int(u) * pitch : (int(u) + 1) * pitch]

        c_names = (ctypes.c_char_p * (N + T))(*[nm.encode("utf-8") for nm in canon_names])
        if use_quotient_fast:
            lib, rc = self._run_tree(N, M, lambda lib: lib.cladon_infer_tree_quotient(
                N, M, P_pat, S_dim,
                _p_u8(aln_u8), _p_i32(weights),
                pack_dna4,
                1 if has_iupac else 0,
                1 if lib is self.lib else 0,          # rows that a second attempt on the CPU would still need are kept
                len(cand_names), _p_i32(cand_extra),
                _p_f64(cand_pi), _p_f64(cand_ev), _p_f64(cand_U), _p_f64(cand_Uinv),
                c_names,
                1 if collapse_polytomies else 0,
                float(min_support_collapse),
                _p_i32(times), T, _p_i32(copy_of),
            ))
        else:
            lib, rc = self._run_tree(N, M, lambda lib: lib.cladon_infer_tree(
                N, M, S_dim,
                _p_u8(aln_u8), _p_i32(col_struct_cls),
                len(cand_names), _p_i32(cand_extra),
                _p_f64(cand_pi), _p_f64(cand_ev), _p_f64(cand_U), _p_f64(cand_Uinv),
                _p_f64(c20_pi), _p_f64(c20_ev), _p_f64(c20_U), _p_f64(c20_Uinv),
                c_names,
                1 if use_indel_model else 0,
                1 if (use_c20_model and col_struct_cls is not None) else 0,
                1 if collapse_polytomies else 0,
                float(min_support_collapse),
                _p_i32(times), T, _p_i32(copy_of),
            ))
        if rc != 0:
            raise RuntimeError("Native CLADON tree inference failed")

        stats4 = np.zeros(4, dtype=np.float64)
        counts7 = np.zeros(7, dtype=np.int32)
        nwk_b = lib.cladon_phylo_get_newick(_p_f64(stats4), _p_i32(counts7))
        nwk_raw = nwk_b.decode("utf-8")
        if copies:
            nwk_raw = _attach_copies(nwk_raw, copies, flat=collapse_polytomies)
        if outgroup is not None:
            from ._phylo_ops import reroot_outgroup
            nwk_raw = reroot_outgroup(nwk_raw, outgroup)
        elif midpoint:
            from ._phylo_ops import reroot_midpoint
            nwk_raw = reroot_midpoint(nwk_raw)
        nwk = format_newick_support_scale(nwk_raw, scale=int(support_scale))
        sel_idx = int(counts7[4])
        sel_model = cand_names[sel_idx]
        used_R = int(counts7[6])

        tr_res = PhyloResult(
            newick=nwk,
            loglik=float(stats4[0]),
            c_hac=float(stats4[1]),
            gamma_alpha=float(stats4[2]),
            homologous=homologous,
            stats={
                "time_s": round(time.perf_counter() - t0, 4),
                "n_taxa": orig_n_taxa,
                "n_cols": M,
                "selected_model": sel_model,
                "mu_indel": round(float(stats4[3]), 5),
                "n_nni_swaps": int(counts7[0]),
                "n_spr_moves": int(counts7[1]),
                "used_c20": int(counts7[2]),
                "used_indel": int(counts7[3]),
                "used_iupac_masks": int(has_iupac),
                "support_scale": int(support_scale),
                "n_rate_categories": used_R,
                "tree_scaling_path": "pathml_g4_spr",
                "tree_device": "cuda" if lib is not self.lib else "cpu",
                **(pbx_meta or {}),
            },
        )
        if report_path is not None:
            write_iqtree_report(
                report_path, tr_res, n_taxa=orig_n_taxa, n_sites=M, alphabet=alphabet,
                model_name=sel_model, pi=cand_pi[sel_idx], support_scale=int(support_scale),
            )
        return tr_res

    def align_and_tree(
        self,
        records: Sequence[Tuple[str, str]] | str,
        alphabet: str = "auto",
        run_null_calibration: bool = True,
        struct_3di: Optional[Dict[str, str] | str] = None,
        pbx_filter: Optional[object] = None,
        pbx_min_cells: int = 1,
        **tree_kwargs,
    ) -> Tuple[MSAResult, PhyloResult]:
        msa = self.align(
            records, alphabet=alphabet, run_null_calibration=run_null_calibration,
            struct_3di=struct_3di, pbx_filter=pbx_filter, pbx_min_cells=pbx_min_cells,
        )
        tree_alpha = 'codon' if alphabet == 'codon' else msa.alphabet
        tree = self.infer_tree(msa, alphabet=tree_alpha, **tree_kwargs)
        return msa, tree


def align(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    threads: Optional[int] = None,
    run_null_calibration: bool = True,
    struct_3di: Optional[Dict[str, str] | str] = None,
    pbx_filter: Optional[object] = None,
    pbx_min_cells: int = 1,
) -> MSAResult:
    return Cladon(device=device, threads=threads).align(
        records, alphabet=alphabet, run_null_calibration=run_null_calibration,
        struct_3di=struct_3di, pbx_filter=pbx_filter, pbx_min_cells=pbx_min_cells,
    )


def add_to_alignment(
    existing: MSAResult | Sequence[Tuple[str, str]] | str,
    new_records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    threads: Optional[int] = None,
    keep_length: bool = False,
) -> MSAResult:
    return Cladon(device=device, threads=threads).add_to_alignment(
        existing, new_records, alphabet=alphabet, keep_length=keep_length
    )


def infer_tree(
    aligned: MSAResult | Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    threads: Optional[int] = None,
    use_indel_model: bool = False,
    use_c20_model: bool = False,
    collapse_polytomies: bool = False,
    min_support_collapse: float = 0.95,
    pbx_group_by: str = "cluster",
    support_scale: int = 1,
    report_path: Optional[str | os.PathLike[str]] = None,
    partitions: Optional[str | os.PathLike[str]] = None,
    outgroup: Optional[Sequence[str] | str] = None,
    midpoint: bool = False,
    start_tree: Optional[str | os.PathLike[str]] = None,
    constraint: Optional[str | os.PathLike[str]] = None,
) -> PhyloResult:
    return Cladon(device=device, threads=threads).infer_tree(
        aligned,
        alphabet=alphabet,
        use_indel_model=use_indel_model,
        use_c20_model=use_c20_model,
        collapse_polytomies=collapse_polytomies,
        min_support_collapse=min_support_collapse,
        pbx_group_by=pbx_group_by,
        support_scale=support_scale,
        report_path=report_path,
        partitions=partitions,
        outgroup=outgroup,
        midpoint=midpoint,
        start_tree=start_tree,
        constraint=constraint,
    )


def align_and_tree(
    records: Sequence[Tuple[str, str]] | str,
    *,
    alphabet: str = "auto",
    device: str = "auto",
    threads: Optional[int] = None,
    run_null_calibration: bool = True,
    struct_3di: Optional[Dict[str, str] | str] = None,
    pbx_filter: Optional[object] = None,
    pbx_min_cells: int = 1,
    **tree_kwargs,
) -> Tuple[MSAResult, PhyloResult]:
    return Cladon(device=device, threads=threads).align_and_tree(
        records, alphabet=alphabet, run_null_calibration=run_null_calibration,
        struct_3di=struct_3di, pbx_filter=pbx_filter, pbx_min_cells=pbx_min_cells, **tree_kwargs,
    )
