"""Self-contained tests for zero-dependency PBX v1 (.pbx) ingestion in CLADON."""
from __future__ import annotations

import base64
import json
import re
import struct
import sys
import zlib
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pytest

import cladon
from cladon._pbx import (
    CODEC_DEFLATE,
    ESCAPE,
    HEADER_LENGTH,
    MAGIC,
    PbxError,
    PbxReader,
    VERSION,
    is_pbx_source,
    read_pbx_profiles,
    select_expressed_from_pbx,
)
from cladon.cli import main as cli_main


def _deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(raw) + co.flush()


def _shuffle(arr: np.ndarray) -> bytes:
    b = np.ascontiguousarray(arr).view(np.uint8)
    w = arr.dtype.itemsize
    if w == 1:
        return b.tobytes()
    return np.ascontiguousarray(b.reshape(-1, w).T).tobytes()


def _encode_shard(lists_idx: Sequence[np.ndarray], lists_val: Sequence[np.ndarray], width: int, lut: np.ndarray) -> Tuple[bytes, int]:
    sizes = np.array([len(x) for x in lists_idx], dtype="<u4")
    nnz = int(sizes.sum())
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    all_idx = np.concatenate([x.astype(dt, copy=False) for x in lists_idx]) if nnz else np.empty(0, dtype=dt)
    all_val = np.concatenate([v.astype("<f4", copy=False) for v in lists_val]) if nnz else np.empty(0, dtype="<f4")
    gaps = np.empty(nnz, dtype=dt)
    if nnz:
        gaps[0] = all_idx[0]
        gaps[1:] = all_idx[1:] - all_idx[:-1]
    lut_map = {float(lut[i]): i for i in range(min(len(lut), 255))}
    codes = np.empty(nnz, dtype=np.uint8)
    escapes: List[float] = []
    for i, val in enumerate(all_val):
        fv = float(val)
        c = lut_map.get(fv)
        if c is not None:
            codes[i] = c
        else:
            codes[i] = ESCAPE
            escapes.append(fv)
    esc_bytes = _shuffle(np.array(escapes, dtype="<f4")) if escapes else b""
    raw = _shuffle(sizes) + _shuffle(gaps) + codes.tobytes() + esc_bytes
    return raw, nnz


def _write_synthetic_pbx(
    path: Path,
    counts: np.ndarray,
    gene_names: Sequence[str],
    gene_ids: Sequence[str],
    clusters: Sequence[int],
    cluster_cats: Sequence[str],
    cell_types: Optional[Sequence[int]] = None,
    cell_type_cats: Optional[Sequence[str]] = None,
    include_cluster_sums: bool = True,
) -> Path:
    """Write a valid PBX1 v1 file with CRC-32 checksums and deflate-raw gene shards."""
    X = np.asarray(counts, dtype=np.float32)
    n_cells, n_genes = X.shape
    blocks_meta = []
    payload = bytearray()

    def add_block(name: str, arrays: List[Tuple[str, str, Sequence[int], bytes, Optional[str]]], extra: Optional[Dict] = None):
        buf = bytearray()
        arr_meta = []
        for aname, dtype, shape, abytes, flt in arrays:
            at = len(buf)
            buf.extend(abytes)
            spec = {"name": aname, "dtype": dtype, "shape": list(shape), "at": at, "bytes": len(abytes)}
            if flt:
                spec["filter"] = flt
            arr_meta.append(spec)
        raw = bytes(buf)
        packed = _deflate_raw(raw)
        bmeta = {
            "name": name,
            "offset": len(payload),
            "size": len(packed),
            "raw": len(raw),
            "codec": CODEC_DEFLATE,
            "crc": zlib.crc32(packed) & 0xFFFFFFFF,
            "arrays": arr_meta,
        }
        if extra:
            bmeta.update(extra)
        payload.extend(packed)
        blocks_meta.append(bmeta)

    add_block("gene/name", [("name", "utf8", [n_genes], "\n".join(gene_names).encode("utf-8"), None)])
    add_block("gene/id", [("id", "utf8", [n_genes], "\n".join(gene_ids).encode("utf-8"), None)])
    cl_arr = np.asarray(clusters, dtype=np.uint8)
    add_block("cell/cluster", [("cluster", "u8", [n_cells], cl_arr.tobytes(), None)], extra={"categories": list(cluster_cats)})
    if cell_types is not None and cell_type_cats is not None:
        ct_arr = np.asarray(cell_types, dtype=np.uint8)
        add_block("cell/cell_type", [("cell_type", "u8", [n_cells], ct_arr.tobytes(), None)], extra={"categories": list(cell_type_cats)})

    K = len(cluster_cats)
    if include_cluster_sums:
        cell_tot = np.maximum(X.sum(axis=1, dtype=np.float64), 1e-12)
        log_X = np.log1p(1e4 * X.astype(np.float64) / cell_tot[:, None])
        n_c = np.zeros(K, dtype="<u4")
        tot_k = np.zeros(K, dtype="<f8")
        sum_gk = np.zeros((n_genes, K), dtype="<f4")
        det_gk = np.zeros((n_genes, K), dtype="<u4")
        mlog_gk = np.zeros((n_genes, K), dtype="<f4")
        for k in range(K):
            m = cl_arr == k
            cnt = int(m.sum())
            n_c[k] = cnt
            if cnt > 0:
                Xk = X[m]
                tot_k[k] = float(Xk.sum(dtype=np.float64))
                sum_gk[:, k] = Xk.sum(axis=0, dtype=np.float32)
                det_gk[:, k] = (Xk > 0).sum(axis=0, dtype=np.uint32)
                mlog_gk[:, k] = log_X[m].mean(axis=0).astype(np.float32)
        add_block(
            "cluster_sums",
            [
                ("n_cells", "u32", [K], n_c.tobytes(), None),
                ("total", "f64", [K], tot_k.tobytes(), None),
                ("sum", "f32", [n_genes, K], sum_gk.tobytes(), None),
                ("detected", "u32", [n_genes, K], det_gk.tobytes(), None),
                ("mean_log", "f32", [n_genes, K], mlog_gk.tobytes(), None),
            ],
        )

    lut = np.arange(0, 255, dtype="<f4")
    width = 2 if n_cells < 65536 else 4
    shard_step = max(1, min(64, n_genes))
    g_starts = list(range(0, n_genes, shard_step)) + [n_genes]
    g_off, g_sz, g_raw, g_crc, g_val = [], [], [], [], []
    for si in range(len(g_starts) - 1):
        a, b = g_starts[si], g_starts[si + 1]
        l_idx, l_val = [], []
        for g in range(a, b):
            col = X[:, g]
            nz = np.flatnonzero(col > 0)
            l_idx.append(nz)
            l_val.append(col[nz])
        raw, nnz = _encode_shard(l_idx, l_val, width, lut)
        packed = _deflate_raw(raw)
        g_off.append(len(payload))
        g_sz.append(len(packed))
        g_raw.append(len(raw))
        g_crc.append(zlib.crc32(packed) & 0xFFFFFFFF)
        g_val.append(nnz)
        payload.extend(packed)

    directory = {
        "meta": {"modality": "rna", "synthetic": True},
        "blocks": blocks_meta,
        "counts": {
            "dictionary": base64.b64encode(lut.tobytes()).decode("ascii"),
            "genes": {
                "start": g_starts,
                "offset": g_off,
                "size": g_sz,
                "raw": g_raw,
                "crc": g_crc,
                "values": g_val,
                "index_width": width,
                "codec": CODEC_DEFLATE,
            },
        },
    }
    dir_raw = json.dumps(directory, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    dir_offset = HEADER_LENGTH
    data_offset = HEADER_LENGTH + len(dir_packed)
    file_len = data_offset + len(payload)
    hdr_no_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC, VERSION, 0, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, file_len, data_offset,
    )
    hdr = hdr_no_crc + struct.pack("<I", zlib.crc32(hdr_no_crc) & 0xFFFFFFFF)
    assert len(hdr) == HEADER_LENGTH
    path.write_bytes(hdr + dir_packed + bytes(payload))
    return path


def _parse_newick_splits(nwk: str) -> List[Tuple[frozenset[str], float]]:
    """Parse internal bipartitions and support values from a Newick string."""
    leaves = set(re.findall(r"(?<=[(,])([A-Za-z0-9_.\-]+):", nwk))
    splits: List[Tuple[frozenset[str], float]] = []
    stack: List[int] = []
    for i, ch in enumerate(nwk):
        if ch == "(":
            stack.append(i)
        elif ch == ")":
            st = stack.pop()
            sub = nwk[st : i + 1]
            m = re.match(r"([0-9]+(?:\.[0-9]+)?)", nwk[i + 1 :])
            if m and stack:
                sup = float(m.group(1))
                sub_leaves = frozenset(re.findall(r"(?<=[(,])([A-Za-z0-9_.\-]+):", sub))
                if 2 <= len(sub_leaves) <= len(leaves) - 2:
                    splits.append((sub_leaves, sup))
    return splits


def _planted_two_clade_counts(seed: int = 20261228) -> Tuple[np.ndarray, List[str], List[str], List[int], List[str], List[int], List[str]]:
    """8 clusters forming 2 strongly separated clades ({C0..C3} vs {C4..C7}), 20 cells/cluster, 120 genes."""
    rng = np.random.default_rng(seed)
    K, cells_per, G = 8, 20, 120
    n_cells = K * cells_per
    clade_a = rng.uniform(0.2, 1.0, size=G)
    clade_b = clade_a.copy()
    clade_a[:40] *= 14.0
    clade_b[40:80] *= 14.0
    X = np.zeros((n_cells, G), dtype=np.float32)
    clusters: List[int] = []
    cell_types: List[int] = []
    for k in range(K):
        base = clade_a.copy() if k < 4 else clade_b.copy()
        if k in (0, 1):
            base[80:90] *= 8.0
        elif k in (2, 3):
            base[90:100] *= 8.0
        elif k in (4, 5):
            base[100:110] *= 8.0
        else:
            base[110:120] *= 8.0
        base *= rng.uniform(0.85, 1.15, size=G)
        a, b = k * cells_per, (k + 1) * cells_per
        X[a:b] = rng.poisson(base, size=(cells_per, G)).astype(np.float32)
        clusters.extend([k] * cells_per)
        cell_types.extend([k] * cells_per)
    g_names = [f"GENE{i}" for i in range(G)]
    g_ids = [f"ENSG{i:06d}" for i in range(G)]
    cl_cats = [f"C{k}" for k in range(K)]
    ct_cats = [f"CT_{k}" for k in range(K)]
    return X, g_names, g_ids, clusters, cl_cats, cell_types, ct_cats


def test_pbx_cluster_sums_recovers_planted_two_clade_phylogeny(tmp_path):
    """(a) Synthetic .pbx with cluster_sums recovers planted 2-clade cluster phylogeny at high support."""
    X, gn, gi, cl, cl_c, ct, ct_c = _planted_two_clade_counts(20261228)
    pbx_p = _write_synthetic_pbx(tmp_path / "planted.pbx", X, gn, gi, cl, cl_c, ct, ct_c, include_cluster_sums=True)
    assert is_pbx_source(pbx_p) is True

    tr = cladon.infer_tree(pbx_p, device="cpu")
    assert tr.stats["input_format"] == "pbx"
    assert tr.stats["pbx_group_by"] == "cluster"
    assert tr.stats["pbx_used_cluster_sums"] is True
    assert tr.stats["pbx_n_cells"] == X.shape[0]
    assert tr.stats["pbx_n_genes"] == X.shape[1]
    assert tr.stats["pbx_n_groups"] == 8
    assert tr.stats["pbx_n_variable_genes"] > 80

    splits = _parse_newick_splits(tr.newick)
    clade_a = frozenset({"C0", "C1", "C2", "C3"})
    clade_b = frozenset({"C4", "C5", "C6", "C7"})
    matched = [sup for sp, sup in splits if sp == clade_a or sp == clade_b]
    assert matched and max(matched) >= 0.95, f"Planted 2-clade split not recovered at >=0.95: {tr.newick}"


def test_pbx_deflate_gene_shard_fallback_without_scipy_matches_cluster_sums(tmp_path, monkeypatch):
    """(b) Pure-NumPy deflate-raw gene-shard aggregation works without scipy and matches cluster_sums."""
    X, gn, gi, cl, cl_c, ct, ct_c = _planted_two_clade_counts(20261229)
    pbx_with = _write_synthetic_pbx(tmp_path / "with_cs.pbx", X, gn, gi, cl, cl_c, ct, ct_c, include_cluster_sums=True)
    pbx_no   = _write_synthetic_pbx(tmp_path / "no_cs.pbx",   X, gn, gi, cl, cl_c, ct, ct_c, include_cluster_sums=False)

    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.sparse", None)

    p_cs = read_pbx_profiles(pbx_with, group_by="cluster")
    p_no = read_pbx_profiles(pbx_no, group_by="cluster")
    p_ct = read_pbx_profiles(pbx_with, group_by="cell_type")

    assert p_cs["used_cluster_sums"] is True
    assert p_no["used_cluster_sums"] is False
    assert p_ct["used_cluster_sums"] is False
    np.testing.assert_allclose(p_no["mean_log"], p_cs["mean_log"], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(p_ct["mean_log"], p_cs["mean_log"], rtol=1e-4, atol=1e-4)

    tr_cs = cladon.infer_tree(pbx_with, device="cpu", pbx_group_by="cluster")
    tr_no = cladon.infer_tree(pbx_no, device="cpu", pbx_group_by="cluster")
    tr_ct = cladon.infer_tree(pbx_with, device="cpu", pbx_group_by="cell_type")
    assert abs(tr_cs.loglik - tr_no.loglik) < 1e-4
    assert tr_ct.stats["pbx_group_by"] == "cell_type"
    assert tr_ct.stats["pbx_used_cluster_sums"] is False
    assert tr_ct.stats["pbx_n_groups"] == 8


def test_pbx_corrupted_crc32_raises_pbx_error(tmp_path):
    """(c) Corrupted header or directory CRC-32 raises PbxError."""
    X, gn, gi, cl, cl_c, _, _ = _planted_two_clade_counts(7)
    pbx_p = _write_synthetic_pbx(tmp_path / "good.pbx", X, gn, gi, cl, cl_c)

    raw = bytearray(pbx_p.read_bytes())
    raw[62] ^= 0xFF
    bad_hdr = tmp_path / "bad_hdr.pbx"
    bad_hdr.write_bytes(bytes(raw))
    with pytest.raises(PbxError, match="CRC-32"):
        PbxReader(bad_hdr)

    raw2 = bytearray(pbx_p.read_bytes())
    raw2[HEADER_LENGTH + 4] ^= 0xFF
    bad_dir = tmp_path / "bad_dir.pbx"
    bad_dir.write_bytes(bytes(raw2))
    with pytest.raises(PbxError, match="CRC-32"):
        PbxReader(bad_dir)


def test_pbx_row_and_column_permutation_invariance(tmp_path):
    """(d) Permuting cluster order and gene column order yields identical ML loglik and Newick."""
    X, gn, gi, cl, cl_c, _, _ = _planted_two_clade_counts(20261230)
    p1 = _write_synthetic_pbx(tmp_path / "orig.pbx", X, gn, gi, cl, cl_c)

    rng = np.random.default_rng(123)
    perm_g = rng.permutation(X.shape[1])
    perm_k = rng.permutation(len(cl_c))
    inv_k = np.argsort(perm_k)
    cl_perm = [int(inv_k[c]) for c in cl]
    cl_c_perm = [cl_c[k] for k in perm_k]
    p2 = _write_synthetic_pbx(
        tmp_path / "perm.pbx",
        X[:, perm_g],
        [gn[i] for i in perm_g],
        [gi[i] for i in perm_g],
        cl_perm,
        cl_c_perm,
    )

    t1 = cladon.infer_tree(p1, device="cpu")
    t2 = cladon.infer_tree(p2, device="cpu")
    assert abs(t1.loglik - t2.loglik) < 1e-4
    assert t1.newick == t2.newick


def test_pbx_structureless_iid_null_zero_false_splits(tmp_path):
    """(e) Structureless i.i.d. random .pbx (K=12 groups x 500 random genes) produces 0 false splits >= 0.95."""
    rng = np.random.default_rng(20261231)
    K, cells_per, G = 12, 15, 500
    X = rng.poisson(2.0, size=(K * cells_per, G)).astype(np.float32)
    cl = [k for k in range(K) for _ in range(cells_per)]
    gn = [f"G{i}" for i in range(G)]
    gi = [f"ID{i}" for i in range(G)]
    cl_c = [f"N{k}" for k in range(K)]
    pbx_p = _write_synthetic_pbx(tmp_path / "null_iid.pbx", X, gn, gi, cl, cl_c)

    tr = cladon.infer_tree(pbx_p, device="cpu")
    splits = _parse_newick_splits(tr.newick)
    false_high = [(sp, sup) for sp, sup in splits if sup >= 0.95]
    assert len(false_high) == 0, f"Structureless i.i.d. .pbx produced false splits >= 0.95: {false_high}"


def test_pbx_filter_in_align_and_align_and_tree(tmp_path):
    """(f) pbx_filter restricts FASTA sequences to expressed genes in align() and align_and_tree()."""
    X = np.zeros((10, 5), dtype=np.float32)
    X[:5, 0] = 3.0
    X[:4, 1] = 2.0
    X[:3, 2] = 1.0
    X[:1, 3] = 5.0
    gn = ["ACTB", "GAPDH", "RPLP0", "RARE1", "SILENT0"]
    gi = ["ENSG001", "ENSG002", "ENSG003", "ENSG004", "ENSG005"]
    pbx_p = _write_synthetic_pbx(tmp_path / "expr.pbx", X, gn, gi, [0] * 5 + [1] * 5, ["0", "1"])

    seqs = [
        ("ACTB human",   "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCCTCC"),
        ("ENSG002",      "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCCTCA"),
        ("RPLP0",        "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCCTCG"),
        ("RARE1",        "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCCTCT"),
        ("SILENT0",      "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCGTTT"),
        ("UNLISTED",     "ATGGATGATGATATCGCCGCGCTCGTCGTCGACAACGGCTCCGGCATGTGCAAGGCCGGCTTCGCGGGCGACGATGCCCCCCGGGCCGTCTTCCCAAAA"),
    ]
    sel = select_expressed_from_pbx(seqs, pbx_p, min_cells=2)
    assert [n for n, _ in sel] == ["ACTB human", "ENSG002", "RPLP0"]

    msa = cladon.align(seqs, alphabet="dna", device="cpu", pbx_filter=pbx_p, pbx_min_cells=2)
    assert msa.names == ["ACTB human", "ENSG002", "RPLP0"]

    msa2, tr2 = cladon.align_and_tree(seqs, alphabet="dna", device="cpu", pbx_filter=pbx_p, pbx_min_cells=2)
    assert msa2.names == ["ACTB human", "ENSG002", "RPLP0"]
    assert tr2.stats["n_taxa"] == 3

    with pytest.raises(ValueError, match="pbx_filter matched"):
        cladon.align(seqs, alphabet="dna", device="cpu", pbx_filter=pbx_p, pbx_min_cells=99)


def test_pbx_cli_tree_and_align_filter(tmp_path):
    """(g) CLI `cladon tree synthetic.pbx -o out.nwk` and `cladon align in.fa --pbx-filter synthetic.pbx -o out.fa`."""
    X, gn, gi, cl, cl_c, ct, ct_c = _planted_two_clade_counts(20261228)
    pbx_p = _write_synthetic_pbx(tmp_path / "cli.pbx", X, gn, gi, cl, cl_c, ct, ct_c)

    out_nwk = tmp_path / "out.nwk"
    out_json = tmp_path / "out.json"
    rc = cli_main(["tree", str(pbx_p), "-o", str(out_nwk), "--device", "cpu", "--pbx-group-by", "cluster", "--stats-json", str(out_json)])
    assert rc == 0
    nwk_txt = out_nwk.read_text(encoding="utf-8").strip()
    assert nwk_txt.endswith(";") and "C0:" in nwk_txt
    st = json.loads(out_json.read_text(encoding="utf-8"))
    assert st["input_format"] == "pbx" and st["pbx_n_groups"] == 8

    in_fa = tmp_path / "in.fa"
    in_fa.write_text(
        ">GENE0\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGT\n"
        ">GENE1\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGA\n"
        ">GENE2\nACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGTACGG\n"
        ">ABSENT_GENE\nTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTTT\n",
        encoding="utf-8",
    )
    out_fa = tmp_path / "aln.fa"
    rc2 = cli_main(["align", str(in_fa), "-o", str(out_fa), "--alphabet", "dna", "--device", "cpu", "--pbx-filter", str(pbx_p)])
    assert rc2 == 0
    aln_txt = out_fa.read_text(encoding="utf-8")
    assert ">GENE0" in aln_txt and ">GENE1" in aln_txt and ">GENE2" in aln_txt and ">ABSENT_GENE" not in aln_txt


def test_pbx_http_range_url_ingestion(tmp_path):
    """(h) HTTP Range URL (`Range: bytes=start-end` -> 206 Partial Content) matches local file exactly."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    X, gn, gi, cl, cl_c, ct, ct_c = _planted_two_clade_counts(20261228)
    pbx_p = _write_synthetic_pbx(tmp_path / "remote.pbx", X, gn, gi, cl, cl_c, ct, ct_c, include_cluster_sums=True)
    blob = pbx_p.read_bytes()
    range_hits = []

    class _RangeHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/remote.pbx":
                self.send_error(404)
                return
            rng_hdr = self.headers.get("Range")
            if rng_hdr and rng_hdr.startswith("bytes="):
                a_s, b_s = rng_hdr[6:].split("-", 1)
                a = int(a_s)
                b = min(len(blob) - 1, int(b_s)) if b_s else len(blob) - 1
                chunk = blob[a : b + 1]
                range_hits.append((a, b))
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {a}-{b}/{len(blob)}")
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), _RangeHandler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{port}/remote.pbx"
        assert is_pbx_source(url) is True
        tr_loc = cladon.infer_tree(pbx_p, device="cpu", pbx_group_by="cluster")
        tr_url = cladon.infer_tree(url, device="cpu", pbx_group_by="cluster")
        tr_ct  = cladon.infer_tree(url, device="cpu", pbx_group_by="cell_type")
        assert len(range_hits) >= 1
        assert abs(tr_loc.loglik - tr_url.loglik) < 1e-6
        assert tr_loc.newick == tr_url.newick
        assert tr_ct.stats["pbx_group_by"] == "cell_type"
        assert tr_ct.stats["pbx_used_cluster_sums"] is False
    finally:
        srv.shutdown()
        srv.server_close()


def test_pbx_oob_shard_index_raises_pbx_error():
    """Out-of-bounds uint32 shard index raises PbxError (never raw IndexError)."""
    from cladon._pbx import _decode_shard
    lut = np.arange(0, 255, dtype="<f4")
    # 1 row with nnz=1 and gap=500 >= max_index=10
    raw, nnz = _encode_shard([np.array([500], dtype="<u4")], [np.array([1.0], dtype="<f4")], 4, lut)
    with pytest.raises(PbxError, match="out of bounds"):
        _decode_shard(raw, 1, nnz, 4, lut, max_index=10)


def test_pbx_gene_svg_category_decoding(tmp_path):
    """gene/svg block maps integer category codes through `categories` cleanly."""
    X, gn, gi, cl, cl_c, _, _ = _planted_two_clade_counts(11)
    p = _write_synthetic_pbx(tmp_path / "svg.pbx", X, gn, gi, cl, cl_c)
    # Append a valid gene/svg block into a fresh synthetic file using PbxReader internals
    n_genes = X.shape[1]
    qvals = np.linspace(0.001, 0.9, n_genes, dtype="<f4")
    cats_u8 = np.array([i % 3 for i in range(n_genes)], dtype=np.uint8)
    raw_b = qvals.tobytes() + cats_u8.tobytes()
    packed_b = _deflate_raw(raw_b)
    with PbxReader(p) as r:
        d = json.loads(json.dumps(r.directory))
        old_payload = p.read_bytes()[r.data_offset:]
    new_off = len(old_payload)
    d["blocks"].append({
        "name": "gene/svg", "offset": new_off, "size": len(packed_b), "raw": len(raw_b),
        "codec": CODEC_DEFLATE, "crc": zlib.crc32(packed_b) & 0xFFFFFFFF,
        "categories": ["high", "mid", "low"],
        "arrays": [
            {"name": "qval", "dtype": "f32", "shape": [n_genes], "at": 0, "bytes": len(qvals.tobytes())},
            {"name": "category", "dtype": "u8", "shape": [n_genes], "at": len(qvals.tobytes()), "bytes": len(cats_u8.tobytes())},
        ],
    })
    dir_raw = json.dumps(d, separators=(",", ":")).encode("utf-8")
    dir_packed = _deflate_raw(dir_raw)
    data_offset = HEADER_LENGTH + len(dir_packed)
    payload = old_payload + packed_b
    hdr_no_crc = struct.pack(
        "<8sHHIQIIIIIIQI", MAGIC, VERSION, 0, 0, X.shape[0], n_genes,
        HEADER_LENGTH, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, data_offset + len(payload), data_offset,
    )
    p2 = tmp_path / "svg2.pbx"
    p2.write_bytes(hdr_no_crc + struct.pack("<I", zlib.crc32(hdr_no_crc) & 0xFFFFFFFF) + dir_packed + payload)
    with PbxReader(p2) as r2:
        svg = r2.gene_svg()
        assert svg is not None
        assert list(svg["category"][:6]) == ["high", "mid", "low", "high", "mid", "low"]


def test_pbx_case_insensitive_http_and_truncated_eof(tmp_path):
    """Case-insensitive HTTP(S):// detection and truncated EOF guard raising PbxError."""
    assert is_pbx_source("HTTPS://EXAMPLE.ORG/ATLAS.PBX?token=abc") is True
    assert is_pbx_source("HTTP://127.0.0.1:9999/test.pbx") is True
    X, gn, gi, cl, cl_c, _, _ = _planted_two_clade_counts(12)
    p = _write_synthetic_pbx(tmp_path / "full.pbx", X, gn, gi, cl, cl_c)
    trunc = tmp_path / "trunc.pbx"
    trunc.write_bytes(p.read_bytes()[:20])
    with pytest.raises(PbxError):
        PbxReader(trunc)


def test_pbx_proteomics_nan_safe_discretization():
    """Non-finite values in proteomics profiles are dropped cleanly without NaN propagation."""
    from cladon._pbx import discretize_profiles_4state
    X = np.array([
        [1.0, np.nan, 5.0, 2.0],
        [2.0, 1.0,    np.inf, 4.0],
        [3.0, 2.0,    3.0, 6.0],
        [4.0, 3.0,    1.0, 8.0],
    ], dtype=np.float64)
    states, kept = discretize_profiles_4state(X)
    assert kept.tolist() == [0, 3]
    assert states.shape == (4, 2)
    assert np.all((states >= 0) & (states <= 3))


def test_pbx_hostile_int32_overflow_header_and_shape_rejected(tmp_path):
    """Hostile 0x80000005 matrix dimensions and overflowing array shapes must raise PbxError."""
    from cladon._pbx import HEADER, MAGIC, VERSION, _decode_array

    # 1. Hostile 0x80000005 n_cells in a validly CRC-signed PBX header -> PbxError
    dir_raw = json.dumps({"meta": {}, "blocks": [], "counts": {}}).encode("utf-8")
    dir_packed = zlib.compress(dir_raw)[2:-4]
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    front_len = 64 + len(dir_packed)
    hdr_body = HEADER.pack(
        MAGIC, VERSION, 0, 0, 0x80000005, 16,
        64, len(dir_packed), len(dir_raw), dir_crc,
        front_len, front_len, front_len, 0,
    )[:60]
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    bad_p = tmp_path / "hostile_dim.pbx"
    bad_p.write_bytes(hdr_body + struct.pack("<I", hdr_crc) + dir_packed)
    with pytest.raises(PbxError, match="Invalid PBX matrix dimensions"):
        PbxReader(str(bad_p))

    # 2. Hostile 0x80000005 / overflowing shape in _decode_array -> PbxError via arbitrary-precision math.prod
    raw = b"\x00" * 16
    with pytest.raises(PbxError, match="invalid dimension"):
        _decode_array(raw, {"name": "bad", "dtype": "f32", "at": 0, "bytes": 16, "shape": [0x80000005, 2]})
    with pytest.raises(PbxError, match="byte size"):
        _decode_array(raw, {"name": "bad2", "dtype": "f32", "at": 0, "bytes": 16, "shape": [100000, 100000]})


def test_pbx_hostile_shard_int32_overflow_index_and_indptr_rejected():
    """Hostile 0x80000005 uint32 shard indices and invalid shard dimensions must raise PbxError."""
    from cladon._pbx import _decode_shard

    lut = np.arange(256, dtype=np.float32)
    # 1 row, 1 nonzero, width=4, gap = 0x80000005 (signed int32 overflow!)
    sizes_b = _shuffle(np.array([1], dtype="<u4"))
    gaps_b = _shuffle(np.array([0x80000005], dtype="<u4"))
    codes_b = bytes([1])
    with pytest.raises(PbxError, match="out of bounds"):
        _decode_shard(sizes_b + gaps_b + codes_b, rows=1, nnz=1, width=4, lut=lut, max_index=None)
    with pytest.raises(PbxError, match="Invalid PBX shard dimensions"):
        _decode_shard(b"", rows=0x80000005, nnz=0, width=4, lut=lut, max_index=10)


def test_pbx_strips_prefixed_and_unprefixed_held_back_blocks_and_meta_tools(tmp_path):
    """Both cell/-prefixed and unprefixed legacy held-back blocks plus meta.tools.rheon are stripped."""
    p = tmp_path / "held_back.pbx"
    X = np.array([[1.0, 2.0, 0.0, 4.0], [3.0, 0.0, 5.0, 1.0]], dtype=np.float32)
    _write_synthetic_pbx(p, X, ["g0", "g1", "g2", "g3"], ["id0", "id1", "id2", "id3"], [0, 1], ["c0", "c1"])

    # Patch the directory JSON cleanly to inject unprefixed & prefixed held-back blocks + meta.tools.rheon!
    data = bytearray(p.read_bytes())
    from cladon._pbx import HEADER
    h = HEADER.unpack(bytes(data[:64]))
    dir_off, dir_len, dir_raw = h[6], h[7], h[8]
    doc = json.loads(zlib.decompress(bytes(data[dir_off : dir_off + dir_len]), -15))
    doc["meta"] = {"species": "test", "flow": {"x": 1}, "tools": {"rheon": {"v": 1}, "cladon": {"v": "1.20"}}}
    dummy = dict(doc["blocks"][0])
    for nm in ("cell/pseudotime", "pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
        b = dict(dummy); b["name"] = nm; doc["blocks"].append(b)
    new_raw = json.dumps(doc).encode("utf-8")
    new_packed = zlib.compress(new_raw)[2:-4]
    new_crc = zlib.crc32(new_packed) & 0xFFFFFFFF
    body_after_dir = bytes(data[h[10] :])
    new_data_off = 64 + len(new_packed)
    new_file_len = new_data_off + len(body_after_dir)
    hdr_body = HEADER.pack(
        h[0], h[1], h[2], h[3], h[4], h[5],
        64, len(new_packed), len(new_raw), new_crc,
        new_data_off, new_file_len, new_data_off, 0,
    )[:60]
    hdr_crc = zlib.crc32(hdr_body) & 0xFFFFFFFF
    p2 = tmp_path / "held_back_patched.pbx"
    p2.write_bytes(hdr_body + struct.pack("<I", hdr_crc) + new_packed + body_after_dir)

    with PbxReader(str(p2)) as r:
        for nm in ("cell/pseudotime", "pseudotime", "flow", "branch", "fates", "fate_entropy", "cyclic_phase", "growth_rate"):
            assert nm not in r.blocks
        assert "flow" not in r.meta
        assert "rheon" not in r.meta.get("tools", {})
        assert r.meta["tools"]["cladon"] == {"v": "1.20"}


def test_pbx_rejects_deflate_bomb_above_rfc1951_ceiling():
    """Declared uncompressed sizes exceeding RFC-1951's exact 1,032x deflate ceiling must raise PbxError before allocation."""
    from cladon._pbx import CODEC_DEFLATE, _decompress
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    small = co.compress(b"A" * 64) + co.flush()
    # Claim an absurd 1 GiB uncompressed output from a tiny deflate stream -> must reject immediately!
    with pytest.raises(PbxError, match="RFC-1951|ceiling"):
        _decompress(small, CODEC_DEFLATE, 1024 * 1024 * 1024)


def test_pbx_rejects_inconsistent_shard_nnz_before_decompression(tmp_path):
    """A shard declaring nnz * (width + 1) > raw_size must raise PbxError before allocating or decompressing."""
    p = tmp_path / "bad_nnz.pbx"
    X = np.array([[2.0, 0.0], [0.0, 3.0], [1.0, 1.0], [0.0, 2.0]], dtype=np.float32)
    _write_synthetic_pbx(p, X, ["g0", "g1"], ["id0", "id1"], np.array([0, 0, 1, 1], dtype=np.int32), ["c0", "c1"], cell_types=["T", "T", "B", "B"], include_cluster_sums=False)
    # Tamper directory's counts.genes.values[0] to an absurdly large nnz (> raw_i) while updating CRCs cleanly
    from cladon._pbx import HEADER, HEADER_LENGTH
    buf = bytearray(p.read_bytes())
    h = list(HEADER.unpack(buf[:HEADER_LENGTH]))
    dir_off, dir_len, dir_raw = h[6], h[7], h[8]
    d_obj = json.loads(zlib.decompress(bytes(buf[dir_off : dir_off + dir_len]), -15, dir_raw))
    d_obj["counts"]["genes"]["values"][0] = 5000000
    co = zlib.compressobj(6, zlib.DEFLATED, -15)
    raw_d = json.dumps(d_obj).encode("utf-8")
    pk_d = co.compress(raw_d) + co.flush()
    new_dir_off = len(buf)
    buf.extend(pk_d)
    h[6], h[7], h[8], h[9], h[11] = new_dir_off, len(pk_d), len(raw_d), zlib.crc32(pk_d) & 0xFFFFFFFF, len(buf)
    head_wo_crc = HEADER.pack(*h)[: HEADER_LENGTH - 4]
    h[13] = zlib.crc32(head_wo_crc) & 0xFFFFFFFF
    buf[:HEADER_LENGTH] = HEADER.pack(*h)
    p.write_bytes(bytes(buf))
    with pytest.raises(PbxError, match="inconsistent"):
        read_pbx_profiles(p, group_by="cluster")


def test_pbx_preserves_duplicate_gene_ids_without_silent_overwrite(tmp_path):
    """Duplicate gene IDs/names across rows must preserve all columns and sum detected counts rather than overwriting."""
    p = tmp_path / "dup_genes.pbx"
    # 4 cells x 3 genes where gene 0 and gene 2 share the same gene name "DUPG":
    # row 0 expressed in 1 cell, row 2 expressed in 2 cells -> combined detected = 3 >= min_cells=3!
    X = np.array([
        [5.0, 0.0, 0.0],
        [0.0, 4.0, 6.0],
        [0.0, 0.0, 7.0],
        [0.0, 3.0, 0.0],
    ], dtype=np.float32)
    _write_synthetic_pbx(p, X, ["DUPG", "UNIQ", "DUPG"], ["ENS_DUP", "ENS_UNIQ", "ENS_DUP"], np.array([0, 0, 1, 1], dtype=np.int32), ["c0", "c1"], cell_types=["T", "T", "B", "B"], include_cluster_sums=True)
    prof = read_pbx_profiles(p, group_by="cluster")
    assert prof["mean_log"].shape == (2, 3), prof["mean_log"].shape
    assert prof["genes"] == ["DUPG", "UNIQ", "DUPG"]
    seqs = [("DUPG", "ACGTACGT"), ("UNIQ", "TGCATGCA"), ("ABSENT", "GGGGCCCC")]
    kept = select_expressed_from_pbx(seqs, p, min_cells=3)
    assert [nm for nm, _ in kept] == ["DUPG"], kept


def test_pbx_fractional_em_noninteger_counts(tmp_path):
    """Fractional EM multi-mapper float32 counts (frac_nonint == 1.0) must match between
    cluster_sums and gene-shard fallback with zero NaN and produce a valid finite ML tree."""
    rng = np.random.default_rng(20261229)
    n_cells, n_genes = 24, 60
    # 4 clusters x 6 cells with 100% non-integer positive float32 EM counts (every nonzero has fractional part!)
    clusters = np.repeat(np.arange(4, dtype=np.int32), 6)
    base_mu = rng.uniform(0.35, 6.75, size=(4, n_genes))
    X = np.zeros((n_cells, n_genes), dtype=np.float32)
    for c in range(n_cells):
        cl = clusters[c]
        mask = rng.random(n_genes) < 0.75
        vals = base_mu[cl, mask] + rng.uniform(0.11, 0.89, size=int(mask.sum()))
        # Guarantee strictly non-integer fractional values (frac_nonint == 1.0)
        vals = np.where(np.isclose(vals, np.round(vals)), vals + 0.37, vals)
        X[c, mask] = vals.astype(np.float32)
    nz = X[X > 0]
    assert float(np.mean(np.abs(nz - np.round(nz)) > 1e-4)) == 1.0

    gnames = [f"EMGENE_{i}" for i in range(n_genes)]
    gids = [f"ENSG_EM_{i:04d}" for i in range(n_genes)]
    p_fast = tmp_path / "em_fast.pbx"
    p_slow = tmp_path / "em_slow.pbx"
    _write_synthetic_pbx(p_fast, X, gnames, gids, clusters, ["c0", "c1", "c2", "c3"], include_cluster_sums=True)
    _write_synthetic_pbx(p_slow, X, gnames, gids, clusters, ["c0", "c1", "c2", "c3"], include_cluster_sums=False)

    pf = read_pbx_profiles(p_fast, group_by="cluster")
    ps = read_pbx_profiles(p_slow, group_by="cluster")
    assert pf["used_cluster_sums"] is True and ps["used_cluster_sums"] is False
    assert np.all(np.isfinite(pf["mean_log"])) and np.all(np.isfinite(ps["mean_log"]))
    assert np.allclose(pf["mean_log"], ps["mean_log"], atol=1e-4, rtol=1e-4)

    kept = select_expressed_from_pbx([("EMGENE_0", "ACGTACGT"), ("MISSING", "GGGGCCCC")], p_slow, min_cells=1)
    assert [nm for nm, _ in kept] == ["EMGENE_0"]

    tr = cladon.Cladon(device="cpu").infer_tree(p_slow, pbx_group_by="cluster")
    assert np.isfinite(tr.loglik) and tr.loglik < 0.0
    assert tr.stats["input_format"] == "pbx" and tr.stats["pbx_n_groups"] == 4


def test_readonly_0555_package_directory_runs_without_writes(tmp_path):
    """Running import cladon, align(), infer_tree(), and CLI tree against a 0555/0444 read-only
    package directory must succeed without attempting any write inside the package tree."""
    import os, shutil, stat, subprocess, sys
    src_pkg = Path(cladon.__file__).resolve().parent
    ro_root = tmp_path / "ro_site"
    ro_pkg = ro_root / "cladon"
    shutil.copytree(src_pkg, ro_pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))

    # Create a tiny synthetic .pbx outside the read-only tree
    rng = np.random.default_rng(77)
    X = rng.poisson(2.5, size=(12, 24)).astype(np.float32) + 0.25
    pbx_p = tmp_path / "ro_test.pbx"
    _write_synthetic_pbx(pbx_p, X, [f"g{i}" for i in range(24)], [f"id{i}" for i in range(24)],
                         np.repeat(np.arange(4, dtype=np.int32), 3), ["a", "b", "c", "d"], include_cluster_sums=True)
    out_nwk = tmp_path / "out.nwk"

    # Lock entire package tree to 0555 (dirs) / 0444 (files)
    all_dirs = []
    for root, dirs, files in os.walk(ro_pkg):
        all_dirs.append(Path(root))
        for fn in files:
            os.chmod(Path(root) / fn, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    for d in reversed(all_dirs):
        os.chmod(d, stat.S_IRUSR | stat.S_IXUSR | stat.S_IRGRP | stat.S_IXGRP | stat.S_IROTH | stat.S_IXOTH)
    try:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ro_root)
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        code = (
            "import cladon; "
            "cl = cladon.Cladon(device='cpp_lite'); "
            "r = cl.align([('a','ACGTACGTACGTACGT'),('b','ACGTACGTACGTACGT'),('c','ACGTACGTACGTACGT')], alphabet='dna', run_null_calibration=False); "
            "assert len(r.aligned_seqs) == 3; "
            f"t = cl.infer_tree({str(pbx_p)!r}); "
            "assert t.loglik < 0.0"
        )
        p1 = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
        assert p1.returncode == 0, p1.stderr
        p2 = subprocess.run([sys.executable, "-m", "cladon.cli", "tree", str(pbx_p), "-o", str(out_nwk)],
                            env=env, capture_output=True, text=True)
        assert p2.returncode == 0 and out_nwk.exists() and ";" in out_nwk.read_text(), p2.stderr
        # Confirm zero __pycache__ or new files created inside ro_pkg
        assert not any(ro_pkg.rglob("__pycache__"))
    finally:
        for d in all_dirs:
            os.chmod(d, 0o755)
        for root, _, files in os.walk(ro_pkg):
            for fn in files:
                os.chmod(Path(root) / fn, 0o644)
