"""Zero-dependency reader and profile extractor for PBX v1 (.pbx) single-cell files.

Implements the PBX1 v1 binary specification using only Python's standard library
(`zlib`, `struct`, `json`, `base64`, `urllib.request`) plus `numpy` (supporting
optional `zstandard` or Python 3.14 `compression.zstd` with transparent
pure-stdlib deflate-raw gene shard fallback — zero `scipy` required).
"""
from __future__ import annotations

import base64
import json
import math
import os
import re
import struct
import urllib.request
import zlib
from typing import Any, Dict, Iterator, List, Sequence, Tuple

import numpy as np

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4", "f64": "<f8", "u8": "|u1", "i8": "|i1",
    "u16": "<u2", "u32": "<u4", "i32": "<i4",
}
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")
HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "pseudotime",
    "cell/flow", "flow",
    "cell/branch", "branch",
    "cell/fates", "fates",
    "cell/fate_entropy", "fate_entropy",
    "cell/cyclic_phase", "cyclic_phase",
    "cell/growth_rate", "growth_rate",
})
_NWK_BAD_RE = re.compile(r"[\s(),:;\[\]'\"\\]+")


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when `obj` is a `.pbx` file path, `.pbx` HTTP(S) URL, `PbxReader`, or PBX1 file."""
    if isinstance(obj, PbxReader):
        return True
    if hasattr(obj, "directory") and hasattr(obj, "n_cells") and hasattr(obj, "n_genes"):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


# Exact RFC-1951 theoretical maximum deflate expansion ratio: 258 bytes per 2 bits = 1,032x.
_RFC1951_MAX_RATIO = 1032


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Negative declared .pbx block size: {raw_size}")
    if codec == CODEC_NONE:
        if raw_size != len(data):
            raise PbxError(f"Uncompressed block length {len(data)} != directory size {raw_size}")
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        max_possible = _RFC1951_MAX_RATIO * max(len(data), 1)
        if raw_size > max_possible:
            raise PbxError(
                f"Declared deflate output size {raw_size} exceeds RFC-1951 ceiling "
                f"{max_possible} for {len(data)}-byte stream"
            )
        dobj = zlib.decompressobj(-15)
        out = dobj.decompress(data, raw_size + 1)
        if len(out) > raw_size or dobj.unconsumed_tail:
            raise PbxError(f"Deflate stream expanded beyond declared directory size {raw_size}")
        tail = dobj.flush(1)
        if tail:
            raise PbxError(f"Deflate stream expanded beyond declared directory size {raw_size}")
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks requires `zstandard` "
                    "(or Python 3.14 `compression.zstd`)."
                ) from exc
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, (list, tuple)):
        raise PbxError(f"{spec.get('name', '?')}: invalid array shape {raw_shape!r}")
    shape: list[int] = []
    for d in raw_shape:
        if isinstance(d, bool) or not isinstance(d, int) or d < 0 or d >= (1 << 31):
            raise PbxError(f"{spec.get('name', '?')}: invalid dimension {d!r} in shape {raw_shape!r}")
        shape.append(d)
    n_elems = math.prod(shape) if shape else 1
    if spec["dtype"] == "utf8":
        n = shape[0] if shape else 0
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec["dtype"] not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    expected_bytes = n_elems * dt.itemsize
    if expected_bytes != size:
        raise PbxError(f"{spec.get('name', '?')}: byte size {size} != shape {shape} * {dt.itemsize} ({expected_bytes})")
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, max_index: int | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4) or rows >= (1 << 31):
        raise PbxError(f"Invalid PBX shard dimensions: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if q + nnz > b.size:
        raise PbxError(f"Truncated PBX shard payload: needed >= {q + nnz} bytes, got {b.size}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    indptr = np.empty(rows + 1, dtype=np.int64)
    indptr[0] = 0
    if rows > 0:
        np.cumsum(sizes.astype(np.int64, copy=False), dtype=np.int64, out=indptr[1:])
    if int(indptr[-1]) != nnz:
        raise PbxError(f"PBX shard row-size sum {int(indptr[-1])} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    index = np.cumsum(gaps, dtype=dt)
    if nnz > 0:
        idx_max = int(index.max())
        if idx_max >= (1 << 31) or (max_index is not None and idx_max >= max_index):
            raise PbxError(f"PBX shard index {idx_max} out of bounds (limit {max_index})")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    if n_esc > 0:
        if q + nnz + 4 * n_esc != b.size:
            raise PbxError(f"PBX shard escape payload mismatch: expected {4 * n_esc} bytes, got {b.size - (q + nnz)}")
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        is_http = s.lower().startswith(("http://", "https://"))
        self._source = _HttpRangeSource(s) if is_http else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            if self.n_cells < 0 or self.n_genes < 0 or self.n_cells >= (1 << 31) or self.n_genes >= (1 << 31):
                raise PbxError(f"Invalid PBX matrix dimensions: n_cells={self.n_cells}, n_genes={self.n_genes}")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            if isinstance(self.meta.get("tools"), dict):
                self.meta["tools"] = dict(self.meta["tools"])
                self.meta["tools"].pop("rheon", None)
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"] not in HELD_BACK_BLOCKS and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c and "dictionary" in c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Invalid PBX read bounds: offset={offset}, size={size}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
        return self.gene_names()

    def gene_svg(self) -> dict[str, Any] | None:
        """Return `gene/svg` block with category codes mapped through `categories` when present."""
        if "gene/svg" not in self.blocks:
            return None
        b = self.blocks["gene/svg"]
        raw = self._read_block("gene/svg")
        cat = raw.get("category")
        if cat is not None and "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            arr = np.asarray(cat, dtype=np.int64)
            if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= cats.size):
                raise PbxError(f"gene/svg category index out of bounds (0..{cats.size - 1})")
            raw["category"] = cats[arr]
        return raw

    def cell_column(self, name: str) -> np.ndarray:
        key = f"cell/{name}"
        if key not in self.blocks:
            raise PbxError(f"Column {name!r} not found in .pbx (available: {self.cell_columns})")
        b = self.blocks[key]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            idx = np.asarray(arr, dtype=np.int64)
            if idx.size > 0 and (int(idx.min()) < 0 or int(idx.max()) >= cats.size):
                raise PbxError(f"cell/{name} category index out of bounds (0..{cats.size - 1})")
            return cats[idx]
        return np.asarray(arr)

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(row_start, row_end, sizes, col_idx, vals)` over cell chunks."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            rows_i, nnz_i, raw_i = b - a, int(t["values"][i]), int(t["raw"][i])
            if rows_i < 0 or nnz_i < 0 or width not in (2, 4) or 4 * rows_i + nnz_i * (width + 1) > raw_i:
                raise PbxError(
                    f"Cell chunk {i} header inconsistent: rows={rows_i}, nnz={nnz_i}, width={width}, raw={raw_i}"
                )
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, raw_i)
            sizes, idx, vals = _decode_shard(raw, rows_i, nnz_i, width, self._lut, max_index=self.n_genes)
            yield a, b, sizes, idx.astype(np.int32, copy=False), vals

    def iter_gene_shards(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield `(gene_start, gene_end, sizes, cell_idx, vals)` over deflate-raw gene shards."""
        c = self.directory.get("counts")
        if not c or "genes" not in c:
            return
        t = c["genes"]
        starts = t["start"]
        width = int(t["index_width"])
        codec = int(t["codec"])
        for i in range(len(starts) - 1):
            a, b = int(starts[i]), int(starts[i + 1])
            rows_i, nnz_i, raw_i = b - a, int(t["values"][i]), int(t["raw"][i])
            if rows_i < 0 or nnz_i < 0 or width not in (2, 4) or 4 * rows_i + nnz_i * (width + 1) > raw_i:
                raise PbxError(
                    f"Gene shard {i} header inconsistent: rows={rows_i}, nnz={nnz_i}, width={width}, raw={raw_i}"
                )
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, raw_i)
            sizes, idx, vals = _decode_shard(raw, rows_i, nnz_i, width, self._lut, max_index=self.n_cells)
            yield a, b, sizes, idx.astype(np.int32, copy=False), vals

    def _can_use_cell_chunks(self) -> bool:
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return False
        codec = int(c["cells"]["codec"])
        return codec != CODEC_ZSTD or _has_zstd()

    def aggregate_profiles(self, group_by: str = "cluster") -> dict[str, Any]:
        """Extract `(K, G)` group expression profiles (`mean_log`, `sum`, `detected`, `n_cells`) using pure NumPy."""
        genes = self.gene_names()
        gene_ids = self.gene_ids()

        # Fast path (<5 ms): precomputed `cluster_sums` when grouping by `cluster`.
        if group_by == "cluster" and "cluster_sums" in self.blocks:
            cs = self._read_block("cluster_sums")
            n_cells = np.asarray(cs["n_cells"], dtype=np.int64)
            K = int(n_cells.size)
            if "cell/cluster" in self.blocks and "categories" in self.blocks["cell/cluster"]:
                raw_labels = [str(x) for x in self.blocks["cell/cluster"]["categories"]]
                if len(raw_labels) != K:
                    raw_labels = [f"cluster_{k}" for k in range(K)]
            else:
                raw_labels = [f"cluster_{k}" for k in range(K)]

            # Stored in PBX as (G, K) -> transpose cleanly to (K, G).
            sum_kg = np.asarray(cs["sum"], dtype=np.float64).T
            det_kg = np.asarray(cs["detected"], dtype=np.int64).T
            if "mean_log" in cs:
                mean_log_kg = np.asarray(cs["mean_log"], dtype=np.float64).T
            else:
                # Proteomics or custom PBX without precomputed mean_log: derive scale-free log-normalized profile safely.
                safe_sum = np.where(np.isfinite(sum_kg), sum_kg, 0.0)
                tot_k = np.asarray(cs.get("total", safe_sum.sum(axis=1)), dtype=np.float64)
                tot_k = np.where(np.isfinite(tot_k), tot_k, 0.0)
                if np.all(safe_sum >= 0.0) and np.all(tot_k > 0.0):
                    mean_log_kg = np.log1p(1e4 * safe_sum / np.maximum(tot_k[:, None], 1e-12))
                else:
                    mean_log_kg = safe_sum / np.maximum(n_cells[:, None], 1.0)
                mean_log_kg = np.where(np.isfinite(sum_kg), mean_log_kg, np.nan)

            keep = n_cells > 0
            return {
                "groups": [raw_labels[k] for k in range(K) if keep[k]],
                "genes": genes,
                "gene_ids": gene_ids,
                "mean_log": np.ascontiguousarray(mean_log_kg[keep], dtype=np.float64),
                "sum": np.ascontiguousarray(sum_kg[keep], dtype=np.float64),
                "detected": np.ascontiguousarray(det_kg[keep], dtype=np.int64),
                "n_cells": np.ascontiguousarray(n_cells[keep], dtype=np.int64),
                "n_cells_total": int(self.n_cells),
                "n_genes": int(self.n_genes),
                "group_by": group_by,
                "used_cluster_sums": True,
            }

        # General path: pure-NumPy aggregation over cell chunks (if zstd/deflate) or deflate-raw gene shards (zero scipy!).
        raw_col = self.cell_column(group_by)
        str_col = [str(x).strip() if x is not None else "" for x in raw_col]
        uniq = sorted({s for s in str_col if s != "" and s.lower() != "nan"})
        if not uniq:
            raise PbxError(f"Column {group_by!r} has no non-empty group labels")
        lbl_to_k = {lbl: k for k, lbl in enumerate(uniq)}
        K = len(uniq)
        G = int(self.n_genes)
        cell_grp = np.array([lbl_to_k.get(s, -1) for s in str_col], dtype=np.int32)
        valid_cell = cell_grp >= 0
        n_cells = np.bincount(cell_grp[valid_cell], minlength=K).astype(np.int64)

        sum_kg = np.zeros((K, G), dtype=np.float64)
        det_kg = np.zeros((K, G), dtype=np.int64)
        log_kg = np.zeros((K, G), dtype=np.float64)

        c = self.directory.get("counts")
        if not c:
            raise PbxError("PBX file contains neither `cluster_sums` nor `counts`")

        if self._can_use_cell_chunks():
            for a, b, sizes, cols, vals in self.iter_cell_chunks():
                if vals.size == 0:
                    continue
                rows = np.repeat(np.arange(a, b, dtype=np.int32), sizes)
                g_codes = cell_grp[rows]
                m = g_codes >= 0
                if not np.any(m):
                    continue
                # Per-cell totals within this chunk (cells are contiguous in [a, b)).
                cell_tot = np.zeros(b - a, dtype=np.float64)
                np.add.at(cell_tot, rows - a, np.maximum(vals.astype(np.float64), 0.0))
                rows_m = rows[m]
                cols_m = cols[m]
                gc_m = g_codes[m]
                v_m = vals[m].astype(np.float64)
                tot_m = np.maximum(cell_tot[rows_m - a], 1e-12)
                np.add.at(sum_kg, (gc_m, cols_m), v_m)
                np.add.at(det_kg, (gc_m, cols_m), (v_m > 0.0).astype(np.int64))
                np.add.at(log_kg, (gc_m, cols_m), np.log1p(1e4 * np.maximum(v_m, 0.0) / tot_m))
        elif "genes" in c:
            # Pure-stdlib deflate-raw gene shards (zero scipy, zero zstandard!).
            # Pass 1: exact per-cell totals (or reuse stored total_counts / n_umis if exact nonnegative counts).
            cell_tot = np.zeros(self.n_cells, dtype=np.float64)
            for a, b, sizes, rows, vals in self.iter_gene_shards():
                if vals.size > 0:
                    np.add.at(cell_tot, rows, np.maximum(vals.astype(np.float64), 0.0))
            cell_tot = np.maximum(cell_tot, 1e-12)
            # Pass 2: exact per-(group, gene) aggregation in pure NumPy.
            for a, b, sizes, rows, vals in self.iter_gene_shards():
                if vals.size == 0:
                    continue
                cols = np.repeat(np.arange(a, b, dtype=np.int32), sizes)
                g_codes = cell_grp[rows]
                m = g_codes >= 0
                if not np.any(m):
                    continue
                gc_m = g_codes[m]
                cols_m = cols[m]
                rows_m = rows[m]
                v_m = vals[m].astype(np.float64)
                np.add.at(sum_kg, (gc_m, cols_m), v_m)
                np.add.at(det_kg, (gc_m, cols_m), (v_m > 0.0).astype(np.int64))
                np.add.at(log_kg, (gc_m, cols_m), np.log1p(1e4 * np.maximum(v_m, 0.0) / cell_tot[rows_m]))
        else:
            raise PbxError("PBX file has neither readable cell chunks nor deflate-raw gene shards")

        mean_log_kg = log_kg / np.maximum(n_cells[:, None], 1.0)
        return {
            "groups": uniq,
            "genes": genes,
            "gene_ids": gene_ids,
            "mean_log": np.ascontiguousarray(mean_log_kg, dtype=np.float64),
            "sum": np.ascontiguousarray(sum_kg, dtype=np.float64),
            "detected": np.ascontiguousarray(det_kg, dtype=np.int64),
            "n_cells": np.ascontiguousarray(n_cells, dtype=np.int64),
            "n_cells_total": int(self.n_cells),
            "n_genes": int(self.n_genes),
            "group_by": group_by,
            "used_cluster_sums": False,
        }

    def gene_detected_counts(self) -> np.ndarray:
        """Return total number of cells expressing each gene (`shape = (n_genes,)`)."""
        if "cluster_sums" in self.blocks:
            cs = self._read_block("cluster_sums")
            if "detected" in cs:
                return np.asarray(cs["detected"], dtype=np.int64).sum(axis=1)
        det = np.zeros(self.n_genes, dtype=np.int64)
        c = self.directory.get("counts")
        if not c:
            return det
        if self._can_use_cell_chunks():
            for a, b, sizes, cols, vals in self.iter_cell_chunks():
                if vals.size > 0:
                    np.add.at(det, cols, (vals > 0).astype(np.int64))
        elif "genes" in c:
            for a, b, sizes, rows, vals in self.iter_gene_shards():
                if vals.size > 0:
                    cols = np.repeat(np.arange(a, b, dtype=np.int32), sizes)
                    np.add.at(det, cols, (vals > 0).astype(np.int64))
        return det


def read_pbx_profiles(
    source: str | os.PathLike[str] | PbxReader,
    group_by: str = "cluster",
) -> dict[str, Any]:
    """Read `(K, G)` group expression profiles from a `.pbx` file, HTTP(S) URL, or `PbxReader`."""
    if isinstance(source, PbxReader):
        return source.aggregate_profiles(group_by=group_by)
    with PbxReader(source) as reader:
        return reader.aggregate_profiles(group_by=group_by)


def select_expressed_from_pbx(
    seqs: Sequence[Tuple[str, str]],
    pbx_source: str | os.PathLike[str] | PbxReader,
    min_cells: int = 1,
) -> List[Tuple[str, str]]:
    """Filter FASTA `(name, seq)` records to genes expressed in at least `min_cells` cells of a `.pbx` file."""
    if min_cells < 1:
        min_cells = 1
    if isinstance(pbx_source, PbxReader):
        names = pbx_source.gene_names()
        ids = pbx_source.gene_ids()
        det = pbx_source.gene_detected_counts()
    else:
        with PbxReader(pbx_source) as reader:
            names = reader.gene_names()
            ids = reader.gene_ids()
            det = reader.gene_detected_counts()

    # Aggregate detected counts additively across duplicate gene_names / gene_ids
    # (never silently drop or overwrite duplicate gene entries via dict key collision).
    det_exact: Dict[str, int] = {}
    det_lower: Dict[str, int] = {}
    for i, d in enumerate(det):
        di = int(d)
        seen_row_exact: set[str] = set()
        seen_row_lower: set[str] = set()
        for tok in (names[i], ids[i]):
            if not tok:
                continue
            if tok not in seen_row_exact:
                det_exact[tok] = det_exact.get(tok, 0) + di
                seen_row_exact.add(tok)
            tl = tok.lower()
            if tl not in seen_row_lower:
                det_lower[tl] = det_lower.get(tl, 0) + di
                seen_row_lower.add(tl)
    exact_expr = {k for k, v in det_exact.items() if v >= min_cells}
    lower_expr = {k for k, v in det_lower.items() if v >= min_cells}

    selected: List[Tuple[str, str]] = []
    for header, seq in seqs:
        tok0 = header.split()[0] if header.strip() else header
        if (
            header in exact_expr
            or tok0 in exact_expr
            or header.lower() in lower_expr
            or tok0.lower() in lower_expr
        ):
            selected.append((header, seq))
    return selected


def _sanitize_taxon_names(raw_names: Sequence[str]) -> List[str]:
    """Convert arbitrary cell-type/cluster labels into unique, Newick-safe taxon names."""
    out: List[str] = []
    seen: Dict[str, int] = {}
    for idx, nm in enumerate(raw_names):
        clean = _NWK_BAD_RE.sub("_", str(nm).strip()).strip("_")
        if not clean:
            clean = f"group_{idx}"
        if clean not in seen:
            seen[clean] = 1
            out.append(clean)
        else:
            seen[clean] += 1
            cand = f"{clean}_{seen[clean]}"
            while cand in seen:
                seen[clean] += 1
                cand = f"{clean}_{seen[clean]}"
            seen[cand] = 1
            out.append(cand)
    return out


def discretize_profiles_4state(mean_log: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Scale-invariant 4-state quartile discretization per variable gene.

    Uses exact mid-ranks across the `K` groups for each gene column so that ties
    receive identical states and the resulting `(K, G_var)` matrix is strictly
    invariant to both group-row permutations and gene-column permutations.
    Returns `(states_uint8[K, G_var], kept_gene_indices[G_var])`.
    """
    X = np.asarray(mean_log, dtype=np.float64)
    if X.ndim != 2:
        raise PbxError(f"Expected 2D (K, G) profile matrix, got shape {X.shape}")
    K, G = X.shape
    if K < 2:
        raise PbxError(f"Need at least 2 groups to infer a phylogeny from .pbx (got K={K})")

    finite = np.all(np.isfinite(X), axis=0)
    ptp = np.where(finite, np.ptp(np.where(np.isfinite(X), X, 0.0), axis=0), 0.0)
    kept = np.flatnonzero(finite & (ptp > 0.0))
    if kept.size == 0:
        raise PbxError("No variable genes (std > 0) found across .pbx groups")

    Xv = X[:, kept]
    Gv = kept.size
    states = np.empty((K, Gv), dtype=np.uint8)
    # Vectorized exact mid-rank per column:
    # For each column, sort values; tied runs share (first_rank + last_rank) / 2.
    # For K == 2..4, scaling mid-rank by 4 / K maps cleanly into {0, 1, 2, 3}.
    order = np.argsort(Xv, axis=0, kind="mergesort")
    sorted_v = np.take_along_axis(Xv, order, axis=0)
    ranks = np.empty((K, Gv), dtype=np.float64)
    for g in range(Gv):
        sv = sorted_v[:, g]
        # Identify tie-run boundaries in sorted order
        diff = np.empty(K + 1, dtype=bool)
        diff[0] = True
        diff[K] = True
        diff[1:K] = sv[1:] != sv[:-1]
        bounds = np.flatnonzero(diff)
        col_r = np.empty(K, dtype=np.float64)
        for bi in range(bounds.size - 1):
            a, b = int(bounds[bi]), int(bounds[bi + 1])
            col_r[a:b] = 0.5 * (a + b - 1)
        ranks[order[:, g], g] = col_r

    q = np.floor((4.0 * ranks) / float(K)).astype(np.int64)
    states[:] = np.clip(q, 0, 3).astype(np.uint8)
    return states, kept


def pbx_profiles_to_dna_records(
    source: str | os.PathLike[str] | PbxReader,
    group_by: str = "cluster",
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Load `.pbx` group expression profiles and encode as 4-state DNA records for `TreeEngine<4>`."""
    prof = read_pbx_profiles(source, group_by=group_by)
    states, kept = discretize_profiles_4state(prof["mean_log"])
    safe_names = _sanitize_taxon_names(prof["groups"])
    lut = np.array(list("ACGT"))
    records = [(safe_names[k], "".join(lut[states[k]])) for k in range(len(safe_names))]
    meta_stats = {
        "input_format": "pbx",
        "pbx_group_by": prof["group_by"],
        "pbx_n_cells": int(prof["n_cells_total"]),
        "pbx_n_genes": int(prof["n_genes"]),
        "pbx_n_groups": int(len(safe_names)),
        "pbx_n_variable_genes": int(kept.size),
        "pbx_used_cluster_sums": bool(prof["used_cluster_sums"]),
    }
    return records, meta_stats
