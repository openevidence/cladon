"""
Self-contained CLADON-ESM35 structural-evolutionary protein encoder (zero `transformers` dependency).
Runs in exact FP32 on CPU and accelerated FP16 Tensor-Core precision (with FP32 LayerNorm & Softmax) on CUDA GPU,
PyTorch is optional: native C++20 and CUDA code run the same weights without it.
"""
from __future__ import annotations
import contextlib
import gc
import http.client
import os
import threading
import warnings
from typing import Optional, Tuple
import numpy as np


def _ca(arr, dtype=None) -> np.ndarray:
    """Return a C-contiguous, naturally aligned NumPy array safe for ctypes handoff."""
    return np.require(arr, dtype=dtype, requirements=["C", "A"])

# Exact ESM2 vocabulary token IDs for alphabetical AA (A=0..Y=19, X=20)
AA_TO_ESM_NP = np.array([5, 23, 13, 9, 18, 6, 21, 12, 15, 4, 20, 17, 14, 16, 10, 8, 11, 7, 22, 19, 24], dtype=np.int64)

_HAS_TORCH: Optional[bool] = None
torch = None
nn = None
F = None
CladonESM35Net = None


def _ensure_torch() -> bool:
    """Lazily import PyTorch on first protein encoding call so DNA/tree workloads stay lean."""
    global _HAS_TORCH, torch, nn, F, CladonESM35Net
    if _HAS_TORCH is not None:
        return _HAS_TORCH
    try:
        import torch as _t
        import torch.nn as _nn
        import torch.nn.functional as _F
        torch, nn, F = _t, _nn, _F
    except ImportError:
        _HAS_TORCH = False
        return False

    if CladonESM35Net is None:
        _define_esm_net()
    _HAS_TORCH = True
    return True


def _define_esm_net() -> None:
    global CladonESM35Net

    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    class _RotaryEmbedding(nn.Module):
        def __init__(self, dim: int, max_seq_len: int = 1032):
            super().__init__()
            inv_freq = 1.0 / (10000 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
            self.register_buffer("inv_freq", inv_freq, persistent=True)
            self._cos_cache: Optional[torch.Tensor] = None
            self._sin_cache: Optional[torch.Tensor] = None
            self._cache_len: int = 0
            self._max_init = max_seq_len

        def _ensure_cache(self, L: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
            if (
                self._cos_cache is None
                or self._cache_len < L
                or self._cos_cache.device != device
                or self._cos_cache.dtype != dtype
            ):
                cap = max(L, self._max_init)
                t = torch.arange(cap, device=device, dtype=torch.float32)
                freqs = torch.outer(t, self.inv_freq.to(device=device, dtype=torch.float32))
                emb = torch.cat((freqs, freqs), dim=-1)[None, None, :, :]
                self._cos_cache = emb.cos().to(dtype)
                self._sin_cache = emb.sin().to(dtype)
                self._cache_len = cap
            return self._cos_cache[:, :, :L, :], self._sin_cache[:, :, :L, :]

        def forward(self, q: torch.Tensor, k: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            L = q.shape[-2]
            cos, sin = self._ensure_cache(L, q.device, q.dtype)
            return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin

    class _EsmSelfAttention(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20):
            super().__init__()
            self.n_heads = n_heads
            self.head_dim = hidden // n_heads
            self.qkv = nn.Linear(hidden, 3 * hidden)
            self.rotary_embeddings = _RotaryEmbedding(self.head_dim)
            self._register_load_state_dict_pre_hook(self._fuse_qkv_state_dict_hook)

        @staticmethod
        def _fuse_qkv_state_dict_hook(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs):
            qw = state_dict.pop(prefix + "query.weight", None)
            kw = state_dict.pop(prefix + "key.weight", None)
            vw = state_dict.pop(prefix + "value.weight", None)
            if qw is not None and kw is not None and vw is not None:
                state_dict[prefix + "qkv.weight"] = torch.cat([qw, kw, vw], dim=0)
            qb = state_dict.pop(prefix + "query.bias", None)
            kb = state_dict.pop(prefix + "key.bias", None)
            vb = state_dict.pop(prefix + "value.bias", None)
            if qb is not None and kb is not None and vb is not None:
                state_dict[prefix + "qkv.bias"] = torch.cat([qb, kb, vb], dim=0)

        def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            B, L, D = x.shape
            qkv = self.qkv(x)
            q, k, v = qkv.view(B, L, 3, self.n_heads, self.head_dim).unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            q, k = self.rotary_embeddings(q, k)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
            return out.transpose(1, 2).contiguous().view(B, L, D)

    class _EsmAttention(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20):
            super().__init__()
            self.self = _EsmSelfAttention(hidden, n_heads)
            self.output = nn.Module()
            self.output.dense = nn.Linear(hidden, hidden)
            self.LayerNorm = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            ln = F.layer_norm(x.float(), (x.shape[-1],), self.LayerNorm.weight, self.LayerNorm.bias, 1e-5).to(x.dtype)
            h = self.self(ln, attn_mask)
            return x + self.output.dense(h)

    class _EsmLayer(nn.Module):
        def __init__(self, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.attention = _EsmAttention(hidden, n_heads)
            self.intermediate = nn.Module()
            self.intermediate.dense = nn.Linear(hidden, inter)
            self.output = nn.Module()
            self.output.dense = nn.Linear(inter, hidden)
            self.LayerNorm = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            x = self.attention(x, attn_mask)
            ln = F.layer_norm(x.float(), (x.shape[-1],), self.LayerNorm.weight, self.LayerNorm.bias, 1e-5).to(x.dtype)
            h = F.gelu(self.intermediate.dense(ln))
            return x + self.output.dense(h)

    class _EsmEncoder(nn.Module):
        def __init__(self, n_layers: int = 12, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.layer = nn.ModuleList([_EsmLayer(hidden, n_heads, inter) for _ in range(n_layers)])
            self.emb_layer_norm_after = nn.LayerNorm(hidden, eps=1e-5)

        def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            for lyr in self.layer:
                x = lyr(x, attn_mask)
            return F.layer_norm(
                x.float(), (x.shape[-1],), self.emb_layer_norm_after.weight, self.emb_layer_norm_after.bias, 1e-5
            ).to(x.dtype)

    class _EsmBackbone(nn.Module):
        def __init__(self, vocab: int = 33, n_layers: int = 12, hidden: int = 480, n_heads: int = 20, inter: int = 1920):
            super().__init__()
            self.embeddings = nn.Module()
            self.embeddings.word_embeddings = nn.Embedding(vocab, hidden, padding_idx=1)
            self.encoder = _EsmEncoder(n_layers, hidden, n_heads, inter)

        def forward(self, input_ids: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
            x = self.embeddings.word_embeddings(input_ids) * 0.88
            if pad_mask is not None:
                x = x * pad_mask.unsqueeze(-1).to(x.dtype)
                attn_mask = pad_mask[:, None, None, :]
            else:
                attn_mask = None
            return self.encoder(x, attn_mask)

    class _CladonESM35NetImpl(nn.Module):
        """Pure-PyTorch zero-transformers CLADON-ESM35 structural-evolutionary encoder."""
        def __init__(self):
            super().__init__()
            self.backbone = _EsmBackbone(vocab=33, n_layers=12, hidden=480, n_heads=20, inter=1920)
            self.head_3di = nn.Sequential(nn.Linear(480, 256), nn.GELU(), nn.Linear(256, 20))
            self.head_pssm = nn.Sequential(nn.Linear(480, 256), nn.GELU(), nn.Linear(256, 20))

        def prepare_for_device(self, dev: torch.device) -> "_CladonESM35NetImpl":
            if dev.type == "cuda":
                self.to(dev, dtype=torch.float16)
                for mod in self.modules():
                    if isinstance(mod, nn.LayerNorm):
                        mod.float()
            else:
                self.to(dev, dtype=torch.float32)
            self.eval()
            return self

        def forward(self, input_ids: torch.Tensor, pad_mask: Optional[torch.Tensor] = None):
            h = self.backbone(input_ids, pad_mask)
            return h, self.head_3di(h), self.head_pssm(h)

    CladonESM35Net = _CladonESM35NetImpl


_ESM_CACHE = {}
_CPP_ESM_LOADED_PATH: Optional[str] = None
_CPP_ESM_LOCK = threading.Lock()
_CUDA_ESM_LOADED_KEY: Optional[Tuple[str, str]] = None
_CUDA_ESM_LOCK = threading.Lock()


WEIGHTS_NAME = "cladon_esm35.pt"
WEIGHTS_URL = f"https://github.com/openevidence/cladon/releases/download/weights-esm35-v1/{WEIGHTS_NAME}"
WEIGHTS_SHA256 = "9d4e711135bf53c15717cdff8f5b244ebef70898e1d5cf5d7673a4a9af0737f2"
_WEIGHTS_PROBLEM: Optional[str] = None
_WEIGHTS_LOCK = threading.Lock()


def weights_problem() -> Optional[str]:
    """Why the weights of the protein encoder could not be had, if so."""
    return _WEIGHTS_PROBLEM


def _weights_cache_dir() -> str:
    given = os.environ.get("CLADON_CACHE_DIR")
    if given:
        return os.path.expanduser(given)
    return os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "cladon")


def _sha256(path: str) -> str:
    import hashlib
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def _download_weights(url: str, target: str) -> None:
    """Fetch the weights to `target`. The file appears there only once it is complete and its SHA-256 is right."""
    import sys
    import tempfile
    import urllib.request
    folder = os.path.dirname(target)
    os.makedirs(folder, exist_ok=True)
    fd, part = tempfile.mkstemp(dir=folder, prefix=WEIGHTS_NAME + ".")
    try:
        print(f"cladon: downloading the protein encoder (64 MB, once) to {target}", file=sys.stderr, flush=True)
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=30) as src:
            while block := src.read(1 << 20):
                out.write(block)
        found = _sha256(part)
        if found != WEIGHTS_SHA256:
            raise ValueError(f"SHA-256 is {found}, expected {WEIGHTS_SHA256}")
        os.chmod(part, 0o644)
        os.replace(part, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(part)
        raise


def resolve_esm35_weights_path() -> Optional[str]:
    """Weights of the protein encoder: the file named by CLADON_WEIGHTS_PATH, one inside the package (source checkouts), or the cached
    download. The download happens at the first protein alignment, from GitHub (or CLADON_WEIGHTS_URL), into
    CLADON_CACHE_DIR (default ~/.cache/cladon). None if it cannot be had; weights_problem() then says why."""
    global _WEIGHTS_PROBLEM
    for variable in ("CLADON_WEIGHTS_PATH", "CLADON_ESM35_WEIGHTS"):
        given = os.environ.get(variable)
        if given:
            if not os.path.isfile(given):
                raise FileNotFoundError(f"{variable} names a file that does not exist: {given}")
            return given
    packaged = os.path.join(os.path.dirname(__file__), "data", WEIGHTS_NAME)
    if os.path.isfile(packaged):
        return packaged
    with _WEIGHTS_LOCK:
        if _WEIGHTS_PROBLEM is not None:                    # tried before in this process
            return None
        cached = os.path.join(_weights_cache_dir(), f"{WEIGHTS_SHA256[:16]}-{WEIGHTS_NAME}")
        if os.path.isfile(cached):
            if _sha256(cached) == WEIGHTS_SHA256:
                return cached
            with contextlib.suppress(OSError):
                os.unlink(cached)
        url = os.environ.get("CLADON_WEIGHTS_URL") or WEIGHTS_URL
        try:
            _download_weights(url, cached)
            return cached
        except (OSError, ValueError, http.client.HTTPException) as exc:
            _WEIGHTS_PROBLEM = (
                f"The protein encoder could not be downloaded from {url} ({exc}). Without a network, fetch that file elsewhere and set "
                "CLADON_WEIGHTS_PATH to it."
            )
            return None


def _load_pt_zip_tensors_no_torch(wpath: str) -> dict:
    """
    Read a standard PyTorch ZIP state_dict archive (`cladon_esm35.pt`) using only
    Python stdlib `zipfile` + restricted allowlist `pickle.Unpickler` + `numpy`.
    Refuses any non-tensor class (matching `weights_only=True` safety without PyTorch).
    Returns {key: np.ndarray} in each tensor's native dtype (float16 or float32).
    """
    import collections
    import io
    import pickle
    import zipfile

    class _StorageRef:
        __slots__ = ("stype", "key", "n_elems")
        def __init__(self, stype: str, key: str, n_elems: int):
            self.stype = stype
            self.key = key
            self.n_elems = int(n_elems)

    def _rebuild_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks, metadata=None):
        if isinstance(storage_offset, bool) or not isinstance(storage_offset, int):
            raise ValueError(f"Invalid tensor storage_offset: {storage_offset!r}")
        for x in size:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(f"Invalid tensor size entry: {x!r}")
        for x in stride:
            if isinstance(x, bool) or not isinstance(x, int):
                raise ValueError(f"Invalid tensor stride entry: {x!r}")
        return (storage, int(storage_offset), tuple(int(x) for x in size), tuple(int(x) for x in stride))

    class _RestrictedUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_v2
            if module == "torch" and name in ("HalfStorage", "FloatStorage", "BFloat16Storage"):
                return name
            if module == "collections" and name == "OrderedDict":
                return collections.OrderedDict
            raise pickle.UnpicklingError(f"Disallowed class in checkpoint: {module}.{name}")

        def persistent_load(self, pid):
            if not (isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage"):
                raise pickle.UnpicklingError("Invalid persistent storage id")
            return _StorageRef(pid[1], str(pid[2]), int(pid[4]))

    with zipfile.ZipFile(wpath, "r") as zf:
        names = zf.namelist()
        pkl_entries = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_entries:
            raise ValueError(f"No data.pkl found in {wpath}")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        _MAX_PKL_BYTES = 32 * 1024 * 1024
        _MAX_STORAGE_BYTES = 512 * 1024 * 1024
        _MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024
        if zf.getinfo(pkl_name).file_size > _MAX_PKL_BYTES:
            raise ValueError(f"Checkpoint metadata {pkl_name!r} exceeds 32 MiB limit")
        with zf.open(pkl_name) as fp:
            raw_pkl = fp.read(_MAX_PKL_BYTES + 1)
        if len(raw_pkl) > _MAX_PKL_BYTES:
            raise ValueError(f"Decompressed metadata {pkl_name!r} exceeds 32 MiB limit")
        bo_entry = f"{prefix}byteorder"
        if bo_entry in names:
            with zf.open(bo_entry) as fp:
                bo_val = fp.read(64).strip()
            if bo_val != b"little":
                raise ValueError(f"Unsupported checkpoint byteorder {bo_val!r}")
        meta = _RestrictedUnpickler(io.BytesIO(raw_pkl)).load()
        if isinstance(meta, dict) and "state_dict" in meta and isinstance(meta["state_dict"], dict):
            meta = meta["state_dict"]
        if not isinstance(meta, dict):
            raise ValueError("Unexpected state_dict root object")

        total_uncompressed = len(raw_pkl)
        storage_cache = {}
        out = {}
        for k, spec in meta.items():
            if not (isinstance(spec, tuple) and len(spec) == 4):
                raise ValueError(f"Invalid tensor spec for {k!r}")
            st_ref, off, shape, stride = spec
            if not isinstance(st_ref, _StorageRef):
                raise ValueError(f"Invalid storage ref for {k!r}")
            if not isinstance(st_ref.key, str) or not st_ref.key or "/" in st_ref.key or "\\" in st_ref.key or ".." in st_ref.key:
                raise ValueError(f"Unsafe storage key {st_ref.key!r}")
            if not isinstance(st_ref.n_elems, int) or isinstance(st_ref.n_elems, bool) or st_ref.n_elems < 0:
                raise ValueError(f"Invalid storage n_elems {st_ref.n_elems!r} for {k!r}")
            if not isinstance(off, int) or isinstance(off, bool) or off < 0:
                raise ValueError(f"Invalid negative/non-int offset {off!r} for {k!r}")
            if not isinstance(shape, (tuple, list)) or not isinstance(stride, (tuple, list)) or len(shape) != len(stride):
                raise ValueError(f"Invalid shape/stride for {k!r}")
            if not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in shape):
                raise ValueError(f"Invalid negative/non-int shape {shape!r} for {k!r}")
            if not all(isinstance(st, int) and not isinstance(st, bool) and st >= 0 for st in stride):
                raise ValueError(f"Invalid negative/non-int stride {stride!r} for {k!r}")
            if st_ref.key not in storage_cache:
                entry = f"{prefix}data/{st_ref.key}"
                info = zf.getinfo(entry)
                if info.file_size > _MAX_STORAGE_BYTES:
                    raise ValueError(f"Storage entry {entry!r} exceeds 512 MiB limit ({info.file_size} bytes)")
                rem_total = _MAX_TOTAL_BYTES - total_uncompressed
                read_cap = min(_MAX_STORAGE_BYTES, max(0, rem_total))
                with zf.open(entry) as fp:
                    raw = fp.read(read_cap + 1)
                if len(raw) > _MAX_STORAGE_BYTES:
                    raise ValueError(f"Decompressed storage {entry!r} exceeds 512 MiB limit")
                total_uncompressed += len(raw)
                if total_uncompressed > _MAX_TOTAL_BYTES:
                    raise ValueError(f"Checkpoint total uncompressed bytes exceed 2 GiB limit")
                if st_ref.stype == "HalfStorage":
                    arr1d = np.frombuffer(raw, dtype="<f2").copy()
                elif st_ref.stype == "FloatStorage":
                    arr1d = np.frombuffer(raw, dtype="<f4").copy()
                elif st_ref.stype == "BFloat16Storage":
                    u16 = np.frombuffer(raw, dtype="<u2")
                    u32 = (u16.astype(np.uint32) << 16)
                    arr1d = u32.view(np.float32).copy()
                else:
                    raise ValueError(f"Unsupported storage type {st_ref.stype}")
                storage_cache[st_ref.key] = arr1d
            base = storage_cache[st_ref.key]
            if base.size < st_ref.n_elems:
                raise ValueError(f"Storage {st_ref.key!r} truncated: {base.size} < {st_ref.n_elems}")
            numel = 1
            for s in shape:
                numel *= s
            if off > base.size or off + numel > base.size:
                raise ValueError(f"Tensor {k!r} range [{off}, {off + numel}) out of bounds for size {base.size}")
            if numel > 0 and shape:
                max_idx = off + sum((s - 1) * st for s, st in zip(shape, stride))
                if max_idx >= base.size:
                    raise ValueError(f"Strided tensor {k!r} max_idx {max_idx} >= storage size {base.size}")
            # Standard row-major contiguous check
            exp_stride = []
            acc_s = 1
            for s in reversed(shape):
                exp_stride.append(acc_s)
                acc_s *= max(1, s)
            exp_stride = tuple(reversed(exp_stride))
            if numel == 0:
                out[k] = np.empty(shape, dtype=base.dtype)
            elif shape and tuple(stride) != exp_stride:
                byte_strides = tuple(st * base.itemsize for st in stride)
                view = np.lib.stride_tricks.as_strided(base[off:], shape=shape, strides=byte_strides)
                out[k] = _ca(view)
            else:
                out[k] = _ca(base[off : off + numel].reshape(shape))
        return out


def resolve_esm35_cuda_fatbin_path() -> Optional[str]:
    if "CLADON_ESM35_CUDA_FATBIN" in os.environ:
        env_p = os.environ["CLADON_ESM35_CUDA_FATBIN"]
        return env_p if (env_p and os.path.isfile(env_p)) else None
    p = os.path.join(os.path.dirname(__file__), "data", "cladon_esm35_cuda.fatbin")
    return p if os.path.isfile(p) else None


def _extract_esm35_blobs_no_torch(wpath: str) -> Tuple[np.ndarray, np.ndarray]:
    """Unpack CladonESM35 FP32/FP16 weight blobs directly from PKZIP without importing PyTorch."""
    sd = _load_pt_zip_tensors_no_torch(wpath)

    def _f32(key: str, n_el: int) -> np.ndarray:
        a = _ca(sd[key], dtype=np.float32).ravel()
        if a.size != n_el:
            raise ValueError(f"Weight {key} size {a.size} != {n_el}")
        return a

    def _u16_f16(arr: np.ndarray, n_el: int) -> np.ndarray:
        a16 = _ca(arr, dtype=np.float16).view(np.uint16).ravel()
        if a16.size != n_el:
            raise ValueError(f"Weight size {a16.size} != {n_el}")
        return a16

    inv_freq_f32 = (1.0 / (10000.0 ** (np.arange(0, 24, 2, dtype=np.float32) / 24.0))).astype(np.float32)
    f32_parts = [
        _f32("backbone.embeddings.word_embeddings.weight", 33 * 480),
        inv_freq_f32,
    ]
    f16_parts = []
    for l in range(12):
        pfx = f"backbone.encoder.layer.{l}."
        apfx = pfx + "attention.self."
        if (apfx + "qkv.weight") in sd:
            qkv_w = sd[apfx + "qkv.weight"]
            qkv_b = sd[apfx + "qkv.bias"]
        else:
            qkv_w = np.concatenate([sd[apfx + "query.weight"], sd[apfx + "key.weight"], sd[apfx + "value.weight"]], axis=0)
            qkv_b = np.concatenate([sd[apfx + "query.bias"], sd[apfx + "key.bias"], sd[apfx + "value.bias"]], axis=0)
        f32_parts.extend([
            _f32(pfx + "attention.LayerNorm.weight", 480),
            _f32(pfx + "attention.LayerNorm.bias", 480),
            _ca(qkv_b, dtype=np.float32).ravel(),
            _f32(pfx + "attention.output.dense.bias", 480),
            _f32(pfx + "LayerNorm.weight", 480),
            _f32(pfx + "LayerNorm.bias", 480),
            _f32(pfx + "intermediate.dense.bias", 1920),
            _f32(pfx + "output.dense.bias", 480),
        ])
        f16_parts.extend([
            _u16_f16(qkv_w, 1440 * 480),
            _u16_f16(sd[pfx + "attention.output.dense.weight"], 480 * 480),
            _u16_f16(sd[pfx + "intermediate.dense.weight"], 1920 * 480),
            _u16_f16(sd[pfx + "output.dense.weight"], 480 * 1920),
        ])
    f32_parts.extend([
        _f32("backbone.encoder.emb_layer_norm_after.weight", 480),
        _f32("backbone.encoder.emb_layer_norm_after.bias", 480),
        _f32("head_3di.0.bias", 256),
        _f32("head_3di.2.weight", 20 * 256),
        _f32("head_3di.2.bias", 20),
        _f32("head_pssm.0.bias", 256),
        _f32("head_pssm.2.weight", 20 * 256),
        _f32("head_pssm.2.bias", 20),
    ])
    f16_parts.extend([
        _u16_f16(sd["head_3di.0.weight"], 256 * 480),
        _u16_f16(sd["head_pssm.0.weight"], 256 * 480),
    ])
    del sd
    gc.collect()
    return _ca(np.concatenate(f32_parts), dtype=np.float32), _ca(np.concatenate(f16_parts), dtype=np.uint16)


def _ensure_cuda_esm35(wpath: str, fb_path: str) -> bool:
    """Initialize Zero-PyTorch dlopen('libcuda.so.1') Tensor-Core GPU weights once per process (thread-safe)."""
    global _CUDA_ESM_LOADED_KEY
    key = (wpath, fb_path)
    if _CUDA_ESM_LOADED_KEY == key:
        return True
    with _CUDA_ESM_LOCK:
        if _CUDA_ESM_LOADED_KEY == key:
            return True
        import ctypes
        from .engine import _load_native
        lib = _load_native()
        fb_b = os.fsencode(fb_path)
        if int(lib.cladon_esm35_cuda_available(fb_b)) != 1:
            return False
        f32_blob, f16_blob = _extract_esm35_blobs_no_torch(wpath)
        rc = int(lib.cladon_esm35_cuda_init(
            fb_b,
            f32_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_int64(f32_blob.size),
            f16_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.c_int64(f16_blob.size),
        ))
        del f32_blob, f16_blob
        gc.collect()
        if rc != 0:
            return False
        _CUDA_ESM_LOADED_KEY = key
        return True


def encode_proteins_esm35_cuda(
    offsets: np.ndarray,
    aa_flat: np.ndarray,
    weights_path: Optional[str] = None,
    fatbin_path: Optional[str] = None,
    mmap_dir: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[str]]]:
    """Zero-PyTorch / Zero-Toolkit dlopen('libcuda.so.1') Tensor-Core GPU CladonESM35 encoder."""
    import ctypes
    from .engine import _load_native

    wpath = weights_path or resolve_esm35_weights_path()
    fb_path = fatbin_path or resolve_esm35_cuda_fatbin_path()
    if wpath is None or fb_path is None:
        return None
    if not _ensure_cuda_esm35(wpath, fb_path):
        return None
    lib = _load_native()

    N = len(offsets) - 1
    tot = int(offsets[-1])
    if N == 0 or tot == 0:
        return (
            np.empty((0, 20), dtype=np.float32),
            np.empty((0, 480), dtype=np.float32),
            np.empty((0, 20), dtype=np.float32),
            None,
        )

    offs_c = _ca(offsets, dtype=np.int64)
    aa_c   = _ca(aa_flat, dtype=np.uint8)
    use_mmap_fp16 = (tot > 500_000)
    mmap_path: Optional[str] = None
    q3_out = np.empty((tot, 20), dtype=np.float32)
    qp_out = np.empty((tot, 20), dtype=np.float32)

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    try:
        if use_mmap_fp16:
            import tempfile
            tdir = mmap_dir or tempfile.gettempdir()
            fd, mmap_path = tempfile.mkstemp(prefix="cladon_emb_", suffix=".f16", dir=tdir)
            os.close(fd)
            h_out = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(tot, 480))
            h_f32_ptr = c_f32_p()
            h_u16_view = h_out.view(np.uint16)
            assert h_u16_view.flags['C_CONTIGUOUS'] and h_u16_view.flags['ALIGNED']
            h_f16_ptr = h_u16_view.ctypes.data_as(c_u16_p)
        else:
            h_out = np.empty((tot, 480), dtype=np.float32)
            h_f32_ptr = h_out.ctypes.data_as(c_f32_p)
            h_f16_ptr = c_u16_p()

        rc = int(lib.cladon_esm35_cuda_encode_batch(
            int(N),
            offs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            aa_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q3_out.ctypes.data_as(c_f32_p),
            h_f32_ptr,
            h_f16_ptr,
            qp_out.ctypes.data_as(c_f32_p),
        ))
        if rc != 0:
            h_out = None
            if mmap_path and os.path.exists(mmap_path):
                try:
                    os.unlink(mmap_path)
                except OSError:
                    pass
            return None
        if use_mmap_fp16:
            h_out.flush()
        return q3_out, h_out, qp_out, mmap_path
    except BaseException:
        h_out = None
        if mmap_path and os.path.exists(mmap_path):
            try:
                os.unlink(mmap_path)
            except OSError:
                pass
        raise


def _ensure_cpp_esm35(wpath: str) -> bool:
    """Initialize native C++20 Multi-ISA CladonESM35 weights once per process (zero PyTorch required)."""
    global _CPP_ESM_LOADED_PATH
    if _CPP_ESM_LOADED_PATH == wpath:
        return True
    with _CPP_ESM_LOCK:
        if _CPP_ESM_LOADED_PATH == wpath:
            return True
        return _ensure_cpp_esm35_locked(wpath)


def _ensure_cpp_esm35_locked(wpath: str) -> bool:
    global _CPP_ESM_LOADED_PATH
    import ctypes
    from .engine import _load_native

    lib = _load_native()
    sd = _load_pt_zip_tensors_no_torch(wpath)

    def _f32(key: str, n_el: int) -> np.ndarray:
        a = _ca(sd[key], dtype=np.float32).ravel()
        if a.size != n_el:
            raise ValueError(f"Weight {key} size {a.size} != {n_el}")
        return a

    def _u16_f16(arr: np.ndarray, n_el: int) -> np.ndarray:
        a16 = _ca(arr, dtype=np.float16).view(np.uint16).ravel()
        if a16.size != n_el:
            raise ValueError(f"Matrix size {a16.size} != {n_el}")
        return a16

    # Match CladonESM35Net._RotaryEmbedding exact float32 inv_freq (1 / 10000^(2k/24))
    inv_freq_f32 = (1.0 / (10000.0 ** (np.arange(0, 24, 2, dtype=np.float32) / 24.0))).astype(np.float32)

    f32_parts = [
        _f32("backbone.embeddings.word_embeddings.weight", 33 * 480),
        inv_freq_f32,
    ]
    f16_parts = []

    for l in range(12):
        pfx = f"backbone.encoder.layer.{l}."
        apfx = pfx + "attention.self."
        if (apfx + "qkv.weight") in sd:
            qkv_w = sd[apfx + "qkv.weight"]
            qkv_b = sd[apfx + "qkv.bias"]
        else:
            qkv_w = np.concatenate([sd[apfx + "query.weight"], sd[apfx + "key.weight"], sd[apfx + "value.weight"]], axis=0)
            qkv_b = np.concatenate([sd[apfx + "query.bias"], sd[apfx + "key.bias"], sd[apfx + "value.bias"]], axis=0)

        f32_parts.extend([
            _f32(pfx + "attention.LayerNorm.weight", 480),
            _f32(pfx + "attention.LayerNorm.bias", 480),
            _ca(qkv_b, dtype=np.float32).ravel(),
            _f32(pfx + "attention.output.dense.bias", 480),
            _f32(pfx + "LayerNorm.weight", 480),
            _f32(pfx + "LayerNorm.bias", 480),
            _f32(pfx + "intermediate.dense.bias", 1920),
            _f32(pfx + "output.dense.bias", 480),
        ])
        f16_parts.extend([
            _u16_f16(qkv_w, 1440 * 480),
            _u16_f16(sd[pfx + "attention.output.dense.weight"], 480 * 480),
            _u16_f16(sd[pfx + "intermediate.dense.weight"], 1920 * 480),
            _u16_f16(sd[pfx + "output.dense.weight"], 480 * 1920),
        ])

    f32_parts.extend([
        _f32("backbone.encoder.emb_layer_norm_after.weight", 480),
        _f32("backbone.encoder.emb_layer_norm_after.bias", 480),
        _f32("head_3di.0.bias", 256),
        _f32("head_3di.2.weight", 20 * 256),
        _f32("head_3di.2.bias", 20),
        _f32("head_pssm.0.bias", 256),
        _f32("head_pssm.2.weight", 20 * 256),
        _f32("head_pssm.2.bias", 20),
    ])
    f16_parts.extend([
        _u16_f16(sd["head_3di.0.weight"], 256 * 480),
        _u16_f16(sd["head_pssm.0.weight"], 256 * 480),
    ])

    del sd
    f32_blob = _ca(np.concatenate(f32_parts), dtype=np.float32)
    f16_blob = _ca(np.concatenate(f16_parts), dtype=np.uint16)
    del f32_parts, f16_parts

    rc = int(lib.cladon_esm35_init(
        f32_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int64(f32_blob.size),
        f16_blob.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
        ctypes.c_int64(f16_blob.size),
    ))
    del f32_blob, f16_blob
    gc.collect()
    if rc != 0:
        raise RuntimeError(f"cladon_esm35_init failed with code {rc}")
    _CPP_ESM_LOADED_PATH = wpath
    return True


def encode_proteins_esm35_cpp(
    offsets: np.ndarray,
    aa_flat: np.ndarray,
    weights_path: Optional[str] = None,
    mmap_dir: Optional[str] = None,
    precision_mode: int = 1,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[str]]]:
    """
    Zero-PyTorch Native C++20 Multi-ISA CladonESM35 CPU protein encoder.
    - precision_mode=0: auto (AVX-512 BF16 on Sapphire Rapids / Genoa, else AVX-512/AVX2 FP16->FP32 FMA)
    - precision_mode=1: strict FP16->FP32 FMA across all ISAs
    """
    import ctypes
    from .engine import _load_native

    wpath = weights_path or resolve_esm35_weights_path()
    if wpath is None:
        return None
    _ensure_cpp_esm35(wpath)
    lib = _load_native()

    N = len(offsets) - 1
    tot = int(offsets[-1])
    if N == 0 or tot == 0:
        return (
            np.empty((0, 20), dtype=np.float32),
            np.empty((0, 480), dtype=np.float32),
            np.empty((0, 20), dtype=np.float32),
            None,
        )

    offs_c = _ca(offsets, dtype=np.int64)
    aa_c   = _ca(aa_flat, dtype=np.uint8)
    use_mmap_fp16 = (tot > 500_000)
    mmap_path: Optional[str] = None
    q3_out = np.empty((tot, 20), dtype=np.float32)
    qp_out = np.empty((tot, 20), dtype=np.float32)

    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)
    try:
        if use_mmap_fp16:
            import tempfile
            tdir = mmap_dir or tempfile.gettempdir()
            fd, mmap_path = tempfile.mkstemp(prefix="cladon_emb_", suffix=".f16", dir=tdir)
            os.close(fd)
            h_out = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(tot, 480))
            h_f32_ptr = c_f32_p()
            h_u16_view = h_out.view(np.uint16)
            assert h_u16_view.flags['C_CONTIGUOUS'] and h_u16_view.flags['ALIGNED']
            h_f16_ptr = h_u16_view.ctypes.data_as(c_u16_p)
        else:
            h_out = np.empty((tot, 480), dtype=np.float32)
            h_f32_ptr = h_out.ctypes.data_as(c_f32_p)
            h_f16_ptr = c_u16_p()

        rc = int(lib.cladon_esm35_encode_batch(
            int(N),
            offs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            aa_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            q3_out.ctypes.data_as(c_f32_p),
            h_f32_ptr,
            h_f16_ptr,
            qp_out.ctypes.data_as(c_f32_p),
            int(precision_mode),
        ))
        if rc != 0:
            raise RuntimeError(f"cladon_esm35_encode_batch failed with code {rc}")
        if use_mmap_fp16:
            h_out.flush()
        return q3_out, h_out, qp_out, mmap_path
    except BaseException:
        h_out = None
        if mmap_path and os.path.exists(mmap_path):
            try:
                os.unlink(mmap_path)
            except OSError:
                pass
        raise


def _has_local_gpu_node() -> bool:
    """Fast filesystem probe so pure-CPU Linux hosts skip `import torch` (~2s + ~600 MB RSS) on device='auto'."""
    if os.name != "posix":
        return True
    if os.path.exists("/dev/nvidiactl") or os.path.exists("/dev/nvidia0") or os.path.exists("/dev/kfd"):
        return True
    return False


def encode_proteins_esm35_torch(
    offsets: np.ndarray,
    aa_flat: np.ndarray,
    device: str = "cuda",
    weights_path: Optional[str] = None,
    mmap_dir: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[str]]]:
    """PyTorch execution path (used for FP16 Tensor-Core CUDA GPUs and reference testing)."""
    if not _ensure_torch():
        return None
    wpath = weights_path or resolve_esm35_weights_path()
    if wpath is None:
        return None

    if device == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        dev = torch.device(device)

    key = (wpath, str(dev))
    if key not in _ESM_CACHE:
        net = CladonESM35Net()
        sd = torch.load(wpath, map_location="cpu", weights_only=True)
        net.load_state_dict(sd, strict=False)
        del sd
        gc.collect()
        net.prepare_for_device(dev)
        _ESM_CACHE[key] = net
    net = _ESM_CACHE[key]

    N = len(offsets) - 1
    tot = int(offsets[-1])
    if N == 0 or tot == 0:
        return (
            np.empty((0, 20), dtype=np.float32),
            np.empty((0, 480), dtype=np.float32),
            np.empty((0, 20), dtype=np.float32),
            None,
        )

    use_mmap_fp16 = (tot > 500_000)
    mmap_path: Optional[str] = None
    q3_out = np.empty((tot, 20), dtype=np.float32)
    qp_out = np.empty((tot, 20), dtype=np.float32)
    h_out = None
    try:
        if use_mmap_fp16:
            import tempfile
            tdir = mmap_dir or tempfile.gettempdir()
            fd, mmap_path = tempfile.mkstemp(prefix="cladon_emb_", suffix=".f16", dir=tdir)
            os.close(fd)
            h_out = np.memmap(mmap_path, dtype=np.float16, mode="w+", shape=(tot, 480))
        else:
            h_out = np.empty((tot, 480), dtype=np.float32)
        return _run_esm35_torch_body(net, dev, offsets, aa_flat, q3_out, h_out, qp_out, use_mmap_fp16, mmap_path)
    except BaseException:
        h_out = None
        if mmap_path and os.path.exists(mmap_path):
            try:
                os.unlink(mmap_path)
            except OSError:
                pass
        raise


def _run_esm35_torch_body(net, dev, offsets, aa_flat, q3_out, h_out, qp_out, use_mmap_fp16, mmap_path):
    N = len(offsets) - 1

    lens = offsets[1:] - offsets[:-1]
    order = sorted(
        range(N),
        key=lambda u: (int(lens[u]), aa_flat[int(offsets[u]) : int(offsets[u + 1])].tobytes()),
    )
    max_batch_tokens = 32768 if dev.type == "cuda" else 6000
    chunk_window = 1022

    batches = []
    cur = []
    cur_max = 0
    long_ids = []
    for u in order:
        L = int(lens[u])
        if L <= 0:
            continue
        if L > chunk_window:
            long_ids.append(u)
            continue
        nm = max(cur_max, L + 2)
        if cur and ((len(cur) + 1) * nm > max_batch_tokens or (len(cur) * cur_max >= 4096 and nm > int(cur_max * 1.25))):
            batches.append(cur)
            cur = [u]
            cur_max = L + 2
        else:
            cur.append(u)
            cur_max = nm
    if cur:
        batches.append(cur)

    mapped_all = AA_TO_ESM_NP[np.minimum(aa_flat, 20)]

    with torch.inference_mode():
        gpu_q3_chunks = []
        gpu_qp_chunks = []
        gpu_h_chunks = []
        chunk_seqs = []
        chunk_res = 0
        FLUSH_RES = 32_768

        def _flush_chunks():
            nonlocal chunk_res
            if not chunk_seqs:
                return
            q3_cat = torch.cat(gpu_q3_chunks, dim=0).cpu().numpy()
            qp_cat = torch.cat(gpu_qp_chunks, dim=0).cpu().numpy()
            h_cat = torch.cat(gpu_h_chunks, dim=0).cpu().numpy()
            pos_c = 0
            for u in chunk_seqs:
                st, en = int(offsets[u]), int(offsets[u + 1])
                L = en - st
                q3_out[st:en] = q3_cat[pos_c : pos_c + L]
                qp_out[st:en] = qp_cat[pos_c : pos_c + L]
                h_out[st:en] = h_cat[pos_c : pos_c + L]
                pos_c += L
            gpu_q3_chunks.clear()
            gpu_qp_chunks.clear()
            gpu_h_chunks.clear()
            chunk_seqs.clear()
            chunk_res = 0

        for b_ids in batches:
            B = len(b_ids)
            Lmin = int(lens[b_ids[0]])
            Lmax = int(lens[b_ids[-1]])
            has_pad = (Lmin != Lmax)
            ids = np.full((B, Lmax + 2), 1, dtype=np.int64)
            pmask = np.zeros((B, Lmax + 2), dtype=bool) if has_pad else None
            imask = np.zeros((B, Lmax + 2), dtype=bool)
            b_res = 0
            for bi, u in enumerate(b_ids):
                st, en = int(offsets[u]), int(offsets[u + 1])
                L = en - st
                ids[bi, 0] = 0
                ids[bi, 1 : 1 + L] = mapped_all[st:en]
                ids[bi, 1 + L] = 2
                if pmask is not None:
                    pmask[bi, : L + 2] = True
                imask[bi, 1 : 1 + L] = True
                b_res += L

            ids_t = torch.from_numpy(ids).to(dev, non_blocking=True)
            pm_t = torch.from_numpy(pmask).to(dev, non_blocking=True) if pmask is not None else None
            im_t = torch.from_numpy(imask).to(dev, non_blocking=True)

            h, l3, lp = net(ids_t, pm_t)
            l3_v = l3[im_t].float()
            lp_v = lp[im_t].float()
            h_v = h[im_t].half() if use_mmap_fp16 else h[im_t].float()

            gpu_q3_chunks.append(F.softmax(l3_v, dim=-1))
            gpu_qp_chunks.append(F.softmax(lp_v, dim=-1))
            gpu_h_chunks.append(h_v)
            chunk_seqs.extend(b_ids)
            chunk_res += b_res
            if dev.type != "cuda" or chunk_res >= FLUSH_RES:
                _flush_chunks()

        _flush_chunks()

        stride = 768
        for u in long_ids:
            st, en = int(offsets[u]), int(offsets[u + 1])
            L = en - st
            q3_acc = np.zeros((L, 20), dtype=np.float32)
            h_acc = np.zeros((L, 480), dtype=np.float32)
            qp_acc = np.zeros((L, 20), dtype=np.float32)
            w_acc = np.zeros((L, 1), dtype=np.float32)
            pos = 0
            while pos < L:
                end = min(L, pos + chunk_window)
                wl = end - pos
                ids = np.empty((1, wl + 2), dtype=np.int64)
                ids[0, 0] = 0
                ids[0, 1 : 1 + wl] = mapped_all[st + pos : st + end]
                ids[0, 1 + wl] = 2
                h, l3, lp = net(torch.from_numpy(ids).to(dev), None)
                idx_w = np.arange(wl, dtype=np.float32)
                dist_l = idx_w / max(1.0, float(wl - 1)) if pos > 0 else np.ones(wl, dtype=np.float32)
                dist_r = (wl - 1 - idx_w) / max(1.0, float(wl - 1)) if end < L else np.ones(wl, dtype=np.float32)
                wt = np.minimum(1.0, np.maximum(0.1, 2.0 * np.minimum(dist_l, dist_r)))[:, None]
                q3_acc[pos:end] += wt * F.softmax(l3[0, 1 : 1 + wl].float(), dim=-1).cpu().numpy()
                h_acc[pos:end] += wt * h[0, 1 : 1 + wl].float().cpu().numpy()
                qp_acc[pos:end] += wt * F.softmax(lp[0, 1 : 1 + wl].float(), dim=-1).cpu().numpy()
                w_acc[pos:end] += wt
                if end == L:
                    break
                pos += stride
            inv_w = 1.0 / np.maximum(w_acc, 1e-6)
            q3_out[st:en] = q3_acc * inv_w
            h_res = h_acc * inv_w
            h_out[st:en] = h_res.astype(np.float16) if use_mmap_fp16 else h_res
            qp_out[st:en] = qp_acc * inv_w

    if use_mmap_fp16:
        h_out.flush()
    return q3_out, h_out, qp_out, mmap_path


def encode_proteins_esm35(
    offsets: np.ndarray,
    aa_flat: np.ndarray,
    device: str = "auto",
    weights_path: Optional[str] = None,
    mmap_dir: Optional[str] = None,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[str]]]:
    """
    Encode protein sequences with standalone CladonESM35:
    - On CUDA GPUs (`device="cuda"` or `device="auto"` when CUDA is present), runs FP16 Tensor-Core PyTorch.
    - On CPU (`device="cpu"`, `device="auto"` without CUDA, or whenever PyTorch is not installed), runs the
      Zero-PyTorch Native C++20 Multi-ISA engine (`cladon_esm35_cpu.hpp`: AVX-512 BF16 / AVX-512 FP16-FMA /
      AVX2+F16C+FMA / Scalar) directly from `cladon_esm35.pt` without importing PyTorch.
    """
    wpath = weights_path or resolve_esm35_weights_path()
    if wpath is None:
        return None

    if device == "cpu":
        return encode_proteins_esm35_cpp(offsets, aa_flat, weights_path=wpath, mmap_dir=mmap_dir, precision_mode=1)

    if device == "auto":
        if _has_local_gpu_node():
            res_cu = encode_proteins_esm35_cuda(offsets, aa_flat, weights_path=wpath, mmap_dir=mmap_dir)
            if res_cu is not None:
                return res_cu
            if _ensure_torch() and torch.cuda.is_available():
                return encode_proteins_esm35_torch(offsets, aa_flat, device="cuda", weights_path=wpath, mmap_dir=mmap_dir)
        return encode_proteins_esm35_cpp(offsets, aa_flat, weights_path=wpath, mmap_dir=mmap_dir, precision_mode=1)

    if device in ("cuda", "cuda:0") or device.startswith("cuda:"):
        if device in ("cuda", "cuda:0"):
            res_cu = encode_proteins_esm35_cuda(offsets, aa_flat, weights_path=wpath, mmap_dir=mmap_dir)
            if res_cu is not None:
                return res_cu
        if _ensure_torch() and torch.cuda.is_available():
            try:
                return encode_proteins_esm35_torch(offsets, aa_flat, device=device, weights_path=wpath, mmap_dir=mmap_dir)
            except RuntimeError:
                pass
        reason = "CUDA driver or runtime unavailable"
        try:
            import ctypes
            from .engine import _load_native
            lib = _load_native()
            if hasattr(lib, "cladon_cuda_driver_diag"):
                st_c, sm_maj, sm_min = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0)
                lib.cladon_cuda_driver_diag(ctypes.byref(st_c), ctypes.byref(sm_maj), ctypes.byref(sm_min))
                code = int(st_c.value)
                if code == 0:
                    reason = "libcuda.so.1 driver not found"
                elif code == 2:
                    reason = "no NVIDIA CUDA GPU detected"
                elif code == 4:
                    reason = (
                        f"GPU compute capability sm_{sm_maj.value}{sm_min.value} is older than required NVIDIA Ampere sm_80 "
                        f"(e.g., T4/V100) — falling back to zero-PyTorch CPU or install cladon[plm]"
                    )
                elif code == 3:
                    reason = "CUDA driver initialization or context/OOM error"
                elif code == 1:
                    reason = "CUDA kernel load or GPU memory allocation (OOM) failed"
        except Exception:
            pass
        warnings.warn(
            f"CUDA CladonESM35 unavailable for device={device!r} ({reason}); falling back to native CPU C++20 CladonESM35.",
            UserWarning,
            stacklevel=2,
        )
        return encode_proteins_esm35_cpp(offsets, aa_flat, weights_path=wpath, mmap_dir=mmap_dir, precision_mode=1)

    if _ensure_torch():
        return encode_proteins_esm35_torch(offsets, aa_flat, device=device, weights_path=wpath, mmap_dir=mmap_dir)
    return None
