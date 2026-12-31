"""
Invariants for Zero-PyTorch / Zero-Toolkit dlopen('libcuda.so.1') Multi-Arch CUDA Engine:
1. Executes full 12-layer Tensor-Core CladonESM35 on GPU AND TreeEngine<S> ML phylogeny on GPU
   inside a fresh process where `sys.modules['torch'] = None` (zero PyTorch imported) and `nvcc` is absent.
2. Exact 0.0 GPU Batch-Composition Invariance & 0.0 GPU Row-Permutation Invariance across heterogeneous
   lengths, >1,022-aa multi-window trapezoidal cross-fade proteins, and float16 output buffers.
3. Cross-device numerical parity (`min_cos >= 0.99999`) between GPU Tensor-Core FP16->FP32 and CPU Multi-ISA FP16->FP32,
   plus numerical parity against PyTorch `CladonESM35Net` whenever PyTorch is installed.
4. Graceful fallback to Zero-PyTorch Native C++20 CPU engine when CUDA fatbin or driver is unavailable.
"""
from __future__ import annotations
import os
import subprocess
import sys
import tempfile
import numpy as np
import pytest

import cladon
from cladon import encoder as enc
from cladon.engine import _load_native
from cladon.io import encode_flat_uint8


def _gpu_esm_ready() -> bool:
    wpath = enc.resolve_esm35_weights_path()
    fb = enc.resolve_esm35_cuda_fatbin_path()
    if wpath is None or fb is None:
        return False
    lib = _load_native()
    return int(lib.cladon_esm35_cuda_available(fb.encode("utf-8"))) == 1


def test_zero_pytorch_gpu_msa_and_phylo_in_fresh_process():
    """Cladon(device='cuda') must run both GPU CladonESM35 and GPU TreeEngine<S> with torch blocked."""
    if not _gpu_esm_ready():
        pytest.skip("sm_80+ GPU or precompiled fatbin unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import sys
sys.path.insert(0, {src_root!r})
sys.modules['torch'] = None
import numpy as np, cladon
from cladon.engine import _load_native

cl = cladon.Cladon(device='cuda')
base = (
    'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG'
    'KKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTP'
)
r = cl.align([
    ('a', base),
    ('b', base[:40] + 'E' + base[41:90] + 'Q' + base[91:]),
    ('c', base[:20] + 'GGG' + base[20:]),
], alphabet='protein', run_null_calibration=True)
assert r.stats['encoder'] == 'cladon_esm35', r.stats
assert r.homologous is True
vram = int(_load_native().cladon_esm35_cuda_vram_bytes())
assert 50_000_000 < vram < 250_000_000, f'Unexpected VRAM bytes: {{vram}}'

# Verify zero-nvcc dlopen('libcuda.so.1') TreeEngine<S> GPU execution & exact CPU log-likelihood parity!
rng = np.random.default_rng(19)
aa = np.array(list('ACDEFGHIKLMNPQRSTVWY'))
bp = rng.integers(0, 20, 600)
recs = []
for i in range(32):
    sq = bp.copy()
    m = rng.random(600) < (0.05 + 0.01 * (i % 10))
    sq[m] = rng.integers(0, 20, int(m.sum()))
    recs.append((f't{{i:02d}}', ''.join(aa[sq])))

tr_gpu = cl.infer_tree(recs, alphabet='protein')
tr_cpu = cladon.Cladon(device='cpu').infer_tree(recs, alphabet='protein')
assert tr_gpu.stats.get('tree_device') == 'cuda', tr_gpu.stats
assert abs(tr_gpu.loglik - tr_cpu.loglik) <= 1e-4, (tr_gpu.loglik, tr_cpu.loglik)
print('ZERO_TORCH_CUDA_ALL_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and "ZERO_TORCH_CUDA_ALL_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_gpu_batch_composition_permutation_long_window_and_cpu_parity():
    """GPU Tensor-Core CladonESM35 must have 0.0 batch-composition/shuffle drift and >=0.99999 cosine vs CPU."""
    if not _gpu_esm_ready():
        pytest.skip("sm_80+ GPU or precompiled fatbin unavailable")

    rng = np.random.default_rng(123)
    aa = np.array(list("ACDEFGHIKLMNPQRSTVWYX"))
    seqs = [
        "".join(aa[rng.integers(0, 20, 41)]),
        "".join(aa[rng.integers(0, 21, 96)]),
        "".join(aa[rng.integers(0, 20, 96)]),
        "".join(aa[rng.integers(0, 20, 310)]),
        "".join(aa[rng.integers(0, 20, 1340)]),  # > 1022 multi-window trapezoidal blend!
    ]
    off, flat = encode_flat_uint8(seqs, "protein")
    q3_cu, h_cu, qp_cu, _ = enc.encode_proteins_esm35_cuda(off, flat)
    q3_cp, h_cp, qp_cp, _ = enc.encode_proteins_esm35_cpp(off, flat, precision_mode=1)

    cos = np.sum(h_cu * h_cp, axis=1) / np.maximum(np.linalg.norm(h_cu, axis=1) * np.linalg.norm(h_cp, axis=1), 1e-12)
    assert float(np.min(cos)) >= 0.99999, f"min_cos={float(np.min(cos))}"
    assert float(np.max(np.abs(q3_cu - q3_cp))) < 2.5e-3
    assert float(np.max(np.abs(qp_cu - qp_cp))) < 2.5e-3

    # Exact 0.0 GPU batch-composition invariance on every sequence (including L=1340 multi-window!)
    for u, sq in enumerate(seqs):
        off1, flat1 = encode_flat_uint8([sq], "protein")
        q3_1, h_1, qp_1, _ = enc.encode_proteins_esm35_cuda(off1, flat1)
        s0, s1 = int(off[u]), int(off[u + 1])
        assert np.array_equal(h_1, h_cu[s0:s1])
        assert np.array_equal(q3_1, q3_cu[s0:s1])
        assert np.array_equal(qp_1, qp_cu[s0:s1])

    # Exact 0.0 GPU row-permutation invariance
    perm = [3, 0, 4, 1, 2]
    off_p, flat_p = encode_flat_uint8([seqs[i] for i in perm], "protein")
    q3_p, h_p, qp_p, _ = enc.encode_proteins_esm35_cuda(off_p, flat_p)
    for ni, oi in enumerate(perm):
        a0, a1 = int(off_p[ni]), int(off_p[ni + 1])
        b0, b1 = int(off[oi]), int(off[oi + 1])
        assert np.array_equal(h_p[a0:a1], h_cu[b0:b1])
        assert np.array_equal(q3_p[a0:a1], q3_cu[b0:b1])
        assert np.array_equal(qp_p[a0:a1], qp_cu[b0:b1])


def test_graceful_cpu_fallback_when_fatbin_missing(monkeypatch):
    """When CUDA fatbin path is missing and PyTorch is absent, device='cuda' falls back cleanly to C++20 CPU."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import os, sys
os.environ['CLADON_ESM35_CUDA_FATBIN'] = '/nonexistent/missing.fatbin'
sys.path.insert(0, {src_root!r})
sys.modules['torch'] = None
import cladon
cl = cladon.Cladon(device='cuda')
r = cl.align([('a', 'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG'),
              ('b', 'MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASE')],
             alphabet='protein', run_null_calibration=False)
assert r.stats['encoder'] == 'cladon_esm35'
from cladon.engine import _load_native
assert int(_load_native().cladon_esm35_cuda_vram_bytes()) == 0
print('FALLBACK_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "FALLBACK_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_explicit_cuda_emits_warning_on_cpu_fallback_for_align_and_tree():
    """Explicit device='cuda' emits UserWarning and succeeds on CPU when CUDA fatbin / GPU is unavailable."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import os, sys, warnings
os.environ['CLADON_ESM35_CUDA_FATBIN'] = '/nonexistent/missing.fatbin'
sys.path.insert(0, {src_root!r})
sys.modules['torch'] = None
import cladon
from cladon.encoder import resolve_esm35_cuda_fatbin_path
assert resolve_esm35_cuda_fatbin_path() is None
recs = [
    ('a', 'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG'),
    ('b', 'MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASE'),
    ('c', 'MVLSGEDKSNIKAAWGKIGGHGAEYGAEALERMFASFPTTKTYFPHFDVSHGSAQVKGHG'),
    ('d', 'MVLSADDKTNIKNCWGKIGGHGGEYGEEALQRMFAAFPTTKTYFSHIDVSPGSAQVKAHG'),
]
with warnings.catch_warnings(record=True) as ws_a:
    warnings.simplefilter('always')
    msa = cladon.Cladon(device='cuda').align(recs, alphabet='protein', run_null_calibration=False)
assert any(issubclass(w.category, UserWarning) and 'CUDA' in str(w.message) for w in ws_a), [str(w.message) for w in ws_a]
assert msa.stats['encoder'] == 'cladon_esm35'

# Force tree backend fallback (either unbuilt tree lib or rc==2 from unavailable GPU driver)
import cladon.engine as eng
orig_load = eng._load_cuda_tree
eng._load_cuda_tree = lambda: None
try:
    with warnings.catch_warnings(record=True) as ws_t:
        warnings.simplefilter('always')
        tr = cladon.Cladon(device='cuda').infer_tree(msa)
    assert any(issubclass(w.category, UserWarning) and 'cuda' in str(w.message).lower() for w in ws_t), [str(w.message) for w in ws_t]
    assert tr.newick.endswith(';')
finally:
    eng._load_cuda_tree = orig_load
print('WARN_BOTH_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "WARN_BOTH_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_explicit_cuda_falls_back_cleanly_with_cpu_only_torch():
    """When CPU-only torch is installed (cuda.is_available()==False) and fatbin is missing, device='cuda' falls back to C++20 CPU with UserWarning."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt unavailable")
    src_root = os.path.abspath(os.path.join(os.path.dirname(cladon.__file__), ".."))
    code = f"""
import os, sys, types, warnings
os.environ['CLADON_ESM35_CUDA_FATBIN'] = '/nonexistent/missing.fatbin'
sys.path.insert(0, {src_root!r})
fake_torch = types.ModuleType('torch')
fake_cuda = types.SimpleNamespace(is_available=lambda: False)
fake_torch.cuda = fake_cuda
sys.modules['torch'] = fake_torch
import cladon
with warnings.catch_warnings(record=True) as ws:
    warnings.simplefilter('always')
    msa = cladon.Cladon(device='cuda').align(
        [('a', 'MVLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHG'),
         ('b', 'MVLSEGEWQLVLHVWAKVEADVAGHGQDILIRLFKSHPETLEKFDRFKHLKTEAEMKASE')],
        alphabet='protein', run_null_calibration=False,
    )
assert any(issubclass(w.category, UserWarning) and 'CUDA' in str(w.message) for w in ws)
assert msa.stats['encoder'] == 'cladon_esm35'
print('CPU_TORCH_FALLBACK_OK')
"""
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0 and "CPU_TORCH_FALLBACK_OK" in p.stdout, f"{p.stdout}\n{p.stderr}"


def test_cuda_encode_batch_ffi_bounds_and_zero_length():
    """cladon_esm35_cuda_encode_batch rejects non-monotone/negative offsets with -3 and returns 0 on zero total length."""
    import ctypes
    from cladon.engine import _load_native
    lib = _load_native()
    c_i64_p = ctypes.POINTER(ctypes.c_int64)
    c_u8_p = ctypes.POINTER(ctypes.c_uint8)
    c_f32_p = ctypes.POINTER(ctypes.c_float)
    c_u16_p = ctypes.POINTER(ctypes.c_uint16)

    z_off = np.array([0, 0, 0], dtype=np.int64)
    rc_z = int(lib.cladon_esm35_cuda_encode_batch(
        2, z_off.ctypes.data_as(c_i64_p), c_u8_p(), c_f32_p(), c_f32_p(), c_u16_p(), c_f32_p()
    ))
    assert rc_z == 0

    bad_off = np.array([0, 5, 3], dtype=np.int64)
    rc_b = int(lib.cladon_esm35_cuda_encode_batch(
        2, bad_off.ctypes.data_as(c_i64_p), c_u8_p(), c_f32_p(), c_f32_p(), c_u16_p(), c_f32_p()
    ))
    assert rc_b == -3

    neg_off = np.array([-1, 4], dtype=np.int64)
    rc_n = int(lib.cladon_esm35_cuda_encode_batch(
        1, neg_off.ctypes.data_as(c_i64_p), c_u8_p(), c_f32_p(), c_f32_p(), c_u16_p(), c_f32_p()
    ))
    assert rc_n == -3


def test_extract_esm35_blobs_no_torch_matches_real_weights():
    """_extract_esm35_blobs_no_torch unpacks real bundled cladon_esm35.pt with exact sizes & finite values."""
    wpath = enc.resolve_esm35_weights_path()
    if wpath is None:
        pytest.skip("cladon_esm35.pt unavailable")
    f32_blob, f16_blob = enc._extract_esm35_blobs_no_torch(wpath)
    assert f32_blob.dtype == np.float32 and f32_blob.size == 102484
    assert f16_blob.dtype == np.uint16 and f16_blob.size == 33423360
    assert np.isfinite(f32_blob).all()
    assert np.isfinite(f16_blob.view(np.float16)).all()
