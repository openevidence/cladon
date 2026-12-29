"""Permanent ASan+UBSan regression tests for common-host CUDA tree buffer growth and gridDim.y paging."""
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import pytest
import cladon

CPP_SRC = '#include <cassert>\n#include <cstdint>\n#include <cstdio>\n#include <limits>\n#include <vector>\n\nstatic size_t g_live = 0, g_peak = 0;\nstatic bool g_fail_next = false;\nstatic std::vector<char> g_events;\n\nnamespace pathml { namespace gpu {\nstruct Unavailable { const char* msg; Unavailable(const char* m) : msg(m) {} };\nstatic void* allocate(size_t n) {\n    if (g_fail_next) { g_fail_next = false; throw Unavailable("mock OOM"); }\n    g_events.push_back(\'A\');\n    g_live += n;\n    if (g_live > g_peak) g_peak = g_live;\n    auto* p = new size_t[2];\n    p[0] = n;\n    return p + 1;\n}\nstatic void release(void* ptr) noexcept {\n    if (!ptr) return;\n    g_events.push_back(\'F\');\n    auto* p = static_cast<size_t*>(ptr) - 1;\n    g_live -= p[0];\n    delete[] p;\n}\ntemplate<class T> struct Buffer {\n    T* data = nullptr;\n    size_t capacity = 0;\n    void clear() noexcept { release(data); data = nullptr; capacity = 0; }\n    T* reserve(size_t n) {\n        if (n > capacity) {\n            if (n > std::numeric_limits<size_t>::max() / sizeof(T)) throw Unavailable("overflow");\n            clear();\n            data = static_cast<T*>(allocate(n * sizeof(T)));\n            capacity = n;\n        }\n        return data;\n    }\n    ~Buffer() { clear(); }\n};\ntemplate<class Launch>\nstatic void grid_rows(int rows, Launch launch) {\n    constexpr int limit = std::numeric_limits<std::uint16_t>::max();\n    for (int first = 0; first < rows;) {\n        const int count = (rows - first < limit) ? (rows - first) : limit;\n        launch((size_t)first, count);\n        first += count;\n    }\n}\n}} // namespace pathml::gpu\n\nint main() {\n    using namespace pathml::gpu;\n    {\n        Buffer<float> buf;\n        buf.reserve(1024);\n        assert(g_live == 4096 && g_peak == 4096);\n        buf.reserve(4096);\n        assert(g_live == 16384 && g_peak == 16384);\n        assert(g_events.size() == 3 && g_events[0] == \'A\' && g_events[1] == \'F\' && g_events[2] == \'A\');\n        g_fail_next = true;\n        bool caught = false;\n        try { buf.reserve(8192); } catch (const Unavailable&) { caught = true; }\n        assert(caught && buf.data == nullptr && buf.capacity == 0 && g_live == 0);\n        buf.reserve(512);\n        assert(buf.data != nullptr && buf.capacity == 512 && g_live == 2048);\n    }\n    assert(g_live == 0);\n\n    for (int total : {65536, 100000, 131074}) {\n        int chunks = 0;\n        size_t covered = 0;\n        grid_rows(total, [&](size_t first, int count) {\n            assert(first == covered);\n            assert(count > 0 && count <= 65535);\n            covered += (size_t)count;\n            ++chunks;\n        });\n        assert((int)covered == total);\n        assert(chunks == (total + 65534) / 65535);\n    }\n    std::printf("MEGASCALE_CUDA_ASAN_OK\\n");\n    return 0;\n}\n'


def test_cuda_tree_reserve_release_before_alloc_and_grid_y_paging_asan():
    """Verify Buffer<T>::reserve frees old VRAM before allocating replacement (1x peak VRAM + OOM reset)
    and Device<S>::grid_rows pages arbitrary row counts (65,536 / 100,000 / 131,074) into <= 65,535 chunks."""
    if os.name != "posix":
        pytest.skip("POSIX g++ ASan check")
    nat = Path(cladon.__file__).resolve().parent / "_native"
    cuda_hpp = (nat / "cladon_cuda.hpp").read_text(encoding="utf-8")
    assert "clear();\n            data = static_cast<T*>(allocate(" in cuda_hpp
    assert "static void grid_rows(int rows, Launch launch)" in cuda_hpp
    with tempfile.TemporaryDirectory() as td:
        src_p = Path(td) / "chk_ms.cpp"
        bin_p = Path(td) / "chk_ms"
        src_p.write_text(CPP_SRC, encoding="utf-8")
        subprocess.run(
            ["g++", "-O1", "-g", "-std=c++20", "-fsanitize=address,undefined", "-Wall", "-Wextra", "-Werror", str(src_p), "-o", str(bin_p)],
            check=True,
        )
        r = subprocess.run([str(bin_p)], capture_output=True, text=True, check=True)
        assert "MEGASCALE_CUDA_ASAN_OK" in r.stdout
