"""Portable C++20/OpenMP native library builder for CLADON (zero nvcc required)."""
from __future__ import annotations
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path


def _macos_omp_flags() -> list[str]:
    for prefix in (os.environ.get("LIBOMP_PREFIX", ""), "/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
        if not prefix:
            continue
        inc = Path(prefix) / "include"
        lib = Path(prefix) / "lib"
        if (inc / "omp.h").exists() and lib.exists():
            return ["-Xpreprocessor", "-fopenmp", f"-I{inc}", f"-L{lib}", "-lomp"]
    brew = shutil.which("brew")
    if brew:
        r = subprocess.run([brew, "--prefix", "libomp"], capture_output=True, text=True)
        if r.returncode == 0 and r.stdout.strip():
            prefix = Path(r.stdout.strip())
            if (prefix / "include" / "omp.h").exists():
                return ["-Xpreprocessor", "-fopenmp", f"-I{prefix / 'include'}", f"-L{prefix / 'lib'}", "-lomp"]
    return []


def _find_cxx() -> str:
    cxx = os.environ.get("CXX")
    if not cxx:
        for cand in ["x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"]:
            p = shutil.which(cand)
            if p:
                cxx = p
                break
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install g++/clang++).")
    return cxx


def _cache_dir() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    return base / "cladon"


def _writable_output_dir(native_root: Path) -> Path:
    """Use package _native/ when writable; fall back cleanly to $XDG_CACHE_HOME/cladon/ on 0555 HPC installs."""
    if os.access(native_root, os.W_OK):
        return native_root
    cd = _cache_dir()
    cd.mkdir(parents=True, exist_ok=True)
    return cd


def _native_source_digest(pkg_root: Path) -> str:
    root = pkg_root / "_native"
    digest = hashlib.sha256()
    for src in sorted(root.iterdir()):
        if src.suffix in (".hpp", ".cpp", ".cu"):
            digest.update(src.name.encode())
            digest.update(hashlib.sha256(src.read_bytes()).digest())
    fb = pkg_root / "data" / "cladon_phylo_cuda.fatbin"
    if fb.is_file():
        digest.update(b"cladon_phylo_cuda.fatbin")
        digest.update(hashlib.sha256(fb.read_bytes()).digest())
    return digest.hexdigest()[:16]


def tree_library() -> Path:
    """Locate or place the GPU tree companion library (pkg _native/ if present or writable, else $XDG_CACHE_HOME/cladon/)."""
    pkg_root = Path(__file__).resolve().parent
    root = pkg_root / "_native"
    name = f"libcladon_tree_{_native_source_digest(pkg_root)}.so"
    pkg_so = root / name
    if pkg_so.is_file():
        return pkg_so
    cache_so = _cache_dir() / name
    if cache_so.is_file():
        return cache_so
    return _writable_output_dir(root) / name


def cached_native_library() -> Path | None:
    """Return cached user-compiled libcladon_native if present under $XDG_CACHE_HOME/cladon/."""
    pkg_root = Path(__file__).resolve().parent
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    p = _cache_dir() / f"libcladon_native_{_native_source_digest(pkg_root)}{ext}"
    return p if p.is_file() else None


def build_cuda_tree(portable: bool = False, verbose: bool = True) -> str:
    """Build the CUDA ML tree companion library.

    When precompiled multi-arch `data/cladon_phylo_cuda.fatbin` is present, compiles with
    plain C++20 (`cladon_phylo_cuda_driver.cpp` + `dlopen("libcuda.so.1")`, zero nvcc required!).
    Falls back to local `nvcc` compilation only when the precompiled fatbin is absent.
    """
    if platform.system() != "Linux":
        raise RuntimeError("The CUDA tree library requires Linux.")
    pkg_root = Path(__file__).resolve().parent
    src_root = pkg_root / "_native"
    out = _writable_output_dir(src_root) / f"libcladon_tree_{_native_source_digest(pkg_root)}.so"
    out.parent.mkdir(parents=True, exist_ok=True)
    fb = pkg_root / "data" / "cladon_phylo_cuda.fatbin"
    cxx = _find_cxx()

    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        lib = Path(tmp) / out.name
        if fb.is_file():
            flags = [
                "-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", "-Wl,-Bsymbolic", "-Wl,-s", "-fopenmp",
                "-DCLADON_CUDA", f"-I{src_root}",
            ]
            if platform.machine().lower() in ("x86_64", "amd64"):
                flags.append("-march=x86-64" if portable else "-march=native")
            cmd = [
                cxx, *flags,
                str(src_root / "cladon_native.cpp"),
                str(src_root / "cladon_phylo_cuda_driver.cpp"),
                "-ldl", "-o", str(lib),
            ]
            if verbose:
                print("Building zero-toolkit CUDA driver tree library:", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                raise RuntimeError(f"CUDA driver tree build failed:\n{r.stderr}")
        else:
            nvcc = shutil.which("nvcc")
            if not nvcc:
                raise RuntimeError("The source distribution leaves out the compiled GPU code: install the Linux wheel, or the CUDA toolkit (nvcc) to build it here.")
            host = Path(tmp) / "tree.o"
            commands = [
                [cxx, "-O3", "-std=c++20", "-fPIC", "-fopenmp", "-ffp-contract=off",
                 "-DCLADON_CUDA", "-c", str(src_root / "cladon_native.cpp"), "-o", str(host)],
                [nvcc, "-ccbin", cxx, "-O3", "-std=c++20", "-arch=native", "--shared", "--cudart=static",
                 "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
                 "-Xcompiler=-fPIC,-fopenmp,-ffp-contract=off", "-Xlinker=-Bsymbolic",
                 str(src_root / "cladon_cuda.cu"), str(host), "-ldl", "-o", str(lib)],
            ]
            for cmd in commands:
                if verbose:
                    print("Building CUDA tree library:", " ".join(cmd))
                subprocess.run(cmd, check=True)
        if lib.exists():
            lib.replace(out)
        for old_so in out.parent.glob("libcladon_tree_*.so"):
            if old_so != out:
                try:
                    old_so.unlink()
                except OSError:
                    pass
    return str(out)


def build_native(portable: bool = False, verbose: bool = True) -> str:
    pkg_root = Path(__file__).resolve().parent
    native_root = pkg_root / "_native"
    native_dir = str(native_root)
    src = str(native_root / "cladon_native.cpp")
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    out_dir = _writable_output_dir(native_root)
    if out_dir == native_root:
        out = str(native_root / f"libcladon_native{ext}")
    else:
        out = str(out_dir / f"libcladon_native_{_native_source_digest(pkg_root)}{ext}")
    if not os.access(out_dir, os.W_OK):
        raise RuntimeError(f"Cannot write to {out_dir}; set XDG_CACHE_HOME to a writable folder.")
    cxx = _find_cxx()

    flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", f"-I{native_dir}"]
    if not portable and platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    if platform.system() == "Darwin":
        omp = _macos_omp_flags()
        attempts = [[*flags, *omp, src]] if omp else []
        attempts.append([*flags, src])
    else:
        attempts = [[*flags, "-Wl,-s", "-fopenmp", src, "-ldl"]]
    # A library that is in use, or a build that is interrupted, never meets a half-written file.
    with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
        lib = Path(tmp) / Path(out).name
        for args in attempts:
            cmd = [cxx, *args, "-o", str(lib)]
            if verbose:
                print("Building CLADON native C++20 library:", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                break
        else:
            raise RuntimeError(f"Native C++20 build failed:\n{r.stderr}")
        os.replace(lib, out)
    if verbose:
        print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")
    return out


if __name__ == "__main__":
    build_native()
    _fb = os.path.join(os.path.dirname(__file__), "data", "cladon_phylo_cuda.fatbin")
    if platform.system() == "Linux" and os.path.isfile(_fb):
        build_cuda_tree()
