"""Portable C++20/OpenMP native library builder for CLADON."""
from __future__ import annotations
import os
import platform
import shutil
import subprocess
from pathlib import Path


def _macos_omp_flags() -> list[str]:
    for prefix in ("/opt/homebrew/opt/libomp", "/usr/local/opt/libomp"):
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


def tree_library() -> Path:
    """Keep a locally compiled GPU library from outliving its source version."""
    import hashlib

    root = Path(__file__).resolve().parent / "_native"
    digest = hashlib.sha256()
    for src in sorted(root.iterdir()):
        if src.suffix in (".hpp", ".cpp", ".cu"):
            digest.update(src.name.encode())
            digest.update(hashlib.sha256(src.read_bytes()).digest())
    return root / f"libcladon_tree_{digest.hexdigest()}.so"


def build_cuda_tree(verbose: bool = True) -> str:
    """Build the optional companion for the local GPUs, not the CPU library."""
    import tempfile

    if platform.system() != "Linux":
        raise RuntimeError("The CUDA tree library requires Linux.")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError("Install the CUDA toolkit to build the CUDA tree library.")
    out = tree_library()
    cxx = os.environ.get("CXX", "g++")
    # Keep identical arithmetic to the portable CPU library, including the
    # ordered sums of branch statistics and bootstrap scores. No fast math.
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        host = Path(tmp) / "tree.o"
        lib = Path(tmp) / out.name
        commands = [
            [cxx, "-O3", "-std=c++20", "-fPIC", "-fopenmp", "-ffp-contract=off",
             "-DCLADON_CUDA", "-c", str(out.parent / "cladon_native.cpp"), "-o", str(host)],
            [nvcc, "-ccbin", cxx, "-O3", "-std=c++20", "-arch=native", "--shared", "--cudart=static",
             "--fmad=false", "--ftz=false", "--prec-div=true", "--prec-sqrt=true",
             "-Xcompiler=-fPIC,-fopenmp,-ffp-contract=off", "-Xlinker=-Bsymbolic",
             str(out.parent / "cladon_cuda.cu"), str(host), "-o", str(lib)],
        ]
        for cmd in commands:
            if verbose:
                print("Building CUDA tree library:", " ".join(cmd))
            subprocess.run(cmd, check=True)
        lib.replace(out)
        for old_so in out.parent.glob("libcladon_tree_*.so"):
            if old_so != out:
                try:
                    old_so.unlink()
                except OSError:
                    pass
    return str(out)


def build_native(portable: bool = False, verbose: bool = True) -> str:
    native_dir = os.path.join(os.path.dirname(__file__), "_native")
    src = os.path.join(native_dir, "cladon_native.cpp")
    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    out = os.path.join(native_dir, f"libcladon_native{ext}")

    cxx = os.environ.get("CXX")
    if not cxx:
        for cand in ["x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"]:
            p = shutil.which(cand)
            if p:
                cxx = p
                break
    if not cxx:
        raise RuntimeError("No C++20 compiler found (set CXX or install g++/clang++).")

    # Keep tree products and ordered reductions identical to the portable build.
    flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", f"-I{native_dir}"]
    if not portable and platform.machine().lower() in ("x86_64", "amd64"):
        flags.append("-march=native")
    if platform.system() == "Darwin":
        omp = _macos_omp_flags()
        if omp:
            cmd = [cxx, *flags, *omp, src, "-o", out]
            if verbose:
                print("Building CLADON native C++20/OpenMP library:", " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                if verbose:
                    print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")
                return out
        cmd = [cxx, *flags, src, "-o", out]
    else:
        cmd = [cxx, *flags, "-fopenmp", src, "-o", out]
    if verbose:
        print("Building CLADON native C++20 library:", " ".join(cmd))
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"Native C++20 build failed:\n{r.stderr}")
    if verbose:
        print(f"Built {out} ({os.path.getsize(out) / 1024:.1f} KiB)")
    return out


if __name__ == "__main__":
    build_native()
