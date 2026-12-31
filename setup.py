"""Build script bundling precompiled multi-core C++20 libcladon_native into platform wheels."""
from __future__ import annotations
import hashlib
import os
import platform
import shutil
import subprocess
from pathlib import Path
from setuptools import Distribution, setup
from setuptools.command.build_py import build_py as _build_py

try:
    from setuptools.command.bdist_wheel import bdist_wheel as _bdist_wheel
except ImportError:
    from wheel.bdist_wheel import bdist_wheel as _bdist_wheel


class BinaryDistribution(Distribution):
    """Ensure wheels carrying the compiled native C++20 library carry a platform tag (never py3-none-any)."""
    def has_ext_modules(self) -> bool:
        return True


class Py3NonePlatformWheel(_bdist_wheel):
    """libcladon_native is a pure C-ABI ctypes library (no Python C-API symbols): tag as py3-none-<plat>."""
    def get_tag(self) -> tuple[str, str, str]:
        _, _, plat = super().get_tag()
        return ("py3", "none", plat)


def _find_cxx() -> str:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for cand in ("x86_64-conda-linux-gnu-g++", "g++", "clang++", "c++"):
        path = shutil.which(cand)
        if path:
            return path
    raise RuntimeError("No C++20 compiler found (tried $CXX, g++, clang++, c++).")


def _macos_omp_flags() -> list[str]:
    """Locate Homebrew libomp headers/library on macOS for multi-core OpenMP wheels."""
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


def _compile_native(native_dir: Path, out_lib: Path) -> None:
    out_lib.parent.mkdir(parents=True, exist_ok=True)
    cxx = _find_cxx()
    src = native_dir / "cladon_native.cpp"
    base_flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", f"-I{native_dir}"]
    is_x86 = platform.machine().lower() in ("x86_64", "amd64")
    if is_x86:
        base_flags.append("-march=native" if os.environ.get("CLADON_NATIVE", "0") == "1" else "-march=x86-64")

    system = platform.system()
    if system == "Darwin":
        omp_flags = _macos_omp_flags()
        if omp_flags:
            cmd_omp = [cxx, *base_flags, *omp_flags, str(src), "-o", str(out_lib)]
            p = subprocess.run(cmd_omp, capture_output=True, text=True)
            if p.returncode == 0:
                return
        cmd_plain = [cxx, *base_flags, str(src), "-o", str(out_lib)]
        p2 = subprocess.run(cmd_plain, capture_output=True, text=True)
        if p2.returncode != 0:
            raise RuntimeError(f"Failed to compile libcladon_native:\n{p2.stderr}")
    else:
        cmd_omp = [cxx, *base_flags, "-Wl,-s", "-fopenmp", str(src), "-ldl", "-o", str(out_lib)]
        p = subprocess.run(cmd_omp, capture_output=True, text=True)
        if p.returncode != 0:
            cmd_plain = [cxx, *base_flags, str(src), "-ldl", "-o", str(out_lib)]
            p2 = subprocess.run(cmd_plain, capture_output=True, text=True)
            if p2.returncode != 0:
                raise RuntimeError(f"Failed to compile libcladon_native:\n{p.stderr}\n{p2.stderr}")


def _tree_library_name(pkg_dir: Path) -> str:
    """Isolated digest matching cladon.build_native.tree_library() without mutating sys.path."""
    native_dir = pkg_dir / "_native"
    digest = hashlib.sha256()
    for src in sorted(native_dir.iterdir()):
        if src.suffix in (".hpp", ".cpp", ".cu"):
            digest.update(src.name.encode())
            digest.update(hashlib.sha256(src.read_bytes()).digest())
    fb = pkg_dir / "data" / "cladon_phylo_cuda.fatbin"
    if fb.is_file():
        digest.update(b"cladon_phylo_cuda.fatbin")
        digest.update(hashlib.sha256(fb.read_bytes()).digest())
    return f"libcladon_tree_{digest.hexdigest()[:16]}.so"


class BuildPyWithNative(_build_py):
    def run(self) -> None:
        super().run()
        # The protein encoder is fetched on first use, and compiled GPU code runs on Linux only.
        data = Path(self.build_lib) / "cladon" / "data"
        for left_out in ("*.pt",) if platform.system() == "Linux" else ("*.pt", "*.fatbin"):
            for f in data.glob(left_out):
                f.unlink()
        ext = ".dylib" if platform.system() == "Darwin" else ".so"
        pkg_dir = Path(__file__).resolve().parent / "src" / "cladon"
        native_dir = pkg_dir / "_native"
        build_out = Path(self.build_lib) / "cladon" / "_native" / f"libcladon_native{ext}"
        _compile_native(native_dir, build_out)
        if getattr(self, "editable_mode", False):
            shutil.copy2(build_out, native_dir / f"libcladon_native{ext}")
        # Bundle zero-toolkit CUDA Driver API tree companion into Linux wheels when precompiled fatbin is present
        fb_phylo = pkg_dir / "data" / "cladon_phylo_cuda.fatbin"
        if platform.system() == "Linux" and fb_phylo.is_file():
            tree_name = _tree_library_name(pkg_dir)
            build_native_dir = Path(self.build_lib) / "cladon" / "_native"
            for stale_so in build_native_dir.glob("libcladon_tree_*.so"):
                if stale_so.name != tree_name:
                    try:
                        stale_so.unlink()
                    except OSError:
                        pass
            tree_out = build_native_dir / tree_name
            cxx = _find_cxx()
            t_flags = ["-O3", "-std=c++20", "-ffp-contract=off", "-shared", "-fPIC", "-Wl,-Bsymbolic", "-Wl,-s", "-DCLADON_CUDA", f"-I{native_dir}"]
            if platform.machine().lower() in ("x86_64", "amd64"):
                t_flags.append("-march=native" if os.environ.get("CLADON_NATIVE", "0") == "1" else "-march=x86-64")
            srcs = [str(native_dir / "cladon_native.cpp"), str(native_dir / "cladon_phylo_cuda_driver.cpp")]
            p_t = subprocess.run([cxx, *t_flags, "-fopenmp", *srcs, "-ldl", "-o", str(tree_out)], capture_output=True, text=True)
            if p_t.returncode != 0:
                p_t2 = subprocess.run([cxx, *t_flags, *srcs, "-ldl", "-o", str(tree_out)], capture_output=True, text=True)
                if p_t2.returncode != 0:
                    raise RuntimeError(f"Failed to compile CUDA driver tree companion:\n{p_t.stderr}\n{p_t2.stderr}")
            if getattr(self, "editable_mode", False):
                shutil.copy2(tree_out, native_dir / tree_name)


setup(
    distclass=BinaryDistribution,
    cmdclass={"build_py": BuildPyWithNative, "bdist_wheel": Py3NonePlatformWheel},
)
