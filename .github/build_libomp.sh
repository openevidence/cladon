#!/usr/bin/env bash
# OpenMP runtime for macOS wheels. Homebrew's is built for the system it runs on; this one runs on the oldest macOS that the wheels support.
set -euo pipefail
version=19.1.7
work=$(mktemp -d)
cd "$work"
for part in openmp cmake; do
  curl -fsSL "https://github.com/llvm/llvm-project/releases/download/llvmorg-$version/$part-$version.src.tar.xz" | tar xJ
done
mv "cmake-$version.src" cmake
cmake -S "openmp-$version.src" -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$LIBOMP_PREFIX" \
  -DCMAKE_OSX_DEPLOYMENT_TARGET="$MACOSX_DEPLOYMENT_TARGET" -DCMAKE_MACOSX_RPATH=OFF \
  -DCMAKE_INSTALL_NAME_DIR="$LIBOMP_PREFIX/lib" -DOPENMP_STANDALONE_BUILD=ON \
  -DLIBOMP_INSTALL_ALIASES=OFF -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DOPENMP_ENABLE_OMPT_TOOLS=OFF
cmake --build build --parallel --target install
lib="$LIBOMP_PREFIX/lib/libomp.dylib"
if [[ "$(otool -D "$lib" | tail -n 1)" != "$lib" ]]; then
  install_name_tool -id "$lib" "$lib"
  codesign --force --sign - "$lib"
fi
otool -D "$lib"
