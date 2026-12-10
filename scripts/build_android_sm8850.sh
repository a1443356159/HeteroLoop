#!/usr/bin/env bash
# Run from a local bash with cmake/ninja/python available. Builds only; no device I/O.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
: "${ANDROID_NDK_ROOT:?Set NDK r27c root}"
: "${HEXAGON_SDK_ROOT:?Set Hexagon SDK 6.7.0.0 root}"
: "${HEXAGON_TOOLS_ROOT:?Set installed Hexagon tools root}"
: "${LLAMA_CPP_DIR:?Set independently patched llama.cpp root under HeteroLoop/third_party}"
: "${OPENCL_INCLUDE_DIR:?Set target OpenCL headers root}"
: "${OPENCL_LIBRARY:?Set Android arm64 libOpenCL.so path}"
cmake -S "$repo" -B "$repo/build/android-sm8850" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$repo/cmake/android_sm8850.cmake" \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=OFF -DHETEROLOOP_LLAMA=ON \
  -DLLAMA_CPP_DIR="$LLAMA_CPP_DIR" \
  -DOpenCL_INCLUDE_DIR="$OPENCL_INCLUDE_DIR" -DOpenCL_LIBRARY="$OPENCL_LIBRARY" "$@"
cmake --build "$repo/build/android-sm8850" --parallel "${BUILD_JOBS:-6}" \
  --target heteroloop heteroloop_replay heteroloop_android_cli htp-v81
printf '%s\n' 'Cross-build completed. Device execution and Batches A-D remain pending authorization.'
