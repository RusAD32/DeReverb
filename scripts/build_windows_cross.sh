#!/usr/bin/env bash
# Build with the separately installed Linux -> Windows MSVC-ABI toolchain.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cross_build_dir="${DEREVERB_WINDOWS_BUILD_DIR:-$project_dir/build/windows-cross-x64}"
cross_tools_dir="${WINDOWS_CROSS_ROOT:-$HOME/.local/share/windows-cross}"
cmake -S "$project_dir" -B "$cross_build_dir" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$cross_tools_dir/cmake/windows-x64-clang.cmake" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
  -DJUCE_PATH="$project_dir/Dependencies/JUCE-8.0.12" \
  -DONNXRUNTIME_ROOT="$project_dir/Dependencies/onnxruntime-win-x64-1.31.0" \
  -DOPENVINO_ROOT="$project_dir/Dependencies/openvino-2026.4.1-windows/openvino"
cmake --build "$cross_build_dir" --target DeReverb_VST3 DeReverb_Standalone DeReverbVST3FactoryTests --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
