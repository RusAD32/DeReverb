#!/usr/bin/env bash
# Build with the separately installed Linux -> Windows MSVC-ABI toolchain.
set -euo pipefail
project_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
gpu_options=()
runtime_dir="$project_dir/Dependencies/onnxruntime-win-x64-1.31.0"
build_name=windows-cross-x64
if [[ "${DEREVERB_WINDOWS_GPU:-0}" == 1 ]]; then
    runtime_dir="${DEREVERB_WINDOWS_CUDA_ROOT:-$project_dir/Dependencies/onnxruntime-win-x64-gpu_cuda12-1.31.0}"
    build_name=windows-nvidia-cross-x64
    # The four MCRNet checkpoints use CUDA EP directly. Derived TensorRT
    # models were built from different checkpoints and are incompatible.
    gpu_options=(-DDEREVERB_TENSORRT=OFF -DDEREVERB_CUDA_FOLDED_MODELS=OFF -DDEREVERB_GPU_MODEL_FOLDING=OFF)
    if [[ ! -f "$runtime_dir/include/onnxruntime_cxx_api.h" || ! -f "$runtime_dir/lib/onnxruntime_providers_cuda.dll" ]]; then
        echo "Fetch the NVIDIA SDK first: python3 scripts/fetch_cuda_runtime.py --platform windows --cuda 12" >&2
        exit 1
    fi
fi
cross_build_dir="${DEREVERB_WINDOWS_BUILD_DIR:-$project_dir/build/$build_name}"
cross_tools_dir="${WINDOWS_CROSS_ROOT:-$HOME/.local/share/windows-cross}"
cmake -S "$project_dir" -B "$cross_build_dir" -G Ninja \
  -DCMAKE_TOOLCHAIN_FILE="$cross_tools_dir/cmake/windows-x64-clang.cmake" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_MSVC_RUNTIME_LIBRARY=MultiThreadedDLL \
  -DJUCE_PATH="$project_dir/Dependencies/JUCE-8.0.12" \
  -DONNXRUNTIME_ROOT="$runtime_dir" \
  -DOPENVINO_ROOT="$project_dir/Dependencies/openvino-2026.4.1-windows/openvino" \
  "${gpu_options[@]}"
cmake --build "$cross_build_dir" --target DeReverb_VST3 DeReverb_Standalone DeReverbVST3FactoryTests --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-4}"
