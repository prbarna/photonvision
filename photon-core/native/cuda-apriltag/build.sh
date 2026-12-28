#!/usr/bin/env bash
# Builds lib971apriltag.so. Usage: build.sh <build directory> [extra CMake arguments]
set -euo pipefail

source_dir=$(cd "$(dirname "$0")" && pwd)
build_dir=${1:?Usage: build.sh <build directory> [extra CMake arguments]}
shift

# JetPack installs CUDA here, but doesn't add it to PATH.
if ! command -v nvcc > /dev/null && [[ -x /usr/local/cuda/bin/nvcc ]]; then
  export PATH=$PATH:/usr/local/cuda/bin
fi

cmake -S "$source_dir" -B "$build_dir" "$@"
# Each nvcc process can use over 1 GB, and an Orin Nano has 8 GB in total.
cmake --build "$build_dir" --parallel "${CUDA_APRILTAG_JOBS:-4}"
