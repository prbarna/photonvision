/*
 * Copyright (C) Photon Vision.
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "napa_cuda.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "dense_threshold.h"

namespace {

// Starting the GPU takes longer than NAPA needs for an image smaller than this.
constexpr int kMinPixels = 250'000;

constexpr int kRangeBlock = 8;
constexpr int kWordBlockWidth = 16;
constexpr int kWordBlockHeight = 4;

__global__ void FindRanges(dense::Level level, dense::Range* ranges) {
  const int tx = blockIdx.x * blockDim.x + threadIdx.x;
  const int ty = blockIdx.y * blockDim.y + threadIdx.y;
  if (tx >= level.tile_cols || ty >= level.tile_rows) return;
  ranges[static_cast<size_t>(ty) * level.tile_cols + tx] = dense::TileRange(level, tx, ty);
}

__global__ void ThresholdWords(dense::Level level, const dense::Range* ranges, int words,
                               uint32_t* bits, uint8_t* tile_rows) {
  const int word = blockIdx.x * blockDim.x + threadIdx.x;
  const int ty = blockIdx.y * blockDim.y + threadIdx.y;
  if (word >= words || ty >= level.tile_rows) return;
  // Several threads may set the same row, all to 1.
  if (dense::ThresholdWord(level, ranges, word, ty, bits, words)) tile_rows[ty] = 1;
}

void Check(cudaError_t error, const char* what) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
  }
}

int Blocks(int size, int block) { return (size + block - 1) / block; }

// Memory that the CPU and the GPU both use. On a Jetson they share the same RAM, so nothing is copied.
template <typename T>
class SharedArray {
 public:
  SharedArray() = default;
  SharedArray(const SharedArray&) = delete;
  SharedArray& operator=(const SharedArray&) = delete;
  ~SharedArray() { cudaFreeHost(data_); }

  void Reserve(size_t size) {
    if (size <= size_) return;
    cudaFreeHost(data_);
    data_ = nullptr;
    size_ = 0;
    void* data;
    Check(cudaHostAlloc(&data, size * sizeof(T), cudaHostAllocMapped), "cudaHostAlloc");
    data_ = static_cast<T*>(data);
    size_ = size;
  }
  T* host() const { return data_; }
  T* device() const {
    void* device;
    Check(cudaHostGetDevicePointer(&device, data_, 0), "cudaHostGetDevicePointer");
    return static_cast<T*>(device);
  }

 private:
  T* data_ = nullptr;
  size_t size_ = 0;
};

// What one call at a time needs.
class Worker {
 public:
  Worker() { Check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreate"); }
  Worker(const Worker&) = delete;
  Worker& operator=(const Worker&) = delete;
  ~Worker() {
    cudaStreamSynchronize(stream_);
    cudaFree(ranges_);
    cudaStreamDestroy(stream_);
  }

  void Run(const napa_dense_level& in) {
    const int tile_cols = Blocks(in.width, dense::kTile);
    const int tile_rows = Blocks(in.height, dense::kTile);
    const int long_words = Blocks(in.width, 64);
    const int words = 2 * long_words;
    const size_t floor_count = static_cast<size_t>(in.floor_cols) * in.floor_rows;
    const size_t tiles = static_cast<size_t>(tile_cols) * tile_rows;

    pixels_.Reserve(static_cast<size_t>(in.width) * in.height);
    floors_.Reserve(floor_count);
    bits_.Reserve(static_cast<size_t>(words) * in.height);
    tile_rows_.Reserve(tile_rows);
    if (tiles > range_count_) {
      Check(cudaFree(ranges_), "cudaFree");
      ranges_ = nullptr;
      range_count_ = 0;
      Check(cudaMalloc(&ranges_, tiles * sizeof(dense::Range)), "cudaMalloc");
      range_count_ = tiles;
    }

    if (in.pitch == static_cast<size_t>(in.width)) {
      std::memcpy(pixels_.host(), in.pixels, in.pitch * in.height);
    } else {
      for (int y = 0; y < in.height; ++y) {
        std::memcpy(pixels_.host() + static_cast<size_t>(y) * in.width, in.pixels + y * in.pitch,
                    in.width);
      }
    }
    std::memcpy(floors_.host(), in.floors, floor_count);
    std::memset(tile_rows_.host(), 0, tile_rows);

    const dense::Level level{.pixels = pixels_.device(),
                             .pitch = static_cast<size_t>(in.width),
                             .width = in.width,
                             .height = in.height,
                             .tile_cols = tile_cols,
                             .tile_rows = tile_rows,
                             .floors = floors_.device(),
                             .floor_cols = in.floor_cols,
                             .floor_rows = in.floor_rows,
                             .contrast_min = in.contrast_min};
    FindRanges<<<dim3(Blocks(tile_cols, kRangeBlock), Blocks(tile_rows, kRangeBlock)),
                 dim3(kRangeBlock, kRangeBlock), 0, stream_>>>(level, ranges_);
    Check(cudaGetLastError(), "FindRanges");
    ThresholdWords<<<dim3(Blocks(words, kWordBlockWidth), Blocks(tile_rows, kWordBlockHeight)),
                     dim3(kWordBlockWidth, kWordBlockHeight), 0, stream_>>>(
        level, ranges_, words, bits_.device(), tile_rows_.device());
    Check(cudaGetLastError(), "ThresholdWords");
    Check(cudaStreamSynchronize(stream_), "cudaStreamSynchronize");

    std::memcpy(in.tile_rows, tile_rows_.host(), tile_rows);
    for (int y = 0; y < in.height; ++y) {
      if (!in.tile_rows[y / dense::kTile]) continue;
      uint64_t* to = in.bits + static_cast<size_t>(y) * in.bit_stride;
      std::memcpy(to, bits_.host() + static_cast<size_t>(y) * words, long_words * sizeof(uint64_t));
      std::fill(to + long_words, to + in.bit_stride, 0);
    }
  }

 private:
  cudaStream_t stream_ = nullptr;
  SharedArray<uint8_t> pixels_;
  SharedArray<uint8_t> floors_;
  SharedArray<uint32_t> bits_;
  SharedArray<uint8_t> tile_rows_;
  dense::Range* ranges_ = nullptr;
  size_t range_count_ = 0;
};

// Never destroyed, because CUDA may already be shut down when the process exits.
struct State {
  std::mutex mutex;
  std::vector<std::unique_ptr<Worker>> idle;
  std::string error;
};
State& GetState() {
  static State* state = new State;
  return *state;
}

}  // namespace

int NapaCudaDeviceCount() {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

std::string NapaCudaError() {
  State& state = GetState();
  std::lock_guard lock(state.mutex);
  return state.error;
}

int NapaCudaThreshold(void*, const napa_dense_level* level) {
  if (static_cast<int64_t>(level->width) * level->height < kMinPixels) return 1;

  State& state = GetState();
  std::unique_ptr<Worker> worker;
  {
    std::lock_guard lock(state.mutex);
    if (!state.error.empty()) return 1;
    if (!state.idle.empty()) {
      worker = std::move(state.idle.back());
      state.idle.pop_back();
    }
  }
  try {
    if (!worker) worker = std::make_unique<Worker>();
    worker->Run(*level);
  } catch (const std::exception& e) {
    std::lock_guard lock(state.mutex);
    state.error = e.what();
    return 1;
  }
  std::lock_guard lock(state.mutex);
  state.idle.push_back(std::move(worker));
  return 0;
}
