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

#include "preprocess.h"

namespace photon::tensorrt {
namespace {

__global__ void BgrToPlanarRgbKernel(const uint8_t* bgr, int width, int height,
                                     float* planar) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) {
    return;
  }
  const int pixel = y * width + x;
  const int planeSize = width * height;
  planar[pixel] = bgr[3 * pixel + 2] / 255.0f;
  planar[planeSize + pixel] = bgr[3 * pixel + 1] / 255.0f;
  planar[2 * planeSize + pixel] = bgr[3 * pixel] / 255.0f;
}

}  // namespace

cudaError_t BgrToPlanarRgb(const uint8_t* bgr, int width, int height,
                           float* planar, cudaStream_t stream) {
  const dim3 block(32, 8);
  const dim3 grid((width + block.x - 1) / block.x,
                  (height + block.y - 1) / block.y);
  BgrToPlanarRgbKernel<<<grid, block, 0, stream>>>(bgr, width, height, planar);
  return cudaGetLastError();
}

}  // namespace photon::tensorrt
