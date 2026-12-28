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

#pragma once

#include <cstdint>

#include <cuda_runtime.h>

namespace photon::tensorrt {

/**
 * Queues the conversion of a tightly packed BGR image into the planar RGB, 0 to
 * 1 float layout that YOLO models take. Both pointers are device memory.
 */
cudaError_t BgrToPlanarRgb(const uint8_t* bgr, int width, int height,
                           float* planar, cudaStream_t stream);

}  // namespace photon::tensorrt
