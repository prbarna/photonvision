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

#include <cstdio>

extern "C" int TestThreshold(void* context, const napa_dense_level* level) {
  static bool reported = false;
  const int status = NapaCudaThreshold(context, level);
  if (const std::string error = NapaCudaError(); !error.empty() && !reported) {
    std::fprintf(stderr, "CUDA failed: %s\n", error.c_str());
    reported = true;
  }
  return status;
}
