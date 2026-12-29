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

// The threshold hook on the CPU, so that the code the GPU runs can be tested without one.

#include <vector>

#include "dense_threshold.h"
#include "napa_core.h"

extern "C" int TestThreshold(void*, const napa_dense_level* in) {
  const dense::Level level{.pixels = in->pixels,
                           .pitch = in->pitch,
                           .width = in->width,
                           .height = in->height,
                           .tile_cols = (in->width + dense::kTile - 1) / dense::kTile,
                           .tile_rows = (in->height + dense::kTile - 1) / dense::kTile,
                           .floors = in->floors,
                           .floor_cols = in->floor_cols,
                           .floor_rows = in->floor_rows,
                           .contrast_min = in->contrast_min};
  std::vector<dense::Range> ranges;
  for (int ty = 0; ty < level.tile_rows; ++ty) {
    for (int tx = 0; tx < level.tile_cols; ++tx) ranges.push_back(TileRange(level, tx, ty));
  }
  for (int ty = 0; ty < level.tile_rows; ++ty) {
    in->tile_rows[ty] = 0;
    for (int word = 0; word < 2 * in->bit_stride; ++word) {
      in->tile_rows[ty] |= ThresholdWord(level, ranges.data(), word, ty,
                                         reinterpret_cast<uint32_t*>(in->bits), 2 * in->bit_stride);
    }
  }
  return 0;
}
