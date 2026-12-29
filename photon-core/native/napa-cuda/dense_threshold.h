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

// NAPA's tile threshold, as napa_dense_level in the patched napa_core.h
// describes it. The GPU kernels and the CPU version that the tests compare with
// NAPA both run these functions.

#pragma once

#include <cstddef>
#include <cstdint>

#ifdef __CUDACC__
#define DENSE_FUNCTION __host__ __device__ inline
#else
#define DENSE_FUNCTION inline
#endif

namespace dense {

constexpr int kTile = 4;
constexpr int kTilesPerFloor = 64 / kTile;
constexpr int kWordBits = 32;

struct Range {
  uint8_t lo;
  uint8_t hi;
};

struct Level {
  const uint8_t* pixels;
  size_t pitch;
  int width;
  int height;
  int tile_cols;
  int tile_rows;
  const uint8_t* floors;
  int floor_cols;
  int floor_rows;
  int contrast_min;
};

DENSE_FUNCTION int Min(int a, int b) { return a < b ? a : b; }
DENSE_FUNCTION int Max(int a, int b) { return a > b ? a : b; }

// The darkest and brightest pixel of a tile. Tiles on the right and bottom edge
// may be cut off.
DENSE_FUNCTION Range TileRange(const Level& level, int tx, int ty) {
  int lo = 255, hi = 0;
  const int x1 = Min((tx + 1) * kTile, level.width);
  const int y1 = Min((ty + 1) * kTile, level.height);
  for (int y = ty * kTile; y < y1; ++y) {
    const uint8_t* row = level.pixels + y * level.pitch;
    for (int x = tx * kTile; x < x1; ++x) {
      lo = Min(lo, row[x]);
      hi = Max(hi, row[x]);
    }
  }
  return {static_cast<uint8_t>(lo), static_cast<uint8_t>(hi)};
}

// Pixels of the tile below this are dark. 0 if the surroundings are too flat
// for a tag's edge.
DENSE_FUNCTION int TileThreshold(const Level& level, const Range* ranges,
                                 int tx, int ty) {
  int lo = 255, hi = 0;
  for (int y = Max(ty - 1, 0); y <= Min(ty + 1, level.tile_rows - 1); ++y) {
    for (int x = Max(tx - 1, 0); x <= Min(tx + 1, level.tile_cols - 1); ++x) {
      const Range range = ranges[static_cast<size_t>(y) * level.tile_cols + x];
      lo = Min(lo, range.lo);
      hi = Max(hi, range.hi);
    }
  }
  const int floor =
      level.floors[Min(ty / kTilesPerFloor, level.floor_rows - 1) *
                       level.floor_cols +
                   Min(tx / kTilesPerFloor, level.floor_cols - 1)];
  return hi - lo >= Max(floor, level.contrast_min) ? (lo + hi + 1) >> 1 : 0;
}

// Fills in word `word` of each of the up to 4 pixel rows in a row of tiles.
// Returns whether any of the tiles has a threshold. `bits` has `stride` 32-bit
// words per row, which hold NAPA's 64-bit words in little-endian order.
DENSE_FUNCTION bool ThresholdWord(const Level& level, const Range* ranges,
                                  int word, int ty, uint32_t* bits,
                                  size_t stride) {
  uint32_t rows[kTile] = {0, 0, 0, 0};
  bool any = false;
  const int y0 = ty * kTile;
  const int count = Min(kTile, level.height - y0);
  const int first = word * (kWordBits / kTile);
  const int last = Min(first + kWordBits / kTile, level.tile_cols);
  for (int tx = first; tx < last; ++tx) {
    const int threshold = TileThreshold(level, ranges, tx, ty);
    if (threshold == 0) continue;
    any = true;
    const int x1 = Min((tx + 1) * kTile, level.width);
    for (int row = 0; row < count; ++row) {
      const uint8_t* pixels = level.pixels + (y0 + row) * level.pitch;
      for (int x = tx * kTile; x < x1; ++x) {
        rows[row] |= static_cast<uint32_t>(pixels[x] < threshold)
                     << (x % kWordBits);
      }
    }
  }
  for (int row = 0; row < count; ++row)
    bits[(y0 + row) * stride + word] = rows[row];
  return any;
}

}  // namespace dense
