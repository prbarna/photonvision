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

#include "yolo_decode.h"

#include <algorithm>
#include <cstddef>
#include <vector>

namespace photon::tensorrt {
namespace {

float IntersectionOverUnion(const Detection& a, const Detection& b) {
  const float overlapWidth =
      std::min(a.centerX + a.width / 2, b.centerX + b.width / 2) -
      std::max(a.centerX - a.width / 2, b.centerX - b.width / 2);
  const float overlapHeight =
      std::min(a.centerY + a.height / 2, b.centerY + b.height / 2) -
      std::max(a.centerY - a.height / 2, b.centerY - b.height / 2);
  if (overlapWidth <= 0 || overlapHeight <= 0) {
    return 0;
  }
  const float intersection = overlapWidth * overlapHeight;
  return intersection /
         (a.width * a.height + b.width * b.height - intersection);
}

}  // namespace

std::vector<Detection> DecodeYolo(const float* output, int classes, int anchors,
                                  float boxThreshold, float nmsThreshold) {
  const size_t stride = static_cast<size_t>(anchors);

  // Walk the planar output row by row, which is much kinder to the cache than
  // anchor by anchor
  std::vector<float> bestScore(output + 4 * stride, output + 5 * stride);
  std::vector<int> bestClass(stride, 0);
  for (int c = 1; c < classes; ++c) {
    const float* scores = output + (4 + c) * stride;
    for (size_t i = 0; i < stride; ++i) {
      if (scores[i] > bestScore[i]) {
        bestScore[i] = scores[i];
        bestClass[i] = c;
      }
    }
  }

  std::vector<Detection> candidates;
  for (size_t i = 0; i < stride; ++i) {
    const float width = output[2 * stride + i];
    const float height = output[3 * stride + i];
    if (bestScore[i] >= boxThreshold && width > 0 && height > 0) {
      candidates.push_back({output[i], output[stride + i], width, height,
                            bestScore[i], bestClass[i]});
    }
  }
  std::stable_sort(
      candidates.begin(), candidates.end(),
      [](const Detection& a, const Detection& b) { return a.score > b.score; });

  std::vector<Detection> kept;
  for (const auto& candidate : candidates) {
    const bool overlaps =
        std::any_of(kept.begin(), kept.end(), [&](const Detection& better) {
          return better.classId == candidate.classId &&
                 IntersectionOverUnion(better, candidate) > nmsThreshold;
        });
    if (!overlaps) {
      kept.push_back(candidate);
    }
  }
  return kept;
}

}  // namespace photon::tensorrt
