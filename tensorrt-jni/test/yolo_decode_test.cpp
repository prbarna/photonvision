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

// Tests for the part that needs no GPU. Exits non-zero on the first failure.

#include "yolo_decode.h"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <vector>

using photon::tensorrt::DecodeYolo;

namespace {

void Check(bool condition, const char* what) {
  if (!condition) {
    std::cerr << "FAILED: " << what << std::endl;
    std::exit(1);
  }
}

/** Builds a planar [4 + classes, anchors] tensor from one row per anchor. */
std::vector<float> Planar(const std::vector<std::vector<float>>& anchors) {
  std::vector<float> out;
  for (size_t channel = 0; channel < anchors[0].size(); ++channel) {
    for (const auto& anchor : anchors) {
      out.push_back(anchor[channel]);
    }
  }
  return out;
}

}  // namespace

int main() {
  // cx, cy, w, h, score of class 0, score of class 1
  const auto output = Planar({
      {100, 100, 50, 40, 0.60f, 0.10f},  // overlaps the next box, lower score
      {102, 101, 50, 40, 0.90f, 0.20f},
      {101, 100, 50, 40, 0.10f, 0.80f},  // overlaps too, but is another class
      {300, 200, 20, 20, 0.70f, 0.00f},
      {400, 400, 20, 20, 0.30f, 0.20f},  // below the threshold
      {500, 500, 0, 20, 0.95f, 0.00f},   // no area
  });

  auto detections = DecodeYolo(output.data(), 2, 6, 0.5f, 0.45f);
  Check(detections.size() == 3, "keeps one box per object and class");
  Check(detections[0].score == 0.90f && detections[0].classId == 0,
        "best score first");
  Check(detections[0].centerX == 102 && detections[0].centerY == 101 &&
            detections[0].width == 50 && detections[0].height == 40,
        "box geometry");
  Check(detections[1].score == 0.80f && detections[1].classId == 1,
        "NMS is per class");
  Check(detections[2].centerX == 300, "separate object kept");

  // The first two boxes overlap with an IoU of about 0.88
  Check(DecodeYolo(output.data(), 2, 6, 0.5f, 0.95f).size() == 4,
        "NMS threshold is respected");
  Check(DecodeYolo(output.data(), 2, 6, 0.99f, 0.45f).empty(), "no detections");

  const auto single = Planar({{10, 20, 4, 6, 0.75f}, {90, 90, 4, 6, 0.1f}});
  detections = DecodeYolo(single.data(), 1, 2, 0.5f, 0.45f);
  Check(detections.size() == 1 && detections[0].centerY == 20,
        "single class model");

  std::cout << "All tests passed" << std::endl;
}
