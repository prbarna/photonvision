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

#include <vector>

namespace photon::tensorrt {

/** A detection in network-input (letterboxed) pixels. */
struct Detection {
  float centerX;
  float centerY;
  float width;
  float height;
  float score;
  int classId;
};

/**
 * Decodes the raw output of an Ultralytics YOLOv8 or YOLO11 detection head,
 * then applies per-class non-maximum suppression.
 *
 * @param output Planar data of shape [4 + classes, anchors]: center x, center
 * y, width and height rows, then one row of scores per class.
 * @param classes The number of classes.
 * @param anchors The number of anchors.
 * @param boxThreshold The minimum class score to keep a box.
 * @param nmsThreshold Of two same-class boxes whose IoU is above this, only the
 * better one is kept.
 * @return The detections, best score first.
 */
std::vector<Detection> DecodeYolo(const float* output, int classes, int anchors,
                                  float boxThreshold, float nmsThreshold);

}  // namespace photon::tensorrt
