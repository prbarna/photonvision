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

// Stand-in for the header flatc generates from aos's
// frc/vision/calibration.fbs. apriltag.h has two inline helpers that read a
// calibration message. We never call them, but they must compile.
#pragma once

#include <cstddef>

namespace frc::vision::calibration {

struct FloatVector {
  float Get(size_t) const { return 0; }
  size_t size() const { return 0; }
};

struct CameraCalibration {
  const FloatVector* intrinsics() const { return nullptr; }
  const FloatVector* dist_coeffs() const { return nullptr; }
};

}  // namespace frc::vision::calibration
