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

// Stand-in for the header flatc generates from aos's frc/vision/vision.fbs. The
// detector only needs the ImageFormat enum. Values match the schema.
#pragma once

#include <cstdint>

namespace frc::vision {

enum class ImageFormat : uint8_t {
  YUYV422 = 0,
  MJPEG = 1,
  MONO8 = 2,
  MONO16 = 3,
  BGR8 = 4,
  BGRA8 = 5,
};

inline const char* EnumNameImageFormat(ImageFormat format) {
  switch (format) {
    case ImageFormat::YUYV422:
      return "YUYV422";
    case ImageFormat::MJPEG:
      return "MJPEG";
    case ImageFormat::MONO8:
      return "MONO8";
    case ImageFormat::MONO16:
      return "MONO16";
    case ImageFormat::BGR8:
      return "BGR8";
    case ImageFormat::BGRA8:
      return "BGRA8";
  }
  return "";
}

}  // namespace frc::vision
