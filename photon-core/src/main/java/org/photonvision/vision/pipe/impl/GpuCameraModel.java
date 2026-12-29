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

package org.photonvision.vision.pipe.impl;

import java.util.Arrays;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;

/**
 * The camera model the CUDA AprilTag detector accepts: a pinhole camera with OpenCV's eight-term
 * distortion.
 */
record GpuCameraModel(
        double fx,
        double cx,
        double fy,
        double cy,
        double k1,
        double k2,
        double p1,
        double p2,
        double k3,
        double k4,
        double k5,
        double k6) {
    /** A distortion-free model, for cameras that are not calibrated. */
    static GpuCameraModel uncalibrated(int width, int height) {
        double focalLength = Math.max(width, height);
        return new GpuCameraModel(
                focalLength, width / 2.0, focalLength, height / 2.0, 0, 0, 0, 0, 0, 0, 0, 0);
    }

    static GpuCameraModel fromCalibration(CameraCalibrationCoefficients calibration) {
        double[] intrinsics = calibration.getIntrinsicsArr();
        // OpenCV order: k1, k2, p1, p2, k3, k4, k5, k6. Older calibrations stop at k3.
        double[] dist = Arrays.copyOf(calibration.getDistCoeffsArr(), 8);
        return new GpuCameraModel(
                intrinsics[0],
                intrinsics[2],
                intrinsics[4],
                intrinsics[5],
                dist[0],
                dist[1],
                dist[2],
                dist[3],
                dist[4],
                dist[5],
                dist[6],
                dist[7]);
    }
}
