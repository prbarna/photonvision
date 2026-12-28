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
import org.ejml.simple.SimpleMatrix;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;

/**
 * The camera model the CUDA AprilTag detector accepts: a pinhole camera with OpenCV's five-term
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
        double k3) {
    private static final Logger logger = new Logger(GpuCameraModel.class, LogGroup.VisionModule);

    private static final int FIT_SAMPLES = 200;
    private static final double MAX_FIT_ERROR_PX = 1.0;
    private static final double RADIUS_STEP = 1e-3;
    private static final double MAX_RADIUS = 10;

    /** A distortion-free model, for cameras that are not calibrated. */
    static GpuCameraModel uncalibrated(int width, int height) {
        double focalLength = Math.max(width, height);
        return new GpuCameraModel(
                focalLength, width / 2.0, focalLength, height / 2.0, 0, 0, 0, 0, 0);
    }

    /**
     * Converts a calibration. Calibrations made by PhotonVision have eight distortion terms, three
     * of which are the denominator of a rational function. Dropping those would change the
     * distortion completely, so instead we fit the best five-term model over the visible image.
     */
    static GpuCameraModel fromCalibration(
            CameraCalibrationCoefficients calibration, int width, int height) {
        double[] intrinsics = calibration.getIntrinsicsArr();
        double fx = intrinsics[0];
        double cx = intrinsics[2];
        double fy = intrinsics[4];
        double cy = intrinsics[5];
        // OpenCV order: k1, k2, p1, p2, k3, k4, k5, k6
        double[] dist = Arrays.copyOf(calibration.getDistCoeffsArr(), 8);
        double p1 = dist[2];
        double p2 = dist[3];

        if (dist[5] == 0 && dist[6] == 0 && dist[7] == 0) {
            return new GpuCameraModel(fx, cx, fy, cy, dist[0], dist[1], p1, p2, dist[4]);
        }

        // Find the undistorted radius that covers the image corner furthest from the center.
        double cornerRadius =
                Math.hypot(Math.max(cx, width - cx) / fx, Math.max(cy, height - cy) / fy);
        double maxRadius = RADIUS_STEP;
        while (maxRadius < MAX_RADIUS && distortRadius(maxRadius, dist) < cornerRadius) {
            maxRadius += RADIUS_STEP;
        }

        // Least squares for r * (k1 r^2 + k2 r^4 + k3 r^6) = distorted(r) - r. This minimizes the
        // error in distorted pixels, rather than in the distortion ratio.
        var a = new SimpleMatrix(FIT_SAMPLES, 3);
        var b = new SimpleMatrix(FIT_SAMPLES, 1);
        for (int i = 0; i < FIT_SAMPLES; i++) {
            double r = maxRadius * (i + 1) / FIT_SAMPLES;
            a.set(i, 0, Math.pow(r, 3));
            a.set(i, 1, Math.pow(r, 5));
            a.set(i, 2, Math.pow(r, 7));
            b.set(i, 0, distortRadius(r, dist) - r);
        }
        var fit = a.solve(b);
        double errorPx = a.mult(fit).minus(b).elementMaxAbs() * Math.max(fx, fy);
        if (errorPx > MAX_FIT_ERROR_PX) {
            logger.warn(
                    "CUDA AprilTag detection only supports five distortion terms, and this"
                            + " calibration can only be approximated to within "
                            + String.format("%.1f", errorPx)
                            + " px. Detections near the image edges may be less accurate than on"
                            + " the CPU.");
        }

        return new GpuCameraModel(
                fx, cx, fy, cy, fit.get(0, 0), fit.get(1, 0), p1, p2, fit.get(2, 0));
    }

    private static double distortRadius(double r, double[] dist) {
        double r2 = r * r;
        double numerator = 1 + r2 * (dist[0] + r2 * (dist[1] + r2 * dist[4]));
        double denominator = 1 + r2 * (dist[5] + r2 * (dist[6] + r2 * dist[7]));
        return r * numerator / denominator;
    }
}
