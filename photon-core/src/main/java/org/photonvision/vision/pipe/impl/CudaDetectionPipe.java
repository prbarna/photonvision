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

import java.util.ArrayList;
import java.util.List;
import org.photonvision.jni.GpuDetectorJNI;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.pipe.CVPipe;
import org.photonvision.vision.pipeline.AprilTagPipelineSettings;
import org.wpilib.vision.apriltag.AprilTagDetection;

/**
 * Detects AprilTags on an NVIDIA GPU. The native detector is only loaded and created once a frame
 * is processed, so this pipe is safe to construct on machines without CUDA.
 */
public class CudaDetectionPipe
        extends CVPipe<Frame, List<AprilTagDetection>, AprilTagPipelineSettings> {
    private static final long NO_DETECTOR = -1;

    private long detector = NO_DETECTOR;
    private CameraCalibrationCoefficients configuredCalibration;

    @Override
    protected List<AprilTagDetection> process(Frame frame) {
        var image = frame.processedImage.getMat();
        if (image.empty()) return List.of();

        if (detector == NO_DETECTOR) {
            detector = GpuDetectorJNI.createGpuDetector(640, 480); // just a guess
        }
        configureCalibration(frame.frameStaticProperties.cameraCalibration);

        var detections = GpuDetectorJNI.processimage(detector, image.getNativeObjAddr());
        if (detections == null || detections.length == 0) {
            return List.of();
        }

        var accepted = new ArrayList<AprilTagDetection>(detections.length);
        for (var detection : detections) {
            if (detection.getDecisionMargin() < params.decisionMargin) continue;
            if (detection.getHamming() > params.hammingDist) continue;
            accepted.add(detection);
        }
        return accepted;
    }

    private void configureCalibration(CameraCalibrationCoefficients calibration) {
        if (calibration == null || calibration == configuredCalibration) return;

        var cameraMatrix = calibration.getCameraIntrinsicsMat();
        var distCoeffs = calibration.getDistCoeffsMat();
        if (cameraMatrix == null || distCoeffs == null) return;

        GpuDetectorJNI.setparams(
                detector,
                cameraMatrix.get(0, 0)[0], // fx
                cameraMatrix.get(0, 2)[0], // cx
                cameraMatrix.get(1, 1)[0], // fy
                cameraMatrix.get(1, 2)[0], // cy
                distCoeffs.get(0, 0)[0], // k1
                distCoeffs.get(0, 1)[0], // k2
                distCoeffs.get(0, 2)[0], // p1
                distCoeffs.get(0, 3)[0], // p2
                distCoeffs.get(0, 4)[0]); // k3
        configuredCalibration = calibration;
    }

    @Override
    public void release() {
        if (detector == NO_DETECTOR) return;
        GpuDetectorJNI.destroyGpuDetector(detector);
        detector = NO_DETECTOR;
        configuredCalibration = null;
    }
}
