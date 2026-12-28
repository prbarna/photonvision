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
import org.opencv.core.Mat;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.jni.GpuDetectorJNI;
import org.photonvision.vision.apriltag.AprilTagFamily;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.pipe.CVPipe;
import org.photonvision.vision.pipeline.AprilTagPipelineSettings;
import org.wpilib.vision.apriltag.AprilTagDetection;

/**
 * Detects AprilTags on an NVIDIA GPU. The native detector is only created once a frame is
 * processed, so this pipe is safe to construct on machines without CUDA. It follows changes in the
 * image size by itself.
 *
 * <p>The tag family, decimate, blur, threads and refine edges settings are fixed inside the native
 * detector. Check {@link #unsupportedReason} before using this pipe.
 */
public class CudaDetectionPipe
        extends CVPipe<Frame, List<AprilTagDetection>, AprilTagPipelineSettings> {
    private static final Logger logger = new Logger(CudaDetectionPipe.class, LogGroup.VisionModule);

    /** The only tag family compiled into the native detector. */
    public static final AprilTagFamily SUPPORTED_FAMILY = AprilTagFamily.kTag36h11;

    private static final long NO_DETECTOR = -1;

    /** The native calls this pipe makes, so that tests can run without a GPU. */
    interface NativeDetector {
        boolean isAvailable();

        long create(int width, int height);

        void destroy(long handle);

        void setCameraModel(long handle, GpuCameraModel model);

        AprilTagDetection[] detect(long handle, Mat image);
    }

    private final NativeDetector nativeDetector;

    private long detector = NO_DETECTOR;
    private GpuCameraModel configuredModel;
    private boolean failed = false;

    public CudaDetectionPipe() {
        this(new JniDetector());
    }

    CudaDetectionPipe(NativeDetector nativeDetector) {
        this.nativeDetector = nativeDetector;
    }

    /**
     * Returns why these settings can't run on the GPU, or null if they can. The CPU detector should
     * be used instead when this is not null.
     */
    public String unsupportedReason(AprilTagPipelineSettings settings) {
        if (settings.tagFamily != SUPPORTED_FAMILY) {
            return "the GPU detector only supports the 36h11 tag family";
        }
        if (!nativeDetector.isAvailable()) return "the CUDA AprilTag library is not available";
        if (failed) return "the GPU detector failed";
        return null;
    }

    @Override
    protected List<AprilTagDetection> process(Frame frame) {
        var image = frame.processedImage.getMat();
        if (image.empty()) return List.of();

        AprilTagDetection[] detections;
        try {
            if (detector == NO_DETECTOR) {
                detector = nativeDetector.create(image.cols(), image.rows());
            }
            configureCameraModel(image, frame.frameStaticProperties.cameraCalibration);
            detections = nativeDetector.detect(detector, image);
        } catch (RuntimeException e) {
            // The pipeline uses the CPU from the next frame on, see unsupportedReason.
            logger.error("CUDA AprilTag detection failed", e);
            failed = true;
            return List.of();
        }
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

    private void configureCameraModel(Mat image, CameraCalibrationCoefficients calibration) {
        var model =
                calibration == null
                        ? GpuCameraModel.uncalibrated(image.cols(), image.rows())
                        : GpuCameraModel.fromCalibration(calibration);
        if (model.equals(configuredModel)) return;
        nativeDetector.setCameraModel(detector, model);
        configuredModel = model;
    }

    @Override
    public void release() {
        if (detector == NO_DETECTOR) return;
        nativeDetector.destroy(detector);
        detector = NO_DETECTOR;
        configuredModel = null;
    }

    private static class JniDetector implements NativeDetector {
        @Override
        public boolean isAvailable() {
            return GpuDetectorJNI.isAvailable();
        }

        @Override
        public long create(int width, int height) {
            return GpuDetectorJNI.createGpuDetector(width, height);
        }

        @Override
        public void destroy(long handle) {
            GpuDetectorJNI.destroyGpuDetector(handle);
        }

        @Override
        public void setCameraModel(long handle, GpuCameraModel model) {
            GpuDetectorJNI.setparams(
                    handle,
                    model.fx(),
                    model.cx(),
                    model.fy(),
                    model.cy(),
                    model.k1(),
                    model.k2(),
                    model.p1(),
                    model.p2(),
                    model.k3(),
                    model.k4(),
                    model.k5(),
                    model.k6());
        }

        @Override
        public AprilTagDetection[] detect(long handle, Mat image) {
            return GpuDetectorJNI.processimage(handle, image);
        }
    }
}
