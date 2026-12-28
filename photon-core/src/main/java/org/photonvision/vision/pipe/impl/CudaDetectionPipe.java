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
 * Detects AprilTags on an NVIDIA GPU. The native detector is only loaded and created once a frame
 * is processed, so this pipe is safe to construct on machines without CUDA.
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
    private boolean creationFailed = false;
    private int width;
    private int height;
    private CameraCalibrationCoefficients configuredCalibration;
    private GpuCameraModel configuredModel;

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
        if (creationFailed) return "the GPU detector could not be created";
        return null;
    }

    @Override
    protected List<AprilTagDetection> process(Frame frame) {
        var image = frame.processedImage.getMat();
        if (image.empty()) return List.of();

        if (!configure(image, frame.frameStaticProperties.cameraCalibration)) return List.of();

        AprilTagDetection[] detections;
        if (image.isContinuous()) {
            detections = nativeDetector.detect(detector, image);
        } else {
            // The native detector reads the image as one block of width * height bytes.
            var continuous = image.clone();
            detections = nativeDetector.detect(detector, continuous);
            continuous.release();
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

    /** Matches the native detector to the image size and calibration. Returns false on failure. */
    private boolean configure(Mat image, CameraCalibrationCoefficients calibration) {
        if (detector != NO_DETECTOR && (image.cols() != width || image.rows() != height)) {
            release();
        }
        if (detector == NO_DETECTOR) {
            width = image.cols();
            height = image.rows();
            detector = nativeDetector.create(width, height);
            if (detector < 0) {
                logger.error("Failed to create a " + width + "x" + height + " GPU detector");
                detector = NO_DETECTOR;
                creationFailed = true;
                return false;
            }
        }

        if (configuredModel != null && calibration == configuredCalibration) return true;
        var model =
                calibration == null || calibration.getIntrinsicsArr().length < 9
                        ? GpuCameraModel.uncalibrated(width, height)
                        : GpuCameraModel.fromCalibration(calibration, width, height);
        // Setting the model rebuilds the native detector, so skip it when nothing changed.
        if (!model.equals(configuredModel)) nativeDetector.setCameraModel(detector, model);
        configuredCalibration = calibration;
        configuredModel = model;
        return true;
    }

    @Override
    public void release() {
        if (detector == NO_DETECTOR) return;
        nativeDetector.destroy(detector);
        detector = NO_DETECTOR;
        configuredCalibration = null;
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
                    model.k3());
        }

        @Override
        public AprilTagDetection[] detect(long handle, Mat image) {
            return GpuDetectorJNI.processimage(handle, image.getNativeObjAddr());
        }
    }
}
