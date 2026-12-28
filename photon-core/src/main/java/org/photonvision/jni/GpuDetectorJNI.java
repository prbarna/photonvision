/*
 * Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements.
 * See the NOTICE file distributed with this work for additional information regarding copyright
 * ownership. The ASF licenses this file to you under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License. You may obtain a copy of the License
 * at http://www.apache.org/licenses/LICENSE-2.0 Unless required by applicable law or agreed to in
 * writing, software distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the License for the specific
 * language governing permissions and limitations under the License.
 */

package org.photonvision.jni;

import java.io.IOException;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.LoadJNI.JNITypes;
import org.photonvision.common.hardware.Platform;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.wpilib.vision.apriltag.AprilTagDetection;

/**
 * AprilTag detection on an NVIDIA GPU. The native side is in photon-core/native/cuda-apriltag, and
 * is only packaged for Linux arm64. See the README there.
 */
public class GpuDetectorJNI {
    private static final Logger logger = new Logger(GpuDetectorJNI.class, LogGroup.VisionModule);

    private static final boolean available = load();

    private static boolean load() {
        try {
            LoadJNI.forceLoad(JNITypes.CUDA_APRILTAG);
        } catch (IOException e) {
            // Most builds and devices don't have it, so only mention it where it could work.
            var message = "CUDA AprilTag library not loaded, AprilTags will use the CPU: ";
            if (Platform.isJetson()) logger.warn(message + e.getMessage());
            else logger.debug(message + e.getMessage());
            return false;
        }
        if (getDeviceCount() == 0) {
            logger.warn("CUDA found no GPU, AprilTags will use the CPU");
            return false;
        }
        return true;
    }

    /**
     * Returns whether the native library was loaded and found a GPU. Don't call the other methods
     * if not.
     */
    public static boolean isAvailable() {
        return available;
    }

    /** Returns the number of GPUs CUDA can use. */
    private static native int getDeviceCount();

    /**
     * Creates a detector for 36h11 tags. It has no lens distortion until {@link #setparams} is
     * called.
     *
     * @param width The expected image width. Any size works, and it can change later.
     * @param height The expected image height.
     * @return A handle for the other methods. Handles are never reused.
     * @throws RuntimeException If CUDA fails, such as when the GPU is out of memory.
     */
    public static native long createGpuDetector(int width, int height);

    /** Frees a detector. Does nothing if it was already freed. */
    public static native void destroyGpuDetector(long handle);

    /**
     * Sets the camera model, with OpenCV's eight-term distortion. This is cheap, and is kept when
     * the image size changes.
     */
    public static native void setparams(
            long handle,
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
            double k6);

    /** Sets the camera model, with OpenCV's five-term distortion. */
    public static void setparams(
            long handle,
            double fx,
            double cx,
            double fy,
            double cy,
            double k1,
            double k2,
            double p1,
            double p2,
            double k3) {
        setparams(handle, fx, cx, fy, cy, k1, k2, p1, p2, k3, 0, 0, 0);
    }

    /**
     * Detects tags. Corners are in the pixels of this image, without undistortion.
     *
     * <p>If the size differs from the last image, the detector's GPU buffers are allocated again
     * first, which is slow.
     *
     * @param handle The detector.
     * @param image An 8-bit greyscale image.
     * @return The detections.
     * @throws RuntimeException If CUDA fails. The detector can still be used for the next image.
     */
    public static AprilTagDetection[] processimage(long handle, Mat image) {
        if (image.type() != CvType.CV_8UC1) {
            throw new IllegalArgumentException(
                    "Expected an 8-bit greyscale image, but got "
                            + CvType.typeToString(image.type()));
        }
        return detect(handle, image.dataAddr(), image.cols(), image.rows(), image.step1());
    }

    private static native AprilTagDetection[] detect(
            long handle, long data, int width, int height, long stride);
}
