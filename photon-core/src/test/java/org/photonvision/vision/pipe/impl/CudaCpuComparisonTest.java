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

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;
import static org.junit.jupiter.api.Assumptions.assumeTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.opencv.core.Mat;
import org.opencv.core.Rect;
import org.opencv.imgcodecs.Imgcodecs;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.util.TestUtils;
import org.photonvision.jni.GpuDetectorJNI;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipeline.AprilTagPipelineSettings;
import org.wpilib.vision.apriltag.AprilTagDetection;

/**
 * Checks that the CUDA detector finds the same tags in the same places as the CPU detector. Skipped
 * on machines without the CUDA AprilTag library.
 */
public class CudaCpuComparisonTest {
    // The GPU detector always looks for tags in a half-size image.
    private static final int GPU_DECIMATE = 2;
    private static final double MAX_CORNER_ERROR_PX = 2.0;

    @BeforeAll
    public static void setup() {
        LoadJNI.loadLibraries();
        assumeTrue(GpuDetectorJNI.isAvailable(), "The CUDA AprilTag library is not available");
    }

    @Test
    public void singleTagWithoutCalibration() {
        compare(load(TestUtils.ApriltagTestImages.kTag1_640_480), null, 1);
    }

    @Test
    public void singleTagWithFiveTermCalibration() {
        compare(
                load(TestUtils.ApriltagTestImages.kTag1_640_480),
                TestUtils.get2020LifeCamCoeffs(false),
                1);
    }

    @Test
    public void manyTagsWithoutCalibration() {
        compare(loadManyTags(), null, 20);
    }

    @Test
    public void manyTagsWithEightTermCalibration() {
        compare(loadManyTags(), TestUtils.get2023LifeCamCoeffs(false), 20);
    }

    /** One pipe has to handle a camera changing resolution. */
    @Test
    public void changingResolution() {
        try (var gpu = new CudaDetectionPipe()) {
            var small = load(TestUtils.ApriltagTestImages.kTag1_640_480);
            var large = loadManyTags();
            compare(gpu, small.clone(), null, 1);
            compare(gpu, large, null, 20);
            compare(gpu, small, null, 1);
        }
    }

    private static Mat load(TestUtils.ApriltagTestImages image) {
        var path = TestUtils.getApriltagImagePath(image, false);
        return Imgcodecs.imread(path.toString(), Imgcodecs.IMREAD_GRAYSCALE);
    }

    /** A 1280x720 part of the stress test image, since cameras don't produce its full size. */
    private static Mat loadManyTags() {
        var full = load(TestUtils.ApriltagTestImages.k36h11_stress_test);
        var region = full.submat(new Rect(0, 0, 1280, 720));
        var image = region.clone();
        region.release();
        full.release();
        return image;
    }

    private static void compare(
            Mat image, CameraCalibrationCoefficients calibration, int minimumTags) {
        try (var gpu = new CudaDetectionPipe()) {
            compare(gpu, image, calibration, minimumTags);
        }
    }

    private static void compare(
            CudaDetectionPipe gpu,
            Mat image,
            CameraCalibrationCoefficients calibration,
            int minimumTags) {
        assertFalse(image.empty());
        var settings = new AprilTagPipelineSettings();
        settings.decimate = GPU_DECIMATE;
        var frame =
                new Frame(
                        0,
                        new CVMat(),
                        new CVMat(image),
                        FrameThresholdType.GREYSCALE,
                        new FrameStaticProperties(image.cols(), image.rows(), 70, calibration));

        try (var cpu = new UmichDetectionPipe()) {
            cpu.setParams(settings);
            gpu.setParams(settings);
            var expected = cpu.run(frame).output;
            var actual = new ArrayList<>(gpu.run(frame).output);

            assertTrue(expected.size() >= minimumTags, "CPU found " + expected.size() + " tags");
            assertEquals(expected.size(), actual.size(), "Number of tags");
            // The same ID can be in the image more than once, so pair up the closest tags.
            for (var cpuTag : expected) {
                var gpuTag = closest(cpuTag, actual);
                assertEquals(0, cornerError(cpuTag, gpuTag), MAX_CORNER_ERROR_PX, "Corner error");
                actual.remove(gpuTag);
            }
        } finally {
            frame.release();
        }
    }

    private static AprilTagDetection closest(AprilTagDetection tag, List<AprilTagDetection> tags) {
        AprilTagDetection best = null;
        for (var other : tags) {
            if (other.getId() != tag.getId()) continue;
            if (best == null || cornerError(tag, other) < cornerError(tag, best)) best = other;
        }
        assertTrue(best != null, "The GPU did not find tag " + tag.getId());
        return best;
    }

    /** The largest distance between matching corners. This also catches a wrong corner order. */
    private static double cornerError(AprilTagDetection a, AprilTagDetection b) {
        double error = 0;
        for (int i = 0; i < 4; i++) {
            error =
                    Math.max(
                            error,
                            Math.hypot(
                                    a.getCornerX(i) - b.getCornerX(i),
                                    a.getCornerY(i) - b.getCornerY(i)));
        }
        return error;
    }
}
