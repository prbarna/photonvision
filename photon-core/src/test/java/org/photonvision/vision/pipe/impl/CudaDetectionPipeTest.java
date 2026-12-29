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
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.Scalar;
import org.opencv.core.Size;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.util.TestUtils;
import org.photonvision.vision.apriltag.AprilTagFamily;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
import org.photonvision.vision.calibration.CameraLensModel;
import org.photonvision.vision.calibration.JsonMatOfDouble;
import org.photonvision.vision.frame.Frame;
import org.photonvision.vision.frame.FrameStaticProperties;
import org.photonvision.vision.frame.FrameThresholdType;
import org.photonvision.vision.opencv.CVMat;
import org.photonvision.vision.pipeline.AprilTagPipelineSettings;
import org.wpilib.vision.apriltag.AprilTagDetection;

/** Tests how the native detector is configured. These use a fake detector and need no GPU. */
public class CudaDetectionPipeTest {
    private static class FakeDetector implements CudaDetectionPipe.NativeDetector {
        boolean available = true;
        boolean failCreate = false;
        boolean failDetect = false;
        final List<String> calls = new ArrayList<>();
        final List<GpuCameraModel> models = new ArrayList<>();

        @Override
        public boolean isAvailable() {
            return available;
        }

        @Override
        public long create(int width, int height) {
            calls.add("create " + width + "x" + height);
            if (failCreate) throw new RuntimeException("Out of memory");
            return 1;
        }

        @Override
        public void destroy(long handle) {
            calls.add("destroy");
        }

        @Override
        public void setCameraModel(long handle, GpuCameraModel model) {
            models.add(model);
        }

        @Override
        public AprilTagDetection[] detect(long handle, Mat image) {
            calls.add("detect " + image.cols() + "x" + image.rows());
            if (failDetect) throw new RuntimeException("CUDA error");
            return new AprilTagDetection[0];
        }
    }

    @BeforeAll
    public static void setup() {
        LoadJNI.loadLibraries();
    }

    private static void run(
            CudaDetectionPipe pipe, Mat image, CameraCalibrationCoefficients calibration) {
        var properties = new FrameStaticProperties(image.cols(), image.rows(), 70, calibration);
        var frame =
                new Frame(
                        0, new CVMat(), new CVMat(image), FrameThresholdType.GREYSCALE, properties);
        pipe.setParams(new AprilTagPipelineSettings());
        pipe.run(frame);
        frame.release();
    }

    private static Mat blank(int width, int height) {
        return new Mat(height, width, CvType.CV_8UC1, new Scalar(0));
    }

    @Test
    public void followsImageSize() {
        var fake = new FakeDetector();
        var pipe = new CudaDetectionPipe(fake);
        run(pipe, blank(1280, 720), null);
        run(pipe, blank(1280, 720), null);
        run(pipe, blank(640, 480), null);
        pipe.release();
        pipe.release();

        assertEquals(
                List.of(
                        "create 1280x720",
                        "detect 1280x720",
                        "detect 1280x720",
                        "detect 640x480",
                        "destroy"),
                fake.calls);
        assertEquals(
                List.of(
                        GpuCameraModel.uncalibrated(1280, 720),
                        GpuCameraModel.uncalibrated(640, 480)),
                fake.models);
    }

    @Test
    public void followsCalibration() {
        var fake = new FakeDetector();
        var pipe = new CudaDetectionPipe(fake);
        var calibration = TestUtils.get2020LifeCamCoeffs(false);

        run(pipe, blank(640, 480), null);
        run(pipe, blank(640, 480), calibration);
        run(pipe, blank(640, 480), calibration);
        // A stale calibration must not stay in use.
        run(pipe, blank(640, 480), null);

        var uncalibrated = GpuCameraModel.uncalibrated(640, 480);
        var calibrated = GpuCameraModel.fromCalibration(calibration);
        assertEquals(List.of(uncalibrated, calibrated, uncalibrated), fake.models);
    }

    private static CameraCalibrationCoefficients calibration(double... distortion) {
        return new CameraCalibrationCoefficients(
                new Size(640, 480),
                new JsonMatOfDouble(3, 3, new double[] {700, 0, 320, 0, 710, 240, 0, 0, 1}),
                new JsonMatOfDouble(1, distortion.length, distortion),
                new double[0],
                List.of(),
                new Size(),
                1,
                CameraLensModel.LENSMODEL_OPENCV,
                null);
    }

    @Test
    public void passesFiveTermDistortion() {
        // OpenCV's order is k1, k2, p1, p2, k3
        assertEquals(
                new GpuCameraModel(700, 320, 710, 240, 1, 2, 0.1, 0.2, 3, 0, 0, 0),
                GpuCameraModel.fromCalibration(calibration(1, 2, 0.1, 0.2, 3)));
    }

    @Test
    public void passesEightTermDistortion() {
        assertEquals(
                new GpuCameraModel(700, 320, 710, 240, 1, 2, 0.1, 0.2, 3, 4, 5, 6),
                GpuCameraModel.fromCalibration(calibration(1, 2, 0.1, 0.2, 3, 4, 5, 6)));
    }

    @Test
    public void reportsUnsupportedSettings() {
        var fake = new FakeDetector();
        var pipe = new CudaDetectionPipe(fake);
        var settings = new AprilTagPipelineSettings();

        settings.tagFamily = AprilTagFamily.kTag36h11;
        assertNull(pipe.unsupportedReason(settings));
        settings.tagFamily = AprilTagFamily.kTag16h5;
        assertNotNull(pipe.unsupportedReason(settings));

        settings.tagFamily = AprilTagFamily.kTag36h11;
        fake.available = false;
        assertNotNull(pipe.unsupportedReason(settings));

        fake.available = true;
        assertNull(pipe.unsupportedReason(settings));
    }

    @Test
    public void stopsUsingCudaAfterCreationFails() {
        var fake = new FakeDetector();
        fake.failCreate = true;
        var pipe = new CudaDetectionPipe(fake);
        run(pipe, blank(640, 480), null);
        assertNotNull(pipe.unsupportedReason(new AprilTagPipelineSettings()));
        pipe.release();
        assertEquals(List.of("create 640x480"), fake.calls);
    }

    @Test
    public void stopsUsingCudaAfterDetectionFails() {
        var fake = new FakeDetector();
        fake.failDetect = true;
        var pipe = new CudaDetectionPipe(fake);
        run(pipe, blank(640, 480), null);
        assertNotNull(pipe.unsupportedReason(new AprilTagPipelineSettings()));
        pipe.release();
        assertEquals(List.of("create 640x480", "detect 640x480", "destroy"), fake.calls);
    }
}
