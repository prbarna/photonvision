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
import static org.junit.jupiter.api.Assertions.assertNotEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.ArrayList;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.opencv.calib3d.Calib3d;
import org.opencv.core.CvType;
import org.opencv.core.Mat;
import org.opencv.core.MatOfDouble;
import org.opencv.core.MatOfPoint2f;
import org.opencv.core.MatOfPoint3f;
import org.opencv.core.Point;
import org.opencv.core.Point3;
import org.opencv.core.Scalar;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.util.TestUtils;
import org.photonvision.vision.apriltag.AprilTagFamily;
import org.photonvision.vision.calibration.CameraCalibrationCoefficients;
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
        final List<String> calls = new ArrayList<>();
        final List<GpuCameraModel> models = new ArrayList<>();

        @Override
        public boolean isAvailable() {
            return available;
        }

        @Override
        public long create(int width, int height) {
            calls.add("create " + width + "x" + height);
            return failCreate ? -1 : 0;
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
            assertTrue(image.isContinuous());
            calls.add("detect " + image.cols() + "x" + image.rows());
            return null;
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
                        "destroy",
                        "create 640x480",
                        "detect 640x480",
                        "destroy"),
                fake.calls);
    }

    @Test
    public void copiesNonContinuousImages() {
        var fake = new FakeDetector();
        var parent = blank(1280, 720);
        // The fake detector asserts that the image it is given is continuous.
        run(new CudaDetectionPipe(fake), parent.submat(0, 480, 0, 640), null);
        parent.release();
        assertEquals(List.of("create 640x480", "detect 640x480"), fake.calls);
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

        double[] intrinsics = calibration.getIntrinsicsArr();
        double[] dist = calibration.getDistCoeffsArr();
        var uncalibrated = new GpuCameraModel(640, 320, 640, 240, 0, 0, 0, 0, 0);
        var calibrated =
                new GpuCameraModel(
                        intrinsics[0],
                        intrinsics[2],
                        intrinsics[4],
                        intrinsics[5],
                        dist[0],
                        dist[1],
                        dist[2],
                        dist[3],
                        dist[4]);
        assertEquals(List.of(uncalibrated, calibrated, uncalibrated), fake.models);
    }

    @Test
    public void approximatesEightTermDistortion() {
        var calibration = TestUtils.get2023LifeCamCoeffs(false);
        assertEquals(8, calibration.getDistCoeffsArr().length);
        assertNotEquals(0, calibration.getDistCoeffsArr()[5]);
        var model = GpuCameraModel.fromCalibration(calibration, 1280, 720);

        var points = new ArrayList<Point3>();
        for (double x = -0.6; x <= 0.6; x += 0.02) {
            for (double y = -0.4; y <= 0.4; y += 0.02) {
                points.add(new Point3(x, y, 1));
            }
        }
        var intrinsics = calibration.getCameraIntrinsicsMat();
        var expected = project(points, intrinsics, calibration.getDistCoeffsMat());
        var actual =
                project(
                        points,
                        intrinsics,
                        new MatOfDouble(
                                model.k1(), model.k2(), model.p1(), model.p2(), model.k3()));

        int compared = 0;
        for (int i = 0; i < expected.length; i++) {
            var p = expected[i];
            if (p.x < 0 || p.x > 1280 || p.y < 0 || p.y > 720) continue;
            compared++;
            assertEquals(0, Math.hypot(p.x - actual[i].x, p.y - actual[i].y), 0.25, p.toString());
        }
        assertTrue(compared > 1000);
    }

    private static Point[] project(List<Point3> points, Mat intrinsics, MatOfDouble distortion) {
        var objectPoints = new MatOfPoint3f(points.toArray(new Point3[0]));
        var imagePoints = new MatOfPoint2f();
        var zero = Mat.zeros(3, 1, CvType.CV_64FC1);
        Calib3d.projectPoints(objectPoints, zero, zero, intrinsics, distortion, imagePoints);
        var result = imagePoints.toArray();
        objectPoints.release();
        imagePoints.release();
        zero.release();
        return result;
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
        fake.failCreate = true;
        run(pipe, blank(640, 480), null);
        assertNotNull(pipe.unsupportedReason(settings));
        assertEquals(List.of("create 640x480"), fake.calls);
    }
}
