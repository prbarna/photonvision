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

package org.photonvision.vision.objects;

import static org.junit.jupiter.api.Assertions.assertDoesNotThrow;
import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.List;
import org.junit.jupiter.api.BeforeAll;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Version;
import org.photonvision.common.configuration.NeuralNetworkModelsSettings.ModelProperties;

/** Covers what runs without a Jetson. Inference itself needs the native library and a GPU. */
public class TensorRTModelTest {
    @TempDir Path tempDir;

    @BeforeAll
    static void loadLibraries() {
        LoadJNI.loadLibraries();
    }

    private ModelProperties properties(Family family, Version version, int width)
            throws IOException {
        Path path = tempDir.resolve("model.onnx");
        if (!Files.exists(path)) {
            Files.createFile(path);
        }
        return new ModelProperties(path, "model", List.of("Fuel"), width, 640, family, version);
    }

    @Test
    void acceptsSupportedModels() {
        assertDoesNotThrow(
                () -> new TensorRTModel(properties(Family.TENSORRT, Version.YOLOV8, 640)));
        assertDoesNotThrow(
                () -> new TensorRTModel(properties(Family.TENSORRT, Version.YOLOV11, 640)));
    }

    @Test
    void rejectsUnsupportedModels() {
        assertThrows(
                IllegalArgumentException.class,
                () -> new TensorRTModel(properties(Family.TENSORRT, Version.YOLOV5, 640)));
        assertThrows(
                IllegalArgumentException.class,
                () -> new TensorRTModel(properties(Family.RKNN, Version.YOLOV8, 640)));
        assertThrows(
                IllegalArgumentException.class,
                () -> new TensorRTModel(properties(Family.TENSORRT, Version.YOLOV8, 0)));
    }

    @Test
    void loadingWithoutTheNativeLibraryExplainsWhy() throws IOException {
        var model = new TensorRTModel(properties(Family.TENSORRT, Version.YOLOV8, 640));
        // Must be a RuntimeException, which the import request reports to the user
        var e = assertThrows(RuntimeException.class, model::load);
        assertTrue(e.getMessage().contains("tensorrt-jni"));
    }

    @Test
    void unpacksDetections() {
        var results =
                TensorRTObjectDetector.toPipeResults(
                        new float[] {100, 50, 20, 10, 2, 0.75f, 300, 200, 8, 6, 0, 0.5f});

        assertEquals(2, results.size());
        assertEquals(100, results.get(0).bbox().center.x);
        assertEquals(50, results.get(0).bbox().center.y);
        assertEquals(20, results.get(0).bbox().size.width);
        assertEquals(10, results.get(0).bbox().size.height);
        assertEquals(2, results.get(0).classIdx());
        assertEquals(0.75, results.get(0).confidence());
        assertEquals(0, results.get(1).classIdx());
        assertTrue(TensorRTObjectDetector.toPipeResults(new float[0]).isEmpty());
    }
}
