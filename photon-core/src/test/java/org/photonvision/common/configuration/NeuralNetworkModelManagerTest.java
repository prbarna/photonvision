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

package org.photonvision.common.configuration;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertTrue;

import java.util.HashMap;
import java.util.List;
import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.photonvision.common.configuration.NeuralNetworkModelManager.Family;
import org.photonvision.common.hardware.Platform;

public class NeuralNetworkModelManagerTest {
    private final Platform originalPlatform = Platform.getCurrentPlatform();

    @AfterEach
    void restorePlatform() {
        Platform.overridePlatform(originalPlatform);
        NeuralNetworkModelManager.getInstance(true);
    }

    @Test
    void jetsonUsesTensorRTAndStartsWithoutModels() {
        Platform.overridePlatform(Platform.LINUX_JETSON);
        var manager = NeuralNetworkModelManager.getInstance(true);
        assertEquals(List.of(Family.TENSORRT.toString()), manager.getSupportedBackends());

        // What discoverModels leaves behind when the models folder has no .onnx files
        manager.models = new HashMap<>();
        assertTrue(manager.getDefaultModel().isEmpty());
    }
}
