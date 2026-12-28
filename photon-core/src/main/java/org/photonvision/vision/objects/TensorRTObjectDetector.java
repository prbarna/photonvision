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

import java.awt.Color;
import java.lang.ref.Cleaner;
import java.lang.ref.Cleaner.Cleanable;
import java.util.ArrayList;
import java.util.List;
import org.opencv.core.Mat;
import org.opencv.core.Point;
import org.opencv.core.RotatedRect;
import org.opencv.core.Size;
import org.photonvision.common.LoadJNI;
import org.photonvision.common.LoadJNI.JNITypes;
import org.photonvision.common.configuration.ConfigProvider;
import org.photonvision.common.logging.LogGroup;
import org.photonvision.common.logging.Logger;
import org.photonvision.common.util.ColorHelper;
import org.photonvision.tensorrt.TensorRTJNI;
import org.photonvision.vision.pipe.impl.NeuralNetworkPipeResult;

/** Manages an object detector using the TensorRT backend. */
public class TensorRTObjectDetector implements ObjectDetector {
    private static final Logger logger = new Logger(TensorRTObjectDetector.class, LogGroup.General);

    private static final Cleaner cleaner = Cleaner.create();

    private static Runnable cleanupAction(long ptr) {
        return () -> TensorRTJNI.destroy(ptr);
    }

    private final Cleanable cleanable;

    /** Pointer to the native object */
    private final long ptr;

    private boolean released = false;

    private final TensorRTModel model;

    private final Size inputSize;

    private final Mat letterboxed = new Mat();

    /**
     * Creates a new TensorRT detector from the given model. The first time that a model is loaded
     * on a Jetson, this compiles it for the GPU, which takes minutes.
     *
     * @param model The model to create the detector from.
     */
    public TensorRTObjectDetector(TensorRTModel model) {
        this.model = model;
        this.inputSize =
                new Size(model.properties.resolutionWidth(), model.properties.resolutionHeight());

        if (!LoadJNI.hasLoaded(JNITypes.TENSORRT_DETECTOR)) {
            throw new RuntimeException(
                    "The TensorRT library is not loaded. Build and install it from tensorrt-jni, then restart PhotonVision.");
        }

        // Next to the models folder and not in it, because these files only work on this device and
        // the whole models folder gets exported
        var cacheDir =
                ConfigProvider.getInstance()
                        .getModelsDirectory()
                        .toPath()
                        .toAbsolutePath()
                        .resolveSibling("tensorrt-cache");

        logger.info(
                "Loading "
                        + model.modelFile.getName()
                        + ". If it is new to this device, compiling it takes a few minutes.");
        try {
            ptr =
                    TensorRTJNI.create(
                            model.modelFile.getPath(),
                            cacheDir.toString(),
                            model.properties.resolutionWidth(),
                            model.properties.resolutionHeight(),
                            model.properties.labels().size());
        } catch (RuntimeException e) {
            logger.error("Failed to create detector from path " + model.modelFile.getPath(), e);
            throw e;
        }

        logger.debug("Created detector for model " + model.modelFile.getName());

        // Register the cleaner to release the detector when it goes out of scope
        cleanable = cleaner.register(this, cleanupAction(ptr));
    }

    /** Returns the model in use by this detector. */
    @Override
    public TensorRTModel getModel() {
        return model;
    }

    /**
     * Returns the classes that the detector can detect
     *
     * @return The classes
     */
    @Override
    public List<String> getClasses() {
        return model.properties.labels();
    }

    /**
     * Detects objects in the given input image using the TensorRT detector.
     *
     * @param in The input image to perform object detection on.
     * @param nmsThresh The threshold value for non-maximum suppression.
     * @param boxThresh The threshold value for bounding box detection.
     * @return The detected objects, or an empty list if the detector has been released.
     */
    @Override
    public synchronized List<NeuralNetworkPipeResult> detect(
            Mat in, double nmsThresh, double boxThresh) {
        if (released) {
            logger.error("Detector has been released! Model: " + model.modelFile.getName());
            return List.of();
        }

        // Resize the frame to the input size of the model
        Letterbox scale =
                Letterbox.letterbox(
                        in, letterboxed, this.inputSize, ColorHelper.colorToScalar(Color.GRAY));
        if (!letterboxed.size().equals(this.inputSize)) {
            throw new RuntimeException("Letterboxed frame is not the right size!");
        }

        float[] results =
                TensorRTJNI.detect(
                        ptr, letterboxed.dataAddr(), letterboxed.step1(), boxThresh, nmsThresh);

        return scale.resizeDetections(toPipeResults(results));
    }

    /** Unpacks the array that {@link TensorRTJNI#detect} returns. */
    static List<NeuralNetworkPipeResult> toPipeResults(float[] results) {
        var detections =
                new ArrayList<NeuralNetworkPipeResult>(
                        results.length / TensorRTJNI.VALUES_PER_DETECTION);
        for (int i = 0; i < results.length; i += TensorRTJNI.VALUES_PER_DETECTION) {
            detections.add(
                    new NeuralNetworkPipeResult(
                            new RotatedRect(
                                    new Point(results[i], results[i + 1]),
                                    new Size(results[i + 2], results[i + 3]),
                                    0),
                            (int) results[i + 4],
                            results[i + 5]));
        }
        return detections;
    }

    /** Thread-safe method to release the detector. */
    @Override
    public synchronized void release() {
        released = true;
        cleanable.clean();
        letterboxed.release();
    }
}
