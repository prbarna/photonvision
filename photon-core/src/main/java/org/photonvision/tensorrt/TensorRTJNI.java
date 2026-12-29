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

package org.photonvision.tensorrt;

/**
 * Bindings to libphoton_tensorrt_jni.so, whose source is in <code>tensorrt-jni/</code>. It links
 * against the CUDA and TensorRT libraries of the Jetson it was built on, so it is installed on the
 * Jetson and not shipped in the JAR.
 */
public class TensorRTJNI {
    private TensorRTJNI() {}

    /** The number of values that {@link #detect} returns for each detection. */
    public static final int VALUES_PER_DETECTION = 6;

    /**
     * Loads a YOLOv8 or YOLO11 ONNX model onto the GPU. The first load of a model on a given Jetson
     * compiles it, which takes minutes. Later loads use the copy in the cache directory.
     *
     * @param onnxPath The path to the model.
     * @param cacheDir Where to keep compiled models. Created if it does not exist.
     * @param width The width of the model input.
     * @param height The height of the model input.
     * @param classes The number of classes that the model must have.
     * @return A pointer to the native detector, which must be passed to {@link #destroy}.
     * @throws RuntimeException if the model could not be loaded.
     */
    public static native long create(
            String onnxPath, String cacheDir, int width, int height, int classes);

    /**
     * Frees a detector.
     *
     * @param ptr The detector, which must not be used again.
     */
    public static native void destroy(long ptr);

    /**
     * Detects objects.
     *
     * @param ptr The detector.
     * @param bgrData The address of an 8-bit BGR image of the same size as the model input.
     * @param stride The number of bytes from one image row to the next.
     * @param boxThreshold The minimum confidence.
     * @param nmsThreshold The IoU above which overlapping boxes of a class are merged.
     * @return For each detection, best first: center x, center y, width, height, class index and
     *     confidence. Lengths are in pixels of the given image.
     * @throws RuntimeException if inference failed.
     */
    public static native float[] detect(
            long ptr, long bgrData, long stride, double boxThreshold, double nmsThreshold);
}
