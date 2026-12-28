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

// The engine cache and the TensorRT calls follow Spectrum 3847's trt_yolo.cu
// (GPL-3.0), https://github.com/Spectrum3847/SpectrumJetson

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <NvInfer.h>
#include <cuda_runtime.h>

#include "yolo_decode.h"

namespace photon::tensorrt {

/** Runs one YOLO model on the GPU. Not thread safe. Every method throws
 * std::runtime_error. */
class YoloDetector {
 public:
  /**
   * Loads an ONNX model. The first load on a given Jetson compiles it for that
   * GPU, which takes minutes, and saves the result in cacheDir for later loads.
   */
  YoloDetector(const std::string& onnxPath, const std::string& cacheDir,
               int width, int height, int classes);
  ~YoloDetector();

  YoloDetector(const YoloDetector&) = delete;
  YoloDetector& operator=(const YoloDetector&) = delete;

  /** Detects objects in a BGR image that is already the size of the network
   * input. */
  std::vector<Detection> Detect(const uint8_t* bgr, size_t stride,
                                float boxThreshold, float nmsThreshold);

 private:
  bool LoadEngine(const std::vector<char>& engineData);
  void PrepareInference();
  void FreeGpuResources();

  int m_width;
  int m_height;
  int m_classes;
  int m_anchors = 0;

  // Destroyed in reverse order: the context, then the engine, then the runtime
  std::unique_ptr<nvinfer1::IRuntime> m_runtime;
  std::unique_ptr<nvinfer1::ICudaEngine> m_engine;
  std::unique_ptr<nvinfer1::IExecutionContext> m_context;

  cudaStream_t m_stream = nullptr;
  uint8_t* m_deviceBgr = nullptr;
  float* m_deviceInput = nullptr;
  float* m_deviceOutput = nullptr;
  std::vector<float> m_hostOutput;
};

}  // namespace photon::tensorrt
