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

#include "yolo_detector.h"

#include <cinttypes>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <NvOnnxParser.h>
#include <unistd.h>

#include "preprocess.h"

namespace photon::tensorrt {
namespace {

class StdoutLogger : public nvinfer1::ILogger {
 public:
  void log(Severity severity, const char* message) noexcept override {
    if (severity <= Severity::kWARNING) {
      std::cout << "TensorRT: " << message << std::endl;
    }
  }
};

StdoutLogger logger;

void CheckCuda(cudaError_t error, const char* action) {
  if (error != cudaSuccess) {
    throw std::runtime_error(std::string{action} + ": " +
                             cudaGetErrorString(error));
  }
}

std::string ToString(const nvinfer1::Dims& dims) {
  std::ostringstream out;
  out << "[";
  for (int i = 0; i < dims.nbDims; ++i) {
    out << (i ? ", " : "") << dims.d[i];
  }
  out << "]";
  return out.str();
}

std::vector<char> ReadFile(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file),
          std::istreambuf_iterator<char>()};
}

void WriteFileAtomically(const std::string& path,
                         const std::vector<char>& data) {
  // Rename into place, so that a power cut can't leave a partial file under the
  // final name
  const std::string temporary = path + ".tmp" + std::to_string(getpid());
  std::error_code error;
  {
    std::ofstream file(temporary, std::ios::binary);
    file.write(data.data(), static_cast<std::streamsize>(data.size()));
    file.close();
    if (!file) {
      std::cout << "TensorRT: could not write " << temporary << std::endl;
      std::filesystem::remove(temporary, error);
      return;
    }
  }
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::cout << "TensorRT: could not write " << path << ": " << error.message()
              << std::endl;
  }
}

/** 64-bit FNV-1a. */
uint64_t Hash(const char* data, size_t size,
              uint64_t hash = 14695981039346656037ULL) {
  for (size_t i = 0; i < size; ++i) {
    hash = (hash ^ static_cast<uint8_t>(data[i])) * 1099511628211ULL;
  }
  return hash;
}

/**
 * Names the compiled engine after everything it depends on: a compiled engine
 * only works with the TensorRT version and GPU that built it, so a JetPack
 * update has to compile the model again.
 */
std::string EnginePath(const std::string& cacheDir,
                       const std::vector<char>& onnx, int width, int height) {
  cudaDeviceProp gpu{};
  CheckCuda(cudaGetDeviceProperties(&gpu, 0), "Could not query the GPU");
  std::ostringstream key;
  key << width << "x" << height << "|" << getInferLibVersion() << "|"
      << gpu.name << "|" << gpu.major << "." << gpu.minor << "|"
      << gpu.multiProcessorCount;
  const std::string keyString = key.str();
  const uint64_t hash =
      Hash(keyString.data(), keyString.size(), Hash(onnx.data(), onnx.size()));
  char name[32];
  std::snprintf(name, sizeof(name), "%016" PRIx64 ".engine", hash);
  return cacheDir + "/" + name;
}

std::vector<char> CompileEngine(const std::vector<char>& onnx, int width,
                                int height) {
  std::unique_ptr<nvinfer1::IBuilder> builder{
      nvinfer1::createInferBuilder(logger)};
  if (!builder) {
    throw std::runtime_error("Could not create the TensorRT builder");
  }
  std::unique_ptr<nvinfer1::INetworkDefinition> network{
      builder->createNetworkV2(0)};
  std::unique_ptr<nvonnxparser::IParser> parser{
      nvonnxparser::createParser(*network, logger)};
  if (!parser || !parser->parse(onnx.data(), onnx.size())) {
    throw std::runtime_error(
        "The file is not an ONNX model that TensorRT can read");
  }

  if (network->getNbInputs() != 1 || network->getNbOutputs() != 1) {
    throw std::runtime_error("The model must have one input and one output");
  }
  auto* input = network->getInput(0);
  const auto dims = input->getDimensions();
  const nvinfer1::Dims4 wanted{1, 3, height, width};
  bool dynamic = false;
  bool matches = dims.nbDims == 4;
  for (int i = 0; matches && i < 4; ++i) {
    dynamic |= dims.d[i] < 0;
    matches = dims.d[i] < 0 || dims.d[i] == wanted.d[i];
  }
  if (!matches) {
    throw std::runtime_error("The model input is " + ToString(dims) + ", but " +
                             ToString(wanted) + " was expected");
  }

  std::unique_ptr<nvinfer1::IBuilderConfig> config{
      builder->createBuilderConfig()};
  if (dynamic) {
    auto* profile = builder->createOptimizationProfile();
    for (auto selector : {nvinfer1::OptProfileSelector::kMIN,
                          nvinfer1::OptProfileSelector::kOPT,
                          nvinfer1::OptProfileSelector::kMAX}) {
      profile->setDimensions(input->getName(), selector, wanted);
    }
    config->addOptimizationProfile(profile);
  }
#if NV_TENSORRT_MAJOR < 11
  // Half precision, about twice as fast. The input and output tensors stay
  // 32-bit. TensorRT 11 removed this flag and takes the precision from the
  // model instead.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
  config->setFlag(nvinfer1::BuilderFlag::kFP16);
#pragma GCC diagnostic pop
#endif

  std::cout << "TensorRT: compiling the model for this GPU. This takes a few "
               "minutes, once."
            << std::endl;
  std::unique_ptr<nvinfer1::IHostMemory> engine{
      builder->buildSerializedNetwork(*network, *config)};
  if (!engine) {
    throw std::runtime_error(
        "TensorRT could not compile the model for this GPU");
  }
  const char* data = static_cast<const char*>(engine->data());
  return {data, data + engine->size()};
}

}  // namespace

YoloDetector::YoloDetector(const std::string& onnxPath,
                           const std::string& cacheDir, int width, int height,
                           int classes)
    : m_width{width}, m_height{height}, m_classes{classes} {
  const auto onnx = ReadFile(onnxPath);
  if (onnx.empty()) {
    throw std::runtime_error("Could not read " + onnxPath);
  }
  const std::string enginePath = EnginePath(cacheDir, onnx, width, height);

  auto engineData = ReadFile(enginePath);
  if (engineData.empty() || !LoadEngine(engineData)) {
    engineData = CompileEngine(onnx, width, height);
    if (!LoadEngine(engineData)) {
      throw std::runtime_error("Could not load the compiled model");
    }
    std::error_code error;
    std::filesystem::create_directories(cacheDir, error);
    WriteFileAtomically(enginePath, engineData);
  }

  // The destructor doesn't run if the constructor throws
  try {
    PrepareInference();
  } catch (...) {
    FreeGpuResources();
    throw;
  }
}

YoloDetector::~YoloDetector() { FreeGpuResources(); }

void YoloDetector::FreeGpuResources() {
  if (m_stream) {
    cudaStreamSynchronize(m_stream);
  }
  m_context.reset();
  cudaFree(m_deviceBgr);
  cudaFree(m_deviceInput);
  cudaFree(m_deviceOutput);
  if (m_stream) {
    cudaStreamDestroy(m_stream);
  }
}

bool YoloDetector::LoadEngine(const std::vector<char>& engineData) {
  if (!m_runtime) {
    m_runtime.reset(nvinfer1::createInferRuntime(logger));
  }
  if (!m_runtime) {
    throw std::runtime_error("Could not create the TensorRT runtime");
  }
  m_engine.reset(
      m_runtime->deserializeCudaEngine(engineData.data(), engineData.size()));
  return m_engine != nullptr;
}

void YoloDetector::PrepareInference() {
  m_context.reset(m_engine->createExecutionContext());
  if (!m_context) {
    throw std::runtime_error("Could not create the TensorRT execution context");
  }

  const char* inputName = nullptr;
  const char* outputName = nullptr;
  for (int i = 0; i < m_engine->getNbIOTensors(); ++i) {
    const char* name = m_engine->getIOTensorName(i);
    if (m_engine->getTensorDataType(name) != nvinfer1::DataType::kFLOAT) {
      throw std::runtime_error(
          "The model must be exported with 32-bit float inputs and outputs");
    }
    const bool isInput =
        m_engine->getTensorIOMode(name) == nvinfer1::TensorIOMode::kINPUT;
    (isInput ? inputName : outputName) = name;
  }
  if (!inputName || !outputName ||
      !m_context->setInputShape(inputName,
                                nvinfer1::Dims4{1, 3, m_height, m_width})) {
    throw std::runtime_error("The model does not take the expected input");
  }

  const auto outputDims = m_context->getTensorShape(outputName);
  if (outputDims.nbDims != 3 || outputDims.d[0] != 1 || outputDims.d[1] < 5 ||
      outputDims.d[2] <= outputDims.d[1]) {
    throw std::runtime_error(
        "The model output is " + ToString(outputDims) +
        ", not a YOLOv8 or YOLO11 detection head. Export it without NMS.");
  }
  if (outputDims.d[1] != 4 + m_classes) {
    throw std::runtime_error(
        "The model has " + std::to_string(outputDims.d[1] - 4) +
        " classes, but " + std::to_string(m_classes) + " labels were given");
  }
  m_anchors = static_cast<int>(outputDims.d[2]);

  const size_t pixels = static_cast<size_t>(m_width) * m_height;
  m_hostOutput.resize(static_cast<size_t>(4 + m_classes) * m_anchors);
  const size_t outputBytes = m_hostOutput.size() * sizeof(float);
  CheckCuda(cudaStreamCreate(&m_stream), "Could not create a CUDA stream");
  CheckCuda(cudaMalloc(&m_deviceBgr, 3 * pixels),
            "Could not allocate GPU memory");
  CheckCuda(cudaMalloc(&m_deviceInput, 3 * pixels * sizeof(float)),
            "Could not allocate GPU memory");
  CheckCuda(cudaMalloc(&m_deviceOutput, outputBytes),
            "Could not allocate GPU memory");
  if (!m_context->setTensorAddress(inputName, m_deviceInput) ||
      !m_context->setTensorAddress(outputName, m_deviceOutput)) {
    throw std::runtime_error("Could not bind the model input and output");
  }
}

std::vector<Detection> YoloDetector::Detect(const uint8_t* bgr, size_t stride,
                                            float boxThreshold,
                                            float nmsThreshold) {
  const size_t rowBytes = static_cast<size_t>(m_width) * 3;
  CheckCuda(cudaMemcpy2DAsync(m_deviceBgr, rowBytes, bgr, stride, rowBytes,
                              m_height, cudaMemcpyHostToDevice, m_stream),
            "Could not copy the image to the GPU");
  CheckCuda(
      BgrToPlanarRgb(m_deviceBgr, m_width, m_height, m_deviceInput, m_stream),
      "Could not convert the image");
  if (!m_context->enqueueV3(m_stream)) {
    throw std::runtime_error("TensorRT could not run the model");
  }
  CheckCuda(cudaMemcpyAsync(m_hostOutput.data(), m_deviceOutput,
                            m_hostOutput.size() * sizeof(float),
                            cudaMemcpyDeviceToHost, m_stream),
            "Could not copy the result from the GPU");
  CheckCuda(cudaStreamSynchronize(m_stream), "Inference failed");
  return DecodeYolo(m_hostOutput.data(), m_classes, m_anchors, boxThreshold,
                    nmsThreshold);
}

}  // namespace photon::tensorrt
