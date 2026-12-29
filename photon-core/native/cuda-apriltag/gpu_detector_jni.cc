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

// JNI bridge between org.photonvision.jni.GpuDetectorJNI and the CUDA AprilTag detector from
// RealtimeRoboticsGroup/aos (frc/orin).
//
// This links neither WPILib nor OpenCV. PhotonVision has its own copies of both in the JVM, and a
// second copy built with other options could clash with them.

#include <jni.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "frc/orin/apriltag.h"
#include "third_party/apriltag/apriltag.h"
#include "third_party/apriltag/common/workerpool.h"
#include "third_party/apriltag/tag36h11.h"

namespace {

using frc::apriltag::CameraMatrix;
using frc::apriltag::DistCoeffs;
using frc::apriltag::GpuDetector;

// The GPU detector aborts the process unless both dimensions are multiples of this.
constexpr int kSizeMultiple = 8;

constexpr int kDecodeThreads = 4;

// Same as WPILib's default, so that the hamming distance setting means the same as on the CPU.
constexpr int kBitsCorrected = 2;

jclass detection_class = nullptr;
jmethodID detection_constructor = nullptr;

int RoundUp(int size) {
  return (size + kSizeMultiple - 1) / kSizeMultiple * kSizeMultiple;
}

struct FamilyDeleter {
  void operator()(apriltag_family_t* family) const { tag36h11_destroy(family); }
};
struct DetectorDeleter {
  void operator()(apriltag_detector_t* detector) const {
    apriltag_detector_destroy(detector);
  }
};

class Detector {
 public:
  Detector(int width, int height)
      : family_(tag36h11_create()), cpu_detector_(apriltag_detector_create()) {
    apriltag_detector_add_family_bits(cpu_detector_.get(), family_.get(), kBitsCorrected);
    // The GPU detector supports no other decimation.
    cpu_detector_->quad_decimate = 2;
    cpu_detector_->nthreads = kDecodeThreads;
    cpu_detector_->wp = workerpool_create(kDecodeThreads);
    cpu_detector_->qtp.min_white_black_diff = 5;
    Resize(width, height);
  }

  void SetCalibration(const CameraMatrix& camera_matrix, const DistCoeffs& dist_coeffs) {
    std::lock_guard lock(mutex_);
    camera_matrix_ = camera_matrix;
    dist_coeffs_ = dist_coeffs;
    if (gpu_detector_) {
      gpu_detector_->SetCameraMatrix(camera_matrix_);
      gpu_detector_->SetDistortionCoefficients(dist_coeffs_);
    }
  }

  jobjectArray Detect(JNIEnv* env, const uint8_t* data, int width, int height, int64_t stride) {
    std::lock_guard lock(mutex_);
    if (!gpu_detector_ || width != width_ || height != height_) Resize(width, height);

    try {
      gpu_detector_->Detect(Pack(data, stride), nullptr);
    } catch (...) {
      // Its CUDA state is unknown now. The next frame starts with a new one.
      gpu_detector_.reset();
      throw;
    }
    return ToJava(env, gpu_detector_->Detections());
  }

 private:
  void Resize(int width, int height) {
    // Free the old buffers first: the GPU shares its memory with the CPU on a Jetson.
    gpu_detector_.reset();
    width_ = width;
    height_ = height;
    gpu_detector_ = std::make_unique<GpuDetector>(RoundUp(width), RoundUp(height),
                                                  cpu_detector_.get(), camera_matrix_, dist_coeffs_,
                                                  frc::vision::ImageFormat::MONO8);
  }

  // Returns the image without gaps between rows and with both dimensions rounded up. Extra pixels go
  // on the right and bottom, so coordinates don't change, and repeat the edge to add no new edges.
  const uint8_t* Pack(const uint8_t* data, int64_t stride) {
    const int packed_width = RoundUp(width_);
    const int packed_height = RoundUp(height_);
    if (packed_width == width_ && packed_height == height_ && stride == width_) return data;

    packed_.resize(static_cast<size_t>(packed_width) * packed_height);
    for (int y = 0; y < packed_height; ++y) {
      const uint8_t* from = data + std::min(y, height_ - 1) * stride;
      uint8_t* to = packed_.data() + static_cast<size_t>(y) * packed_width;
      std::memcpy(to, from, width_);
      std::memset(to + width_, from[width_ - 1], packed_width - width_);
    }
    return packed_.data();
  }

  static jobjectArray ToJava(JNIEnv* env, const zarray_t* detections) {
    const int count = zarray_size(detections);
    jobjectArray result = env->NewObjectArray(count, detection_class, nullptr);
    if (!result) return nullptr;

    for (int i = 0; i < count; ++i) {
      apriltag_detection_t* detection;
      zarray_get(detections, i, &detection);

      jstring family = env->NewStringUTF(detection->family->name);
      jdoubleArray homography = env->NewDoubleArray(9);
      jdoubleArray corners = env->NewDoubleArray(8);
      if (!family || !homography || !corners) return nullptr;
      env->SetDoubleArrayRegion(homography, 0, 9, detection->H->data);
      env->SetDoubleArrayRegion(corners, 0, 8, &detection->p[0][0]);

      jobject object = env->NewObject(
          detection_class, detection_constructor, family, static_cast<jint>(detection->id),
          static_cast<jint>(detection->hamming), static_cast<jfloat>(detection->decision_margin),
          homography, detection->c[0], detection->c[1], corners);
      if (!object) return nullptr;
      env->SetObjectArrayElement(result, i, object);

      env->DeleteLocalRef(object);
      env->DeleteLocalRef(corners);
      env->DeleteLocalRef(homography);
      env->DeleteLocalRef(family);
    }
    return result;
  }

  std::mutex mutex_;
  int width_ = 0;
  int height_ = 0;
  // No lens distortion until SetCalibration is called.
  CameraMatrix camera_matrix_{.fx = 1, .cx = 0, .fy = 1, .cy = 0};
  DistCoeffs dist_coeffs_{.num_params = 5};
  std::vector<uint8_t> packed_;
  // Destroyed in reverse order: the GPU detector uses the CPU detector, which uses the family.
  std::unique_ptr<apriltag_family_t, FamilyDeleter> family_;
  std::unique_ptr<apriltag_detector_t, DetectorDeleter> cpu_detector_;
  std::unique_ptr<GpuDetector> gpu_detector_;
};

// Handles are never reused, so a stale one is an error rather than another camera's detector.
std::mutex detectors_mutex;
std::unordered_map<jlong, std::shared_ptr<Detector>> detectors;
jlong next_handle = 1;

std::shared_ptr<Detector> Find(jlong handle) {
  std::lock_guard lock(detectors_mutex);
  auto it = detectors.find(handle);
  if (it == detectors.end()) {
    throw std::invalid_argument("No CUDA AprilTag detector with handle " + std::to_string(handle));
  }
  return it->second;
}

// Runs the function, turning a C++ exception into a Java RuntimeException.
template <typename Function, typename Result>
Result Guard(JNIEnv* env, Result on_error, Function function) {
  std::string error;
  try {
    return function();
  } catch (const std::exception& e) {
    error = e.what();
  } catch (...) {
    error = "Unknown error in the CUDA AprilTag detector";
  }
  if (!env->ExceptionCheck()) {
    env->ThrowNew(env->FindClass("java/lang/RuntimeException"), error.c_str());
  }
  return on_error;
}

}  // namespace

extern "C" {

JNIEXPORT jint JNICALL JNI_OnLoad(JavaVM* vm, void*) {
  JNIEnv* env;
  if (vm->GetEnv(reinterpret_cast<void**>(&env), JNI_VERSION_1_6) != JNI_OK) return JNI_ERR;

  jclass local = env->FindClass("org/wpilib/vision/apriltag/AprilTagDetection");
  if (!local) return JNI_ERR;
  detection_class = static_cast<jclass>(env->NewGlobalRef(local));
  detection_constructor =
      env->GetMethodID(detection_class, "<init>", "(Ljava/lang/String;IIF[DDD[D)V");
  return detection_constructor ? JNI_VERSION_1_6 : JNI_ERR;
}

JNIEXPORT jint JNICALL Java_org_photonvision_jni_GpuDetectorJNI_getDeviceCount(JNIEnv*, jclass) {
  int count = 0;
  return cudaGetDeviceCount(&count) == cudaSuccess ? count : 0;
}

JNIEXPORT jlong JNICALL Java_org_photonvision_jni_GpuDetectorJNI_createGpuDetector(JNIEnv* env,
                                                                                   jclass,
                                                                                   jint width,
                                                                                   jint height) {
  return Guard(env, jlong{-1}, [&]() -> jlong {
    if (width <= 0 || height <= 0) throw std::invalid_argument("Image size must be positive");
    auto detector = std::make_shared<Detector>(width, height);
    std::lock_guard lock(detectors_mutex);
    detectors.emplace(next_handle, std::move(detector));
    return next_handle++;
  });
}

JNIEXPORT void JNICALL
Java_org_photonvision_jni_GpuDetectorJNI_destroyGpuDetector(JNIEnv*, jclass, jlong handle) {
  std::shared_ptr<Detector> detector;
  {
    std::lock_guard lock(detectors_mutex);
    auto it = detectors.find(handle);
    if (it == detectors.end()) return;
    detector = std::move(it->second);
    detectors.erase(it);
  }
  // Freed here, or once a detection still running on another thread finishes.
}

JNIEXPORT void JNICALL Java_org_photonvision_jni_GpuDetectorJNI_setparams(
    JNIEnv* env, jclass, jlong handle, jdouble fx, jdouble cx, jdouble fy, jdouble cy, jdouble k1,
    jdouble k2, jdouble p1, jdouble p2, jdouble k3, jdouble k4, jdouble k5, jdouble k6) {
  Guard(env, 0, [&] {
    Find(handle)->SetCalibration(
        CameraMatrix{.fx = fx, .cx = cx, .fy = fy, .cy = cy},
        DistCoeffs{.k1 = k1,
                   .k2 = k2,
                   .p1 = p1,
                   .p2 = p2,
                   .k3 = k3,
                   .k4 = k4,
                   .k5 = k5,
                   .k6 = k6,
                   .num_params = k4 == 0 && k5 == 0 && k6 == 0 ? 5 : 8});
    return 0;
  });
}

JNIEXPORT jobjectArray JNICALL Java_org_photonvision_jni_GpuDetectorJNI_detect(
    JNIEnv* env, jclass, jlong handle, jlong data, jint width, jint height, jlong stride) {
  return Guard(env, jobjectArray{nullptr}, [&] {
    if (!data || width <= 0 || height <= 0 || stride < width) {
      throw std::invalid_argument("Invalid image");
    }
    return Find(handle)->Detect(env, reinterpret_cast<const uint8_t*>(data), width, height, stride);
  });
}

}  // extern "C"
