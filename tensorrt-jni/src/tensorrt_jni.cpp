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

// Native half of org.photonvision.tensorrt.TensorRTJNI

#include <exception>
#include <string>
#include <vector>

#include <jni.h>

#include "yolo_detector.h"

using photon::tensorrt::YoloDetector;

namespace {

void ThrowRuntimeException(JNIEnv* env, const char* message) {
  env->ThrowNew(env->FindClass("java/lang/RuntimeException"), message);
}

std::string ToString(JNIEnv* env, jstring string) {
  const char* chars = env->GetStringUTFChars(string, nullptr);
  std::string result{chars};
  env->ReleaseStringUTFChars(string, chars);
  return result;
}

}  // namespace

extern "C" {

/*
 * Class:     org_photonvision_tensorrt_TensorRTJNI
 * Method:    create
 * Signature: (Ljava/lang/String;Ljava/lang/String;III)J
 */
JNIEXPORT jlong JNICALL
Java_org_photonvision_tensorrt_TensorRTJNI_create
  (JNIEnv* env, jclass, jstring onnxPath, jstring cacheDir, jint width,
   jint height, jint classes)
{
  try {
    return reinterpret_cast<jlong>(new YoloDetector{ToString(env, onnxPath),
                                                    ToString(env, cacheDir),
                                                    width, height, classes});
  } catch (const std::exception& e) {
    ThrowRuntimeException(env, e.what());
    return 0;
  }
}

/*
 * Class:     org_photonvision_tensorrt_TensorRTJNI
 * Method:    destroy
 * Signature: (J)V
 */
JNIEXPORT void JNICALL
Java_org_photonvision_tensorrt_TensorRTJNI_destroy
  (JNIEnv*, jclass, jlong ptr)
{
  delete reinterpret_cast<YoloDetector*>(ptr);
}

/*
 * Class:     org_photonvision_tensorrt_TensorRTJNI
 * Method:    detect
 * Signature: (JJJDD)[F
 */
JNIEXPORT jfloatArray JNICALL
Java_org_photonvision_tensorrt_TensorRTJNI_detect
  (JNIEnv* env, jclass, jlong ptr, jlong bgrData, jlong stride,
   jdouble boxThreshold, jdouble nmsThreshold)
{
  try {
    const auto detections = reinterpret_cast<YoloDetector*>(ptr)->Detect(
        reinterpret_cast<const uint8_t*>(bgrData), static_cast<size_t>(stride),
        static_cast<float>(boxThreshold), static_cast<float>(nmsThreshold));
    std::vector<float> flat;
    flat.reserve(detections.size() * 6);
    for (const auto& d : detections) {
      flat.insert(flat.end(), {d.centerX, d.centerY, d.width, d.height,
                               static_cast<float>(d.classId), d.score});
    }
    const auto length = static_cast<jsize>(flat.size());
    jfloatArray result = env->NewFloatArray(length);
    if (result) {
      env->SetFloatArrayRegion(result, 0, length, flat.data());
    }
    return result;
  } catch (const std::exception& e) {
    ThrowRuntimeException(env, e.what());
    return nullptr;
  }
}

}  // extern "C"
