# CUDA AprilTag detector

This builds `lib971apriltag.so`, which finds 36h11 AprilTags on an NVIDIA Jetson Orin's GPU. `GpuDetectorJNI.java` loads it. If it is missing, can't be loaded, or finds no GPU, PhotonVision detects tags on the CPU.

It is built for JetPack 7.2.1 (Ubuntu 24.04, CUDA 13.2). It won't load on JetPack 6, which has an older glibc and CUDA 12.

## Building on a Jetson

This needs the CUDA toolkit from JetPack, JDK 25, CMake 3.28 or later, and an internet connection. The full JAR also needs g++ 14, for PhotonVision's own native code, and [Node.js 24](https://nodejs.org/en/download/), for the web interface. Ubuntu's `nodejs` package is too old. From the root of the repository:

```bash
sudo apt install cmake g++ g++-14 patch openjdk-25-jdk-headless cuda-toolkit-13-2
export JAVA_HOME=/usr/lib/jvm/java-25-openjdk-arm64
./gradlew photon-targeting:jar photon-server:shadowJar -PwithCuda -PArchOverride=linuxarm64 -Ponlylinuxarm64
```

CMake can't find JDK 25 if `JAVA_HOME` isn't set. `photon-targeting:jar` and `-Ponlylinuxarm64` build PhotonVision's own native library. Without them the JAR builds, but PhotonVision exits when it starts with "Could not find library photontargetingJNI".

To check that the GPU finds the same tags as the CPU, which needs neither g++ 14 nor Node.js:

```bash
./gradlew photon-core:test -PwithCuda -PArchOverride=linuxarm64 --tests '*CudaCpuComparisonTest'
```

The tests are skipped if there is no usable GPU, so check that they passed.

To build only the library, run `photon-core/native/cuda-apriltag/build.sh <build directory>`. Set `CUDA_APRILTAG_JOBS=1` if it runs out of memory.

## Building elsewhere

CI builds the library on an arm64 machine without a GPU, using NVIDIA's compiler from PyPI (see `build-cuda-apriltag` in `.github/workflows/jetson-build.yml`). To package a library that is already built, on any computer:

```bash
./gradlew photon-server:shadowJar -PArchOverride=linuxarm64 -PcudaAprilTagLibrary=<path to lib971apriltag.so>
```

## Running

The Jetson needs the CUDA runtime, `libcudart.so.13`, which is part of JetPack's CUDA toolkit. We don't ship it. PhotonVision logs a warning on startup of an AprilTag pipeline with CUDA enabled if the library can't be used, with the reason.

## Source

CMake downloads these at fixed versions:

| Source | Use | License |
| --- | --- | --- |
| [RealtimeRoboticsGroup/aos](https://github.com/RealtimeRoboticsGroup/aos), `frc/orin` | The detector, by Austin Schuh and FRC 971 | Apache-2.0 |
| [AprilRobotics/apriltag](https://github.com/AprilRobotics/apriltag), as modified in aos | Decoding the tags the GPU finds | BSD-2-Clause |
| [abseil-cpp](https://github.com/abseil/abseil-cpp) | Used by the detector | Apache-2.0 |

- `gpu_detector_jni.cc` connects the detector to Java.
- `patches/` makes a failed CUDA call throw an exception. The original aborts, which would stop all of PhotonVision.
- `shims/` stands in for the few aos headers that would need the rest of aos.

## Limits

- The tag family is always 36h11, and the image is always decimated by 2.
- Image sizes that aren't a multiple of 8 are padded on the right and bottom.
