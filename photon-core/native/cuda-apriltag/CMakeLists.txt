# Builds lib971apriltag.so, the CUDA AprilTag detector that org.photonvision.jni.GpuDetectorJNI loads.
# See README.md for how to run this.
cmake_minimum_required(VERSION 3.28)

# The GPU in every Jetson Orin.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
# Use the CUDA runtime installed on the Jetson, which matches its driver, and not a copy of ours.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

project(cuda_apriltag LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_C_VISIBILITY_PRESET hidden)
set(CMAKE_CXX_VISIBILITY_PRESET hidden)
set(CMAKE_CUDA_VISIBILITY_PRESET hidden)

include(FetchContent)

# The detector. Apache-2.0; its third_party/apriltag is BSD-2-Clause.
FetchContent_Declare(
    aos
    URL
        https://github.com/RealtimeRoboticsGroup/aos/archive/4c6edff582506b679f7c9a8d9d4ff01d58d522a9.tar.gz
    URL_HASH
        SHA256=cc71bb188a54c1c123d99246e976ebe6eb03e90d8bb5987c5c447eabe957deb2
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    PATCH_COMMAND
        patch -p1 -i
        ${CMAKE_CURRENT_SOURCE_DIR}/patches/0001-throw-on-cuda-errors.patch
    # aos builds with Bazel. This names no directory of it, so that only the sources are fetched.
    SOURCE_SUBDIR not-a-cmake-project
)
# Apache-2.0. The version aos uses.
FetchContent_Declare(
    abseil
    URL https://github.com/abseil/abseil-cpp/archive/refs/tags/20260526.0.tar.gz
    URL_HASH
        SHA256=6e1aee535473414164bf83e4ebc40240dec71a4701f8a642d906e95bea1aea0c
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    EXCLUDE_FROM_ALL
)
set(ABSL_PROPAGATE_CXX_STD ON)
set(ABSL_ENABLE_INSTALL OFF)
FetchContent_MakeAvailable(aos abseil)

find_package(Threads REQUIRED)
find_package(JNI REQUIRED COMPONENTS JVM)

set(APRILTAG_DIR ${aos_SOURCE_DIR}/third_party/apriltag)
file(GLOB APRILTAG_SOURCES CONFIGURE_DEPENDS ${APRILTAG_DIR}/common/*.c)
add_library(
    apriltag
    STATIC
    ${APRILTAG_SOURCES}
    ${APRILTAG_DIR}/apriltag.c
    ${APRILTAG_DIR}/apriltag_quad_thresh.c
    ${APRILTAG_DIR}/tag36h11.c
)
target_include_directories(apriltag PRIVATE ${APRILTAG_DIR})
target_compile_options(apriltag PRIVATE -w)
target_link_libraries(apriltag PUBLIC Threads::Threads m)

set(ORIN_DIR ${aos_SOURCE_DIR}/frc/orin)
set(CUDA_SOURCES
    ${ORIN_DIR}/apriltag.cc
    ${ORIN_DIR}/apriltag_detect.cc
    ${ORIN_DIR}/labeling_allegretti_2019_BKE.cc
    ${ORIN_DIR}/line_fit_filter.cc
    ${ORIN_DIR}/points.cc
    ${ORIN_DIR}/threshold.cc
    # Not kernels, but these include CUDA headers that only nvcc finds by itself.
    ${ORIN_DIR}/cuda.cc
    ${ORIN_DIR}/fatal_neon_threshold.cc
    gpu_detector_jni.cc
)
set_source_files_properties(${CUDA_SOURCES} PROPERTIES LANGUAGE CUDA)

add_library(971apriltag SHARED ${CUDA_SOURCES})
# Where JetPack installs libcudart.so, in case the system's library path doesn't include it.
set_target_properties(
    971apriltag
    PROPERTIES
        BUILD_WITH_INSTALL_RPATH TRUE
        INSTALL_RPATH "/usr/local/cuda/lib64;/usr/local/cuda/lib"
)
target_include_directories(
    971apriltag
    PRIVATE
        # Before aos, to stand in for headers that need the rest of it.
        ${CMAKE_CURRENT_SOURCE_DIR}/shims
        ${aos_SOURCE_DIR}
        ${APRILTAG_DIR}
        ${JNI_INCLUDE_DIRS}
)
target_compile_options(971apriltag PRIVATE -w --expt-relaxed-constexpr)
target_link_libraries(
    971apriltag
    PRIVATE
        apriltag
        absl::absl_check
        absl::absl_log
        absl::flags
        Threads::Threads
)
target_link_options(
    971apriltag
    PRIVATE
        # Export only our JNI functions, so that nothing clashes with WPILib's AprilTag library.
        -Wl,--exclude-libs,ALL
        # Report a missing symbol now and not when Java loads the library.
        -Wl,--no-undefined
        -static-libstdc++
        -static-libgcc
)
