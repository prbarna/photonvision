cmake_minimum_required(VERSION 3.22)
project(photon_tensorrt_jni LANGUAGES CXX)

option(BUILD_JNI "Build the JNI library. Needs CUDA, TensorRT and a JDK." ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
add_compile_options(
    $<$<COMPILE_LANGUAGE:CXX>:-Wall>
    $<$<COMPILE_LANGUAGE:CXX>:-Wextra>
)

enable_testing()
add_executable(yolo_decode_test test/yolo_decode_test.cpp src/yolo_decode.cpp)
target_include_directories(yolo_decode_test PRIVATE src)
add_test(NAME yolo_decode_test COMMAND yolo_decode_test)

if(BUILD_JNI)
    # JetPack does not put nvcc on the PATH
    if(
        NOT CMAKE_CUDA_COMPILER
        AND NOT DEFINED ENV{CUDACXX}
        AND EXISTS /usr/local/cuda/bin/nvcc
    )
        set(CMAKE_CUDA_COMPILER /usr/local/cuda/bin/nvcc)
    endif()
    if(NOT CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 87) # Orin
    endif()
    enable_language(CUDA)
    set(CMAKE_CUDA_STANDARD 17)

    # Only the headers: the JVM that loads the library provides the rest
    find_path(JNI_INCLUDE_DIR jni.h HINTS $ENV{JAVA_HOME}/include REQUIRED)
    find_path(TENSORRT_INCLUDE_DIR NvInfer.h REQUIRED)
    find_library(NVINFER_LIBRARY nvinfer REQUIRED)
    find_library(NVONNXPARSER_LIBRARY nvonnxparser REQUIRED)

    add_library(
        photon_tensorrt_jni
        SHARED
        src/preprocess.cu
        src/tensorrt_jni.cpp
        src/yolo_decode.cpp
        src/yolo_detector.cpp
    )
    target_include_directories(
        photon_tensorrt_jni
        PRIVATE
            ${JNI_INCLUDE_DIR}
            ${JNI_INCLUDE_DIR}/linux
            ${CMAKE_CUDA_TOOLKIT_INCLUDE_DIRECTORIES}
    )
    target_include_directories(
        photon_tensorrt_jni
        SYSTEM
        PRIVATE ${TENSORRT_INCLUDE_DIR}
    )
    target_link_libraries(
        photon_tensorrt_jni
        PRIVATE ${NVINFER_LIBRARY} ${NVONNXPARSER_LIBRARY}
    )
    # Java's default library path on Linux includes /usr/lib
    install(TARGETS photon_tensorrt_jni LIBRARY DESTINATION /usr/lib)
endif()
