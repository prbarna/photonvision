# Builds the test and speed comparison for NAPA with its tile threshold on the GPU. See README.md.
cmake_minimum_required(VERSION 3.28)

option(
    NAPA_CUDA
    "Build the CUDA version, and not only the CPU version of the same code"
    ON
)

# The GPU in every Jetson Orin.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 87)
endif()
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()
# Use the CUDA runtime installed on the Jetson, which matches its driver, and not a copy of ours.
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

project(napa_cuda LANGUAGES C CXX)
if(NAPA_CUDA)
    enable_language(CUDA)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

include(FetchContent)
# GPL-3.0-only
FetchContent_Declare(
    napa
    URL https://github.com/zwatx/NAPA/archive/refs/tags/v1.1.0.tar.gz
    URL_HASH
        SHA256=022e26e8234b18d9040a0be41dc730e5d0cc016f101726fa0c14383194ba0f5f
    DOWNLOAD_EXTRACT_TIMESTAMP FALSE
    PATCH_COMMAND
        patch -p1 -i
        ${CMAKE_CURRENT_SOURCE_DIR}/patches/0001-dense-threshold-hook.patch
    # The test compiles NAPA's sources itself, because it uses their internals.
    SOURCE_SUBDIR not-a-cmake-project
)
FetchContent_MakeAvailable(napa)

find_package(Threads REQUIRED)

add_library(napa_test OBJECT test/dense_threshold_test.c)
set_target_properties(napa_test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED ON)
target_include_directories(
    napa_test
    PUBLIC
        ${napa_SOURCE_DIR}/src/napa_vision/_native
        ${CMAKE_CURRENT_SOURCE_DIR}
)
target_compile_definitions(napa_test PUBLIC NAPA_STATIC)
# As in NAPA's own CMakeLists.txt.
target_compile_options(napa_test PRIVATE -O3 -fno-wrapv -ffp-contract=off)
target_link_libraries(napa_test PUBLIC Threads::Threads m)

enable_testing()

add_executable(cpu_threshold_test test/cpu_threshold.cc)
target_link_libraries(cpu_threshold_test PRIVATE napa_test)
add_test(NAME cpu_threshold_test COMMAND cpu_threshold_test)

if(NAPA_CUDA)
    add_executable(cuda_threshold_test test/cuda_threshold.cc napa_cuda.cu)
    target_link_libraries(cuda_threshold_test PRIVATE napa_test)
    set_target_properties(
        cuda_threshold_test
        PROPERTIES
            BUILD_WITH_INSTALL_RPATH TRUE
            INSTALL_RPATH "/usr/local/cuda/lib64;/usr/local/cuda/lib"
    )
    add_test(NAME cuda_threshold_test COMMAND cuda_threshold_test)
endif()
