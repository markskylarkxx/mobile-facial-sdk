cmake_minimum_required(VERSION 3.13)
project(MobileFacialSDK VERSION 1.0)

# Set C++ standard and position-independent code
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

# --- Find Dependencies ---
find_package(OpenCV REQUIRED COMPONENTS core imgproc highgui videoio)
find_package(FlatBuffers REQUIRED)
find_package(Protobuf REQUIRED)

# --- Define Paths ---
set(TFLITE_ROOT_DIR "${CMAKE_SOURCE_DIR}/third_party/tensorflow_lite")
set(TFLITE_SRC_DIR "${TFLITE_ROOT_DIR}/tensorflow/lite")
set(GEMMLOWP_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/gemmlowp")
set(RUY_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/ruy")
set(EIGEN_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/eigen3")
set(FFT2D_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party/fft2d")
# This path is crucial if 'xla' is directly under 'third_party'
set(THIRD_PARTY_ROOT_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/third_party")


message("Eigen Include Path: ${EIGEN_INCLUDE_DIR}")
message("FFT2D Include Path: ${FFT2D_INCLUDE_DIR}")
message("Third Party Root Include Path: ${THIRD_PARTY_ROOT_INCLUDE_DIR}") # Debug message

# --- Define TFLite Source Files ---
set(TFLITE_SRC
    "${TFLITE_SRC_DIR}/core/api/flatbuffer_conversions.cc"
    "${TFLITE_SRC_DIR}/core/api/op_resolver.cc"
    "${TFLITE_SRC_DIR}/core/kernels/register.cc"
    "${TFLITE_SRC_DIR}/kernels/kernel_util.cc"
    "${TFLITE_SRC_DIR}/util.cc"
)

# Glob all kernel source files first
file(GLOB KERNEL_SRCS
    "${TFLITE_SRC_DIR}/kernels/*.cc"
    "${TFLITE_SRC_DIR}/kernels/internal/reference/*.cc"
    "${TFLITE_SRC_DIR}/kernels/internal/optimized/*.cc"
    "${TFLITE_SRC_DIR}/kernels/integer_ops/*.cc"
)

# Dynamically find all test files and remove them from the source list
file(GLOB TEST_SRCS
    "${TFLITE_SRC_DIR}/kernels/*_test.cc"
    "${TFLITE_SRC_DIR}/kernels/internal/optimized/*_test.cc"
    "${TFLITE_SRC_DIR}/kernels/internal/reference/*_test.cc"
)
list(REMOVE_ITEM KERNEL_SRCS ${TEST_SRCS})

# Also, remove any utility files that are not part of the core library
list(REMOVE_ITEM KERNEL_SRCS
    "${TFLITE_SRC_DIR}/kernels/subgraph_test_util.cc"
    "${TFLITE_SRC_DIR}/kernels/acceleration_test_util.cc"
    "${TFLITE_SRC_DIR}/kernels/acceleration_test_util_internal.cc"
)

list(APPEND TFLITE_SRC ${KERNEL_SRCS})

# --- Build the TFLite Static Library ---
add_library(tflite_lib STATIC ${TFLITE_SRC})

# Add compile definitions to configure Eigen/TensorFlow Lite
target_compile_definitions(tflite_lib PRIVATE
    EIGEN_USE_CUSTOM_THREAD_POOL # Use custom thread pool as defined by TFLite
    EIGEN_USE_THREADS           # Enable Eigen's threading support
    TFLITE_REDUCE_INSTANTIATIONS # Apply TFLite's specific Eigen template reductions
    EIGEN_NO_DEBUG              # Disable Eigen's debug assertions for release builds
    # Force Eigen's internal GEMM (General Matrix Multiply) block size 'nr' to 4.
    # This directly addresses the '8 == 4' static assertion error.
    # EIGEN_NEON_GEBP_NR is for ARM/NEON architectures (common on macOS).
    # EIGEN_ARCH_DEFAULT_GEMM_NR is a more general fallback.
    EIGEN_NEON_GEBP_NR=4
    EIGEN_ARCH_DEFAULT_GEMM_NR=4
    # EIGEN_MAX_ALIGN_BYTES might still be useful, keep it for now.
    EIGEN_MAX_ALIGN_BYTES=16
)

# Set the TFLite include directories
target_include_directories(tflite_lib PRIVATE
    "${TFLITE_ROOT_DIR}"
    "${TFLITE_SRC_DIR}"
    "${FlatBuffers_INCLUDE_DIRS}"
    ${PROTOBUF_INCLUDE_DIRS}
    "${GEMMLOWP_INCLUDE_DIR}"
    "${RUY_INCLUDE_DIR}"
    "${EIGEN_INCLUDE_DIR}"
    "${FFT2D_INCLUDE_DIR}"
    "${THIRD_PARTY_ROOT_INCLUDE_DIR}" # For 'xla/tsl/...' includes
)

# Link TFLite against its dependencies
target_link_libraries(tflite_lib PRIVATE
    flatbuffers
    ${PROTOBUF_LIBRARIES}
)

# --- Define Your SDK and its Dependencies ---
set(CORE_SRCS
    src/core/face_detector.cpp
    src/core/emotion_detector.cpp
    src/core/liveness_detector.cpp
    src/main.cpp
)

# Create the shared library for your facial SDK
add_library(facial_sdk SHARED ${CORE_SRCS})

# Link your SDK to the TFLite library we just built
target_link_libraries(facial_sdk PRIVATE
    opencv_core
    opencv_imgproc
    opencv_highgui
    opencv_videoio
    tflite_lib
)

# Set the include directories for your SDK
target_include_directories(facial_sdk PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
    ${OpenCV_INCLUDE_DIRS}
    "${TFLITE_ROOT_DIR}"
    "${FlatBuffers_INCLUDE_DIRS}"
    ${PROTOBUF_INCLUDE_DIRS}
    "${GEMMLOWP_INCLUDE_DIR}"
    "${RUY_INCLUDE_DIR}"
    "${EIGEN_INCLUDE_DIR}"
    "${FFT2D_INCLUDE_DIR}"
    "${THIRD_PARTY_ROOT_INCLUDE_DIR}" # For 'xla/tsl/...' includes
)

# --- Test Executable ---
add_executable(test_face_detector src/test/test_face_detector.cpp)
target_link_libraries(test_face_detector PRIVATE facial_sdk)

# --- Build Configuration ---
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(CMAKE_INSTALL_RPATH "@loader_path")
set(CMAKE_BUILD_WITH_INSTALL_RPATH TRUE)














# https://github.com/tensorflow/tensorflow/tree/master/third_party/fft2d/fft.h


# https://github.com/tensorflow/tensorflow/tree/master/third_party/xla/xla/tsl/framework/convolution/eigen_convolution_helpers.h

