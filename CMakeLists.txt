cmake_minimum_required(VERSION 3.16)
project(DriverMonitoringPipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Otimizações de CPU (no RPi4 depois trocamos -march=native por -mcpu=cortex-a72)
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -march=native")

find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs)
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs videoio)

include(FetchContent)
set(TFLITE_ENABLE_XNNPACK ON CACHE BOOL "Enable XNNPACK" FORCE)
set(TFLITE_ENABLE_RUY ON CACHE BOOL "Enable RUY" FORCE)
set(TFLITE_ENABLE_GPU OFF CACHE BOOL "Disable GPU" FORCE)
set(TFLITE_ENABLE_NNAPI OFF CACHE BOOL "Disable NNAPI" FORCE)

FetchContent_Declare(
    tensorflow
    GIT_REPOSITORY https://github.com/tensorflow/tensorflow.git
    GIT_TAG        v2.17.0
    GIT_SHALLOW    TRUE
    SOURCE_SUBDIR  tensorflow/lite
)
FetchContent_MakeAvailable(tensorflow)

include_directories(${PROJECT_SOURCE_DIR}/include)

# Biblioteca principal (agora com preprocessor + engine)
add_library(core_pipeline
    src/preprocessor.cpp
    src/engine.cpp
)
target_link_libraries(core_pipeline PUBLIC
    ${OpenCV_LIBS}
    tensorflow-lite
)

# Teste 1: Só o crop
add_executable(test_crop tests/test_crop.cpp)
target_link_libraries(test_crop PRIVATE core_pipeline)

# Teste 2: Pipeline completo (Crop + Inferência + Benchmark)
add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE core_pipeline)