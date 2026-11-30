cmake_minimum_required(VERSION 3.16)
project(DriverMonitoringPipeline CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -O3 -mcpu=cortex-a72")

find_package(Threads REQUIRED)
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

add_library(core_pipeline
    src/preprocessor.cpp
    src/engine.cpp
    src/pipeline.cpp src/face_tracker.cpp
)
target_link_libraries(core_pipeline PUBLIC
    ${OpenCV_LIBS}
    tensorflow-lite
    Threads::Threads
)

add_executable(dms_app src/main.cpp)
target_link_libraries(dms_app PRIVATE core_pipeline)

add_executable(test_crop tests/test_crop.cpp)
target_link_libraries(test_crop PRIVATE core_pipeline)

add_executable(test_engine tests/test_engine.cpp)
target_link_libraries(test_engine PRIVATE core_pipeline)
