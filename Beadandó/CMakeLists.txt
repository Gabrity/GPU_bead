cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()

project(contours LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(heightmap STATIC src/heightmap.cpp)
target_include_directories(heightmap PUBLIC src)

add_executable(contours
  src/main.cpp
  src/count_segments.cu
  src/scan.cu
  src/write_segments.cu
  src/chains.cpp
  src/bezier.cu
  src/render.cpp
)
target_include_directories(contours PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_link_libraries(contours PRIVATE heightmap)
