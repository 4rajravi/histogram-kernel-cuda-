cmake_minimum_required(VERSION 3.18)

project(GPU_Architecture_Assignments LANGUAGES CUDA CXX C)

find_package(GTest REQUIRED)
find_package(CUDA REQUIRED)
enable_testing()

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES "80;89;120")
add_compile_options(-Wall -Wextra -Wno-sign-compare)
include_directories(${CUDA_INCLUDE_DIRS})

# Set the output directory for all binaries
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

add_subdirectory(src)
