cmake_minimum_required(VERSION 3.18)
project(tensorforge LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Check for CUDA
option(USE_CUDA "Compile with CUDA support" ON)

if(USE_CUDA)
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(CMAKE_CUDA_STANDARD 17)
        set(CMAKE_CUDA_STANDARD_REQUIRED ON)
        message(STATUS "CUDA found: enabling GPU acceleration.")
    else()
        message(STATUS "CUDA compiler not found. Falling back to CPU-only mode.")
        set(USE_CUDA OFF)
    endif()
endif()

# Source files
set(SOURCES
    src/tensor.cpp
    src/autograd.cpp
    src/main.cpp
)

# Header files
set(HEADERS
    src/tensor.h
    src/autograd.h
)

if(USE_CUDA)
    list(APPEND SOURCES src/cuda_kernels.cu)
    add_executable(tensorforge ${SOURCES})
    target_compile_definitions(tensorforge PRIVATE TENSORFORGE_USE_CUDA)
    set_target_properties(tensorforge PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
else()
    add_executable(tensorforge ${SOURCES})
    target_compile_definitions(tensorforge PRIVATE TENSORFORGE_CPU_ONLY)
endif()

target_include_directories(tensorforge PRIVATE src)
