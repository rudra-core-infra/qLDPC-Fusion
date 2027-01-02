cmake_minimum_required(VERSION 3.16)
project(qldpc_fusion VERSION 7.3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(Threads REQUIRED)

# Target x86-64 / ARM64 high-throughput low-latency builds
option(QLDPC_NATIVE_OPT "Enable -march=native optimizations" ON)
option(QLDPC_RUNTIME_DISPATCH "Enable x86-64 runtime ISA dispatch (AVX-512F -> AVX2+FMA -> Scalar)" OFF)
option(QLDPC_PORTABLE "Build portable baseline binary without -march=native" OFF)
option(QLDPC_BUILD_TESTS "Build standalone unit test suite" ON)
option(QLDPC_BUILD_SHARED "Build C ABI shared library libqldpc_fusion" ON)

add_library(qldpc_core STATIC
    src/gf2.cpp
    src/tanner_graph.cpp
    src/css_code.cpp
    src/dem_loader.cpp
    src/b8_io.cpp
    src/feed.cpp
    src/decoder.cpp
    src/sliding_window.cpp
    src/stats.cpp
    src/benchmark.cpp
)

set_target_properties(qldpc_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(qldpc_core PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_compile_options(qldpc_core PUBLIC
    -Wall -Wextra -Wpedantic -Wshadow
    $<$<CONFIG:Release>:-O3 -DNDEBUG -fno-math-errno>
)

target_link_libraries(qldpc_core PUBLIC Threads::Threads)

if(QLDPC_RUNTIME_DISPATCH)
    target_compile_definitions(qldpc_core PUBLIC QLDPC_RUNTIME_DISPATCH)
    target_sources(qldpc_core PRIVATE src/simd_dispatch.cpp src/simd_scalar.cpp)
    if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64|amd64")
        target_compile_options(qldpc_core PUBLIC -mno-avx -mno-avx2 -mno-avx512f)
        target_sources(qldpc_core PRIVATE src/simd_avx2.cpp src/simd_avx512.cpp)
        set_source_files_properties(src/simd_avx2.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx2;-mfma;-mno-avx512f")
        set_source_files_properties(src/simd_avx512.cpp PROPERTIES
            COMPILE_OPTIONS "-mavx512f")
    endif()
elseif(QLDPC_NATIVE_OPT AND NOT QLDPC_PORTABLE)
    target_compile_options(qldpc_core PRIVATE $<$<CONFIG:Release>:-march=native>)
endif()

add_executable(qldpc_bench src/main.cpp)
target_link_libraries(qldpc_bench PRIVATE qldpc_core)

if(QLDPC_BUILD_SHARED)
    add_library(qldpc_fusion SHARED src/c_api.cpp)
    target_link_libraries(qldpc_fusion PRIVATE qldpc_core)
    target_compile_definitions(qldpc_fusion PRIVATE QLDPC_BUILD_SHARED)
    set_target_properties(qldpc_fusion PROPERTIES OUTPUT_NAME qldpc_fusion)
endif()

if(QLDPC_BUILD_TESTS)
    enable_testing()
    add_executable(qldpc_tests tests/test_decoder.cpp src/c_api.cpp)
    target_link_libraries(qldpc_tests PRIVATE qldpc_core)
    add_test(NAME qldpc_unit_tests COMMAND qldpc_tests)
endif()
