CXX       ?= g++
UNAME_M   := $(shell uname -m)
IS_X86_64 := $(filter x86_64 amd64 AMD64,$(UNAME_M))

BASE_CXXFLAGS := -std=c++20 -O3 -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC -Iinclude
LDFLAGS       := -pthread

ifeq ($(QLDPC_RUNTIME_DISPATCH),1)
    DISPATCH_DEFS := -DQLDPC_RUNTIME_DISPATCH
    ifneq ($(IS_X86_64),)
        ARCH_FLAGS   := -mno-avx -mno-avx2 -mno-avx512f
        AVX2_FLAGS   := -mavx2 -mfma -mno-avx512f
        AVX512_FLAGS := -mavx512f
        SIMD_OBJS    := build/simd_dispatch.o build/simd_scalar.o build/simd_avx2.o build/simd_avx512.o
    else
        ARCH_FLAGS   :=
        AVX2_FLAGS   :=
        AVX512_FLAGS :=
        SIMD_OBJS    := build/simd_dispatch.o build/simd_scalar.o
    endif
else ifeq ($(QLDPC_PORTABLE),1)
    DISPATCH_DEFS :=
    ARCH_FLAGS    :=
    SIMD_OBJS     :=
else
    DISPATCH_DEFS :=
    ARCH_FLAGS    := -march=native
    SIMD_OBJS     :=
endif

CXXFLAGS := $(BASE_CXXFLAGS) $(ARCH_FLAGS) $(DISPATCH_DEFS)

CORE_SRCS := src/gf2.cpp src/tanner_graph.cpp src/css_code.cpp src/dem_loader.cpp src/b8_io.cpp src/feed.cpp src/decoder.cpp src/sliding_window.cpp src/stats.cpp src/benchmark.cpp
CORE_OBJS := $(patsubst src/%.cpp,build/%.o,$(CORE_SRCS))

.PHONY: all shared clean test bench

all: build/qldpc_bench build/qldpc_tests

shared: build/libqldpc_fusion.so

build:
	@mkdir -p build

build/simd_dispatch.o: src/simd_dispatch.cpp include/qldpc/simd_dispatch_internal.hpp include/qldpc/simd_kernels.hpp | build
	$(CXX) $(BASE_CXXFLAGS) $(ARCH_FLAGS) $(DISPATCH_DEFS) -c $< -o $@

build/simd_scalar.o: src/simd_scalar.cpp include/qldpc/simd_dispatch_internal.hpp | build
	$(CXX) $(BASE_CXXFLAGS) $(ARCH_FLAGS) $(DISPATCH_DEFS) -c $< -o $@

build/simd_avx2.o: src/simd_avx2.cpp include/qldpc/simd_dispatch_internal.hpp | build
	$(CXX) $(BASE_CXXFLAGS) $(AVX2_FLAGS) $(DISPATCH_DEFS) -c $< -o $@

build/simd_avx512.o: src/simd_avx512.cpp include/qldpc/simd_dispatch_internal.hpp | build
	$(CXX) $(BASE_CXXFLAGS) $(AVX512_FLAGS) $(DISPATCH_DEFS) -c $< -o $@

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/libqldpc_fusion.so: $(CORE_OBJS) $(SIMD_OBJS) src/c_api.cpp include/qldpc/c_api.h | build
	$(CXX) $(CXXFLAGS) -shared -DQLDPC_BUILD_SHARED $(CORE_OBJS) $(SIMD_OBJS) src/c_api.cpp -o $@ $(LDFLAGS)

build/qldpc_bench: $(CORE_OBJS) $(SIMD_OBJS) src/main.cpp | build
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) $(SIMD_OBJS) src/main.cpp -o $@ $(LDFLAGS)

build/qldpc_tests: $(CORE_OBJS) $(SIMD_OBJS) src/c_api.cpp tests/test_decoder.cpp | build
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) $(SIMD_OBJS) src/c_api.cpp tests/test_decoder.cpp -o $@ $(LDFLAGS)

test: build/qldpc_tests
	./build/qldpc_tests

bench: build/qldpc_bench
	./build/qldpc_bench --code steane --shots 50000 --p 0.03 --relay

clean:
	rm -rf build
