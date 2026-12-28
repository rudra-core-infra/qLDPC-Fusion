CXX       ?= g++
ifeq ($(QLDPC_PORTABLE),1)
ARCH_FLAGS :=
else
ARCH_FLAGS := -march=native
endif
CXXFLAGS  := -std=c++20 -O3 $(ARCH_FLAGS) -DNDEBUG -fno-math-errno -Wall -Wextra -Wpedantic -Wshadow -fPIC -Iinclude
LDFLAGS   := -pthread

CORE_SRCS := src/gf2.cpp src/tanner_graph.cpp src/css_code.cpp src/dem_loader.cpp src/b8_io.cpp src/feed.cpp src/decoder.cpp src/sliding_window.cpp src/stats.cpp src/benchmark.cpp
CORE_OBJS := $(patsubst src/%.cpp,build/%.o,$(CORE_SRCS))

.PHONY: all shared clean test bench

all: build/qldpc_bench build/qldpc_tests

shared: build/libqldpc_fusion.so

build:
	@mkdir -p build

build/%.o: src/%.cpp | build
	$(CXX) $(CXXFLAGS) -c $< -o $@

build/libqldpc_fusion.so: $(CORE_OBJS) src/c_api.cpp include/qldpc/c_api.h | build
	$(CXX) $(CXXFLAGS) -shared -DQLDPC_BUILD_SHARED $(CORE_OBJS) src/c_api.cpp -o $@ $(LDFLAGS)

build/qldpc_bench: $(CORE_OBJS) src/main.cpp | build
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) src/main.cpp -o $@ $(LDFLAGS)

build/qldpc_tests: $(CORE_OBJS) src/c_api.cpp tests/test_decoder.cpp | build
	$(CXX) $(CXXFLAGS) $(CORE_OBJS) src/c_api.cpp tests/test_decoder.cpp -o $@ $(LDFLAGS)

test: build/qldpc_tests
	./build/qldpc_tests

bench: build/qldpc_bench
	./build/qldpc_bench --code steane --shots 50000 --p 0.03 --relay

clean:
	rm -rf build
