CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_80

all: verify_cpu_ref gpu_trail_prop

verify_cpu_ref: verify_cpu_ref.cpp sha256_4bp.cuh
	$(CXX) -O3 -std=c++17 -Wall -Wextra verify_cpu_ref.cpp -o verify_cpu_ref

gpu_trail_prop: gpu_trail_prop.cu sha256_4bp.cuh
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) gpu_trail_prop.cu -o gpu_trail_prop

test-cpu: verify_cpu_ref
	./verify_cpu_ref

test-gpu: gpu_trail_prop
	./gpu_trail_prop

clean:
	rm -f verify_cpu_ref gpu_trail_prop

.PHONY: all test-cpu test-gpu clean
