CXX ?= g++
NVCC ?= nvcc
ARCH ?= sm_80
NVCC_FLAGS ?= -O3 -std=c++17 --cudart static -Wno-deprecated-gpu-targets

ifeq ($(ARCH),fatbin)
  GENCODE := \
    -gencode arch=compute_61,code=sm_61 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_89,code=sm_89 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_120,code=sm_120 \
    -gencode arch=compute_120,code=compute_120
else
  GENCODE := -arch=$(ARCH)
endif

all: verify_cpu_ref gpu_trail_prop sha256_schedule_blaster

verify_cpu_ref: verify_cpu_ref.cpp sha256_4bp.cuh
	$(CXX) -O3 -std=c++17 -Wall -Wextra verify_cpu_ref.cpp -o verify_cpu_ref

gpu_trail_prop: gpu_trail_prop.cu sha256_4bp.cuh
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) gpu_trail_prop.cu -o gpu_trail_prop

sha256_schedule_blaster: sha256_schedule_blaster.cu
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) sha256_schedule_blaster.cu -o sha256_schedule_blaster

test-cpu: verify_cpu_ref
	./verify_cpu_ref

test-gpu: gpu_trail_prop
	./gpu_trail_prop

clean:
	rm -f verify_cpu_ref gpu_trail_prop sha256_schedule_blaster

.PHONY: all test-cpu test-gpu clean
