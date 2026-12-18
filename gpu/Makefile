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

RESEARCH_BINS := \
	research/a100_r40_lc_gpu \
	research/cegis_gpu \
	research/cuda_r39_hull_sfs \
	research/gpu_elser_rrr_q2b \
	research/gpu_schedule_sls \
	research/mps_fwi_blackwell \
	research/r41_r42_tail_probe

all: verify_cpu_ref test_s21_hflip_cpu gpu_trail_prop gpu_pure12k_vram_dpll_s21 sha256_schedule_blaster

research: $(RESEARCH_BINS)

research/%: research/%.cu
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) $< -o $@

verify_cpu_ref: verify_cpu_ref.cpp sha256_4bp.cuh
	$(CXX) -O3 -std=c++17 -Wall -Wextra verify_cpu_ref.cpp -o verify_cpu_ref

test_s21_hflip_cpu: test_s21_hflip_cpu.cpp gpu_pure12k_vram_dpll_s21.cu sha256_4bp.cuh
	$(CXX) -O3 -std=c++17 -Wall -Wextra -DS21_CPU_UNIT_TEST test_s21_hflip_cpu.cpp -o test_s21_hflip_cpu

gpu_trail_prop: gpu_trail_prop.cu sha256_4bp.cuh
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) gpu_trail_prop.cu -o gpu_trail_prop

gpu_pure12k_vram_dpll_s21: gpu_pure12k_vram_dpll_s21.cu sha256_4bp.cuh
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) gpu_pure12k_vram_dpll_s21.cu -o gpu_pure12k_vram_dpll_s21

sha256_schedule_blaster: sha256_schedule_blaster.cu
	$(NVCC) $(NVCC_FLAGS) $(GENCODE) sha256_schedule_blaster.cu -o sha256_schedule_blaster

test-cpu: verify_cpu_ref test_s21_hflip_cpu
	./verify_cpu_ref
	./test_s21_hflip_cpu

test-gpu: gpu_trail_prop
	./gpu_trail_prop

clean:
	rm -f verify_cpu_ref test_s21_hflip_cpu gpu_trail_prop gpu_pure12k_vram_dpll_s21 sha256_schedule_blaster $(RESEARCH_BINS)

.PHONY: all research test-cpu test-gpu clean
