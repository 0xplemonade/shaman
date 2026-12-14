CXX       ?= g++
CC        ?= gcc
OPT_FLAGS ?= -O3 -march=native
CXXFLAGS  := -std=c++17 $(OPT_FLAGS) -Wall -Wextra -Wno-unused-parameter -pthread
CFLAGS    := -std=c11 $(OPT_FLAGS) -Wall -Wextra
LDFLAGS   ?=
CADICAL   ?= ../third_party/cadical
INC       := -I$(CADICAL)/src
CADICAL_A := $(CADICAL)/build/libcadical.a

BUILD := build

.PHONY: all clean test

all: $(BUILD)/keccak_shaman $(BUILD)/keccak_intdiff_shaman $(BUILD)/keccak_ref

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/keccak_shaman: keccak_shaman.cpp $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

$(BUILD)/keccak_intdiff_shaman: keccak_intdiff_shaman.cpp $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

$(BUILD)/keccak_ref: keccak_ref.c | $(BUILD)
	$(CC) $(CFLAGS) -DKECCAK_REF_MAIN $(LDFLAGS) $< -o $@

test: all
	$(BUILD)/keccak_ref | grep -q "a7ffc6f8bf1ed76651c14756a061d662f580ff4de43b49fa82d80a4b80f8434a"
	python3 keccak_ref.py
	$(BUILD)/keccak_shaman --r-trail 3 --w1-max 16 --w-tot-max 40 --timeout 15 --seed 1 --out $(BUILD)/test_r3.json
	@echo "[PASS] keccak_shaman & keccak_ref verified!"

clean:
	rm -rf $(BUILD)
