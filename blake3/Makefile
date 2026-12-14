CXX       ?= g++
OPT_FLAGS ?= -O3 -march=native
CXXFLAGS  := -std=c++17 $(OPT_FLAGS) -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS   ?=
CADICAL   ?= ../third_party/cadical
SHAMAN_SRC := ../src
INC       := -I$(SHAMAN_SRC) -I$(CADICAL)/src
CADICAL_A := $(CADICAL)/build/libcadical.a

BUILD := build

.PHONY: all clean test

all: $(BUILD)/blake3_shaman $(BUILD)/blake3_diff_opt

$(BUILD):
	@mkdir -p $(BUILD)

$(BUILD)/pairtab.o: $(SHAMAN_SRC)/pairtab.cpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/shaprop.o: $(SHAMAN_SRC)/shaprop.cpp $(SHAMAN_SRC)/shaprop.hpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/wordwise.o: $(SHAMAN_SRC)/wordwise.cpp $(SHAMAN_SRC)/wordwise.hpp $(SHAMAN_SRC)/shaprop.hpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/model.o: $(SHAMAN_SRC)/model.cpp $(SHAMAN_SRC)/model.hpp $(SHAMAN_SRC)/shaprop.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/blake3_shaman: blake3_shaman.cpp $(BUILD)/pairtab.o $(BUILD)/shaprop.o $(BUILD)/wordwise.o $(BUILD)/model.o $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

$(BUILD)/blake3_diff_opt: blake3_diff_opt.cpp $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

test: all
	python3 blake3_ref.py
	python3 gen_blake3_cnf.py --mode collide --rounds 1 --len1 64 --len2 64 --trunc-bits 256 --out $(BUILD)/test_r1.cnf
	$(BUILD)/blake3_shaman --seed=1 --time=30 $(BUILD)/test_r1.cnf > $(BUILD)/test_r1.out || test $$? -eq 10
	grep -q "^s SATISFIABLE" $(BUILD)/test_r1.out
	@echo "[PASS] blake3_shaman solved full 256-bit BLAKE3-R1 collision!"

clean:
	rm -rf $(BUILD)
