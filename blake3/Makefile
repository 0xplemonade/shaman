CXX       ?= g++
OPT_FLAGS ?= -O3 -march=native
CXXFLAGS  := -std=c++17 $(OPT_FLAGS) -Wall -Wextra -Wno-unused-parameter -pthread
LDFLAGS   ?=
CADICAL   ?= ../third_party/cadical
SHAMAN_SRC := ../src
INC       := -I$(SHAMAN_SRC) -I$(CADICAL)/src
CADICAL_A := $(CADICAL)/build/libcadical.a

BUILD := build

.PHONY: all clean test test-signed3

all: $(BUILD)/blake3_shaman $(BUILD)/blake3_shaman_fiber $(BUILD)/blake3_diff_opt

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

$(BUILD)/ew_adder.o: $(SHAMAN_SRC)/ew_adder.cpp $(SHAMAN_SRC)/ew_adder.hpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/wavefront_mcao.o: $(SHAMAN_SRC)/wavefront_mcao.cpp $(SHAMAN_SRC)/wavefront_mcao.hpp $(SHAMAN_SRC)/model.hpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/seismic_optics.o: $(SHAMAN_SRC)/seismic_optics.cpp $(SHAMAN_SRC)/seismic_optics.hpp $(SHAMAN_SRC)/model.hpp $(SHAMAN_SRC)/pairtab.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/carry_knife.o: $(SHAMAN_SRC)/carry_knife.cpp $(SHAMAN_SRC)/carry_knife.hpp $(SHAMAN_SRC)/shaprop.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/bangbang_switch.o: $(SHAMAN_SRC)/bangbang_switch.cpp $(SHAMAN_SRC)/bangbang_switch.hpp $(SHAMAN_SRC)/shaprop.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/r3max_prop.o: $(SHAMAN_SRC)/r3max_prop.cpp $(SHAMAN_SRC)/r3max_prop.hpp $(SHAMAN_SRC)/pairtab.hpp $(SHAMAN_SRC)/model.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

$(BUILD)/kc2_adaptive.o: $(SHAMAN_SRC)/kc2_adaptive.cpp $(SHAMAN_SRC)/kc2_adaptive.hpp $(SHAMAN_SRC)/r3max_prop.hpp $(SHAMAN_SRC)/pairtab.hpp $(SHAMAN_SRC)/model.hpp | $(BUILD)
	$(CXX) $(CXXFLAGS) $(INC) -c $< -o $@

SHAMAN_OBJS := $(BUILD)/pairtab.o $(BUILD)/ew_adder.o $(BUILD)/r3max_prop.o $(BUILD)/kc2_adaptive.o $(BUILD)/shaprop.o $(BUILD)/wordwise.o $(BUILD)/model.o \
               $(BUILD)/wavefront_mcao.o $(BUILD)/seismic_optics.o $(BUILD)/carry_knife.o $(BUILD)/bangbang_switch.o

$(BUILD)/blake3_shaman: blake3_shaman.cpp $(SHAMAN_OBJS) $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

$(BUILD)/blake3_shaman_fiber: blake3_shaman_fiber.cpp $(SHAMAN_OBJS) $(CADICAL_A) $(SHAMAN_SRC)/shaman_fiber_engine.hpp $(SHAMAN_SRC)/shaman_fiber_oracle.h | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) blake3_shaman_fiber.cpp $(SHAMAN_OBJS) $(CADICAL_A) -o $@ -pthread -lrt -ldl -rdynamic

$(BUILD)/blake3_diff_opt: blake3_diff_opt.cpp $(CADICAL_A) | $(BUILD)
	$(CXX) $(CXXFLAGS) $(LDFLAGS) $(INC) $^ -o $@ -pthread

test: all
	python3 blake3_ref.py
	python3 gen_blake3_cnf.py --mode collide --rounds 1 --len1 64 --len2 64 --trunc-bits 256 --out $(BUILD)/test_r1.cnf
	$(BUILD)/blake3_shaman --seed=1 --time=30 $(BUILD)/test_r1.cnf > $(BUILD)/test_r1.out || test $$? -eq 10
	grep -q "^s SATISFIABLE" $(BUILD)/test_r1.out
	@echo "[PASS] blake3_shaman solved full 256-bit BLAKE3-R1 collision!"

test-signed3: all
	python3 signed3_sat_builder.py --self-test
	python3 decoupled_solver.py --mode selftest
	python3 test_signed3_and_decoupled.py -v

clean:
	rm -rf $(BUILD)
