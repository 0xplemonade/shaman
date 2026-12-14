CXX ?= g++
OPT_FLAGS ?= -O3 -march=native
EXTRA_CXXFLAGS ?=
CXXFLAGS ?= $(OPT_FLAGS) $(EXTRA_CXXFLAGS) -g -std=c++17 -Wall -Wextra -DNDEBUG
LDFLAGS ?=
CADICAL ?= third_party/cadical
HDR = src/pairtab.hpp src/ew_adder.hpp src/model.hpp src/shaprop.hpp src/wordwise.hpp \
      src/wavefront_mcao.hpp src/seismic_optics.hpp src/carry_knife.hpp src/bangbang_switch.hpp \
      src/pincer_dir.hpp src/pincer_heuristics.hpp src/spectral_prior.hpp
OBJ = build/pairtab.o build/ew_adder.o build/model.o build/shaprop.o build/wordwise.o \
      build/wavefront_mcao.o build/seismic_optics.o build/carry_knife.o build/bangbang_switch.o build/main.o

all: build/shaman

build/%.o: src/%.cpp $(HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -I$(CADICAL)/src -c $< -o $@

build/shaman: $(OBJ) $(CADICAL)/build/libcadical.a
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(OBJ) $(CADICAL)/build/libcadical.a -lpthread -rdynamic

build/test_pairtab: tests/test_pairtab.cpp src/pairtab.cpp src/pairtab.hpp
	@mkdir -p build
	$(CXX) $(OPT_FLAGS) -std=c++17 -Wall -Wextra -o $@ tests/test_pairtab.cpp src/pairtab.cpp

# Differential test of the word-wise decision engine against the MIT reference
# (tests/ww_ref, from cadical-sha256); `make test-wordwise` runs it.
build/ww_ref.o: tests/ww_ref/wordwise_propagate.cpp tests/ww_ref/wordwise_propagate.hpp tests/ww_ref/util.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -w -c $< -o $@

build/test_wordwise: tests/test_wordwise.cpp src/wordwise.cpp src/wordwise.hpp build/ww_ref.o
	$(CXX) -O2 -std=c++17 -Wall -Wextra -o $@ tests/test_wordwise.cpp src/wordwise.cpp build/ww_ref.o

test-wordwise: build/test_wordwise
	build/test_wordwise

build/test_ew_adder: tests/test_ew_adder.cpp src/ew_adder.cpp src/ew_adder.hpp src/pairtab.cpp src/pairtab.hpp
	@mkdir -p build
	$(CXX) $(OPT_FLAGS) -std=c++17 -Wall -Wextra -Isrc -o $@ tests/test_ew_adder.cpp src/ew_adder.cpp src/pairtab.cpp

build/test_ww_v2: tests/test_ww_v2.cpp src/wordwise.cpp src/wordwise.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Isrc -o $@ tests/test_ww_v2.cpp src/wordwise.cpp

# Propagator unit test using a stub CaDiCaL interface (no CaDiCaL build required).
PROP_SRC = src/shaprop.cpp src/wordwise.cpp src/wavefront_mcao.cpp src/seismic_optics.cpp \
           src/carry_knife.cpp src/bangbang_switch.cpp src/ew_adder.cpp src/model.cpp src/pairtab.cpp
build/test_ww_prop: tests/test_ww_prop.cpp tests/stub/cadical.hpp $(PROP_SRC) $(HDR)
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DSHAMAN_STUB_CADICAL -Itests/stub -Isrc -o $@ tests/test_ww_prop.cpp $(PROP_SRC)

test-ww-prop: build/test_ww_prop
	build/test_ww_prop

build/audit: tools/audit.cpp src/model.cpp src/pairtab.cpp src/model.hpp src/pairtab.hpp $(CADICAL)/build/libcadical.a
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -I$(CADICAL)/src -o $@ tools/audit.cpp src/model.cpp src/pairtab.cpp $(CADICAL)/build/libcadical.a -lpthread

test: build/test_pairtab build/test_ew_adder build/test_ww_v2 test-wordwise test-ww-prop
	build/test_pairtab
	build/test_ew_adder
	build/test_ww_v2

.PHONY: all test test-wordwise test-ww-prop clean

clean:
	rm -f build/*.o build/shaman build/test_pairtab build/test_ew_adder build/test_ww_v2 build/test_wordwise build/test_ww_prop build/audit
	rm -rf build/base
