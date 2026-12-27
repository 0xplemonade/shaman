CC ?= gcc
CXX ?= g++
OPT_FLAGS ?= -O3 -march=native
EXTRA_CXXFLAGS ?=
CADICAL ?= third_party/cadical
SHAMAN_CADICAL_V25 ?= $(if $(wildcard $(CADICAL)/src/automod_v25.hpp),1,0)
V25_DEF := $(if $(filter 1,$(SHAMAN_CADICAL_V25)),-DSHAMAN_CADICAL_V25,)
CXXFLAGS ?= $(OPT_FLAGS) $(EXTRA_CXXFLAGS) $(V25_DEF) -g -std=c++17 -Wall -Wextra -DNDEBUG
LDFLAGS ?=
HDR = src/pairtab.hpp src/ew_adder.hpp src/model.hpp src/round_profile.hpp src/kc2_adaptive.hpp src/shaprop.hpp src/wordwise.hpp \
      src/wavefront_mcao.hpp src/seismic_optics.hpp src/carry_knife.hpp src/bangbang_switch.hpp \
      src/pincer_dir.hpp src/pincer_heuristics.hpp src/r3max_prop.hpp src/spectral_prior.hpp \
      src/sha_nnue.hpp src/weightcraft_heuristic.hpp src/weightcraft_v2_distilled.hpp \
      src/g4_shm_blackboard.hpp src/automod_v25.hpp \
      src/shaman_fiber_oracle.h src/shaman_fiber_engine.hpp
OBJ = build/pairtab.o build/ew_adder.o build/model.o build/round_profile.o build/kc2_adaptive.o build/r3max_prop.o build/shaprop.o build/wordwise.o \
      build/wavefront_mcao.o build/seismic_optics.o build/carry_knife.o build/bangbang_switch.o build/main.o

all: build/shaman

build/shaprop.o: src/shaprop.cpp $(HDR) src/sha_nnue_cf_weights.hpp
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -I$(CADICAL)/src -c $< -o $@

build/%.o: src/%.cpp $(HDR)
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -I$(CADICAL)/src -c $< -o $@

build/shaman: $(OBJ) $(CADICAL)/build/libcadical.a
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $(OBJ) $(CADICAL)/build/libcadical.a -lpthread -lrt -ldl -rdynamic

plugins: build/libfiber_toy_planted_sat.so build/libfiber_blake3_slide_demo.so

plugins-prod: build/libfiber_sha256_w45_v65.so build/libfiber_sha256_w79_voltron.so build/libfiber_blake3_r3_h78.so build/libfiber_blake3_g0g4.so build/libfiber_fuse_sfs_mitm.so build/libfiber_r40_r3max.so

plugins-all: plugins plugins-prod

build/libfiber_r40_r3max.so: plugins/fiber_r40_r3max.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc $< -lpthread -o $@

build/test_fiber_r40_r3max: tests/test_fiber_r40_r3max.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ $< -ldl -lpthread

build/libfiber_toy_planted_sat.so: plugins/fiber_toy_planted_sat.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc $< -o $@

build/libfiber_blake3_slide_demo.so: plugins/fiber_blake3_slide_demo.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc $< -o $@

build/closer_v65_embed.o: plugins/closer_v65_embed.c plugins/closer_v65_embed.h
	@mkdir -p build
	$(CC) -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -fPIC -Wall -Wextra -Werror -Iplugins -c $< -o $@

build/libfiber_sha256_w45_v65.so: plugins/fiber_sha256_w45_v65.cpp build/closer_v65_embed.o src/shaman_fiber_oracle.h plugins/closer_v65_embed.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc -Iplugins plugins/fiber_sha256_w45_v65.cpp build/closer_v65_embed.o -lpthread -o $@

build/closer_v7p5_embed.o: plugins/closer_v7p5_embed.c plugins/closer_v7p5_embed.h plugins/r10_c9_dp64.h
	@mkdir -p build
	$(CC) -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -fPIC -Wall -Wextra -Werror -Iplugins -c $< -o $@

build/closer_v7p8_wave84.o: plugins/closer_v7p8_wave84.c plugins/closer_v7p8_wave84.h plugins/r10_c9_dp64.h include/s3_exact_128_u64x2.h
	@mkdir -p build
	$(CC) -O3 -std=c11 -D_POSIX_C_SOURCE=200809L -fPIC -Wall -Wextra -Werror -Iinclude -Iplugins -c $< -o $@

build/test_closer_v7p8: tests/test_closer_v7p8.c build/closer_v7p8_wave84.o plugins/closer_v7p8_wave84.h plugins/r10_c9_dp64.h include/s3_exact_128_u64x2.h
	@mkdir -p build
	$(CC) -O2 -std=c11 -D_POSIX_C_SOURCE=200809L -Wall -Wextra -Werror -Iinclude -Iplugins -o $@ tests/test_closer_v7p8.c build/closer_v7p8_wave84.o -lpthread -lm

build/libfiber_sha256_w79_voltron.so: plugins/fiber_sha256_w79_voltron.cpp build/closer_v7p5_embed.o src/shaman_fiber_oracle.h plugins/closer_v7p5_embed.h plugins/r10_c9_dp64.h
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc -Iplugins plugins/fiber_sha256_w79_voltron.cpp build/closer_v7p5_embed.o -lpthread -lm -o $@

build/libfiber_blake3_r3_h78.so: plugins/fiber_blake3_r3_h78.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc $< -o $@

build/libfiber_blake3_g0g4.so: plugins/fiber_blake3_g0g4.c src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CC) -O3 -std=c99 -fPIC -shared -Wall -Wextra -Werror -Isrc $< -o $@

build/libfiber_fuse_sfs_mitm.so: plugins/fiber_fuse_sfs_mitm.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -pedantic -Isrc $< -o $@

build/test_fiber_w45_abi: tests/test_fiber_w45_abi.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ $< -ldl

build/test_fiber_w79_abi: tests/test_fiber_w79_abi.cpp src/shaman_fiber_oracle.h
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ $< -lpthread -ldl

test-fiber-plugins: build/shaman plugins plugins-prod build/test_fiber_w45_abi build/test_fiber_r40_r3max
	$(MAKE) -C blake3 build/blake3_shaman_fiber
	./build/test_fiber_r40_r3max build/libfiber_r40_r3max.so
	python3 -O -B tests/test_fiber_plugins.py -v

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

build/test_neural_heuristics: tests/test_neural_heuristics.cpp src/sha_nnue.hpp src/sha_nnue_cf_weights.hpp src/weightcraft_heuristic.hpp src/weightcraft_v2_distilled.hpp
	@mkdir -p build
	$(CXX) $(OPT_FLAGS) -std=c++17 -Wall -Wextra -Isrc -o $@ tests/test_neural_heuristics.cpp

build/test_lean4_guard_pack: tests/test_lean4_guard_pack.c include/lean4_0fn_guard_pack.h
	@mkdir -p build
	$(CC) -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Iinclude -o $@ tests/test_lean4_guard_pack.c

build/test_lean4_guard_pack_v2: tests/test_lean4_guard_pack_v2.c include/lean4_0fn_guard_pack_v2.h
	@mkdir -p build
	$(CC) -std=c99 -O3 -Wall -Wextra -Werror -pedantic -Iinclude -o $@ tests/test_lean4_guard_pack_v2.c

build/test_s3_exact_128: tests/test_s3_exact_128.c include/s3_exact_128_u64x2.h
	@mkdir -p build
	$(CC) -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -o $@ tests/test_s3_exact_128.c

build/test_dw18_modnaf1_inv: tests/test_dw18_modnaf1_inv.c include/dw18_modnaf1_inv.h
	@mkdir -p build
	$(CC) -std=c99 -O2 -Wall -Wextra -Wpedantic -Werror -Iinclude -o $@ tests/test_dw18_modnaf1_inv.c

build/test_r39_propagators: tests/test_r39_propagators.cpp src/pairtab.cpp src/pairtab.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ tests/test_r39_propagators.cpp src/pairtab.cpp

build/test_r3max_xor: tests/test_r3max_xor.cpp src/r3max_prop.cpp src/r3max_prop.hpp src/pairtab.cpp src/pairtab.hpp src/model.hpp
	@mkdir -p build
	$(CXX) -O3 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ tests/test_r3max_xor.cpp src/r3max_prop.cpp src/pairtab.cpp

# Propagator unit test using a stub CaDiCaL interface (no CaDiCaL build required).
PROP_SRC = src/shaprop.cpp src/r3max_prop.cpp src/kc2_adaptive.cpp src/wordwise.cpp src/wavefront_mcao.cpp src/seismic_optics.cpp \
           src/carry_knife.cpp src/bangbang_switch.cpp src/ew_adder.cpp src/model.cpp src/pairtab.cpp

build/test_kc2_adaptive: tests/test_kc2_adaptive.cpp src/kc2_adaptive.cpp src/kc2_adaptive.hpp src/r3max_prop.cpp src/r3max_prop.hpp src/pairtab.cpp src/pairtab.hpp src/model.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -Isrc -o $@ tests/test_kc2_adaptive.cpp src/kc2_adaptive.cpp src/r3max_prop.cpp src/pairtab.cpp

build/test_round_profile: tests/test_round_profile.cpp tests/stub/cadical.hpp src/round_profile.cpp src/round_profile.hpp src/kc2_adaptive.hpp src/model.hpp src/shaprop.hpp
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -Werror -DSHAMAN_STUB_CADICAL -Itests/stub -Isrc -o $@ tests/test_round_profile.cpp src/round_profile.cpp
build/test_ww_prop: tests/test_ww_prop.cpp tests/stub/cadical.hpp $(PROP_SRC) $(HDR)
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DSHAMAN_STUB_CADICAL -Itests/stub -Isrc -o $@ tests/test_ww_prop.cpp $(PROP_SRC)

build/test_vx_pairbit: tests/test_vx_pairbit.cpp tests/stub/cadical.hpp $(PROP_SRC) $(HDR)
	@mkdir -p build
	$(CXX) -O2 -std=c++17 -Wall -Wextra -DSHAMAN_STUB_CADICAL -Itests/stub -Isrc -o $@ tests/test_vx_pairbit.cpp $(PROP_SRC)

test-ww-prop: build/test_ww_prop
	build/test_ww_prop

build/audit: tools/audit.cpp src/model.cpp src/pairtab.cpp src/model.hpp src/pairtab.hpp $(CADICAL)/build/libcadical.a
	@mkdir -p build
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -I$(CADICAL)/src -o $@ tools/audit.cpp src/model.cpp src/pairtab.cpp $(CADICAL)/build/libcadical.a -lpthread

build/uf_distill_miner: tools/uf_distill_miner.cpp
	@mkdir -p build
	$(CXX) -std=c++17 -O3 -Wall -Wextra -Werror -o $@ $<

uf_distill_miner: build/uf_distill_miner

test-tools:
	python3 -O -B tests/test_defensive_regressions.py -v
	python3 -O -B tests/test_verify_r40_universal.py -v
	python3 -O -B tests/test_r40_tools.py -v

test: build/test_pairtab build/test_ew_adder build/test_vx_pairbit build/test_r3max_xor build/test_kc2_adaptive build/test_round_profile build/test_ww_v2 build/test_neural_heuristics build/test_lean4_guard_pack build/test_lean4_guard_pack_v2 build/test_s3_exact_128 build/test_dw18_modnaf1_inv build/test_r39_propagators build/test_closer_v7p8 test-wordwise test-ww-prop test-tools
	build/test_pairtab
	build/test_ew_adder
	build/test_vx_pairbit
	build/test_r3max_xor
	build/test_kc2_adaptive
	build/test_round_profile
	build/test_ww_v2
	build/test_neural_heuristics
	build/test_lean4_guard_pack
	build/test_lean4_guard_pack_v2
	build/test_s3_exact_128
	build/test_dw18_modnaf1_inv
	build/test_r39_propagators
	build/test_closer_v7p8

.PHONY: all plugins plugins-prod plugins-all uf_distill_miner test test-wordwise test-ww-prop test-tools test-fiber-plugins clean

clean:
	rm -f build/*.o build/shaman build/libfiber_*.so build/test_pairtab build/test_ew_adder build/test_vx_pairbit build/test_r3max_xor build/test_kc2_adaptive build/test_round_profile build/test_ww_v2 build/test_neural_heuristics build/test_lean4_guard_pack build/test_lean4_guard_pack_v2 build/test_s3_exact_128 build/test_dw18_modnaf1_inv build/test_r39_propagators build/test_closer_v7p8 build/test_wordwise build/test_ww_prop build/test_fiber_w45_abi build/test_fiber_w79_abi build/test_fiber_r40_r3max build/audit build/uf_distill_miner
	rm -rf build/base
