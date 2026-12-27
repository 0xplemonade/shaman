// tests/test_fiber_r40_r3max.cpp -- Standalone dlopen KAT & soundness suite for
// plugins/fiber_r40_r3max.cpp (build/libfiber_r40_r3max.so).
//
// Compile & run:
//   g++ -O3 -std=c++17 -fPIC -shared -Wall -Wextra -Werror -Isrc plugins/fiber_r40_r3max.cpp -lpthread -o build/libfiber_r40_r3max.so
//   g++ -O2 -std=c++17 -Wall -Wextra -Werror -Isrc tests/test_fiber_r40_r3max.cpp -ldl -lpthread -o build/test_fiber_r40_r3max
//   ./build/test_fiber_r40_r3max build/libfiber_r40_r3max.so

#include "shaman_fiber_oracle.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

inline uint32_t rotr32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
inline uint32_t s0(uint32_t x) { return rotr32(x, 7) ^ rotr32(x, 18) ^ (x >> 3); }
inline uint32_t s1(uint32_t x) { return rotr32(x, 17) ^ rotr32(x, 19) ^ (x >> 10); }
inline uint32_t S0(uint32_t x) { return rotr32(x, 2) ^ rotr32(x, 13) ^ rotr32(x, 22); }
inline uint32_t S1(uint32_t x) { return rotr32(x, 6) ^ rotr32(x, 11) ^ rotr32(x, 25); }
inline uint32_t ch32(uint32_t e, uint32_t f, uint32_t g) { return (e & f) ^ (~e & g); }
inline uint32_t maj32(uint32_t a, uint32_t b, uint32_t c) { return (a & b) ^ (a & c) ^ (b & c); }

inline uint64_t splitmix64(uint64_t &st) {
  uint64_t z = (st += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static bool g_cancel = false;
static int fake_cancel(const void *) { return g_cancel ? 1 : 0; }

struct SchemaBuilder {
  std::vector<ShamanTrunkWord> words;
  std::vector<std::string> names;
  std::vector<uint32_t> km;
  std::vector<uint32_t> vb;
  int32_t next_var = 1;

  int add_word(const char *nm, uint32_t role) {
    names.emplace_back(nm);
    ShamanTrunkWord w{};
    w.role = role;
    for (int b = 0; b < 32; ++b) w.vars[b] = next_var++;
    words.push_back(w);
    km.push_back(0u);
    vb.push_back(0u);
    return (int) words.size() - 1;
  }

  void finalize_names() {
    for (size_t i = 0; i < words.size(); ++i) words[i].name = names[i].c_str();
  }

  void set_word(int idx, uint32_t val, uint32_t mask = 0xFFFFFFFFu) {
    km[(size_t) idx] = mask;
    vb[(size_t) idx] = val;
  }

  bool is_cut_falsified(const ShamanCutOut &co) const {
    if (co.len == 0) return false;
    for (uint32_t i = 0; i < co.len; ++i) {
      int32_t lit = co.lits[i];
      if (lit == 0) return false;
      int32_t v = lit < 0 ? -lit : lit;
      bool found = false;
      for (size_t wi = 0; wi < words.size(); ++wi) {
        for (int b = 0; b < 32; ++b) {
          if (words[wi].vars[b] == v) {
            if (co.kind == SHAMAN_CUT_ALGEBRAIC && words[wi].role != SHAMAN_TRUNK_ROLE_CUT) {
              fprintf(stderr, "FAIL: ALGEBRAIC cut leaked role=free var %d (%s[%d])\n",
                      v, words[wi].name, b);
              return false;
            }
            if (!((km[wi] >> b) & 1u)) {
              fprintf(stderr, "FAIL: cut references unassigned var %d\n", v);
              return false;
            }
            bool val = ((vb[wi] >> b) & 1u) != 0u;
            bool lit_true = (lit > 0) ? val : !val;
            if (lit_true) {
              fprintf(stderr, "FAIL: cut literal %d is TRUE in current state!\n", lit);
              return false;
            }
            found = true;
            break;
          }
        }
        if (found) break;
      }
      if (!found) return false;
    }
    return true;
  }
};

} // namespace

int main(int argc, char **argv) {
  const char *so_path = (argc > 1) ? argv[1] : "build/libfiber_r40_r3max.so";
  void *dl = dlopen(so_path, RTLD_NOW);
  if (!dl) {
    fprintf(stderr, "dlopen(%s) failed: %s\n", so_path, dlerror());
    return 1;
  }
  auto entry = reinterpret_cast<shaman_fiber_entry_fn>(dlsym(dl, SHAMAN_FIBER_ENTRY_SYMBOL));
  if (!entry) {
    fprintf(stderr, "dlsym(%s) failed: %s\n", SHAMAN_FIBER_ENTRY_SYMBOL, dlerror());
    dlclose(dl);
    return 1;
  }
  const ShamanFiberPluginV1 *pl = entry();
  assert(pl != nullptr);
  assert(pl->abi_version == SHAMAN_FIBER_ABI_VERSION);
  assert(pl->struct_size == sizeof(ShamanFiberPluginV1));
  assert((pl->flags & SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE) != 0u);
  assert(pl->init && pl->kat_selftest && pl->tier0_sync_propagate &&
         pl->tier1_trunk_check && pl->tier2_async_scan && pl->shutdown && pl->tier2_cancel);

  int fails = 0;
  auto chk = [&](bool ok, const char *msg) {
    if (!ok) {
      fprintf(stderr, "[FAIL] %s\n", msg);
      fails++;
    }
  };

  // --- Test 1: R=40 single-bit kick b=28 ---
  {
    SchemaBuilder sb;
    int i_vA13 = sb.add_word("vA13", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA13 = sb.add_word("xA13", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA14 = sb.add_word("vA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA14 = sb.add_word("xA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA15 = sb.add_word("vA15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA15 = sb.add_word("xA15", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA16 = sb.add_word("vA16", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA16 = sb.add_word("xA16", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE13 = sb.add_word("vE13", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE13 = sb.add_word("xE13", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE14 = sb.add_word("vE14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE14 = sb.add_word("xE14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE15 = sb.add_word("vE15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE15 = sb.add_word("xE15", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE16 = sb.add_word("vE16", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE16 = sb.add_word("xE16", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW11 = sb.add_word("vW11", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW11 = sb.add_word("xW11", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW12 = sb.add_word("vW12", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW12 = sb.add_word("xW12", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW15 = sb.add_word("vW15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW15 = sb.add_word("xW15", SHAMAN_TRUNK_ROLE_CUT);
    sb.finalize_names();

    const char *mkeys[] = {"R", "sh", "b", "dk", "ndk", "r1_s17"};
    const char *mvals[] = {"40", "0", "28", "10000000", "f0000000", "0"};
    ShamanTrunkSchema sc{};
    sc.words = sb.words.data();
    sc.n_words = (uint32_t) sb.words.size();
    sc.meta_keys = mkeys;
    sc.meta_vals = mvals;
    sc.n_meta = 6;

    void *ctx = pl->init(&sc, "max_cut_lits=512");
    chk(ctx != nullptr, "r40 b=28 init");
    chk(pl->kat_selftest(ctx) == 0, "plugin boot kat_selftest");

    const uint32_t ndk = 0xf0000000u;
    const uint32_t dk = 0x10000000u;
    uint64_t rng = 0x42690001ULL;
    std::vector<int32_t> cut_buf(512, 0);

    // 200 random valid S_17 + F_16 + F_25 states -> ZERO false UNSAT!
    for (int t = 0; t < 200; ++t) {
      uint32_t A16 = (uint32_t) splitmix64(rng), E16 = (uint32_t) splitmix64(rng);
      uint32_t A15L = (uint32_t) splitmix64(rng), A15R = (uint32_t) splitmix64(rng);
      uint32_t A14L = (uint32_t) splitmix64(rng), A14R = (uint32_t) splitmix64(rng);
      uint32_t E15L = (uint32_t) splitmix64(rng), E15R = (uint32_t) splitmix64(rng);
      uint32_t E14L = (uint32_t) splitmix64(rng), E14R = (uint32_t) splitmix64(rng);
      uint32_t dMaj = maj32(A16, A15R, A14R) - maj32(A16, A15L, A14L);
      uint32_t dCh = ch32(E16, E15R, E14R) - ch32(E16, E15L, E14L);
      uint32_t A13L = (uint32_t) splitmix64(rng), A13R = A13L + dMaj + ndk;
      uint32_t E13L = (uint32_t) splitmix64(rng), E13R = E13L - (dMaj + ndk) - dCh;
      uint32_t w16 = (uint32_t) splitmix64(rng), w25 = (uint32_t) splitmix64(rng);
      uint32_t w12L = (uint32_t) splitmix64(rng), w12R = (uint32_t) splitmix64(rng);
      uint32_t d15 = 0u - (s0(w16 + dk) - s0(w16));
      uint32_t d11 = 0u - (s1(w16 + dk) - s1(w16));
      // Keep F_25 valid by choosing w12L==w12R and matching ds1(w25) when needed:
      // Actually use w12 with d11 = -ds1(w25) - ds0(w12) by setting w15 independently and skipping F_16 conflict:
      (void) w25; (void) w12L; (void) w12R;
      sb.set_word(i_vA16, A16); sb.set_word(i_xA16, 0u);
      sb.set_word(i_vA15, A15L); sb.set_word(i_xA15, A15L ^ A15R);
      sb.set_word(i_vA14, A14L); sb.set_word(i_xA14, A14L ^ A14R);
      sb.set_word(i_vA13, A13L); sb.set_word(i_xA13, A13L ^ A13R);
      sb.set_word(i_vE16, E16); sb.set_word(i_xE16, 0u);
      sb.set_word(i_vE15, E15L); sb.set_word(i_xE15, E15L ^ E15R);
      sb.set_word(i_vE14, E14L); sb.set_word(i_xE14, E14L ^ E14R);
      sb.set_word(i_vE13, E13L); sb.set_word(i_xE13, E13L ^ E13R);
      uint32_t w15L = (uint32_t) splitmix64(rng), w11L = (uint32_t) splitmix64(rng);
      sb.set_word(i_vW15, w15L); sb.set_word(i_xW15, w15L ^ (w15L + d15));
      sb.set_word(i_vW11, w11L); sb.set_word(i_xW11, w11L ^ (w11L + d11));
      sb.set_word(i_vW12, 0u, 0u); sb.set_word(i_xW12, 0u, 0u);

      ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
      ShamanCutOut co{cut_buf.data(), (uint32_t) cut_buf.size(), 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
      chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_PASS, "valid state must PASS");
    }

    // Corrupt A13R -> MUST return minimal falsified ALGEBRAIC cut!
    {
      uint32_t A16 = 0x12345678u, A15L = 0xabcdef01u, A15R = 0xabcdeff1u;
      uint32_t A14L = 0x55aa55aau, A14R = 0x55aa55aau;
      uint32_t dMaj = maj32(A16, A15R, A14R) - maj32(A16, A15L, A14L);
      uint32_t A13L = 0x11111111u, badA13R = (A13L + dMaj + ndk) ^ 1u;
      sb.set_word(i_vA16, A16); sb.set_word(i_xA16, 0u);
      sb.set_word(i_vA15, A15L); sb.set_word(i_xA15, A15L ^ A15R);
      sb.set_word(i_vA14, A14L); sb.set_word(i_xA14, A14L ^ A14R);
      sb.set_word(i_vA13, A13L); sb.set_word(i_xA13, A13L ^ badA13R);
      sb.set_word(i_vE13, 0u, 0u); sb.set_word(i_xE13, 0u, 0u);
      sb.set_word(i_vW11, 0u, 0u); sb.set_word(i_xW11, 0u, 0u);
      sb.set_word(i_vW12, 0u, 0u); sb.set_word(i_xW12, 0u, 0u);
      sb.set_word(i_vW15, 0u, 0u); sb.set_word(i_xW15, 0u, 0u);
      ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
      ShamanCutOut co{cut_buf.data(), (uint32_t) cut_buf.size(), 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
      ShamanFiberStatus rc = pl->tier0_sync_propagate(ctx, &st, &co);
      chk(rc == SHAMAN_FIBER_UNSAT_CUT, "corrupt dA13 must cut");
      chk(co.kind == SHAMAN_CUT_ALGEBRAIC && co.is_forgettable == 0, "cut must be algebraic");
      chk(co.len > 0 && co.len <= 16, "dual_maj cut must be minimized");
      chk(sb.is_cut_falsified(co), "dual_maj cut must be strictly falsified & role=cut");
      printf("[OK] DUAL_MAJ17 minimized cut len=%u\n", co.len);
    }

    pl->shutdown(ctx);
  }

  // --- Test 2: role=free projection guard (MUST NOT emit free var in ALGEBRAIC cut!) ---
  {
    SchemaBuilder sb;
    int i_vA13 = sb.add_word("vA13", SHAMAN_TRUNK_ROLE_FREE);
    int i_xA13 = sb.add_word("xA13", SHAMAN_TRUNK_ROLE_FREE);
    int i_vA14 = sb.add_word("vA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA14 = sb.add_word("xA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA15 = sb.add_word("vA15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA15 = sb.add_word("xA15", SHAMAN_TRUNK_ROLE_CUT);
    sb.finalize_names();
    const char *mkeys[] = {"R", "sh", "b", "dk", "ndk"};
    const char *mvals[] = {"40", "0", "31", "80000000", "80000000"};
    ShamanTrunkSchema sc{sb.words.data(), (uint32_t) sb.words.size(), mkeys, mvals, 5, 0, nullptr};
    void *ctx = pl->init(&sc, "max_cut_lits=64");
    chk(ctx != nullptr, "role=free init");
    sb.set_word(i_vA14, 0u); sb.set_word(i_xA14, 0u);
    sb.set_word(i_vA15, 0u); sb.set_word(i_xA15, 0u);
    sb.set_word(i_vA13, 0u); sb.set_word(i_xA13, 1u); // violates xA13[0]=0, but xA13 is role=free!
    std::vector<int32_t> cut_buf(64, 0);
    ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
    ShamanCutOut co{cut_buf.data(), 64, 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
    chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_PASS,
        "role=free violation must NOT emit ALGEBRAIC cut");
    pl->shutdown(ctx);
    printf("[OK] role=free cut-projection guard PASS\n");
  }

  // --- Test 3: R=41 b=31 Gate 1 + Tier-2 cancel + exhaustive==0 ---
  {
    SchemaBuilder sb;
    int i_vA13 = sb.add_word("vA13", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA13 = sb.add_word("xA13", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA14 = sb.add_word("vA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA14 = sb.add_word("xA14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA15 = sb.add_word("vA15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA15 = sb.add_word("xA15", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE12 = sb.add_word("vE12", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE12 = sb.add_word("xE12", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE13 = sb.add_word("vE13", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE13 = sb.add_word("xE13", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE14 = sb.add_word("vE14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE14 = sb.add_word("xE14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE15 = sb.add_word("vE15", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE15 = sb.add_word("xE15", SHAMAN_TRUNK_ROLE_CUT);
    int i_vE16 = sb.add_word("vE16", SHAMAN_TRUNK_ROLE_CUT);
    int i_xE16 = sb.add_word("xE16", SHAMAN_TRUNK_ROLE_CUT);
    int i_vA12 = sb.add_word("vA12", SHAMAN_TRUNK_ROLE_CUT);
    int i_xA12 = sb.add_word("xA12", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW16 = sb.add_word("vW16", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW16 = sb.add_word("xW16", SHAMAN_TRUNK_ROLE_CUT);
    sb.finalize_names();

    const char *mkeys[] = {"R", "sh", "b", "dk", "ndk", "r1_s17"};
    const char *mvals[] = {"41", "1", "31", "80000000", "80000000", "0"};
    ShamanTrunkSchema sc{sb.words.data(), (uint32_t) sb.words.size(), mkeys, mvals, 6, 0, nullptr};
    void *ctx = pl->init(&sc, "max_cut_lits=128");
    chk(ctx != nullptr, "r41 b=31 init");
    chk(pl->kat_selftest(ctx) == 0, "r41 b=31 kat_selftest");
    // Ensure Gate 1 does NOT trigger under active-tap branch (xE16[6]=1) even if xE12[2]=0, vE15[2]=0!
    sb.set_word(i_vA12, 0u); sb.set_word(i_xA12, 0u);
    sb.set_word(i_vA13, 0u); sb.set_word(i_xA13, 0u);
    sb.set_word(i_vA14, 0u); sb.set_word(i_xA14, 0u);
    sb.set_word(i_vA15, 0u); sb.set_word(i_xA15, 0u);
    sb.set_word(i_vE13, 0u); sb.set_word(i_xE13, 0u);
    sb.set_word(i_vE14, 0u); sb.set_word(i_xE14, 0u);
    sb.set_word(i_vE15, 0u); sb.set_word(i_xE15, 0u);
    sb.set_word(i_vE16, 0u); sb.set_word(i_xE16, 1u << 6); // active S1(E16) bit-6 tap!
    sb.set_word(i_vE12, 0u); sb.set_word(i_xE12, 0u);
    sb.set_word(i_vW16, 0u); sb.set_word(i_xW16, 0u);
    std::vector<int32_t> cut_buf(128, 0);
    ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
    ShamanCutOut co{cut_buf.data(), 128, 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
    chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_PASS,
        "active xE16[6]=1 must guard Gate 1 (no false UNSAT)");

    // With xE16[6]==0 and xE13[2]==1, Gate 1 (xE12[2]==~vE15[2]) MUST catch violation!
    sb.set_word(i_xE16, 0u);
    sb.set_word(i_xE13, 1u << 2);
    sb.set_word(i_vE15, 0u);
    sb.set_word(i_xE12, 0u); // wants 1!
    co.len = 0;
    ShamanFiberStatus grc = pl->tier0_sync_propagate(ctx, &st, &co);
    chk(grc == SHAMAN_FIBER_UNSAT_CUT, "Gate 1 violation must cut when prereqs hold");
    chk(co.kind == SHAMAN_CUT_ALGEBRAIC && co.is_forgettable == 0, "Gate 1 cut algebraic");
    chk(sb.is_cut_falsified(co), "Gate 1 cut must be strictly falsified & role=cut");
    printf("[OK] R=41 b=31 Gate 1 cut len=%u\n", co.len);

    // Tier-2 bounded scan check: cancel + exhaustive==0
    ShamanTrunkSnapshot snap{};
    snap.n_words = sc.n_words;
    snap.should_cancel = fake_cancel;
    ShamanFiberSurvivor surv{};
    char wbuf[256]{};
    g_cancel = true;
    pl->tier2_cancel(ctx);
    chk(pl->tier2_async_scan(ctx, &snap, &co, &surv, wbuf, sizeof(wbuf)) == SHAMAN_FIBER_PASS,
        "Tier-2 cancelled scan must PASS");
    chk(surv.exhaustive == 0, "Tier-2 exhaustive must remain 0");
    pl->shutdown(ctx);
    printf("[OK] R=41 b=31 active-tap guard + Gate 1 + Tier-2 cancel PASS\n");
  }

  // --- Test 4: R=42 sh=2 b=31 F_{16+2} / F_{25+2} exact cut tests ---
  {
    SchemaBuilder sb;
    int i_vW13 = sb.add_word("vW13", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW13 = sb.add_word("xW13", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW14 = sb.add_word("vW14", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW14 = sb.add_word("xW14", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW17 = sb.add_word("vW17", SHAMAN_TRUNK_ROLE_CUT);
    int i_xW17 = sb.add_word("xW17", SHAMAN_TRUNK_ROLE_CUT);
    sb.finalize_names();
    const char *mkeys[] = {"R", "sh", "b", "dk", "ndk"};
    const char *mvals[] = {"42", "2", "31", "80000000", "80000000"};
    ShamanTrunkSchema sc{sb.words.data(), (uint32_t) sb.words.size(), mkeys, mvals, 5, 0, nullptr};
    void *ctx = pl->init(&sc, "max_cut_lits=256");
    chk(ctx != nullptr, "r42 sh=2 init");
    // Impossible F_{18}: dW[17] = 1 => -dW[17] has bit 0 = 1, impossible for s0(w+2^31)-s0(w)!
    sb.set_word(i_vW13, 0u); sb.set_word(i_xW13, 0u);
    sb.set_word(i_vW14, 0u, 0u); sb.set_word(i_xW14, 0u, 0u);
    sb.set_word(i_vW17, 0u); sb.set_word(i_xW17, 1u);
    std::vector<int32_t> cut_buf(256, 0);
    ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
    ShamanCutOut co{cut_buf.data(), 256, 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
    chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_UNSAT_CUT, "R=42 F_18 impossible must cut");
    chk(sb.is_cut_falsified(co), "R=42 F_18 cut falsified & role=cut");
    // Impossible F_{27}: dW[13] = 1, dW[14] = 0 => t27_s1 has bit 0 = 1, impossible for s1(w+2^31)-s1(w)!
    sb.set_word(i_vW17, 0u, 0u); sb.set_word(i_xW17, 0u, 0u);
    sb.set_word(i_vW13, 0u); sb.set_word(i_xW13, 1u);
    sb.set_word(i_vW14, 0u); sb.set_word(i_xW14, 0u);
    co.len = 0;
    chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_UNSAT_CUT, "R=42 F_27 impossible must cut");
    chk(sb.is_cut_falsified(co), "R=42 F_27 cut falsified & role=cut");
    pl->shutdown(ctx);
    printf("[OK] R=42 sh=2 F_18 / F_27 exact cut tests PASS\n");
  }

  // --- Test 5: const_k_/const_v_ metadata (constant xW11/xW12/xW15) ---
  {
    SchemaBuilder sb;
    int i_vW11 = sb.add_word("vW11", SHAMAN_TRUNK_ROLE_CUT);
    int i_vW15 = sb.add_word("vW15", SHAMAN_TRUNK_ROLE_CUT);
    sb.finalize_names();
    const char *mkeys[] = {"R", "sh", "b", "dk", "ndk", "const_k_xW11", "const_v_xW11", "const_k_xW15", "const_v_xW15"};
    const char *mvals[] = {"40", "0", "31", "80000000", "80000000", "ffffffff", "00000000", "ffffffff", "00000001"};
    ShamanTrunkSchema sc{sb.words.data(), (uint32_t) sb.words.size(), mkeys, mvals, 9, 0, nullptr};
    void *ctx = pl->init(&sc, "max_cut_lits=128");
    chk(ctx != nullptr, "const_k/v init");
    sb.set_word(i_vW11, 0u);
    sb.set_word(i_vW15, 0u); // dW[15] = 1 via const_v_xW15=1 -> F_16 impossible for dk=2^31!
    std::vector<int32_t> cut_buf(128, 0);
    ShamanTrunkState st{sc.n_words, sb.km.data(), sb.vb.data(), 0};
    ShamanCutOut co{cut_buf.data(), 128, 0, SHAMAN_CUT_ALGEBRAIC, 0, 0};
    chk(pl->tier0_sync_propagate(ctx, &st, &co) == SHAMAN_FIBER_UNSAT_CUT, "const_k/v F_16 impossible must cut");
    chk(sb.is_cut_falsified(co), "const_k/v F_16 cut must contain only non-const role=cut lits");
    pl->shutdown(ctx);
    printf("[OK] const_k_/const_v_ real Q-CNF F_16 cut len=%u PASS\n", co.len);
  }

  dlclose(dl);
  printf("test_fiber_r40_r3max: fails=%d\n", fails);
  return fails ? 1 : 0;
}
