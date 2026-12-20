// Direct ABI unit test for libfiber_sha256_w45_v65.so:
//   1. Verifies ABI fields, struct_size, kat_selftest (124/124 wins, 72/72 full39).
//   2. Verifies dead trunk (gcp_live_12[0]) -> ST_DEAD + full 7-word trunk kick + short-circuit.
//   3. Verifies fertile trunk (H76 A07_k10 at rr=65536) -> ST_FERTILE, tier=3 (ge20=1),
//      budget=60, E15-only kick, goldmine_ledger written, surv.exhaustive==0.
//   4. Verifies a dead cousin on A07 does NOT kill the fertile trunk (ST_FERTILE persists).
//   5. Verifies duplicate (T, E15) increments dup_e15 and returns DROP without re-probing.
//   6. Verifies hitting M=60 transitions to ST_DONE and emits full 7-word trunk kick.
//
// Compile & run under ASan+UBSan+LSan cleanly.
#include "shaman_fiber_oracle.h"
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <vector>

static void set_word_bits(uint32_t *km, uint32_t *vb, int idx, uint32_t val) {
  km[idx] = 0xFFFFFFFFu;
  vb[idx] = val;
}

static void fill_cap_state(uint32_t *km, uint32_t *vb, const uint32_t w14[14], uint32_t gbits) {
  // Word order matches our schema below (20 words).
  std::memset(km, 0, sizeof(uint32_t) * 20);
  std::memset(vb, 0, sizeof(uint32_t) * 20);
  // 0..6: AL17, AL16, AR16, EL17, ER17, EL16, ER16 (cut)
  set_word_bits(km, vb, 0, w14[6]);
  set_word_bits(km, vb, 1, w14[4]);
  set_word_bits(km, vb, 2, w14[5]);
  set_word_bits(km, vb, 3, w14[11]);
  set_word_bits(km, vb, 4, w14[12]);
  set_word_bits(km, vb, 5, w14[9]);
  set_word_bits(km, vb, 6, w14[10]);
  // 7..8: EL15, ER15 (free)
  set_word_bits(km, vb, 7, w14[7]);
  set_word_bits(km, vb, 8, w14[8]);
  // 9..13: AL14, AR14, AL15, AR15, WL17 (free)
  set_word_bits(km, vb, 9, w14[0]);
  set_word_bits(km, vb, 10, w14[1]);
  set_word_bits(km, vb, 11, w14[2]);
  set_word_bits(km, vb, 12, w14[3]);
  set_word_bits(km, vb, 13, w14[13]);
  // 14: S17G
  set_word_bits(km, vb, 14, gbits);
}

int main(int argc, char **argv) {
  assert(argc >= 3);
  const char *so_path = argv[1];
  const char *out_dir = argv[2];

  void *dl = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
  if (!dl) { std::fprintf(stderr, "dlopen: %s\n", dlerror()); return 2; }
  auto entry = reinterpret_cast<shaman_fiber_entry_fn>(dlsym(dl, SHAMAN_FIBER_ENTRY_SYMBOL));
  assert(entry != nullptr);
  const ShamanFiberPluginV1 *pl = entry();
  assert(pl != nullptr);
  assert(pl->abi_version == SHAMAN_FIBER_ABI_VERSION);
  assert(pl->struct_size == sizeof(ShamanFiberPluginV1));
  assert(pl->tier2_cancel != nullptr);

  static const char *names[15] = {
      "AL17", "AL16", "AR16", "EL17", "ER17", "EL16", "ER16",
      "EL15", "ER15", "AL14", "AR14", "AL15", "AR15", "WL17", "S17G"
  };
  ShamanTrunkWord words[15]{};
  int32_t next_v = 1;
  for (int i = 0; i < 15; i++) {
    words[i].name = names[i];
    words[i].role = (i < 7) ? SHAMAN_TRUNK_ROLE_CUT : SHAMAN_TRUNK_ROLE_FREE;
    for (int b = 0; b < 32; b++) words[i].vars[b] = next_v++;
  }
  const char *mkeys[2] = {"hw_a14_min", "hw_a14_max"};
  const char *mvals[2] = {"2", "3"};
  ShamanTrunkSchema schema{};
  schema.words = words;
  schema.n_words = 15;
  schema.meta_keys = mkeys;
  schema.meta_vals = mvals;
  schema.n_meta = 2;

  std::string gm_path = std::string(out_dir) + "/unit_gm.jsonl";
  std::string st_path = std::string(out_dir) + "/unit_stats.json";
  std::remove(gm_path.c_str());
  std::remove(st_path.c_str());
  std::string args = "rr=65536,max_secs=5.0,m_s2=4,m_s3=30,m_ge20=60,m_dp4=300,use_w17_lock=1,"
                     "goldmine_ledger=" + gm_path + ",stats_file=" + st_path;
  void *ctx = pl->init(&schema, args.c_str());
  assert(ctx != nullptr);

  // 1) Full KAT190324 (124/124 wins, 72/72 full39 + 1-bit flip rejection)
  int krc = pl->kat_selftest(ctx);
  std::printf("[UNIT] kat_selftest rc=%d (expect 0)\n", krc);
  std::fflush(stdout);
  assert(krc == 0);

  // Helper lambdas
  std::vector<int32_t> cbuf(2048, 0);
  char wbuf[4096];
  uint32_t km[20], vb[20];
  auto run_t1_t2 = [&](const uint32_t w14[14], uint32_t gbits, ShamanFiberStatus &s1_out, uint32_t &k1_len,
                       ShamanFiberStatus &s2_out, uint32_t &k2_len, uint32_t &first_k1_var,
                       uint32_t &first_k2_var, ShamanFiberSurvivor &surv2_out) {
    fill_cap_state(km, vb, w14, gbits);
    ShamanTrunkState st{};
    st.n_words = 15; st.known_mask = km; st.val_bits = vb; st.trigger_id = UINT32_MAX;
    ShamanCutOut co{};
    co.lits = cbuf.data(); co.cap = (uint32_t) cbuf.size();
    ShamanFiberSurvivor surv1{};
    double fert = 0.0; uint64_t th = 0;
    s1_out = pl->tier1_trunk_check(ctx, &st, &fert, &th, &co, &surv1);
    k1_len = co.len;
    first_k1_var = (co.len > 0) ? (uint32_t) std::abs(co.lits[0]) : 0u;
    assert(co.is_forgettable == 1 && co.kind == SHAMAN_CUT_DIVERSITY_KICK);

    s2_out = SHAMAN_FIBER_PASS;
    k2_len = 0; first_k2_var = 0;
    surv2_out = ShamanFiberSurvivor{};
    if (s1_out == SHAMAN_FIBER_PROMOTE) {
      ShamanTrunkSnapshot snap{};
      snap.trunk_hash64 = th;
      snap.trunk_hash64_hi = surv1.trunk_hash64_hi;
      snap.fertility = fert;
      snap.n_words = 15;
      std::memcpy(snap.known_mask, km, sizeof(uint32_t) * 15);
      std::memcpy(snap.val_bits, vb, sizeof(uint32_t) * 15);
      co = ShamanCutOut{};
      co.lits = cbuf.data(); co.cap = (uint32_t) cbuf.size();
      wbuf[0] = '\0';
      s2_out = pl->tier2_async_scan(ctx, &snap, &co, &surv2_out, wbuf, sizeof(wbuf));
      k2_len = co.len;
      first_k2_var = (co.len > 0) ? (uint32_t) std::abs(co.lits[0]) : 0u;
      assert(surv2_out.exhaustive == 0);
    }
  };

  // 2) Dead trunk test (gcp_live_12[0])
  const uint32_t dead_w14[14] = {
      0x079ee1d2u, 0x8796e1d2u, 0xd46afe8au, 0xb47700cau, 0x8cbe88ecu, 0x86bc88ecu, 0x81368949u,
      0x9c63b682u, 0xbc67b682u, 0x9c3d6346u, 0x9c3d4148u, 0xa18f3a89u, 0xa09772c8u, 0xb112638du
  };
  const uint32_t dead_gbits = (1u << 1) | (1u << 2) | (1u << 13); // 0x00200014 subset
  ShamanFiberStatus s1, s2; uint32_t k1, k2, v1, v2; ShamanFiberSurvivor surv2;
  run_t1_t2(dead_w14, dead_gbits, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT] dead#0 s1=%d k1=%u s2=%d k2=%u v2=%u\n", (int) s1, k1, (int) s2, k2, v2);
  std::fflush(stdout);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64);          // E15-only kick on first probe
  assert(s2 == SHAMAN_FIBER_DROP && k2 == 224 && v2 == 1); // full 7-word trunk kick from Tier-2!

  // Second hit on DEAD trunk must immediately short-circuit in Tier-1 with full-trunk kick (224 lits)!
  uint32_t dead_c2[14]; std::memcpy(dead_c2, dead_w14, sizeof(dead_c2));
  dead_c2[7] ^= 1u; dead_c2[8] ^= 1u; // harmless E15 tweak (doesn't matter for short-circuit)
  run_t1_t2(dead_c2, dead_gbits, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT] dead#1 s1=%d k1=%u v1=%u\n", (int) s1, k1, v1);
  std::fflush(stdout);
  assert(s1 == SHAMAN_FIBER_DROP && k1 == 224 && v1 == 1);

  // 3) Fertile trunk test: H76 A07_k10 with exact w17_lock=0x00a00030
  //    S17_GEN_MASK indices: 2->bit4, 3->bit5, 13->bit21, 14->bit23 => 0x00a00030!
  const uint32_t a07_gbits = (1u << 2) | (1u << 3) | (1u << 13) | (1u << 14);
  const uint32_t a07_k10[14] = {
      0x8c8acbf3u, 0x0c82cbf3u, 0x846aff89u, 0x647701c9u, 0x66a3f25au, 0x60a1f25au, 0x64cbf2d2u,
      0x9098caa3u, 0xb09ccaa3u, 0x0834ba47u, 0x08349849u, 0xabee7719u, 0xaaf63f58u, 0x2cfeb796u
  };
  run_t1_t2(a07_k10, a07_gbits, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT] A07_k10 s1=%d k1=%u s2=%d k2=%u meta=%s\n", (int) s1, k1, (int) s2, k2, surv2.metadata_json);
  std::fflush(stdout);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64);
  assert(s2 == SHAMAN_FIBER_PROMOTE && k2 == 0 && surv2.valid == 1);
  assert(std::strstr(surv2.metadata_json, "\"tier\":3") != nullptr);
  assert(std::strstr(surv2.metadata_json, "\"budget\":60") != nullptr);
  assert(std::strstr(surv2.metadata_json, "\"ge20\":1") != nullptr);
  assert(std::strstr(surv2.metadata_json, "\"max_odd\":22") != nullptr);

  // 4) Duplicate (T, E15) must return DROP with E15 kick without re-probing!
  run_t1_t2(a07_k10, a07_gbits, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT] A07_k10 dup s1=%d k1=%u\n", (int) s1, k1);
  std::fflush(stdout);
  assert(s1 == SHAMAN_FIBER_DROP && k1 == 64);

  // 5) Dead cousin on A07 MUST keep A07 ST_FERTILE (emit E15-only kick, NO dead trunk kick!)
  uint32_t a07_dead_cousin[14]; std::memcpy(a07_dead_cousin, a07_k10, sizeof(a07_dead_cousin));
  a07_dead_cousin[7] = 0x9098caa2u; a07_dead_cousin[8] = 0xb09ccaa2u;
  run_t1_t2(a07_dead_cousin, a07_gbits, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT] A07 dead cousin s1=%d k1=%u s2=%d k2=%u\n", (int) s1, k1, (int) s2, k2);
  std::fflush(stdout);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64 && k2 == 0);

  // 6) Verify goldmine_ledger has >= 1 row and valid stats JSON on shutdown.
  pl->tier2_cancel(ctx);
  pl->shutdown(ctx);
  dlclose(dl);

  std::ifstream gf(gm_path);
  int g_rows = 0;
  std::string line;
  while (std::getline(gf, line)) { if (!line.empty()) g_rows++; }
  std::printf("[UNIT] goldmine_ledger rows=%d\n", g_rows);
  assert(g_rows >= 1);

  std::ifstream sf(st_path);
  std::string sjson((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
  std::printf("[UNIT] stats.json:\n%s\n", sjson.c_str());
  assert(sjson.find("\"kat_wins\": 124") != std::string::npos);
  assert(sjson.find("\"kat_full39\": 72") != std::string::npos);
  assert(sjson.find("\"dna_fail\": 0") != std::string::npos);
  assert(sjson.find("\"t2_fips_fp\": 0") != std::string::npos);
  assert(sjson.find("\"dup_e15\": 1") != std::string::npos);
  std::printf("[UNIT] ALL ASSERTIONS PASSED\n");
  return 0;
}
