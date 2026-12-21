// Direct ABI + zero-FN + Smart CDCL Feedback + concurrency test for libfiber_sha256_w79_voltron.so.
//
// Attribution:
//   - Lamb (@lamb356): Waves 64-79 E202, w16[13]=1, mc<=10, ctz=0, JointE8DP, Voltron filters.
//   - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028).
//   - CyberAxe (@Jbenisek): start_step=13 closer, xA14[31]==1, b=18 gap-jump.
#include "shaman_fiber_oracle.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <string>
#include <thread>
#include <vector>

static void set_word(uint32_t *km, uint32_t *vb, int idx, uint32_t val) {
  km[idx] = 0xFFFFFFFFu;
  vb[idx] = val;
}

static void fill_state(uint32_t *km, uint32_t *vb, const uint32_t w14[14],
                       uint32_t gbits, uint32_t el12, uint32_t er12) {
  std::memset(km, 0, sizeof(uint32_t) * 19);
  std::memset(vb, 0, sizeof(uint32_t) * 19);
  // 0..5: AL14, AR14, AL15, AR15, AL16, AR16 (role=cut)
  for (int i = 0; i < 6; i++) set_word(km, vb, i, w14[i]);
  // 6..13: AL17, EL15, ER15, EL16, ER16, EL17, ER17, WL17 (role=free)
  for (int i = 6; i < 14; i++) set_word(km, vb, i, w14[i]);
  // 14: S17G, 15: EL12, 16: ER12
  set_word(km, vb, 14, gbits);
  set_word(km, vb, 15, el12);
  set_word(km, vb, 16, er12);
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
  assert(std::strcmp(pl->name, "fiber_sha256_w79_voltron") == 0);
  assert(pl->tier2_cancel != nullptr);

  static const char *names[17] = {
      "AL14", "AR14", "AL15", "AR15", "AL16", "AR16",
      "AL17", "EL15", "ER15", "EL16", "ER16", "EL17", "ER17", "WL17",
      "S17G", "EL12", "ER12"
  };
  ShamanTrunkWord words[17]{};
  int32_t next_v = 1;
  for (int i = 0; i < 17; i++) {
    words[i].name = names[i];
    words[i].role = (i < 6) ? SHAMAN_TRUNK_ROLE_CUT : SHAMAN_TRUNK_ROLE_FREE;
    for (int b = 0; b < 32; b++) words[i].vars[b] = next_v++;
  }
  const char *mkeys[5] = {"hw_a14_min", "hw_a14_max", "xa14_msb1", "max_he12", "min_e12_00"};
  const char *mvals[5] = {"1", "3", "1", "22", "0"};
  ShamanTrunkSchema schema{};
  schema.words = words;
  schema.n_words = 17;
  schema.meta_keys = mkeys;
  schema.meta_vals = mvals;
  schema.n_meta = 5;

  std::string gm_path = std::string(out_dir) + "/unit_w79_gm.jsonl";
  std::string st_path = std::string(out_dir) + "/unit_w79_stats.json";
  std::remove(gm_path.c_str());
  std::remove(st_path.c_str());
  std::string args = "voltron=1,rr=65536,max_secs=5.0,max_he12=22,min_he11=18,req_odd=1,"
                     "block_mode=cap6,block_on=da6,m_s2=4,m_da6=16,m_ge20=40,m_dp4=200,"
                     "use_w17_lock=1,goldmine_ledger=" + gm_path + ",stats_file=" + st_path;
  void *ctx = pl->init(&schema, args.c_str());
  assert(ctx != nullptr);

  // 1) Full Voltron self-test (v75 + v76 + v77) + KAT190324 (124/124 wins, 124/124 full39, 0 fail, 1-bit flip reject)
  auto v77_selftest = reinterpret_cast<int (*)(void)>(dlsym(dl, "closer_v7p7_selftest"));
  assert(v77_selftest != nullptr);
  int v77_rc = v77_selftest();
  std::printf("[UNIT-W79] closer_v7p7_selftest rc=%d (expect 0)\n", v77_rc);
  assert(v77_rc == 0);

  auto v77_gate = reinterpret_cast<int (*)(uint32_t, uint32_t, uint32_t, uint32_t,
                                           uint32_t, uint32_t, uint32_t, uint32_t,
                                           uint32_t, int, int)>(dlsym(dl, "v77_r10_dp64_gate"));
  assert(v77_gate != nullptr);
  // Fail-open contract: d12_residual != 0u MUST return 1 even for inconsistent dE10.
  assert(v77_gate(0u, 0u, 0u, 0u, 0u, 0u, 0x40u, 0x3fu, 1u, 1, 512) == 1);

  int krc = pl->kat_selftest(ctx);
  std::printf("[UNIT-W79] kat_selftest rc=%d (expect 0)\n", krc);
  std::fflush(stdout);
  assert(krc == 0);

  std::vector<int32_t> cbuf(2048, 0);
  char wbuf[4096];
  uint32_t km[19], vb[19];
  auto run_t1_t2 = [&](const uint32_t w14[14], uint32_t gbits, uint32_t el12, uint32_t er12,
                       ShamanFiberStatus &s1_out, uint32_t &k1_len,
                       ShamanFiberStatus &s2_out, uint32_t &k2_len,
                       uint32_t &first_k1_var, uint32_t &first_k2_var,
                       ShamanFiberSurvivor &surv2_out) {
    fill_state(km, vb, w14, gbits, el12, er12);
    ShamanTrunkState st{};
    st.n_words = 17; st.known_mask = km; st.val_bits = vb; st.trigger_id = UINT32_MAX;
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
      snap.n_words = 17;
      std::memcpy(snap.known_mask, km, sizeof(uint32_t) * 17);
      std::memcpy(snap.val_bits, vb, sizeof(uint32_t) * 17);
      co = ShamanCutOut{};
      co.lits = cbuf.data(); co.cap = (uint32_t) cbuf.size();
      wbuf[0] = '\0';
      s2_out = pl->tier2_async_scan(ctx, &snap, &co, &surv2_out, wbuf, sizeof(wbuf));
      k2_len = co.len;
      first_k2_var = (co.len > 0) ? (uint32_t) std::abs(co.lits[0]) : 0u;
      assert(surv2_out.exhaustive == 0);
    }
  };

  // 2) DNA rejection: ctz(xE12) == 6 freeze theorem MUST be rejected with cap6 kick (192 lits, var 1..192)!
  const uint32_t dead_w14[14] = {
      0x079ee1d2u, 0x8796e1d2u, 0xd46afe8au, 0xb47700cau, 0x8cbe88ecu, 0x86bc88ecu, 0x81368949u,
      0x9c63b682u, 0xbc67b682u, 0x9c3d6346u, 0x9c3d4148u, 0xa18f3a89u, 0xa09772c8u, 0xb112638du
  };
  const uint32_t dead_gbits = (1u << 1) | (1u << 2) | (1u << 13);
  ShamanFiberStatus s1, s2; uint32_t k1, k2, v1, v2; ShamanFiberSurvivor surv2;
  run_t1_t2(dead_w14, dead_gbits, 0x00000000u, 0x00000040u, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT-W79] ctz12==6 reject s1=%d k1=%u v1=%u\n", (int) s1, k1, v1);
  assert(s1 == SHAMAN_FIBER_DROP && k1 == 192 && v1 == 1);

  // 3) Dead cap test (min_e12_00=0, el12=0xffffffff, er12=0xfffffffe => 00-count == 0 ACCEPTED by unlocked DNA!)
  run_t1_t2(dead_w14, dead_gbits, 0xFFFFFFFFu, 0xFFFFFFFEu, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT-W79] dead#0 (e12_00=0) s1=%d k1=%u s2=%d k2=%u v2=%u\n", (int) s1, k1, (int) s2, k2, v2);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64);          // E15 kick on first probe
  assert(s2 == SHAMAN_FIBER_DROP && k2 == 192 && v2 == 1); // 192-lit (AL14..AR16) blocking clause!

  // Second hit on same (AL14..AR16) MUST immediately short-circuit in Tier-1 with 192-lit blocking clause!
  uint32_t dead_c2[14]; std::memcpy(dead_c2, dead_w14, sizeof(dead_c2));
  dead_c2[7] ^= 1u; dead_c2[8] ^= 1u;
  run_t1_t2(dead_c2, dead_gbits, 0xFFFFFFFFu, 0xFFFFFFFEu, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT-W79] dead#1 short-circuit s1=%d k1=%u v1=%u\n", (int) s1, k1, v1);
  assert(s1 == SHAMAN_FIBER_DROP && k1 == 192 && v1 == 1);

  // 4) Fertile cap test: H76 A07_k10 (xA14[31]==1, hwA14=2, w17_lock=0x00a00030)
  const uint32_t a07_gbits = (1u << 2) | (1u << 3) | (1u << 13) | (1u << 14);
  const uint32_t a07_k10[14] = {
      0x8c8acbf3u, 0x0c82cbf3u, 0x846aff89u, 0x647701c9u, 0x66a3f25au, 0x60a1f25au, 0x64cbf2d2u,
      0x9098caa3u, 0xb09ccaa3u, 0x0834ba47u, 0x08349849u, 0xabee7719u, 0xaaf63f58u, 0x2cfeb796u
  };
  run_t1_t2(a07_k10, a07_gbits, 0xFFFFFFFFu, 0xFFFFFFFEu, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT-W79] A07_k10 s1=%d k1=%u s2=%d k2=%u meta=%s\n", (int) s1, k1, (int) s2, k2, surv2.metadata_json);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64);
  assert(s2 == SHAMAN_FIBER_PROMOTE && k2 == 0 && surv2.valid == 1);
  assert(std::strstr(surv2.metadata_json, "\"tier\":3") != nullptr);
  assert(std::strstr(surv2.metadata_json, "\"ge20\":1") != nullptr);

  // 5) Duplicate (cap, E15) blocked with 192-lit cap6 kick without re-probing!
  run_t1_t2(a07_k10, a07_gbits, 0xFFFFFFFFu, 0xFFFFFFFEu, s1, k1, s2, k2, v1, v2, surv2);
  assert(s1 == SHAMAN_FIBER_DROP && k1 == 192);

  // 6) Dead cousin on fertile A07_k10 keeps ST_FERTILE!
  uint32_t a07_dead_cousin[14]; std::memcpy(a07_dead_cousin, a07_k10, sizeof(a07_dead_cousin));
  a07_dead_cousin[7] = 0x9098caa2u; a07_dead_cousin[8] = 0xb09ccaa2u;
  run_t1_t2(a07_dead_cousin, a07_gbits, 0xFFFFFFFFu, 0xFFFFFFFEu, s1, k1, s2, k2, v1, v2, surv2);
  std::printf("[UNIT-W79] A07 dead cousin s1=%d k1=%u s2=%d k2=%u\n", (int) s1, k1, (int) s2, k2);
  assert(s1 == SHAMAN_FIBER_PROMOTE && k1 == 64 && k2 == 0);

  // 7) 2-thread concurrent Tier-2 stress on a fresh ctx (min_he11=1, req_odd=0 for kat190324's hwE11=12, ctz11=7 wins!)
  //    Also verify req_odd=0 does NOT reject even-dE11 (b0b0) trunks when AL8..AR10 are present,
  //    while req_odd=1 (default) still rejects them with a cap6 drop.
  {
    static const char *b0_names[23] = {
        "AL14", "AR14", "AL15", "AR15", "AL16", "AR16",
        "AL17", "EL15", "ER15", "EL16", "ER16", "EL17", "ER17", "WL17",
        "S17G", "EL12", "ER12",
        "AL8", "AR8", "AL9", "AR9", "AL10", "AR10"
    };
    ShamanTrunkWord b0_words[23]{};
    int32_t nv = 1;
    for (int i = 0; i < 23; i++) {
      b0_words[i].name = b0_names[i];
      b0_words[i].role = (i < 6) ? SHAMAN_TRUNK_ROLE_CUT : SHAMAN_TRUNK_ROLE_FREE;
      for (int b = 0; b < 32; b++) b0_words[i].vars[b] = nv++;
    }
    const char *bmkeys[5] = {"hw_a14_min", "hw_a14_max", "xa14_msb1", "max_he12", "min_e12_00"};
    const char *bmvals[5] = {"1", "3", "1", "32", "0"};
    ShamanTrunkSchema b0_schema{};
    b0_schema.words = b0_words;
    b0_schema.n_words = 23;
    b0_schema.meta_keys = bmkeys;
    b0_schema.meta_vals = bmvals;
    b0_schema.n_meta = 5;
    uint32_t bkm[23], bvb[23];
    std::memset(bkm, 0, sizeof(bkm));
    std::memset(bvb, 0, sizeof(bvb));
    for (int i = 0; i < 14; i++) set_word(bkm, bvb, i, a07_k10[i]);
    set_word(bkm, bvb, 14, a07_gbits);
    set_word(bkm, bvb, 15, 0xFFFFFFFFu);
    set_word(bkm, bvb, 16, 0xFFFFFFFEu);
    // AL8=0, AR8=0x80000000, AL9=AR9=0, AL10=0, AR10=2 => hw_xA10=1 (passes hw_xA10),
    // dS0_A10=S0(2)=0x80100800, dmaj10=0 => dE11=0x7feff800 (ctz=11, even b0b0!).
    set_word(bkm, bvb, 17, 0x00000000u);
    set_word(bkm, bvb, 18, 0x80000000u);
    set_word(bkm, bvb, 19, 0x00000000u);
    set_word(bkm, bvb, 20, 0x00000000u);
    set_word(bkm, bvb, 21, 0x00000000u);
    set_word(bkm, bvb, 22, 0x00000002u);
    ShamanTrunkState bst{};
    bst.n_words = 23; bst.known_mask = bkm; bst.val_bits = bvb; bst.trigger_id = UINT32_MAX;
    auto check_b0b0 = [&](int req_odd_val, std::string &stats_out) -> ShamanFiberStatus {
      std::string sp = std::string(out_dir) + "/b0b0_req_odd_" + std::to_string(req_odd_val) + ".json";
      std::remove(sp.c_str());
      std::string bargs = "voltron=1,rr=1,max_secs=2.0,max_he12=32,min_he11=1,req_odd="
                          + std::to_string(req_odd_val) + ",block_mode=cap6,use_w17_lock=0,stats_file=" + sp;
      void *bctx = pl->init(&b0_schema, bargs.c_str());
      assert(bctx != nullptr);
      std::vector<int32_t> bcb(2048, 0);
      ShamanCutOut bco{};
      bco.lits = bcb.data(); bco.cap = (uint32_t) bcb.size();
      ShamanFiberSurvivor bsv{};
      double bf = 0.0; uint64_t bth = 0;
      ShamanFiberStatus bs = pl->tier1_trunk_check(bctx, &bst, &bf, &bth, &bco, &bsv);
      pl->tier2_cancel(bctx);
      pl->shutdown(bctx);
      std::ifstream bsf(sp);
      stats_out.assign((std::istreambuf_iterator<char>(bsf)), std::istreambuf_iterator<char>());
      return bs;
    };
    std::string st_odd, st_b0;
    ShamanFiberStatus bs_odd = check_b0b0(1, st_odd);
    ShamanFiberStatus bs_b0  = check_b0b0(0, st_b0);
    std::printf("[UNIT-W79] b0b0 even-dE11 req_odd=1->%d (expect DROP) req_odd=0->%d (expect PROMOTE)\n",
                (int) bs_odd, (int) bs_b0);
    assert(bs_odd == SHAMAN_FIBER_DROP && st_odd.find("\"dna_fail\": 1") != std::string::npos);
    assert(bs_b0 == SHAMAN_FIBER_PROMOTE && st_b0.find("\"dna_fail\": 0") != std::string::npos);
  }

  std::string args2 = "voltron=1,rr=1,max_secs=10.0,max_he12=22,min_he11=1,req_odd=0,"
                      "block_mode=cap6,block_on=s2,m_s2=1,use_w17_lock=0";
  void *ctx2 = pl->init(&schema, args2.c_str());
  assert(ctx2 != nullptr);
  const uint32_t kat_w14[14] = {
      0x305a4209u, 0xb0524249u, 0x16dfa319u, 0x36d3a159u, 0xcd420365u, 0xc7400365u, 0xc23b42b3u,
      0x2d879805u, 0x0d879805u, 0x64ada895u, 0x64adaa95u, 0xa43dfa5cu, 0xa538c25fu, 0x4034517du
  };
  std::atomic<int> mt_wins{0};
  std::atomic<int> mt_bad{0};
  auto worker = [&](int tid) {
    uint32_t lkm[19], lvb[19];
    std::vector<int32_t> lcb(2048, 0);
    char lw[4096];
    for (int it = 0; it < 2; it++) {
      fill_state(lkm, lvb, (it == 0) ? kat_w14 : dead_w14, 0u, 0xFFFFFFFFu, 0xFFFFFFFEu);
      ShamanTrunkSnapshot snap{};
      snap.trunk_hash64 = (uint64_t) (tid * 100 + it + 1);
      snap.trunk_hash64_hi = 1u;
      snap.fertility = 10.0;
      snap.n_words = 17;
      std::memcpy(snap.known_mask, lkm, sizeof(uint32_t) * 17);
      std::memcpy(snap.val_bits, lvb, sizeof(uint32_t) * 17);
      ShamanCutOut co{};
      co.lits = lcb.data(); co.cap = (uint32_t) lcb.size();
      ShamanFiberSurvivor sv{};
      lw[0] = '\0';
      ShamanFiberStatus st2 = pl->tier2_async_scan(ctx2, &snap, &co, &sv, lw, sizeof(lw));
      if (it == 0) {
        if (st2 == SHAMAN_FIBER_SAT_WIN && std::strstr(lw, "\"verified_fips180_4\":true") != nullptr &&
            std::strstr(lw, "\"full39\":true") != nullptr) {
          mt_wins.fetch_add(1);
        } else {
          mt_bad.fetch_add(1);
        }
      } else {
        if (st2 != SHAMAN_FIBER_DROP) mt_bad.fetch_add(1);
      }
    }
  };
  std::thread t0(worker, 0), t1(worker, 1);
  t0.join();
  t1.join();
  pl->tier2_cancel(ctx2);
  pl->shutdown(ctx2);
  std::printf("[UNIT-W79] 2T concurrent tier2 mt_wins=%d mt_bad=%d\n", mt_wins.load(), mt_bad.load());
  assert(mt_wins.load() == 2 && mt_bad.load() == 0);

  pl->tier2_cancel(ctx);
  pl->shutdown(ctx);
  dlclose(dl);

  std::ifstream gf(gm_path);
  int g_rows = 0;
  std::string line;
  while (std::getline(gf, line)) { if (!line.empty()) g_rows++; }
  assert(g_rows >= 1);

  std::ifstream sf(st_path);
  std::string sjson((std::istreambuf_iterator<char>(sf)), std::istreambuf_iterator<char>());
  std::printf("[UNIT-W79] stats.json:\n%s\n", sjson.c_str());
  assert(sjson.find("\"kat_selftest_rc\": 0") != std::string::npos);
  assert(sjson.find("\"kat_wins\": 124") != std::string::npos);
  assert(sjson.find("\"kat_full39\": 124") != std::string::npos);
  assert(sjson.find("\"dna_fail\": 1") != std::string::npos);
  assert(sjson.find("\"t2_fips_fp\": 0") != std::string::npos);
  assert(sjson.find("\"t2_w61b_fail\": 0") != std::string::npos);
  assert(sjson.find("\"t2_dw12_fail\": 0") != std::string::npos);
  assert(sjson.find("\"dead_short_circuit\": 1") != std::string::npos);
  std::printf("[UNIT-W79] ALL ASSERTIONS PASSED\n");
  return 0;
}
