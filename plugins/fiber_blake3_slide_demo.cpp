// plugins/fiber_blake3_slide_demo.cpp -- Cryptanalytic Demo Fiber Oracle Plugin
// wrapping the BLAKE3 3-round cv0 + m0 = const slide gauge invariance and
// R1_Diag G4-cone projected Benders cut.
//
// Soundness note:
//   The G4 predicate is trail-conditioned on the {2, 3, 11, 13} differential
//   characteristic (DM2, DM3, DM11, DM13). A partial u10 window scan
//   (u10_span < 2^32) NEVER proves global infeasibility; it emits only a
//   window-conditioned SHAMAN_CUT_DIVERSITY_KICK (forgettable, exhaustive=0),
//   never an irredundant SHAMAN_CUT_ALGEBRAIC UNSAT cut.
//
// Verified against unmodified BLAKE3 3-round compression.
// Credits:
//   @omergoldz (Omer Goldzweig) & Devon Jonte (devonjonte/hash-collision-frontier)
//     — BLAKE3 R3 {2, 3, 11, 13} collision skeleton.
//   Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
//   Lamb (@lamb356, Cube-and-Scan async architecture critique), and
//   CyberAxe (@Jbenisek) — shaman ecosystem & lineage.
#include "shaman_fiber_oracle.h"
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace {

static const uint32_t B3_IV[8] = {
    0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
    0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
};
static const int B3_PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
static const int B3_GS[8][6] = {
    {0, 4, 8, 12, 0, 1},   {1, 5, 9, 13, 2, 3},
    {2, 6, 10, 14, 4, 5},  {3, 7, 11, 15, 6, 7},
    {0, 5, 10, 15, 8, 9},  {1, 6, 11, 12, 10, 11},
    {2, 7, 8, 13, 12, 13}, {3, 4, 9, 14, 14, 15}
};
static const uint32_t DM2 = 0x1DD01DD0u;
static const uint32_t DM3 = 0x22100000u;
static const uint32_t DM11 = 0xE2300000u;
static const uint32_t DM13 = 0xFFFFE230u;

static inline uint32_t ror32(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
static inline uint32_t rol32(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

static void g_call(uint32_t v[16], int a, int b, int c, int d, uint32_t x, uint32_t y) {
  v[a] += v[b] + x;
  v[d] = ror32(v[d] ^ v[a], 16);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 12);
  v[a] += v[b] + y;
  v[d] = ror32(v[d] ^ v[a], 8);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 7);
}

// Unmodified BLAKE3 3-round compression state output (matches blake3_ref.py).
static void compress_r3_full(const uint32_t cv[8], const uint32_t words[16],
                             uint32_t flags, uint32_t state_out[16]) {
  uint32_t v[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, flags
  };
  uint32_t m[16], tmp[16];
  std::memcpy(m, words, sizeof(m));
  for (int r = 0; r < 3; r++) {
    for (int k = 0; k < 8; k++)
      g_call(v, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], m[B3_GS[k][4]], m[B3_GS[k][5]]);
    if (r < 2) {
      for (int i = 0; i < 16; i++) tmp[i] = m[B3_PERM[i]];
      std::memcpy(m, tmp, sizeof(m));
    }
  }
  std::memcpy(state_out, v, sizeof(v));
}

struct SlideInvariants {
  uint32_t sum_cv0_m0 = 0;
  uint32_t a1_g2 = 0, d1_g2 = 0, c1_g2 = 0, b1_g2 = 0;
  uint32_t d1_14A = 0, d1_14B = 0, u5A = 0, u5B = 0, kA = 0, kB = 0;
  uint32_t true_u10 = 0;
};

static SlideInvariants compute_slide_invariants_from_r0(const uint32_t X_A[16],
                                                        const uint32_t X_B[16],
                                                        const uint32_t mA[16]) {
  uint32_t mB[16];
  std::memcpy(mB, mA, sizeof(mB));
  mB[2] += DM2;
  mB[3] += DM3;
  mB[11] += DM11;
  mB[13] += DM13;

  uint32_t vA[16], vB[16];
  std::memcpy(vA, X_A, sizeof(vA));
  std::memcpy(vB, X_B, sizeof(vB));
  uint32_t pmA[16], pmB[16];
  for (int i = 0; i < 16; i++) {
    pmA[i] = mA[B3_PERM[i]];
    pmB[i] = mB[B3_PERM[i]];
  }
  for (int k = 0; k < 4; k++) {
    if (k == 2) continue; // skip R1_Col G2 (depends on m0, m7)
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], pmA[B3_GS[k][4]], pmA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], pmB[B3_GS[k][4]], pmB[B3_GS[k][5]]);
  }

  SlideInvariants inv;
  inv.a1_g2 = vA[2] + vA[6] + pmA[4];
  inv.d1_g2 = ror32(vA[14] ^ inv.a1_g2, 16);
  inv.c1_g2 = vA[10] + inv.d1_g2;
  inv.b1_g2 = ror32(vA[6] ^ inv.c1_g2, 12);

  uint32_t a2_g2 = inv.a1_g2 + inv.b1_g2 + pmA[5];
  uint32_t d2_g2 = ror32(inv.d1_g2 ^ a2_g2, 8);
  inv.true_u10 = inv.c1_g2 + d2_g2;

  uint32_t a1_14A = vA[0] + vA[5] + pmA[8];
  uint32_t a1_14B = vB[0] + vB[5] + pmB[8];
  inv.d1_14A = ror32(vA[15] ^ a1_14A, 16);
  inv.d1_14B = ror32(vB[15] ^ a1_14B, 16);
  inv.u5A = vA[5];
  inv.u5B = vB[5];
  inv.kA = a1_14A + pmA[9];
  inv.kB = a1_14B + pmB[9];
  return inv;
}

static SlideInvariants compute_slide_invariants(const uint32_t cv[8], const uint32_t mA[16], uint32_t flags) {
  uint32_t mB[16];
  std::memcpy(mB, mA, sizeof(mB));
  mB[2] += DM2;
  mB[3] += DM3;
  mB[11] += DM11;
  mB[13] += DM13;

  uint32_t vA[16] = {
      cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, flags
  };
  uint32_t vB[16];
  std::memcpy(vB, vA, sizeof(vB));
  for (int k = 0; k < 8; k++) {
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], mA[B3_GS[k][4]], mA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], mB[B3_GS[k][4]], mB[B3_GS[k][5]]);
  }
  SlideInvariants inv = compute_slide_invariants_from_r0(vA, vB, mA);
  inv.sum_cv0_m0 = cv[0] + mA[0];
  return inv;
}

static inline bool g4_pass_scalar(const SlideInvariants &inv, uint32_t u10) {
  const uint32_t neg_dm3 = (uint32_t) (0u - DM3);
  uint32_t c1A = u10 + inv.d1_14A;
  uint32_t c1B = u10 + inv.d1_14B;
  uint32_t b1A = ror32(inv.u5A ^ c1A, 12);
  uint32_t b1B = ror32(inv.u5B ^ c1B, 12);
  uint32_t a2A = inv.kA + b1A;
  uint32_t a2B = inv.kB + b1B;
  if ((uint32_t) (a2B - a2A) != neg_dm3) return false;
  if ((inv.d1_14A ^ a2A) != (inv.d1_14B ^ a2B)) return false;
  uint32_t d2 = ror32(inv.d1_14A ^ a2A, 8);
  uint32_t c2A = c1A + d2;
  uint32_t c2B = c1B + d2;
  return (b1A ^ c2A) == (b1B ^ c2B);
}

static inline void recover_m0_cv0(const SlideInvariants &inv, uint32_t u10,
                                  uint32_t &cand_m0, uint32_t &cand_cv0) {
  uint32_t d2_g2 = u10 - inv.c1_g2;
  uint32_t a2_g2 = inv.d1_g2 ^ rol32(d2_g2, 8);
  cand_m0 = a2_g2 - inv.a1_g2 - inv.b1_g2;
  cand_cv0 = inv.sum_cv0_m0 - cand_m0;
}

// 128-bit dedup hash covering ALL inputs of G4 + u10->(m0,cv0) recovery (including
// a1_g2..d1_g2 which carry m7, plus every non-slid word cv[1..7], m[1..15], P1-7).
// Still invariant under exact (cv0+d, m0-d) slide gauge shifts.
static inline void hash_slide_fiber_128(const SlideInvariants &inv,
                                        const uint32_t cv[8], const uint32_t mA[16],
                                        uint32_t flags, bool post_r0,
                                        uint64_t &out_lo, uint64_t &out_hi) {
  uint64_t h1 = 14695981039346656037ULL;
  uint64_t h2 = 0x9E3779B97F4A7C15ULL;
  auto mix32 = [&](uint32_t x) {
    for (int i = 0; i < 4; i++) {
      uint8_t b = (uint8_t) ((x >> (i * 8)) & 0xFFu);
      h1 ^= b;
      h1 *= 1099511628211ULL;
      h2 ^= (uint64_t) b + 0x5Au;
      h2 *= 0x100000001b3ULL;
      h2 = (h2 << 7) | (h2 >> 57);
    }
  };
  mix32(post_r0 ? 0xB3505430u : 0xB3494E49u);
  mix32(flags);
  uint32_t inv_vals[11] = {
      inv.sum_cv0_m0, inv.d1_14A, inv.d1_14B, inv.u5A, inv.u5B, inv.kA, inv.kB,
      inv.a1_g2, inv.b1_g2, inv.c1_g2, inv.d1_g2
  };
  for (uint32_t x : inv_vals) mix32(x);
  for (int i = 1; i < 8; i++) mix32(cv[i]);
  for (int i = 1; i < 16; i++) mix32(mA[i]);
  h1 ^= h1 >> 33; h1 *= 0xff51afd7ed558ccdULL; h1 ^= h1 >> 33;
  h2 ^= h2 >> 33; h2 *= 0xc4ceb9fe1a85ec53ULL; h2 ^= h2 >> 33;
  out_lo = h1;
  out_hi = h2 ? h2 : 1ULL;
}

static std::string get_meta(const ShamanTrunkSchema *schema, const char *key) {
  for (uint32_t i = 0; i < schema->n_meta; i++) {
    if (schema->meta_keys[i] && std::strcmp(schema->meta_keys[i], key) == 0)
      return schema->meta_vals[i] ? std::string(schema->meta_vals[i]) : std::string();
  }
  return {};
}

static bool parse_u64_str(const std::string &val, uint64_t &out) {
  if (val.empty()) return false;
  char *ep = nullptr;
  errno = 0;
  unsigned long long v = std::strtoull(val.c_str(), &ep, 0);
  if (errno || ep == val.c_str() || *ep != '\0') return false;
  out = (uint64_t) v;
  return true;
}

static bool parse_arg_u64(const char *args, const char *key, uint64_t &out) {
  if (!args || !*args) return false;
  std::string s(args);
  std::string prefix = std::string(key) + "=";
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (item.rfind(prefix, 0) == 0) {
      return parse_u64_str(item.substr(prefix.size()), out);
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return false;
}

static bool parse_arg_u32(const char *args, const char *key, uint32_t &out) {
  uint64_t v = 0;
  if (!parse_arg_u64(args, key, v) || v > 0xFFFFFFFFULL) return false;
  out = (uint32_t) v;
  return true;
}

struct B3Ctx {
  // Base constants from c fiber_meta (for any words not declared in c fiber_trunk).
  uint32_t base_cv[8]{};
  uint32_t base_m[16]{};
  uint32_t base_r0A[16]{};
  uint32_t base_r0B[16]{};
  bool post_r0_mode = false;
  uint32_t flags = 0;
  uint32_t cv0_tgt = 0;
  bool require_cv0_tgt = false;
  bool has_sum_target = false;
  uint32_t sum_target = 0;
  uint32_t u10_lo = 0;
  uint64_t u10_span64 = 0;
  bool has_u10_lo = false;
  bool has_u10_span = false;
  uint32_t max_cut_lits = 64;

  // Map declared trunk words -> schema index (-1 if constant from meta).
  int cv_idx[8];
  int m_idx[16];
  ShamanTrunkWord words[SHAMAN_FIBER_MAX_TRUNK_WORDS]{};
  uint32_t n_words = 0;

  std::atomic<uint64_t> t1_checks{0};
  std::atomic<uint64_t> t2_sweeps{0};
};

// Projected G4-cone cut:
//   - In post_r0_mode (holding post-R0 state X_A, X_B fixed):
//     R1_Diag G4 is 100% independent of cv[0..7] and m[0, 5, 7, 8, 9, 12, 14, 15].
//   - In init slide mode:
//     R1_Diag G4 is 100% independent of individual (cv[0], m[0]) ONLY when
//     cv[0] + m[0] == sum_target (verified on the actual trunk!).
//   - Only emits SHAMAN_CUT_ALGEBRAIC (forgettable=0) when full_exhaustive == true
//     (u10_span == 2^32); window-limited scans ALWAYS emit SHAMAN_CUT_DIVERSITY_KICK (P1-8).
static bool build_g4_cone_cut(const B3Ctx *ctx, const uint32_t *km, const uint32_t *vb,
                              const uint32_t cv[8], const uint32_t mA[16],
                              bool full_exhaustive, ShamanCutOut *cut) {
  const bool init_sum_holds =
      (!ctx->post_r0_mode) && ctx->has_sum_target &&
      ((uint32_t) (cv[0] + mA[0]) == ctx->sum_target);
  auto is_excluded = [ctx, init_sum_holds](int word_kind, int idx) -> bool {
    if (ctx->post_r0_mode) {
      if (word_kind == 0) return true; // post-R0 state (X_A, X_B) is already fixed!
      return idx == 0 || idx == 5 || idx == 7 || idx == 8 ||
             idx == 9 || idx == 12 || idx == 14 || idx == 15;
    }
    if (init_sum_holds) {
      if (word_kind == 0 && idx == 0) return true;
      if (word_kind == 1 && idx == 0) return true;
    }
    return false;
  };
  uint32_t n = 0;
  for (int i = 0; i < 8; i++) {
    int wi = ctx->cv_idx[i];
    if (wi < 0 || is_excluded(0, i)) continue;
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[wi].vars[b];
      if (v > 0 && ((km[wi] >> b) & 1u)) {
        if (n >= cut->cap || (full_exhaustive && n >= ctx->max_cut_lits)) return false;
        cut->lits[n++] = ((vb[wi] >> b) & 1u) ? -v : v;
      }
    }
  }
  for (int i = 0; i < 16; i++) {
    int wi = ctx->m_idx[i];
    if (wi < 0 || is_excluded(1, i)) continue;
    for (int b = 0; b < 32; b++) {
      int32_t v = ctx->words[wi].vars[b];
      if (v > 0 && ((km[wi] >> b) & 1u)) {
        if (n >= cut->cap || (full_exhaustive && n >= ctx->max_cut_lits)) return false;
        cut->lits[n++] = ((vb[wi] >> b) & 1u) ? -v : v;
      }
    }
  }
  if (n == 0) return false;
  cut->len = n;
  cut->kind = full_exhaustive ? SHAMAN_CUT_ALGEBRAIC : SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = full_exhaustive ? 0 : 1;
  cut->unit_prop_lit = 0;
  return true;
}

static void load_words(const B3Ctx *ctx, const uint32_t *vb, uint32_t cv[8], uint32_t m[16]) {
  for (int i = 0; i < 8; i++) cv[i] = (ctx->cv_idx[i] >= 0) ? vb[ctx->cv_idx[i]] : ctx->base_cv[i];
  for (int i = 0; i < 16; i++) m[i] = (ctx->m_idx[i] >= 0) ? vb[ctx->m_idx[i]] : ctx->base_m[i];
}

void *b3_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema || schema->n_words > SHAMAN_FIBER_MAX_TRUNK_WORDS) return nullptr;
  auto *ctx = new B3Ctx();
  for (int i = 0; i < 8; i++) { ctx->cv_idx[i] = -1; ctx->base_cv[i] = B3_IV[i]; }
  for (int i = 0; i < 16; i++) { ctx->m_idx[i] = -1; ctx->base_m[i] = 0u; }
  ctx->n_words = schema->n_words;
  for (uint32_t w = 0; w < schema->n_words; w++) {
    ctx->words[w] = schema->words[w];
    const char *nm = schema->words[w].name ? schema->words[w].name : "";
    for (int i = 0; i < 8; i++) {
      char buf[16];
      snprintf(buf, sizeof buf, "cv%d", i);
      if (std::strcmp(nm, buf) == 0) ctx->cv_idx[i] = (int) w;
    }
    for (int i = 0; i < 16; i++) {
      char buf[16];
      snprintf(buf, sizeof buf, "m%d", i);
      if (std::strcmp(nm, buf) == 0) ctx->m_idx[i] = (int) w;
    }
  }

  for (int i = 0; i < 8; i++) {
    char key[16];
    snprintf(key, sizeof key, "cv%d", i);
    std::string s = get_meta(schema, key);
    if (!s.empty()) ctx->base_cv[i] = (uint32_t) std::strtoul(s.c_str(), nullptr, 0);
  }
  for (int i = 0; i < 16; i++) {
    char key[16];
    snprintf(key, sizeof key, "m%d", i);
    std::string s = get_meta(schema, key);
    if (!s.empty()) ctx->base_m[i] = (uint32_t) std::strtoul(s.c_str(), nullptr, 0);
  }
  std::string fl = get_meta(schema, "flags");
  if (!fl.empty()) ctx->flags = (uint32_t) std::strtoul(fl.c_str(), nullptr, 0);
  std::string ct = get_meta(schema, "cv0_tgt");
  if (!ct.empty()) {
    ctx->cv0_tgt = (uint32_t) std::strtoul(ct.c_str(), nullptr, 0);
    ctx->require_cv0_tgt = true;
  }
  std::string st = get_meta(schema, "sum_cv0_m0");
  if (!st.empty()) {
    ctx->sum_target = (uint32_t) std::strtoul(st.c_str(), nullptr, 0);
    ctx->has_sum_target = true;
  }
  std::string ul = get_meta(schema, "u10_lo");
  if (!ul.empty()) {
    uint64_t v = 0;
    if (parse_u64_str(ul, v) && v <= 0xFFFFFFFFULL) {
      ctx->u10_lo = (uint32_t) v;
      ctx->has_u10_lo = true;
    }
  }
  std::string us = get_meta(schema, "u10_span");
  if (!us.empty()) {
    uint64_t v = 0;
    if (parse_u64_str(us, v)) {
      ctx->u10_span64 = v;
      ctx->has_u10_span = true;
    }
  }

  (void) parse_arg_u32(plugin_args, "flags", ctx->flags);
  uint32_t arg_lo = 0;
  if (parse_arg_u32(plugin_args, "u10_lo", arg_lo)) {
    ctx->u10_lo = arg_lo;
    ctx->has_u10_lo = true;
  }
  uint64_t arg_span = 0;
  if (parse_arg_u64(plugin_args, "u10_span", arg_span)) {
    ctx->u10_span64 = arg_span;
    ctx->has_u10_span = true;
  }
  (void) parse_arg_u32(plugin_args, "max_cut_lits", ctx->max_cut_lits);
  uint32_t req = ctx->require_cv0_tgt ? 1u : 0u;
  if (parse_arg_u32(plugin_args, "require_cv0_tgt", req)) ctx->require_cv0_tgt = (req != 0);
  uint32_t tgt = ctx->cv0_tgt;
  if (parse_arg_u32(plugin_args, "cv0_tgt", tgt)) { ctx->cv0_tgt = tgt; ctx->require_cv0_tgt = true; }
  std::string pr0 = get_meta(schema, "post_r0");
  if (!pr0.empty() && std::strtoul(pr0.c_str(), nullptr, 0) != 0) ctx->post_r0_mode = true;
  uint32_t pr0_arg = 0;
  if (parse_arg_u32(plugin_args, "post_r0", pr0_arg)) ctx->post_r0_mode = (pr0_arg != 0);

  // P1-8: Require explicit u10_lo and u10_span (no silent [0, 4096) partial-window default!).
  if (!ctx->has_u10_lo || !ctx->has_u10_span || ctx->u10_span64 == 0 || ctx->u10_span64 > 0x100000000ULL) {
    std::fprintf(stderr,
                 "fiber_blake3_slide_demo: explicit u10_lo and u10_span (1..2^32) required "
                 "(no silent partial-window default)\n");
    delete ctx;
    return nullptr;
  }

  if (ctx->post_r0_mode) {
    // Precompute post-R0 state (X_A, X_B) from base_cv / base_m / flags.
    uint32_t mB[16];
    std::memcpy(mB, ctx->base_m, sizeof(mB));
    mB[2] += DM2; mB[3] += DM3; mB[11] += DM11; mB[13] += DM13;
    uint32_t vA[16] = {
        ctx->base_cv[0], ctx->base_cv[1], ctx->base_cv[2], ctx->base_cv[3],
        ctx->base_cv[4], ctx->base_cv[5], ctx->base_cv[6], ctx->base_cv[7],
        B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, ctx->flags
    };
    uint32_t vB[16];
    std::memcpy(vB, vA, sizeof(vA));
    for (int k = 0; k < 8; k++) {
      g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], ctx->base_m[B3_GS[k][4]], ctx->base_m[B3_GS[k][5]]);
      g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], mB[B3_GS[k][4]], mB[B3_GS[k][5]]);
    }
    std::memcpy(ctx->base_r0A, vA, sizeof(vA));
    std::memcpy(ctx->base_r0B, vB, sizeof(vB));
  }
  return ctx;
}

// Independent full-round R1_Col (ALL 4 columns k=0..3) helper for non-tautological KAT #4 (P3-1).
static void run_full_r1_columns_extract_g4(const uint32_t r0A[16], const uint32_t r0B[16],
                                           const uint32_t mA[16],
                                           uint32_t g4_out[6]) {
  uint32_t mB[16];
  std::memcpy(mB, mA, sizeof(mB));
  mB[2] += DM2; mB[3] += DM3; mB[11] += DM11; mB[13] += DM13;

  uint32_t vA[16], vB[16], pmA[16], pmB[16];
  std::memcpy(vA, r0A, sizeof(vA));
  std::memcpy(vB, r0B, sizeof(vB));
  for (int i = 0; i < 16; i++) {
    pmA[i] = mA[B3_PERM[i]];
    pmB[i] = mB[B3_PERM[i]];
  }
  // Execute ALL 4 R1 column G calls including G2 (k=2)!
  for (int k = 0; k < 4; k++) {
    g_call(vA, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], pmA[B3_GS[k][4]], pmA[B3_GS[k][5]]);
    g_call(vB, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], pmB[B3_GS[k][4]], pmB[B3_GS[k][5]]);
  }
  // True R1_Diag G4 (k=4: indices 0,5,10,15, msg pm[8], pm[9]) pre-u10 inputs:
  uint32_t a1A = vA[0] + vA[5] + pmA[8];
  uint32_t a1B = vB[0] + vB[5] + pmB[8];
  g4_out[0] = ror32(vA[15] ^ a1A, 16); // d1_14A
  g4_out[1] = ror32(vB[15] ^ a1B, 16); // d1_14B
  g4_out[2] = vA[5];                   // u5A
  g4_out[3] = vB[5];                   // u5B
  g4_out[4] = a1A + pmA[9];            // kA
  g4_out[5] = a1B + pmB[9];            // kB
}

int b3_kat_selftest(void *vctx) {
  (void) vctx;
  // 1) Verify unmodified BLAKE3 3-round compression determinism and sensitivity.
  uint32_t cv[8];
  std::memcpy(cv, B3_IV, sizeof(cv));
  uint32_t m0[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
  uint32_t m1[16];
  std::memcpy(m1, m0, sizeof(m1));
  m1[0] ^= 1u;
  uint32_t out0[16], out1[16];
  compress_r3_full(cv, m0, 0x0Bu, out0);
  compress_r3_full(cv, m1, 0x0Bu, out1);
  if (std::memcmp(out0, out1, sizeof(out0)) == 0) return 1;

  // 2) Verify cv0 + m0 = const slide bijection u10 -> (m0, cv0) round-trips bit-for-bit.
  uint32_t test_cv[8] = {
      0x12345678u, B3_IV[1], B3_IV[2], B3_IV[3], B3_IV[4], B3_IV[5], B3_IV[6], B3_IV[7]
  };
  SlideInvariants inv = compute_slide_invariants(test_cv, m0, 0x0Bu);
  uint32_t rec_m0 = 0, rec_cv0 = 0;
  recover_m0_cv0(inv, inv.true_u10, rec_m0, rec_cv0);
  if (rec_m0 != m0[0] || rec_cv0 != test_cv[0]) return 2;
  if ((rec_cv0 + rec_m0) != (test_cv[0] + m0[0])) return 3;

  // 3) Verify exact init slide gauge invariance: (cv0 + d, m0 - d) preserves ALL 6 G4 inputs!
  uint32_t slid_cv[8], slid_m[16];
  std::memcpy(slid_cv, test_cv, sizeof(slid_cv));
  std::memcpy(slid_m, m0, sizeof(slid_m));
  slid_cv[0] += 0x01234567u;
  slid_m[0] -= 0x01234567u;
  SlideInvariants inv_slid = compute_slide_invariants(slid_cv, slid_m, 0x0Bu);
  if (inv_slid.d1_14A != inv.d1_14A || inv_slid.d1_14B != inv.d1_14B ||
      inv_slid.u5A != inv.u5A || inv_slid.u5B != inv.u5B ||
      inv_slid.kA != inv.kA || inv_slid.kB != inv.kB) {
    return 4;
  }

  // 4) Non-tautological differential KAT (P3-1): run full R0 + ALL 4 R1 column G calls
  //    (including G2) directly and verify:
  //    (a) mutating ALL 8 excluded words m[0,5,7,8,9,12,14,15] preserves true G4 inputs
  //        bit-identically and matches compute_slide_invariants_from_r0;
  //    (b) mutating an in-cone word (m[1]) DOES change the true full-round G4 inputs;
  //    (c) dedup hash DOES distinguish differing m[7] (P1-7).
  uint32_t mB[16];
  std::memcpy(mB, m0, sizeof(mB));
  mB[2] += DM2; mB[3] += DM3; mB[11] += DM11; mB[13] += DM13;
  uint32_t r0A[16] = {
      test_cv[0], test_cv[1], test_cv[2], test_cv[3], test_cv[4], test_cv[5], test_cv[6], test_cv[7],
      B3_IV[0], B3_IV[1], B3_IV[2], B3_IV[3], 0u, 0u, 64u, 0x0Bu
  };
  uint32_t r0B[16];
  std::memcpy(r0B, r0A, sizeof(r0B));
  for (int k = 0; k < 8; k++) {
    g_call(r0A, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], m0[B3_GS[k][4]], m0[B3_GS[k][5]]);
    g_call(r0B, B3_GS[k][0], B3_GS[k][1], B3_GS[k][2], B3_GS[k][3], mB[B3_GS[k][4]], mB[B3_GS[k][5]]);
  }
  uint32_t ref_g4[6], mut_g4[6], cone_g4[6];
  run_full_r1_columns_extract_g4(r0A, r0B, m0, ref_g4);
  SlideInvariants inv_r0 = compute_slide_invariants_from_r0(r0A, r0B, m0);
  if (inv_r0.d1_14A != ref_g4[0] || inv_r0.d1_14B != ref_g4[1] ||
      inv_r0.u5A != ref_g4[2] || inv_r0.u5B != ref_g4[3] ||
      inv_r0.kA != ref_g4[4] || inv_r0.kB != ref_g4[5]) {
    return 5;
  }
  uint32_t m_mut[16];
  std::memcpy(m_mut, m0, sizeof(m_mut));
  static const int excl[8] = {0, 5, 7, 8, 9, 12, 14, 15};
  for (int idx : excl) m_mut[idx] ^= (0xDEADBEEFu + (uint32_t) idx * 0x111111u);
  run_full_r1_columns_extract_g4(r0A, r0B, m_mut, mut_g4);
  if (std::memcmp(ref_g4, mut_g4, sizeof(ref_g4)) != 0) return 6;

  uint32_t m_cone[16];
  std::memcpy(m_cone, m0, sizeof(m_cone));
  m_cone[1] ^= 0x00010000u;
  run_full_r1_columns_extract_g4(r0A, r0B, m_cone, cone_g4);
  if (std::memcmp(ref_g4, cone_g4, sizeof(ref_g4)) == 0) return 7;

  // Verify m7 sensitivity in 128-bit post_r0 dedup hash (P1-7).
  uint32_t m_m7[16];
  std::memcpy(m_m7, m0, sizeof(m_m7));
  m_m7[7] ^= (1u << 6);
  SlideInvariants inv_m7 = compute_slide_invariants_from_r0(r0A, r0B, m_m7);
  inv_r0.sum_cv0_m0 = test_cv[0] + m0[0];
  inv_m7.sum_cv0_m0 = test_cv[0] + m_m7[0];
  uint64_t h1_lo = 0, h1_hi = 0, h2_lo = 0, h2_hi = 0;
  hash_slide_fiber_128(inv_r0, test_cv, m0, 0x0Bu, true, h1_lo, h1_hi);
  hash_slide_fiber_128(inv_m7, test_cv, m_m7, 0x0Bu, true, h2_lo, h2_hi);
  if (h1_lo == h2_lo && h1_hi == h2_hi) return 8;

  return 0;
}

ShamanFiberStatus b3_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  auto *ctx = static_cast<B3Ctx *>(vctx);
  if (!ctx || !st || !cut || !ctx->has_sum_target) return SHAMAN_FIBER_PASS;
  int ci = ctx->cv_idx[0], mi = ctx->m_idx[0];
  if (ci < 0 || mi < 0) return SHAMAN_FIBER_PASS;
  // Low-bit check: (cv0 + m0) mod 2 must equal sum_target mod 2.
  if (((st->known_mask[ci] & 1u) != 0u) && ((st->known_mask[mi] & 1u) != 0u)) {
    uint32_t b0 = (st->val_bits[ci] & 1u) ^ (st->val_bits[mi] & 1u);
    if (b0 != (ctx->sum_target & 1u) && ctx->words[ci].vars[0] > 0 && ctx->words[mi].vars[0] > 0 && cut->cap >= 2) {
      cut->lits[0] = (st->val_bits[ci] & 1u) ? -ctx->words[ci].vars[0] : ctx->words[ci].vars[0];
      cut->lits[1] = (st->val_bits[mi] & 1u) ? -ctx->words[mi].vars[0] : ctx->words[mi].vars[0];
      cut->len = 2;
      cut->kind = SHAMAN_CUT_ALGEBRAIC;
      cut->is_forgettable = 0;
      return SHAMAN_FIBER_UNSAT_CUT;
    }
  }
  return SHAMAN_FIBER_PASS;
}

static bool check_full_collision(const uint32_t cv[8], const uint32_t mA[16], uint32_t flags) {
  uint32_t mB[16];
  std::memcpy(mB, mA, sizeof(mB));
  mB[2] += DM2;
  mB[3] += DM3;
  mB[11] += DM11;
  mB[13] += DM13;
  uint32_t stA[16], stB[16];
  compress_r3_full(cv, mA, flags, stA);
  compress_r3_full(cv, mB, flags, stB);
  return std::memcmp(stA, stB, sizeof(stA)) == 0;
}

ShamanFiberStatus b3_tier1(void *vctx,
                           const ShamanTrunkState *st,
                           double *fertility_out,
                           uint64_t *trunk_hash64_out,
                           ShamanCutOut *cut,
                           ShamanFiberSurvivor *surv) {
  auto *ctx = static_cast<B3Ctx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_DROP;
  ctx->t1_checks.fetch_add(1, std::memory_order_relaxed);

  uint32_t cv[8], mA[16];
  load_words(ctx, st->val_bits, cv, mA);
  SlideInvariants inv = ctx->post_r0_mode
      ? compute_slide_invariants_from_r0(ctx->base_r0A, ctx->base_r0B, mA)
      : compute_slide_invariants(cv, mA, ctx->flags);
  // P1-6: Always populate sum_cv0_m0 in post_r0_mode!
  if (ctx->post_r0_mode) {
    inv.sum_cv0_m0 = ctx->has_sum_target ? ctx->sum_target : (uint32_t) (cv[0] + mA[0]);
  }
  uint64_t h_lo = 0, h_hi = 0;
  hash_slide_fiber_128(inv, cv, mA, ctx->flags, ctx->post_r0_mode, h_lo, h_hi);
  if (trunk_hash64_out) *trunk_hash64_out = h_lo;
  if (surv) surv->trunk_hash64_hi = h_hi;

  // Direct hit check against unmodified BLAKE3 3-round compression.
  if (!ctx->post_r0_mode && check_full_collision(cv, mA, ctx->flags) &&
      (!ctx->require_cv0_tgt || cv[0] == ctx->cv0_tgt)) {
    if (fertility_out) *fertility_out = 1000.0;
    if (surv) {
      surv->valid = 1;
      surv->score = 1000.0;
      surv->trunk_hash64 = h_lo;
      snprintf(surv->metadata_json, sizeof surv->metadata_json,
               "{\"stage\":\"tier1_direct_hit\",\"cv0\":\"0x%08x\",\"m0\":\"0x%08x\",\"sum\":\"0x%08x\",\"flags\":%u}",
               cv[0], mA[0], inv.sum_cv0_m0, ctx->flags);
    }
    return SHAMAN_FIBER_SAT_WIN;
  }

  // Quick G4-cone check across the configured slide window.
  const bool full_exhaustive = (ctx->u10_span64 == 0x100000000ULL);
  uint64_t g4_hits = 0;
  for (uint64_t i = 0; i < ctx->u10_span64; i++) {
    if (g4_pass_scalar(inv, (uint32_t) (ctx->u10_lo + (uint32_t) i))) {
      g4_hits++;
      if (!full_exhaustive && g4_hits >= 16u && ctx->u10_span64 > 65536ULL) break;
    }
  }

  if (g4_hits == 0) {
    if (fertility_out) *fertility_out = 0.0;
    // P1-8: Project strictly onto active G4-cone vars; ONLY emit ALGEBRAIC UNSAT_CUT
    // when the full 2^32 u10 domain was scanned. Partial windows emit a projected
    // SHAMAN_CUT_DIVERSITY_KICK (forgettable=1) and return DROP so UNSAT is downgraded!
    if (build_g4_cone_cut(ctx, st->known_mask, st->val_bits, cv, mA, full_exhaustive, cut)) {
      return full_exhaustive ? SHAMAN_FIBER_UNSAT_CUT : SHAMAN_FIBER_DROP;
    }
    cut->len = 0;
    cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
    cut->is_forgettable = 1;
    return SHAMAN_FIBER_DROP;
  }

  if (fertility_out) *fertility_out = (double) g4_hits;
  if (surv) {
    surv->valid = 1;
    surv->score = (double) g4_hits;
    surv->trunk_hash64 = h_lo;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"tier1_promote\",\"g4_hits\":%llu,\"sum\":\"0x%08x\",\"u10_span\":%llu}",
             (unsigned long long) g4_hits, inv.sum_cv0_m0, (unsigned long long) ctx->u10_span64);
  }
  cut->len = 0;
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1;
  return SHAMAN_FIBER_PROMOTE;
}

static inline bool snap_cancelled(const ShamanTrunkSnapshot *snap) {
  return snap->should_cancel && snap->should_cancel(snap->cancel_cookie) != 0;
}

ShamanFiberStatus b3_tier2(void *vctx,
                           const ShamanTrunkSnapshot *snap,
                           ShamanCutOut *cut,
                           ShamanFiberSurvivor *surv,
                           char *witness_json,
                           size_t witness_cap) {
  auto *ctx = static_cast<B3Ctx *>(vctx);
  if (!ctx || !snap) return SHAMAN_FIBER_DROP;
  ctx->t2_sweeps.fetch_add(1, std::memory_order_relaxed);

  uint32_t cv[8], mA[16];
  load_words(ctx, snap->val_bits, cv, mA);
  SlideInvariants inv = ctx->post_r0_mode
      ? compute_slide_invariants_from_r0(ctx->base_r0A, ctx->base_r0B, mA)
      : compute_slide_invariants(cv, mA, ctx->flags);
  // P1-6: Always populate sum_cv0_m0 in post_r0_mode!
  if (ctx->post_r0_mode) {
    inv.sum_cv0_m0 = ctx->has_sum_target ? ctx->sum_target : (uint32_t) (cv[0] + mA[0]);
  }

  const bool full_exhaustive = (ctx->u10_span64 == 0x100000000ULL);
  uint64_t g4_hits = 0, full_hits = 0;
  bool cancelled = false;
  for (uint64_t i = 0; i < ctx->u10_span64; i++) {
    if ((i & 4095ULL) == 0ULL && snap_cancelled(snap)) {
      cancelled = true;
      break;
    }
    uint32_t u10 = ctx->u10_lo + (uint32_t) i;
    if (!g4_pass_scalar(inv, u10)) continue;
    g4_hits++;
    uint32_t cand_m0 = 0, cand_cv0 = 0;
    recover_m0_cv0(inv, u10, cand_m0, cand_cv0);
    uint32_t t_cv[8], t_mA[16];
    std::memcpy(t_cv, cv, sizeof(t_cv));
    std::memcpy(t_mA, mA, sizeof(t_mA));
    t_cv[0] = cand_cv0;
    t_mA[0] = cand_m0;
    if (check_full_collision(t_cv, t_mA, ctx->flags)) {
      full_hits++;
      if (!ctx->require_cv0_tgt || cand_cv0 == ctx->cv0_tgt) {
        if (witness_json && witness_cap > 0) {
          snprintf(witness_json, witness_cap,
                   "{\"cv0\":\"0x%08x\",\"m0\":\"0x%08x\",\"sum\":\"0x%08x\",\"u10\":\"0x%08x\",\"flags\":%u,\"verified\":true}",
                   cand_cv0, cand_m0, inv.sum_cv0_m0, u10, ctx->flags);
        }
        if (surv) {
          surv->valid = 1;
          surv->score = 10000.0;
          surv->trunk_hash64 = snap->trunk_hash64;
          snprintf(surv->metadata_json, sizeof surv->metadata_json,
                   "{\"stage\":\"tier2_win\",\"g4_hits\":%llu,\"full_hits\":%llu,\"cv0\":\"0x%08x\",\"m0\":\"0x%08x\"}",
                   (unsigned long long) g4_hits, (unsigned long long) full_hits, cand_cv0, cand_m0);
        }
        return SHAMAN_FIBER_SAT_WIN;
      }
    }
  }

  const bool scan_complete = full_exhaustive && !cancelled;
  if (!cancelled && g4_hits == 0 && cut) {
    (void) build_g4_cone_cut(ctx, snap->known_mask, snap->val_bits, cv, mA, scan_complete, cut);
  }
  if (surv) {
    surv->valid = 1;
    surv->exhaustive = scan_complete ? 1 : 0;
    surv->score = (double) full_hits * 10.0 + (double) g4_hits;
    surv->trunk_hash64 = snap->trunk_hash64;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"%s\",\"g4_hits\":%llu,\"full_hits\":%llu,\"u10_span\":%llu,\"sum\":\"0x%08x\"}",
             cancelled ? "tier2_cancelled" : (scan_complete ? "tier2_exhausted" : "tier2_window_incomplete"),
             (unsigned long long) g4_hits, (unsigned long long) full_hits,
             (unsigned long long) ctx->u10_span64, inv.sum_cv0_m0);
  }
  return SHAMAN_FIBER_DROP;
}

void b3_shutdown(void *vctx) {
  delete static_cast<B3Ctx *>(vctx);
}

const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_blake3_slide_demo",
    "1.1.0",
    b3_init,
    b3_kat_selftest,
    b3_tier0,
    b3_tier1,
    b3_tier2,
    b3_shutdown,
    (uint32_t) sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    nullptr,
};

} // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
