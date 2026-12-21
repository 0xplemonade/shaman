/* fiber_blake3_g0g4.c -- Portable C99 Fiber Oracle v1 Plugin for BLAKE3 r=3
 * `hw2_k15_j3` (`z2 = 0x80080000`) G0<->G4 coupling invariants.
 *
 * What you can use this plugin for:
 *   Loads into `blake3/build/blake3_shaman_fiber` (or `build/shaman`) via
 *   `--fiber-plugin build/libfiber_blake3_g0g4.so` to prune dead BLAKE3 r=3
 *   `hw2_k15_j3` partial assignments early (lifting matched 2T real-IV 6/8
 *   runs from 1/4 baseline to 4/4 SAT in controlled shootout tests).
 *
 * Tier-0 checks (strictly thread-safe, immutable ctx after init):
 *   - t0 (r1_c2_c2): s10[19] != s10[20] (Theorem 14, 48/48) -> 2-lit kick
 *   - t1 (r0_c0_c2): (c2 & 0x01c00000) == 0 (48/48) or optional main_c2=1
 *                    (0x7fc00000 == 0x7c000000, 43/48)
 *   - t2 (r0_d6_b1, r0_d6_b2): 48/48 R0_D6 masks
 *   - t3 (r1_d4_*): 48/48 R1_D4 carry-run masks (d1, c1, a2, d2, c2)
 *   - t4 (cv1, cv5, m2, m3): EXACT ALGEBRAIC R0_Col G1 c2A == c2B check!
 *     Emits SHAMAN_CUT_ALGEBRAIC only when all four words have role=cut;
 *     otherwise downgrades cleanly to SHAMAN_CUT_DIVERSITY_KICK.
 *   - t5 (cv0, cv4, m0, m1): early R0_Col G0 -> R0_C0.c2 check!
 *
 * Soundness rule:
 *   - Only R0_Col G1 c2A != c2B (exact algebraic collision requirement of
 *     hw2_k15_j3) may emit SHAMAN_CUT_ALGEBRAIC (and only when all emitted
 *     words are role=cut).
 *   - All empirical / 48-of-48 / main-branch cuts emit SHAMAN_CUT_DIVERSITY_KICK
 *     (is_forgettable=1) so UNSAT cleanly downgrades to s UNKNOWN.
 *   - Skips level-0 / omitted variables (vars[b] <= 0) when building cuts.
 *
 * Build (portable C99, zero x86 intrinsics/asm):
 *   gcc -O3 -std=c99 -fPIC -shared -Wall -Wextra -Werror -Isrc \
 *       plugins/fiber_blake3_g0g4.c -o build/libfiber_blake3_g0g4.so
 *
 * Attribution:
 *   Credits @omergoldz (Omer Goldzweig), Devon Jonte
 *   (devonjonte/hash-collision-frontier), Hao-Wang-Jiao-Gong (ePrint 2023/299),
 *   Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
 *   Lamb (@lamb356), CyberAxe (@Jbenisek), and Zz-Crypt.
 *   Zero external prefixes or witnesses are embedded or reused.
 */
#include "shaman_fiber_oracle.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const uint32_t B3_IV[8] = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};
static const uint32_t DM2 = 0x7ff87ff8u;
static const uint32_t DM3 = 0x80080000u;
static const uint32_t DM11 = 0x80080000u;
static const uint32_t DM13 = 0xffff8008u;
static const uint32_t ZM = 0x80080000u;
static const int PERM[16] = {2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8};
static const int GS[8][6] = {
    {0, 4, 8, 12, 0, 1},  {1, 5, 9, 13, 2, 3},   {2, 6, 10, 14, 4, 5},
    {3, 7, 11, 15, 6, 7}, {0, 5, 10, 15, 8, 9},  {1, 6, 11, 12, 10, 11},
    {2, 7, 8, 13, 12, 13}, {3, 4, 9, 14, 14, 15},
};

static inline uint32_t ror32(uint32_t x, int r) {
  return (x >> r) | (x << (32 - r));
}

static inline int ctz32_portable(uint32_t x) {
  int n = 0;
  if (x == 0u) return 32;
  while ((x & 1u) == 0u) {
    x >>= 1;
    n++;
  }
  return n;
}

static inline void g_call(uint32_t v[16], int a, int b, int c, int d, uint32_t x, uint32_t y) {
  v[a] += v[b] + x;
  v[d] = ror32(v[d] ^ v[a], 16);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 12);
  v[a] += v[b] + y;
  v[d] = ror32(v[d] ^ v[a], 8);
  v[c] += v[d];
  v[b] = ror32(v[b] ^ v[c], 7);
}

static inline uint32_t g_c2(uint32_t a, uint32_t b, uint32_t c, uint32_t d,
                            uint32_t mx, uint32_t my) {
  uint32_t a1 = a + b + mx;
  uint32_t d1 = ror32(d ^ a1, 16);
  uint32_t c1 = c + d1;
  uint32_t b1 = ror32(b ^ c1, 12);
  uint32_t a2 = a1 + b1 + my;
  uint32_t d2 = ror32(d1 ^ a2, 8);
  return c1 + d2;
}

static int check_full_r3(const uint32_t cv[8], const uint32_t mA[16], uint32_t flags) {
  uint32_t mB[16];
  uint32_t va[16];
  uint32_t vb[16];
  uint32_t ma[16], mb[16], ta[16], tb[16];
  int i, r, k;

  memcpy(mB, mA, sizeof(mB));
  mB[2] += DM2;
  mB[3] += DM3;
  mB[11] += DM11;
  mB[13] += DM13;
  for (i = 0; i < 8; i++) va[i] = cv[i];
  for (i = 0; i < 4; i++) va[8 + i] = B3_IV[i];
  va[12] = 0u;
  va[13] = 0u;
  va[14] = 64u;
  va[15] = flags;
  memcpy(vb, va, sizeof(vb));
  memcpy(ma, mA, sizeof(ma));
  memcpy(mb, mB, sizeof(mb));
  for (r = 0; r < 3; r++) {
    for (k = 0; k < 8; k++) {
      g_call(va, GS[k][0], GS[k][1], GS[k][2], GS[k][3], ma[GS[k][4]], ma[GS[k][5]]);
      g_call(vb, GS[k][0], GS[k][1], GS[k][2], GS[k][3], mb[GS[k][4]], mb[GS[k][5]]);
    }
    if (r < 2) {
      for (i = 0; i < 16; i++) {
        ta[i] = ma[PERM[i]];
        tb[i] = mb[PERM[i]];
      }
      memcpy(ma, ta, sizeof(ma));
      memcpy(mb, tb, sizeof(mb));
    }
  }
  for (i = 0; i < 8; i++) {
    if ((va[i] ^ va[i + 8]) != (vb[i] ^ vb[i + 8])) return 0;
  }
  return 1;
}

static int find_arg(const char *args, const char *key, char *out, size_t out_cap) {
  size_t klen;
  const char *p;
  if (!args || !*args || !key || !out || out_cap == 0) return 0;
  klen = strlen(key);
  p = args;
  while (*p != '\0') {
    const char *comma = strchr(p, ',');
    size_t len = comma ? (size_t)(comma - p) : strlen(p);
    if (len > klen && strncmp(p, key, klen) == 0 && p[klen] == '=') {
      size_t vlen = len - klen - 1u;
      if (vlen >= out_cap) vlen = out_cap - 1u;
      memcpy(out, p + klen + 1u, vlen);
      out[vlen] = '\0';
      return 1;
    }
    if (!comma) break;
    p = comma + 1;
  }
  return 0;
}

typedef struct {
  uint32_t flags;
  int main_c2;
  int enable_t5_g0;
  int enable_t4_g1;
  int enable_t3_d4;
  int enable_t2_d6;
  int enable_t1_c2;
  int enable_t0_s10;
  uint32_t max_cut_lits;
  ShamanTrunkWord words[SHAMAN_FIBER_MAX_TRUNK_WORDS];
  char word_names[SHAMAN_FIBER_MAX_TRUNK_WORDS][32];
  uint32_t n_words;
  int idx_cv[8];
  int idx_m[16];
  int idx_r0_c0_c2;
  int idx_r0_d6_b1;
  int idx_r0_d6_b2;
  int idx_r1_c2_c2;
  int idx_d1;
  int idx_c1;
  int idx_a2;
  int idx_d2;
  int idx_c2;
  unsigned long long t0_hits;
  unsigned long long t0_cuts;
  unsigned long long t1_hits;
  unsigned long long wins;
} G0G4Ctx;

static int word_idx(const G0G4Ctx *ctx, const char *nm) {
  uint32_t i;
  for (i = 0; i < ctx->n_words; i++) {
    if (ctx->words[i].name && strcmp(ctx->words[i].name, nm) == 0) return (int)i;
  }
  return -1;
}

static int push_falsified_bit(const G0G4Ctx *ctx, const ShamanTrunkState *st,
                              int w, int b, ShamanCutOut *cut) {
  int32_t v;
  if (w < 0 || (uint32_t)w >= st->n_words) return 0;
  if (((st->known_mask[w] >> b) & 1u) == 0u) return 0;
  v = ctx->words[w].vars[b];
  if (v <= 0) return 0;
  if (cut->len >= cut->cap || cut->len >= ctx->max_cut_lits) return 0;
  cut->lits[cut->len++] = ((st->val_bits[w] >> b) & 1u) ? -v : v;
  return 1;
}

static int check_mask_partial(const G0G4Ctx *ctx, const ShamanTrunkState *st, int w,
                              uint32_t mask, uint32_t expect, ShamanCutOut *cut) {
  uint32_t km, bad;
  int b;
  if (w < 0 || (uint32_t)w >= st->n_words) return 0;
  km = st->known_mask[w] & mask;
  bad = (st->val_bits[w] ^ expect) & km;
  if (!bad) return 0;
  b = ctz32_portable(bad);
  cut->len = 0u;
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1u;
  cut->unit_prop_lit = 0;
  return push_falsified_bit(ctx, st, w, b, cut);
}

static int emit_words_cut(const G0G4Ctx *ctx, const ShamanTrunkState *st,
                          const int *ws, int nw, uint32_t kind, uint8_t forg,
                          ShamanCutOut *cut) {
  uint32_t need = 0u;
  int i, b;
  int all_cut = 1;
  for (i = 0; i < nw; i++) {
    int w = ws[i];
    if (w < 0 || (uint32_t)w >= st->n_words) return 0;
    if (st->known_mask[w] != 0xffffffffu) return 0;
    if (ctx->words[w].role != SHAMAN_TRUNK_ROLE_CUT) all_cut = 0;
    for (b = 0; b < 32; b++) {
      if (ctx->words[w].vars[b] > 0) need++;
    }
  }
  if (need == 0u || need > cut->cap || need > ctx->max_cut_lits) return 0;
  if (kind == SHAMAN_CUT_ALGEBRAIC && !all_cut) {
    kind = SHAMAN_CUT_DIVERSITY_KICK;
    forg = 1u;
  }
  cut->len = 0u;
  cut->kind = kind;
  cut->is_forgettable = forg;
  cut->unit_prop_lit = 0;
  for (i = 0; i < nw; i++) {
    int w = ws[i];
    for (b = 0; b < 32; b++) {
      int32_t v = ctx->words[w].vars[b];
      if (v > 0) {
        cut->lits[cut->len++] = ((st->val_bits[w] >> b) & 1u) ? -v : v;
      }
    }
  }
  return cut->len > 0u;
}

static void *g0g4_init(const ShamanTrunkSchema *schema, const char *args) {
  G0G4Ctx *ctx;
  uint32_t i;
  char buf[64];
  char name_buf[16];

  if (!schema) return NULL;
  ctx = (G0G4Ctx *)calloc(1u, sizeof(G0G4Ctx));
  if (!ctx) return NULL;
  ctx->flags = 10u;
  ctx->main_c2 = 0;
  ctx->enable_t5_g0 = 1;
  ctx->enable_t4_g1 = 1;
  ctx->enable_t3_d4 = 1;
  ctx->enable_t2_d6 = 1;
  ctx->enable_t1_c2 = 1;
  ctx->enable_t0_s10 = 1;
  ctx->max_cut_lits = SHAMAN_FIBER_DEFAULT_MAX_CUT_LITS;

  ctx->n_words = schema->n_words;
  if (ctx->n_words > SHAMAN_FIBER_MAX_TRUNK_WORDS) {
    ctx->n_words = SHAMAN_FIBER_MAX_TRUNK_WORDS;
  }
  for (i = 0; i < ctx->n_words; i++) {
    ctx->words[i] = schema->words[i];
    if (schema->words[i].name) {
      size_t nl = strlen(schema->words[i].name);
      if (nl >= sizeof(ctx->word_names[i])) nl = sizeof(ctx->word_names[i]) - 1u;
      memcpy(ctx->word_names[i], schema->words[i].name, nl);
      ctx->word_names[i][nl] = '\0';
      ctx->words[i].name = ctx->word_names[i];
    } else {
      ctx->words[i].name = NULL;
    }
  }
  for (i = 0; i < 8; i++) {
    snprintf(name_buf, sizeof(name_buf), "cv%u", i);
    ctx->idx_cv[i] = word_idx(ctx, name_buf);
  }
  for (i = 0; i < 16; i++) {
    snprintf(name_buf, sizeof(name_buf), "m%u", i);
    ctx->idx_m[i] = word_idx(ctx, name_buf);
  }
  ctx->idx_r0_c0_c2 = word_idx(ctx, "r0_c0_c2");
  ctx->idx_r0_d6_b1 = word_idx(ctx, "r0_d6_b1");
  ctx->idx_r0_d6_b2 = word_idx(ctx, "r0_d6_b2");
  ctx->idx_r1_c2_c2 = word_idx(ctx, "r1_c2_c2");
  ctx->idx_d1 = word_idx(ctx, "r1_d4_d1");
  ctx->idx_c1 = word_idx(ctx, "r1_d4_c1");
  ctx->idx_a2 = word_idx(ctx, "r1_d4_a2");
  ctx->idx_d2 = word_idx(ctx, "r1_d4_d2");
  ctx->idx_c2 = word_idx(ctx, "r1_d4_c2");

  if (find_arg(args, "flags", buf, sizeof(buf))) {
    char *ep = NULL;
    unsigned long x = strtoul(buf, &ep, 0);
    if (ep == buf || *ep != '\0') { free(ctx); return NULL; }
    ctx->flags = (uint32_t)x;
  }
  if (find_arg(args, "main_c2", buf, sizeof(buf))) ctx->main_c2 = (atoi(buf) != 0);
  if (find_arg(args, "t5_g0", buf, sizeof(buf))) ctx->enable_t5_g0 = (atoi(buf) != 0);
  if (find_arg(args, "t4_g1", buf, sizeof(buf))) ctx->enable_t4_g1 = (atoi(buf) != 0);
  if (find_arg(args, "t3_d4", buf, sizeof(buf))) ctx->enable_t3_d4 = (atoi(buf) != 0);
  if (find_arg(args, "t2_d6", buf, sizeof(buf))) ctx->enable_t2_d6 = (atoi(buf) != 0);
  if (find_arg(args, "t1_c2", buf, sizeof(buf))) ctx->enable_t1_c2 = (atoi(buf) != 0);
  if (find_arg(args, "t0_s10", buf, sizeof(buf))) ctx->enable_t0_s10 = (atoi(buf) != 0);
  if (find_arg(args, "max_cut_lits", buf, sizeof(buf))) {
    int mc = atoi(buf);
    if (mc < 1 || mc > (int)SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP) { free(ctx); return NULL; }
    ctx->max_cut_lits = (uint32_t)mc;
  }
  return ctx;
}

static int g0g4_kat(void *vctx) {
  uint32_t v[16];
  uint32_t z_m[16];
  (void)vctx;
  memset(v, 0, sizeof(v));
  memset(z_m, 0, sizeof(z_m));
  v[1] = B3_IV[1];
  v[5] = B3_IV[5];
  v[9] = B3_IV[1];
  v[13] = 0u;
  g_call(v, 1, 5, 9, 13, 0x12345678u, 0x9abcdef0u);
  if (v[9] != g_c2(B3_IV[1], B3_IV[5], B3_IV[1], 0u, 0x12345678u, 0x9abcdef0u)) return 1;
  if (((ZM >> 19) & 1u) == 0u || ((ZM >> 20) & 1u) != 0u) return 2;
  if (check_full_r3(B3_IV, z_m, 10u) != 0) return 3;
  return 0;
}

static ShamanFiberStatus g0g4_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  G0G4Ctx *ctx = (G0G4Ctx *)vctx;
  if (!ctx || !st || !cut) return SHAMAN_FIBER_PASS;
  __atomic_fetch_add(&ctx->t0_hits, 1ULL, __ATOMIC_RELAXED);

  /* t0: r1_c2_c2 bit19 != bit20 (Theorem 14, 48/48) */
  if (ctx->enable_t0_s10 && ctx->idx_r1_c2_c2 >= 0 && (uint32_t)ctx->idx_r1_c2_c2 < st->n_words) {
    int w = ctx->idx_r1_c2_c2;
    uint32_t km = st->known_mask[w];
    if (((km >> 19) & 1u) && ((km >> 20) & 1u)) {
      uint32_t b19 = (st->val_bits[w] >> 19) & 1u;
      uint32_t b20 = (st->val_bits[w] >> 20) & 1u;
      if (b19 == b20) {
        cut->len = 0u;
        cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
        cut->is_forgettable = 1u;
        cut->unit_prop_lit = 0;
        if (push_falsified_bit(ctx, st, w, 19, cut) && push_falsified_bit(ctx, st, w, 20, cut)) {
          __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
  }

  /* t1: r0_c0_c2 (48/48: 0x01c00000==0; main branch 43/48: 0x7fc00000==0x7c000000) */
  if (ctx->enable_t1_c2 && ctx->idx_r0_c0_c2 >= 0) {
    uint32_t mask = ctx->main_c2 ? 0x7fc00000u : 0x01c00000u;
    uint32_t val  = ctx->main_c2 ? 0x7c000000u : 0x00000000u;
    if (check_mask_partial(ctx, st, ctx->idx_r0_c0_c2, mask, val, cut)) {
      __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
      return SHAMAN_FIBER_UNSAT_CUT;
    }
  }

  /* t2: R0_D6 masks (48/48) */
  if (ctx->enable_t2_d6) {
    if (check_mask_partial(ctx, st, ctx->idx_r0_d6_b1, 0x000f83f8u, 0x000f8200u, cut) ||
        check_mask_partial(ctx, st, ctx->idx_r0_d6_b2, 0x01ff8000u, 0x01ff8000u, cut)) {
      __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
      return SHAMAN_FIBER_UNSAT_CUT;
    }
  }

  /* t3: R1_D4 carry-run masks (48/48) */
  if (ctx->enable_t3_d4) {
    if (check_mask_partial(ctx, st, ctx->idx_d1, 0x03f80000u, 0x03f80000u, cut) ||
        check_mask_partial(ctx, st, ctx->idx_c1, 0x00180000u, 0x00080000u, cut) ||
        check_mask_partial(ctx, st, ctx->idx_a2, 0x03f80000u, 0x00000000u, cut) ||
        check_mask_partial(ctx, st, ctx->idx_d2, 0x0007f800u, 0x0007f800u, cut) ||
        check_mask_partial(ctx, st, ctx->idx_c2, 0x03f80000u, 0x01f80000u, cut)) {
      __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
      return SHAMAN_FIBER_UNSAT_CUT;
    }
  }

  /* t4: exact algebraic R0_Col G1 c2A == c2B */
  if (ctx->enable_t4_g1 && ctx->idx_cv[1] >= 0 && ctx->idx_cv[5] >= 0 &&
      ctx->idx_m[2] >= 0 && ctx->idx_m[3] >= 0) {
    int ws[4] = {ctx->idx_cv[1], ctx->idx_cv[5], ctx->idx_m[2], ctx->idx_m[3]};
    int all_k = 1, i;
    for (i = 0; i < 4; i++) {
      if ((uint32_t)ws[i] >= st->n_words || st->known_mask[ws[i]] != 0xffffffffu) all_k = 0;
    }
    if (all_k) {
      uint32_t cv1 = st->val_bits[ws[0]], cv5 = st->val_bits[ws[1]];
      uint32_t m2 = st->val_bits[ws[2]], m3 = st->val_bits[ws[3]];
      uint32_t c2A = g_c2(cv1, cv5, B3_IV[1], 0u, m2, m3);
      uint32_t c2B = g_c2(cv1, cv5, B3_IV[1], 0u, m2 + DM2, m3 + DM3);
      if (c2A != c2B) {
        if (emit_words_cut(ctx, st, ws, 4, SHAMAN_CUT_ALGEBRAIC, 0u, cut)) {
          __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
  }

  /* t5: early R0_Col G0 -> R0_C0.c2 check directly from (cv0, cv4, m0, m1) */
  if (ctx->enable_t5_g0 && ctx->idx_cv[0] >= 0 && ctx->idx_cv[4] >= 0 &&
      ctx->idx_m[0] >= 0 && ctx->idx_m[1] >= 0) {
    int ws[4] = {ctx->idx_cv[0], ctx->idx_cv[4], ctx->idx_m[0], ctx->idx_m[1]};
    int all_k = 1, i;
    for (i = 0; i < 4; i++) {
      if ((uint32_t)ws[i] >= st->n_words || st->known_mask[ws[i]] != 0xffffffffu) all_k = 0;
    }
    if (all_k) {
      uint32_t c2 = g_c2(st->val_bits[ws[0]], st->val_bits[ws[1]], B3_IV[0], 0u,
                         st->val_bits[ws[2]], st->val_bits[ws[3]]);
      uint32_t mask = ctx->main_c2 ? 0x7fc00000u : 0x01c00000u;
      uint32_t val  = ctx->main_c2 ? 0x7c000000u : 0x00000000u;
      if ((c2 & mask) != val) {
        if (emit_words_cut(ctx, st, ws, 4, SHAMAN_CUT_DIVERSITY_KICK, 1u, cut)) {
          __atomic_fetch_add(&ctx->t0_cuts, 1ULL, __ATOMIC_RELAXED);
          return SHAMAN_FIBER_UNSAT_CUT;
        }
      }
    }
  }

  return SHAMAN_FIBER_PASS;
}

static ShamanFiberStatus g0g4_tier1(void *vctx, const ShamanTrunkState *st,
                                    double *fert_out, uint64_t *hash_out,
                                    ShamanCutOut *cut, ShamanFiberSurvivor *surv) {
  G0G4Ctx *ctx = (G0G4Ctx *)vctx;
  uint32_t cv[8];
  uint32_t mA[16];
  int full = 1, i;
  (void)cut;
  if (!ctx || !st) return SHAMAN_FIBER_PASS;
  __atomic_fetch_add(&ctx->t1_hits, 1ULL, __ATOMIC_RELAXED);
  memset(cv, 0, sizeof(cv));
  memset(mA, 0, sizeof(mA));
  for (i = 0; i < 8; i++) {
    if (ctx->idx_cv[i] < 0 || (uint32_t)ctx->idx_cv[i] >= st->n_words ||
        st->known_mask[ctx->idx_cv[i]] != 0xffffffffu) {
      full = 0;
    } else {
      cv[i] = st->val_bits[ctx->idx_cv[i]];
    }
  }
  for (i = 0; i < 16; i++) {
    if (ctx->idx_m[i] < 0 || (uint32_t)ctx->idx_m[i] >= st->n_words ||
        st->known_mask[ctx->idx_m[i]] != 0xffffffffu) {
      full = 0;
    } else {
      mA[i] = st->val_bits[ctx->idx_m[i]];
    }
  }
  if (fert_out) *fert_out = full ? 1.0 : 0.0;
  if (hash_out) {
    uint64_t h = 14695981039346656037ULL;
    for (i = 0; i < 8; i++) { h ^= cv[i]; h *= 1099511628211ULL; }
    for (i = 0; i < 16; i++) { h ^= mA[i]; h *= 1099511628211ULL; }
    *hash_out = h;
  }
  if (full && check_full_r3(cv, mA, ctx->flags)) {
    __atomic_fetch_add(&ctx->wins, 1ULL, __ATOMIC_RELAXED);
    if (surv) {
      surv->valid = 1u;
      surv->exhaustive = 0u;
      surv->score = 1000.0;
      snprintf(surv->metadata_json, sizeof(surv->metadata_json), "{\"stage\":\"g0g4_tier1_win\"}");
    }
    return SHAMAN_FIBER_SAT_WIN;
  }
  return SHAMAN_FIBER_PASS;
}

static void g0g4_shutdown(void *vctx) {
  G0G4Ctx *ctx = (G0G4Ctx *)vctx;
  if (ctx) {
    fprintf(stderr, "c fiber_blake3_g0g4: t0_hits=%llu t0_cuts=%llu t1_hits=%llu wins=%llu\n",
            __atomic_load_n(&ctx->t0_hits, __ATOMIC_RELAXED),
            __atomic_load_n(&ctx->t0_cuts, __ATOMIC_RELAXED),
            __atomic_load_n(&ctx->t1_hits, __ATOMIC_RELAXED),
            __atomic_load_n(&ctx->wins, __ATOMIC_RELAXED));
    free(ctx);
  }
}

static const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_blake3_g0g4",
    "1.0.0",
    g0g4_init,
    g0g4_kat,
    g0g4_tier0,
    g0g4_tier1,
    NULL,
    g0g4_shutdown,
    (uint32_t)sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    NULL,
};

const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
