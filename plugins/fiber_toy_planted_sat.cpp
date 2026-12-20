// plugins/fiber_toy_planted_sat.cpp -- Reference v1 Fiber Oracle Plugin
// exercising ALL 3 tiers (Tier-0 sync propagate, Tier-1 projected algebraic
// Benders cut killing a 2^k subspace in 1 cut, Tier-2 async fiber sweep
// finding a planted solution + persistent JSONL survivor ledger + 128-bit dedup
// + cooperative cancellation).
//
// Credits & lineage:
//   shaman v1 Fiber Oracle ABI — alongside work by Dariia Porechna
//   (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
//   Lamb (@lamb356, Cube-and-Scan async architecture critique),
//   CyberAxe (@Jbenisek), Devon Jonte (devonjonte/hash-collision-frontier),
//   and @omergoldz.
#include "shaman_fiber_oracle.h"
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace {

struct ToyCtx {
  ShamanTrunkWord core_word{};
  ShamanTrunkWord free_word{};
  int core_idx = -1;
  int free_idx = -1;
  uint32_t core_bits = 0;
  uint32_t free_bits = 0;

  uint32_t target_core = 0;
  uint32_t target_fiber = 0;
  uint32_t fiber_bits = 8;
  uint32_t bad_low2 = 3;
  uint32_t tier2_delay_ms = 0;

  bool enable_tier0 = true;
  bool no_win = false;
  bool bad_kat = false;
  bool oversize_test = false;
  bool oob_test = false;
  bool free_cut_test = false;
  bool bad_trunk_witness = false;
  bool quotient_hash = true;
  bool emit_tier2_kick = false;
  uint32_t max_var = 0;

  std::atomic<uint64_t> t0_hits{0};
  std::atomic<uint64_t> t1_cuts{0};
  std::atomic<uint64_t> t2_sweeps{0};
};

uint64_t fnv64_u32(uint32_t a, uint32_t b, uint32_t tag, uint64_t seed) {
  uint64_t h = seed;
  auto mix = [&](uint32_t x) {
    for (int i = 0; i < 4; i++) {
      h ^= (x >> (i * 8)) & 0xFFu;
      h *= 1099511628211ULL;
    }
  };
  mix(tag);
  mix(a);
  mix(b);
  h ^= h >> 33;
  h *= 0xff51afd7ed558ccdULL;
  h ^= h >> 33;
  return h;
}

std::string get_meta(const ShamanTrunkSchema *schema, const char *key) {
  for (uint32_t i = 0; i < schema->n_meta; i++) {
    if (schema->meta_keys[i] && std::strcmp(schema->meta_keys[i], key) == 0) {
      return schema->meta_vals[i] ? std::string(schema->meta_vals[i]) : std::string();
    }
  }
  return {};
}

bool parse_arg_u32(const char *args, const char *key, uint32_t &out) {
  if (!args || !*args) return false;
  std::string s(args);
  std::string prefix = std::string(key) + "=";
  size_t pos = 0;
  while (pos < s.size()) {
    size_t comma = s.find(',', pos);
    std::string item = (comma == std::string::npos) ? s.substr(pos) : s.substr(pos, comma - pos);
    if (item.rfind(prefix, 0) == 0) {
      std::string val = item.substr(prefix.size());
      if (val.empty()) return false;
      char *ep = nullptr;
      unsigned long v = std::strtoul(val.c_str(), &ep, 0);
      if (ep == val.c_str() || *ep != '\0') return false;
      out = (uint32_t) v;
      return true;
    }
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return false;
}

bool parse_arg_flag(const char *args, const char *key) {
  uint32_t v = 0;
  return parse_arg_u32(args, key, v) && v != 0;
}

// Toy nonlinear fiber predicate: planted unique match for (target_core, target_fiber).
inline bool fiber_check(uint32_t core, uint32_t fiber, uint32_t target_core, uint32_t target_fiber) {
  return (core == target_core) && (fiber == target_fiber);
}

void *toy_init(const ShamanTrunkSchema *schema, const char *plugin_args) {
  if (!schema || schema->n_words == 0) return nullptr;
  auto *ctx = new ToyCtx();

  for (uint32_t w = 0; w < schema->n_words; w++) {
    const char *nm = schema->words[w].name ? schema->words[w].name : "";
    if (std::strcmp(nm, "t_core") == 0) {
      ctx->core_idx = (int) w;
      ctx->core_word = schema->words[w];
    } else if (std::strcmp(nm, "t_free") == 0) {
      ctx->free_idx = (int) w;
      ctx->free_word = schema->words[w];
    }
    for (int b = 0; b < 32; b++) {
      if ((uint32_t) schema->words[w].vars[b] > ctx->max_var)
        ctx->max_var = (uint32_t) schema->words[w].vars[b];
    }
  }
  if (ctx->core_idx < 0) {
    ctx->core_idx = 0;
    ctx->core_word = schema->words[0];
  }
  for (int b = 0; b < 32; b++) {
    if (ctx->core_word.vars[b] > 0) ctx->core_bits = (uint32_t) (b + 1);
    if (ctx->free_idx >= 0 && ctx->free_word.vars[b] > 0) ctx->free_bits = (uint32_t) (b + 1);
  }

  std::string tc = get_meta(schema, "target_core");
  if (!tc.empty()) ctx->target_core = (uint32_t) std::strtoul(tc.c_str(), nullptr, 0);
  std::string tf = get_meta(schema, "target_fiber");
  if (!tf.empty()) ctx->target_fiber = (uint32_t) std::strtoul(tf.c_str(), nullptr, 0);
  std::string fb = get_meta(schema, "fiber_bits");
  if (!fb.empty()) ctx->fiber_bits = (uint32_t) std::strtoul(fb.c_str(), nullptr, 0);
  std::string bl = get_meta(schema, "bad_low2");
  if (!bl.empty()) ctx->bad_low2 = (uint32_t) std::strtoul(bl.c_str(), nullptr, 0);

  (void) parse_arg_u32(plugin_args, "target_core", ctx->target_core);
  (void) parse_arg_u32(plugin_args, "target_fiber", ctx->target_fiber);
  (void) parse_arg_u32(plugin_args, "fiber_bits", ctx->fiber_bits);
  (void) parse_arg_u32(plugin_args, "bad_low2", ctx->bad_low2);
  (void) parse_arg_u32(plugin_args, "delay_ms", ctx->tier2_delay_ms);

  uint32_t t0 = 1;
  if (parse_arg_u32(plugin_args, "tier0", t0)) ctx->enable_tier0 = (t0 != 0);
  uint32_t qh = 1;
  if (parse_arg_u32(plugin_args, "quotient_hash", qh)) ctx->quotient_hash = (qh != 0);
  ctx->no_win = parse_arg_flag(plugin_args, "no_win");
  ctx->bad_kat = parse_arg_flag(plugin_args, "bad_kat");
  ctx->oversize_test = parse_arg_flag(plugin_args, "oversize_test");
  ctx->oob_test = parse_arg_flag(plugin_args, "oob_test");
  ctx->free_cut_test = parse_arg_flag(plugin_args, "free_cut_test");
  ctx->bad_trunk_witness = parse_arg_flag(plugin_args, "bad_trunk_witness");
  ctx->emit_tier2_kick = parse_arg_flag(plugin_args, "tier2_kick");
  if (ctx->fiber_bits > 20) ctx->fiber_bits = 20;
  return ctx;
}

int toy_kat_selftest(void *vctx) {
  auto *ctx = static_cast<ToyCtx *>(vctx);
  if (!ctx || ctx->bad_kat) return -1;
  // Positive planted-SAT check
  if (!fiber_check(0x5Au, 0x33u, 0x5Au, 0x33u)) return 1;
  // Negative check (0% FP/FN)
  if (fiber_check(0x5Au, 0x32u, 0x5Au, 0x33u)) return 2;
  if (fiber_check(0x5Bu, 0x33u, 0x5Au, 0x33u)) return 3;
  return 0;
}

ShamanFiberStatus toy_tier0(void *vctx, const ShamanTrunkState *st, ShamanCutOut *cut) {
  auto *ctx = static_cast<ToyCtx *>(vctx);
  if (!ctx || !ctx->enable_tier0 || !st || !cut) return SHAMAN_FIBER_PASS;
  if (ctx->core_idx < 0 || (uint32_t) ctx->core_idx >= st->n_words) return SHAMAN_FIBER_PASS;
  const uint32_t km = st->known_mask[ctx->core_idx];
  const uint32_t vb = st->val_bits[ctx->core_idx];
  if ((km & 0x3u) == 0x3u && ctx->core_word.vars[0] > 0 && ctx->core_word.vars[1] > 0) {
    if ((vb & 0x3u) == (ctx->bad_low2 & 0x3u) && (ctx->target_core & 0x3u) != (ctx->bad_low2 & 0x3u)) {
      if (cut->cap >= 2) {
        cut->lits[0] = (vb & 1u) ? -ctx->core_word.vars[0] : ctx->core_word.vars[0];
        cut->lits[1] = (vb & 2u) ? -ctx->core_word.vars[1] : ctx->core_word.vars[1];
        cut->len = 2;
        cut->kind = SHAMAN_CUT_ALGEBRAIC;
        cut->is_forgettable = 0;
        cut->unit_prop_lit = 0;
        ctx->t0_hits.fetch_add(1, std::memory_order_relaxed);
        return SHAMAN_FIBER_UNSAT_CUT;
      }
    }
  }
  return SHAMAN_FIBER_PASS;
}

ShamanFiberStatus toy_tier1(void *vctx,
                            const ShamanTrunkState *st,
                            double *fertility_out,
                            uint64_t *trunk_hash64_out,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv) {
  auto *ctx = static_cast<ToyCtx *>(vctx);
  if (!ctx || !st || !cut) return SHAMAN_FIBER_DROP;
  const uint32_t core = st->val_bits[ctx->core_idx];
  const uint32_t free_v = (ctx->free_idx >= 0) ? st->val_bits[ctx->free_idx] : 0u;
  const uint64_t th_lo = ctx->quotient_hash
      ? fnv64_u32(core, 0u, 0x544F5931u, 14695981039346656037ULL)
      : fnv64_u32(core, free_v, 0x544F5932u, 14695981039346656037ULL);
  const uint64_t th_hi = ctx->quotient_hash
      ? fnv64_u32(core, 0u, 0x544F5941u, 0x9E3779B97F4A7C15ULL)
      : fnv64_u32(core, free_v, 0x544F5942u, 0x9E3779B97F4A7C15ULL);
  if (trunk_hash64_out) *trunk_hash64_out = th_lo;
  if (surv) surv->trunk_hash64_hi = th_hi ? th_hi : 1ULL;

  if (ctx->oob_test && cut->cap >= 1) {
    cut->lits[0] = (int32_t) (ctx->max_var + 100u);
    cut->len = 1;
    cut->kind = SHAMAN_CUT_ALGEBRAIC;
    cut->is_forgettable = 0;
    return SHAMAN_FIBER_UNSAT_CUT;
  }

  if (ctx->oversize_test) {
    uint32_t n = 0;
    for (int b = 0; b < 32 && n < cut->cap; b++) {
      if (ctx->core_word.vars[b] > 0) cut->lits[n++] = -ctx->core_word.vars[b];
    }
    if (ctx->free_idx >= 0) {
      for (int b = 0; b < 32 && n < cut->cap; b++) {
        if (ctx->free_word.vars[b] > 0) cut->lits[n++] = -ctx->free_word.vars[b];
      }
    }
    cut->len = n;
    cut->kind = SHAMAN_CUT_ALGEBRAIC;
    cut->is_forgettable = 0;
    return SHAMAN_FIBER_UNSAT_CUT;
  }

  if (ctx->free_cut_test && ctx->free_idx >= 0) {
    // Emit a model-falsified ALGEBRAIC cut that touches t_free (tests role=free gate, P2-1).
    uint32_t n = 0;
    for (int b = 0; b < 32 && n < cut->cap; b++) {
      int32_t v = ctx->free_word.vars[b];
      if (v > 0 && ((st->known_mask[ctx->free_idx] >> b) & 1u)) {
        cut->lits[n++] = ((free_v >> b) & 1u) ? -v : v;
        break;
      }
    }
    if (n > 0) {
      cut->len = n;
      cut->kind = SHAMAN_CUT_ALGEBRAIC;
      cut->is_forgettable = 0;
      return SHAMAN_FIBER_UNSAT_CUT;
    }
  }

  if (core != ctx->target_core) {
    // Projected algebraic Benders cut strictly over t_core bits (omits all 2^k t_free vars!).
    uint32_t n = 0;
    for (int b = 0; b < 32 && n < cut->cap; b++) {
      int32_t v = ctx->core_word.vars[b];
      if (v > 0 && ((st->known_mask[ctx->core_idx] >> b) & 1u)) {
        cut->lits[n++] = ((core >> b) & 1u) ? -v : v;
      }
    }
    cut->len = n;
    cut->kind = SHAMAN_CUT_ALGEBRAIC;
    cut->is_forgettable = 0;
    cut->unit_prop_lit = 0;
    if (fertility_out) *fertility_out = 0.0;
    ctx->t1_cuts.fetch_add(1, std::memory_order_relaxed);
    return SHAMAN_FIBER_UNSAT_CUT;
  }

  // Core matched -> promote to async Tier-2 fiber sweep and emit forgettable kick.
  if (fertility_out) *fertility_out = 100.0;
  if (surv) {
    surv->valid = 1;
    surv->score = 100.0;
    surv->trunk_hash64 = th_lo;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"tier1_promote\",\"t_core\":\"0x%x\",\"t_free\":\"0x%x\",\"fiber_bits\":%u}",
             core, free_v, ctx->fiber_bits);
  }
  cut->len = 0; // engine emits full-trunk SHAMAN_CUT_DIVERSITY_KICK (is_forgettable=1)
  cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
  cut->is_forgettable = 1;
  return SHAMAN_FIBER_PROMOTE;
}

static inline bool snap_cancelled(const ShamanTrunkSnapshot *snap) {
  return snap->should_cancel && snap->should_cancel(snap->cancel_cookie) != 0;
}

ShamanFiberStatus toy_tier2(void *vctx,
                            const ShamanTrunkSnapshot *snap,
                            ShamanCutOut *cut,
                            ShamanFiberSurvivor *surv,
                            char *witness_json,
                            size_t witness_cap) {
  auto *ctx = static_cast<ToyCtx *>(vctx);
  if (!ctx || !snap) return SHAMAN_FIBER_DROP;
  ctx->t2_sweeps.fetch_add(1, std::memory_order_relaxed);

  // Cooperative sleep honoring immediate engine cancellation (P1-2).
  if (ctx->tier2_delay_ms > 0) {
    uint32_t rem = ctx->tier2_delay_ms;
    while (rem > 0) {
      if (snap_cancelled(snap)) {
        if (surv) {
          surv->valid = 1;
          surv->exhaustive = 0;
          surv->score = 0.0;
          surv->trunk_hash64 = snap->trunk_hash64;
          snprintf(surv->metadata_json, sizeof surv->metadata_json, "{\"stage\":\"tier2_cancelled\"}");
        }
        return SHAMAN_FIBER_DROP;
      }
      uint32_t step = rem > 5u ? 5u : rem;
      std::this_thread::sleep_for(std::chrono::milliseconds(step));
      rem -= step;
    }
  }

  const uint32_t core = snap->val_bits[ctx->core_idx];
  const uint64_t space = 1ULL << ctx->fiber_bits;
  if (!ctx->no_win) {
    for (uint64_t f = 0; f < space; f++) {
      if ((f & 4095ULL) == 0ULL && snap_cancelled(snap)) {
        if (surv) {
          surv->valid = 1;
          surv->exhaustive = 0;
          surv->score = 0.0;
          surv->trunk_hash64 = snap->trunk_hash64;
          snprintf(surv->metadata_json, sizeof surv->metadata_json, "{\"stage\":\"tier2_cancelled\"}");
        }
        return SHAMAN_FIBER_DROP;
      }
      if (fiber_check(core, (uint32_t) f, ctx->target_core, ctx->target_fiber)) {
        if (witness_json && witness_cap > 0) {
          snprintf(witness_json, witness_cap,
                   "{\"t_core\":\"0x%x\",\"fiber\":\"0x%llx\",\"verified\":true,\"sweeps\":%llu}",
                   core, (unsigned long long) f,
                   (unsigned long long) ctx->t2_sweeps.load(std::memory_order_relaxed));
        }
        if (surv) {
          surv->valid = 1;
          surv->score = 1000.0;
          surv->trunk_hash64 = snap->trunk_hash64;
          surv->has_witness_trunk = 1;
          for (uint32_t w = 0; w < snap->n_words && w < SHAMAN_FIBER_MAX_TRUNK_WORDS; w++) {
            surv->witness_known_mask[w] = snap->known_mask[w];
            surv->witness_val_bits[w] = snap->val_bits[w];
          }
          if (ctx->bad_trunk_witness && ctx->core_idx >= 0) {
            // Deliberately corrupt bit 0 to test engine trunk-clause rejection (P1-4 / T-07).
            surv->witness_val_bits[ctx->core_idx] ^= 1u;
          }
          snprintf(surv->metadata_json, sizeof surv->metadata_json,
                   "{\"stage\":\"tier2_win\",\"t_core\":\"0x%x\",\"fiber\":\"0x%llx\"}",
                   core, (unsigned long long) f);
        }
        return SHAMAN_FIBER_SAT_WIN;
      }
    }
  }
  if (cut && ctx->emit_tier2_kick && ctx->core_word.vars[0] > 0 && cut->cap >= 1) {
    cut->lits[0] = (core & 1u) ? -ctx->core_word.vars[0] : ctx->core_word.vars[0];
    cut->len = 1;
    cut->kind = SHAMAN_CUT_DIVERSITY_KICK;
    cut->is_forgettable = 1;
  }
  if (surv) {
    surv->valid = 1;
    surv->exhaustive = snap_cancelled(snap) ? 0 : 1;
    surv->score = 1.0;
    surv->trunk_hash64 = snap->trunk_hash64;
    snprintf(surv->metadata_json, sizeof surv->metadata_json,
             "{\"stage\":\"tier2_exhausted\",\"t_core\":\"0x%x\",\"scanned\":%llu}",
             core, (unsigned long long) space);
  }
  return SHAMAN_FIBER_DROP;
}

void toy_shutdown(void *vctx) {
  delete static_cast<ToyCtx *>(vctx);
}

const ShamanFiberPluginV1 kPlugin = {
    SHAMAN_FIBER_ABI_VERSION,
    "fiber_toy_planted_sat",
    "1.1.0",
    toy_init,
    toy_kat_selftest,
    toy_tier0,
    toy_tier1,
    toy_tier2,
    toy_shutdown,
    (uint32_t) sizeof(ShamanFiberPluginV1),
    SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE,
    nullptr,
};

} // namespace

extern "C" const ShamanFiberPluginV1 *shaman_fiber_plugin_v1(void) {
  return &kPlugin;
}
