// shaman_fiber_oracle.h -- Versioned C/C++ dlopen Plugin ABI (v1) for
// Hybrid Logic-Based Benders Decomposition (LBBD) & Async Cube-and-Scan
// Fiber Oracles in shaman.
//
// Zero modifications required to stock CaDiCaL 3.1.0.
//
// Credits & lineage:
//   Built for the shaman ecosystem alongside cryptanalytic work by
//   Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
//   Lamb (@lamb356, Cube-and-Scan async architecture critique),
//   CyberAxe (@Jbenisek), Devon Jonte (devonjonte/hash-collision-frontier),
//   and @omergoldz.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SHAMAN_FIBER_ABI_VERSION 1u
#define SHAMAN_FIBER_MAX_TRUNK_WORDS 64u
#define SHAMAN_FIBER_MAX_TRIGGERS 64u
#define SHAMAN_FIBER_DEFAULT_MAX_CUT_LITS 64u
#define SHAMAN_FIBER_MAX_CUT_LITS_HARD_CAP 4096u
#define SHAMAN_FIBER_SURVIVOR_META_CAP 1024u

// Plugin capability flags (ShamanFiberPluginV1::flags).
// By default (flags == 0), the engine serializes Tier-0 and Tier-1 calls
// behind an internal mutex when --threads > 1. Plugins whose Tier-0/1 hooks
// are strictly thread-safe across concurrent solver threads may advertise
// SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE to opt into lock-free concurrency.
#define SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE (1u << 0)

typedef enum {
  SHAMAN_FIBER_PASS = 0,       // No obstruction yet (continue search)
  SHAMAN_FIBER_SAT_WIN = 1,    // Full solution found & independently verified
  SHAMAN_FIBER_UNSAT_CUT = 2,  // Fiber proven infeasible -> emit cut_lits[0..len-1]
  SHAMAN_FIBER_PROMOTE = 3,    // High fertility -> ledger + enqueue async Tier-2 + kick
  SHAMAN_FIBER_DROP = 4        // Low fertility -> reject trunk with forgettable kick
} ShamanFiberStatus;

// Distinguishes permanent projected algebraic Benders cuts from transient
// statistical basin-exhaustion diversity kicks.
typedef enum {
  SHAMAN_CUT_ALGEBRAIC = 0,      // is_forgettable = 0; MUST project onto role=cut trunk vars, len <= max_cut_lits
  SHAMAN_CUT_DIVERSITY_KICK = 1  // is_forgettable = 1; transient taboo kick (never bloats CaDiCaL)
} ShamanFiberCutKind;

// Role of a declared c fiber_trunk word in the engine's cut-projection gate.
typedef enum {
  SHAMAN_TRUNK_ROLE_CUT = 0,   // Allowed in SHAMAN_CUT_ALGEBRAIC cuts (default)
  SHAMAN_TRUNK_ROLE_FREE = 1   // Free/fiber word: FORBIDDEN in SHAMAN_CUT_ALGEBRAIC cuts (kicks only)
} ShamanTrunkRole;

// Cooperative cancellation callback passed inside ShamanTrunkSnapshot.
// Thread-safe (uses engine atomics); returns non-zero if the engine has
// requested cancellation (WIN found, --time/--cpu-time expired, or SIGINT/SIGTERM).
typedef int (*shaman_fiber_should_cancel_fn)(const void *cancel_cookie);

typedef struct {
  const char *name;
  int32_t vars[32];  // CNF var IDs (1..nvars, 0 if absent/constant), LSB..MSB
  uint32_t role;     // ShamanTrunkRole (SHAMAN_TRUNK_ROLE_CUT or SHAMAN_TRUNK_ROLE_FREE)
} ShamanTrunkWord;

typedef struct {
  const ShamanTrunkWord *words;
  uint32_t n_words;
  const char **meta_keys;
  const char **meta_vals;
  uint32_t n_meta;
  uint32_t n_triggers;
  const uint64_t *trigger_word_masks;  // bit w set => word w participates in trigger
} ShamanTrunkSchema;

typedef struct {
  uint32_t n_words;
  const uint32_t *known_mask;  // bit b == 1 iff word w bit b is assigned on trail
  const uint32_t *val_bits;    // bit b == 1 iff word w bit b is TRUE (valid where known_mask==1)
  uint32_t trigger_id;         // fired Tier-0 trigger index (UINT32_MAX in Tier-1)
} ShamanTrunkState;

typedef struct {
  uint64_t trunk_hash64;
  double fertility;
  uint32_t n_words;
  uint32_t known_mask[SHAMAN_FIBER_MAX_TRUNK_WORDS];
  uint32_t val_bits[SHAMAN_FIBER_MAX_TRUNK_WORDS];
  // Cooperative cancellation & 128-bit hash extension (always populated by engine):
  uint64_t trunk_hash64_hi;
  shaman_fiber_should_cancel_fn should_cancel;
  const void *cancel_cookie;
} ShamanTrunkSnapshot;

typedef struct {
  int32_t *lits;            // caller-owned buffer (capacity = cap); plugin MUST NOT overwrite lits or cap
  uint32_t cap;
  uint32_t len;             // number of literals written (0 => auto full-trunk kick)
  uint32_t kind;            // ShamanFiberCutKind (SHAMAN_CUT_ALGEBRAIC or SHAMAN_CUT_DIVERSITY_KICK)
  uint8_t is_forgettable;   // 0 = irredundant algebraic cut, 1 = forgettable diversity kick
  int32_t unit_prop_lit;    // optional hint (must appear in cut lits if cut len > 0; never emitted bare)
} ShamanCutOut;

// Content-addressed survivor record written to the persistent JSONL ledger.
// Zero-initialized by the engine before every hook invocation.
typedef struct {
  uint8_t valid;                                      // 1 if plugin populated this survivor
  double score;                                       // fertility / quality score
  uint64_t trunk_hash64;                              // canonical content-addressed trunk hash (low 64 bits)
  char metadata_json[SHAMAN_FIBER_SURVIVOR_META_CAP]; // valid single-line JSON object string (e.g. "{\"g4\":12}")
  // Extended v1 fields (zero-initialized by engine):
  uint8_t exhaustive;                                 // Tier-2: set 1 ONLY if full fiber domain was exhaustively scanned
  uint64_t trunk_hash64_hi;                           // optional high 64 bits of 128-bit dedup key (0 => 64-bit compat)
  uint8_t has_witness_trunk;                          // Tier-2 SAT_WIN: set 1 if witness_* arrays specify a trunk assignment
  uint32_t witness_known_mask[SHAMAN_FIBER_MAX_TRUNK_WORDS];
  uint32_t witness_val_bits[SHAMAN_FIBER_MAX_TRUNK_WORDS];
} ShamanFiberSurvivor;

typedef struct {
  uint32_t abi_version;
  const char *name;
  const char *version_tag;

  // Allocate plugin context from DIMACS c fiber_trunk / c fiber_meta schema.
  void *(*init)(const ShamanTrunkSchema *schema, const char *plugin_args);

  // Boot-time Known-Answer Test (0 = PASS, nonzero = abort run).
  // Run automatically by default on plugin load. Optional (NULL allowed).
  int (*kat_selftest)(void *ctx);

  // Hook 1 — Tier-0 (<10 us): sync inside cb_propagate when a c fiber_trigger completes.
  // Serialized by engine unless SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE is set.
  // Optional (NULL allowed).
  ShamanFiberStatus (*tier0_sync_propagate)(void *ctx,
                                            const ShamanTrunkState *st,
                                            ShamanCutOut *cut);

  // Hook 2 — Tier-1 (0.2-10 ms): sync inside cb_check_found_model when the SAT solver
  // finds a complete CNF model (not on partial trunk assignment; use Tier-0 triggers for
  // partial assignments). Every returned cut MUST be falsified by the supplied model.
  // Serialized by engine unless SHAMAN_FIBER_FLAG_TIER01_THREAD_SAFE is set.
  // Required.
  ShamanFiberStatus (*tier1_trunk_check)(void *ctx,
                                         const ShamanTrunkState *st,
                                         double *fertility_out,
                                         uint64_t *trunk_hash64_out,
                                         ShamanCutOut *cut,
                                         ShamanFiberSurvivor *survivor_out);

  // Hook 3 — Tier-2 (0.5-60 s): async background worker pool.
  // MUST be thread-safe across concurrent worker invocations (or stateless).
  // Long scans SHOULD poll snap->should_cancel(snap->cancel_cookie) periodically.
  // Optional (NULL allowed if plugin is Tier-0/1 only).
  ShamanFiberStatus (*tier2_async_scan)(void *ctx,
                                        const ShamanTrunkSnapshot *snap,
                                        ShamanCutOut *cut,
                                        ShamanFiberSurvivor *survivor_out,
                                        char *witness_json,
                                        size_t witness_cap);

  // Hook 4 — Clean teardown after all Tier-2 workers have been joined.
  void (*shutdown)(void *ctx);

  // Extended v1 metadata & optional async cancellation hook.
  // Plugins MUST set struct_size = sizeof(ShamanFiberPluginV1) (0 is tolerated
  // only for legacy aggregate initializers, yielding flags=0 and tier2_cancel=NULL).
  uint32_t struct_size;
  uint32_t flags;
  void (*tier2_cancel)(void *ctx);
} ShamanFiberPluginV1;

// Required exported symbol name in every plugin shared library (.so).
#define SHAMAN_FIBER_ENTRY_SYMBOL "shaman_fiber_plugin_v1"
typedef const ShamanFiberPluginV1 *(*shaman_fiber_entry_fn)(void);

#ifdef __cplusplus
}
#endif
