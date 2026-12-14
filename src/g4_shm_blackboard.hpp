// g4_shm_blackboard.hpp — Lock-Free /dev/shm Blackboard ABI v2 between an external
// orchestrator and a Persistent Incremental `shaman` Worker Pool (cache-line separated +
// Priority Hot-Slot + Wide Bitmask Nogood Channel).
//
// Byte-identical 12,782,080-byte layout (`CompactClause`, `MaskClause`, `CubeJob`,
// `CubeResult`, `BlackboardHeader`, `Blackboard`) for zero-copy IPC across CPU/GPU fleets.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace g4_shm {

static constexpr uint64_t SHM_MAGIC         = 0x4734424C4B420002ULL; // "G4BLKB\0\2"
static constexpr uint32_t SHM_VERSION       = 2u;
static constexpr uint32_t MAX_AE_WORDS      = 52u;     // up to 48 rounds + 4 CV words
static constexpr uint32_t JOB_RING_CAP      = 4096u;   // power of 2
static constexpr uint32_t JOB_RING_MASK     = JOB_RING_CAP - 1u;
static constexpr uint32_t PRIO_RING_CAP     = 512u;    // power of 2 (GPU-refined elite + Tier-2 priority)
static constexpr uint32_t PRIO_RING_MASK    = PRIO_RING_CAP - 1u;
static constexpr uint32_t RES_RING_CAP      = 4096u;   // power of 2
static constexpr uint32_t RES_RING_MASK     = RES_RING_CAP - 1u;
static constexpr uint32_t REV_CL_CAP        = 65536u;  // shaman -> GPU b12x (compact <=7-bit clauses)
static constexpr uint32_t REV_CL_MASK       = REV_CL_CAP - 1u;
static constexpr uint32_t REV_MASK_CAP      = 4096u;   // shaman -> GPU b12x (arbitrary-len 1..1024-bit cores)
static constexpr uint32_t REV_MASK_MASK     = REV_MASK_CAP - 1u;
static constexpr uint32_t FWD_CL_CAP        = 16384u;  // GPU 2-SAC / short core broadcast -> shaman
static constexpr uint32_t FWD_CL_MASK       = FWD_CL_CAP - 1u;

// Per-job atomic state machine (lock-free coordination between GPU pruner & shaman workers)
static constexpr uint32_t JOB_EMPTY         = 0u;
static constexpr uint32_t JOB_READY         = 1u;
static constexpr uint32_t JOB_GPU_LOCKED    = 2u;
static constexpr uint32_t JOB_CLAIMED       = 3u;
static constexpr uint32_t JOB_PRUNED_UNSAT  = 4u;
static constexpr uint32_t JOB_DONE          = 5u;

// Result status codes
static constexpr uint32_t STATUS_UNKNOWN         = 0u;
static constexpr uint32_t STATUS_SAT_VERIFIED    = 10u;
static constexpr uint32_t STATUS_SAT_REPLAY_FAIL = 11u;
static constexpr uint32_t STATUS_UNSAT           = 20u;
static constexpr uint32_t STATUS_GPU_PRUNED      = 21u;
static constexpr uint32_t STATUS_BASE_UNSAT      = 22u;

// 16-byte compact bridge clause — byte-identical to CUDA `G4CompactBridgeClause`.
struct alignas(16) CompactClause {
    uint8_t  len;           // 1..7 unique bit entries
    uint8_t  flags;         // bit 0: S.failed() core, bit 1: GPU 2-SAC, bit 2: CDCL Learner
    uint16_t lit_packed[7]; // bits [9:0] = bit_id [0..1023], bits [13:10] = sat4 [1..14]
};
static_assert(sizeof(CompactClause) == 16, "CompactClause must be 16 bytes");

// 512-byte arbitrary-length tracked-window nogood mask — byte-identical to CUDA `G4MaskBridgeClause`.
// words[w][p] bit b == 1 iff pair-state p at bit_id=(w*32+b) SATISFIES the negated UNSAT core clause.
struct alignas(64) MaskClause {
    uint32_t words[32][4];
};
static_assert(sizeof(MaskClause) == 512, "MaskClause must be 512 bytes");

struct alignas(64) CubeJob {
    uint64_t job_seq;
    uint32_t cube_id;
    uint32_t r_rounds;
    uint32_t first_step;
    uint32_t last_step;
    uint32_t constraint_mode; // 0=Full, 1=DiffOnly, 2=OuterOnly
    uint32_t time_limit_ms;
    uint32_t conflict_limit;  // 0 = unlimited
    uint32_t cut_lo;
    uint32_t cut_hi;
    uint32_t flags;           // bit 0: cancelled
    uint32_t avoid_arm_mask;  // bit (worker_id & 7): prefer a different portfolio arm on escalation
    uint32_t tier;            // 0=direct, 1=triage, 2=deep escalation
    uint32_t priority;        // 0=normal ring, 1=priority hot ring
    uint32_t a_planes[MAX_AE_WORDS][4];
    uint32_t e_planes[MAX_AE_WORDS][4];
};
static_assert(sizeof(CubeJob) == 1728, "CubeJob must be 1728 bytes");

struct alignas(64) CubeResult {
    uint32_t ready_seq;       // release-stored to (slot_seq + 1) AFTER writing all fields
    uint32_t worker_id;
    uint64_t job_seq;
    uint32_t cube_id;
    uint32_t status;          // STATUS_*
    uint32_t core_len;
    uint32_t core_emitted;    // bit 0: compact core, bit 1: wide mask core
    uint32_t wall_ms;
    uint32_t tier;
    uint64_t conflicts;
    uint64_t clauses_exported;
    uint64_t clauses_imported;
    char     model_path[192];
};
static_assert(sizeof(CubeResult) == 256, "CubeResult must be 256 bytes");

struct alignas(64) BlackboardHeader {
    // Cache lines 0-2 (0..191): immutable config initialized by orchestrator before spawning workers
    uint64_t magic;
    uint32_t version;
    uint32_t track_step_lo;
    uint32_t track_step_hi;
    uint32_t r_rounds;
    uint32_t need_collision;  // 1 = collision, 0 = replay
    uint32_t stop_on_sat;     // 1 = abort other workers immediately on verified SAT
    char     sat_out_dir[160];

    // Cache line 3 (192..255): read-mostly lifecycle flags
    alignas(64) uint32_t shutdown_flag;
    uint32_t sat_found_flag;
    uint32_t base_unsat_flag;
    uint32_t workers_ready;
    uint32_t pad_cl3[12];

    // Cache line 4 (256..319): job dispatch & queue cursors
    alignas(64) uint32_t active_workers;
    uint32_t jobs_submitted;
    uint32_t jobs_base_seq;
    uint32_t jobs_claim_hint;
    uint32_t prio_submitted;
    uint32_t prio_base_seq;
    uint32_t pad_cl4[10];

    // Cache line 5 (320..383): result ring write cursor (isolated from job claims & clauses!)
    alignas(64) uint32_t res_write_idx;
    uint32_t pad_cl5[15];

    // Cache line 6 (384..447): reverse clause export cursors (shaman -> GPU b12x)
    alignas(64) uint32_t rev_cl_write_idx;
    uint32_t rev_mask_write_idx;
    uint32_t pad_cl6[14];

    // Cache line 7 (448..511): forward clause broadcast cursor (GPU / orchestrator -> shaman)
    alignas(64) uint32_t fwd_cl_write_idx;
    uint32_t pad_cl7[15];
};
static_assert(sizeof(BlackboardHeader) == 512, "BlackboardHeader must be 512 bytes");

struct alignas(64) Blackboard {
    BlackboardHeader hdr;
    alignas(64) uint32_t      job_state[JOB_RING_CAP];
    alignas(64) CubeJob       jobs[JOB_RING_CAP];
    alignas(64) uint32_t      prio_state[PRIO_RING_CAP];
    alignas(64) CubeJob       prio_jobs[PRIO_RING_CAP];
    alignas(64) CubeResult    results[RES_RING_CAP];
    alignas(64) uint32_t      rev_cl_ready[REV_CL_CAP];
    alignas(64) CompactClause rev_clauses[REV_CL_CAP];
    alignas(64) uint32_t      rev_mask_ready[REV_MASK_CAP];
    alignas(64) MaskClause    rev_masks[REV_MASK_CAP];
    alignas(64) uint32_t      fwd_cl_ready[FWD_CL_CAP];
    alignas(64) CompactClause fwd_clauses[FWD_CL_CAP];
};
static_assert(sizeof(Blackboard) == 12782080, "Blackboard total size must match Rust ShmBlackboardLayout");

static inline uint32_t atomic_load_acq(const uint32_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static inline void atomic_store_rel(uint32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static inline uint32_t atomic_fetch_add_acq_rel(uint32_t *p, uint32_t d) {
    return __atomic_fetch_add(p, d, __ATOMIC_ACQ_REL);
}
static inline bool atomic_cas_acq_rel(uint32_t *p, uint32_t expected, uint32_t desired) {
    return __atomic_compare_exchange_n(p, &expected, desired, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}

} // namespace g4_shm
