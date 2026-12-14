// keccak_shaman.cpp -- Custom CaDiCaL 3.1.0 + IPASIR-UP Keccak-f[1600] Differential Trail Solver
//
// Links ../third_party/cadical/build/libcadical.a (CaDiCaL 3.1.0).
// Eliminates ALL cardinality-counter CNF variables by tracking exact monotone lower bounds
// on w1_min(alpha_2), per-round chi weights w_r, total weight sum(w_r), active rows,
// odd column parities, and Hamming weights inside an ExternalPropagator with O(1) trail undo,
// minimal learned conflict clauses, and tight slack-boundary unit propagation.

#include "cadical.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static const int RHO[25] = {
    0, 1, 62, 28, 27,
    36, 44, 6, 55, 20,
    3, 10, 43, 25, 39,
    41, 45, 15, 21, 8,
    18, 2, 61, 56, 14,
};

// Monotone exact 5-bit chi input weight w(d) in {0, 2, 3, 4}
static const uint8_t W_IN[32] = {
    0, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 3, 3, 3, 4, 4,
    2, 3, 3, 4, 3, 3, 3, 4, 3, 4, 3, 4, 4, 4, 4, 4
};

// Monotone exact 5-bit chi minimum input weight for output o: w1_min(o) in {0, 2, 3}
static const uint8_t W1_OUT[32] = {
    0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 3, 2, 3,
    2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 3, 3, 2, 3, 3, 3
};

// Exact minimal 46 CNF clauses for 5-bit chi DDT[d][o] > 0 (1..5 = d0..d4, 6..10 = o0..o4)
static const std::vector<std::vector<int>> CL_DDT = {
    {1, 3, -6, 7},
    {2, 3, 4, -7},
    {-1, 3, 6, 7},
    {-3, 5, 8, 9},
    {1, -4, 9, 10},
    {1, 4, 5, -9},
    {2, -5, 6, 10},
    {3, 5, -8, 9},
    {-2, 4, 7, 8},
    {2, 5, 6, -10},
    {-2, -3, 4, -5, -7, -8},
    {-1, 2, -3, -5, -6, -10},
    {-1, -3, -4, 5, -8, -9},
    {1, 2, -5, 10},
    {1, -2, -4, -5, -9, -10},
    {-1, -2, 3, -4, -6, -7},
    {1, 2, 5, -10},
    {2, 4, -7, 8},
    {-2, 3, 4, 7},
    {1, -2, 3, -4, 6, -7},
    {-1, 2, -3, 5, -6, 10},
    {-1, 3, -4, 5, 8, -9},
    {1, 4, -9, 10},
    {1, -2, 4, -5, 9, -10},
    {2, -3, 4, -5, 7, -8},
    {1, 2, 3, -6},
    {3, 4, 5, -8},
    {-1, 2, 3, 6},
    {-3, 4, 5, 8},
    {1, -4, 5, 9},
    {-2, 6, 7, 8, 9, 10},
    {-1, -2, -4, -5, -6, -7, -8, 9, -10},
    {-1, -4, 6, 7, -8, -9, 10},
    {-1, -2, -3, -5, -6, 7, 8, -9, 10},
    {-3, -5, 6, -7, -8, 9, 10},
    {-2, -4, -5, -6, -7, 8, -9, -10},
    {-1, -2, -4, -6, -7, -8, -9, 10},
    {-2, -3, -5, 6, -7, -8, -9, -10},
    {-2, -3, -4, -5, -6, 7, -8, 9, 10},
    {-2, -3, -4, -5, -6, 7, -8, -9, -10},
    {-1, -2, -3, -4, 6, -7, 8, 9, -10},
    {-2, -4, -6, -7, 8, 9, 10},
    {-1, -3, -4, -5, 6, -7, 8, -9, 10},
    {-2, -5, 6, 7, 8, -9, -10},
    {-1, -3, -6, 7, 8, 9, -10},
    {-1, -2, -4, -5, 6, 7, -8, 9, -10},
};

static inline int bit_idx(int x, int y, int z) {
    return 64 * (x + 5 * y) + z;
}

static inline uint64_t rotl64(uint64_t v, int r) {
    r &= 63;
    return r == 0 ? v : ((v << r) | (v >> (64 - r)));
}

static void apply_L_u64(const uint64_t a[25], uint64_t b[25]) {
    uint64_t C[5], D[5];
    for (int x = 0; x < 5; x++)
        C[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (int x = 0; x < 5; x++)
        D[x] = C[(x + 4) % 5] ^ rotl64(C[(x + 1) % 5], 1);
    for (int y = 0; y < 5; y++) {
        for (int x = 0; x < 5; x++) {
            int idx = x + 5 * y;
            int dst = y + 5 * ((2 * x + 3 * y) % 5);
            b[dst] = rotl64(a[idx] ^ D[x], RHO[idx]);
        }
    }
}

static int chi5(int v) {
    int out = 0;
    for (int i = 0; i < 5; i++) {
        int b0 = (v >> i) & 1;
        int b1 = (v >> ((i + 1) % 5)) & 1;
        int b2 = (v >> ((i + 2) % 5)) & 1;
        out |= (b0 ^ ((1 ^ b1) & b2)) << i;
    }
    return out;
}

static int DDT[32][32];
static void init_ddt() {
    memset(DDT, 0, sizeof(DDT));
    for (int d = 0; d < 32; d++)
        for (int x = 0; x < 32; x++)
            DDT[d][chi5(x) ^ chi5(x ^ d)]++;
}

// Minimal subset of 1-bits inside a 5-bit mask m that already achieves table[sub] >= target.
// Precomputed for fast, ultra-short conflict/reason clauses!
static uint8_t MIN_SUB_WIN[32];
static uint8_t MIN_SUB_W1[32];

static void init_min_subs() {
    for (int m = 0; m < 32; m++) {
        int target = W_IN[m];
        int best = m;
        int best_pc = __builtin_popcount(m);
        for (int s = 0; s <= m; s++) {
            if ((s & m) == s && W_IN[s] >= target) {
                int pc = __builtin_popcount(s);
                if (pc < best_pc) { best_pc = pc; best = s; }
            }
        }
        MIN_SUB_WIN[m] = (uint8_t)best;

        int t1 = W1_OUT[m];
        best = m;
        best_pc = __builtin_popcount(m);
        for (int s = 0; s <= m; s++) {
            if ((s & m) == s && W1_OUT[s] >= t1) {
                int pc = __builtin_popcount(s);
                if (pc < best_pc) { best_pc = pc; best = s; }
            }
        }
        MIN_SUB_W1[m] = (uint8_t)best;
    }
}

// Exact last-2-round hull computation (sum over compatible alpha_{R-1})
struct HullResult {
    bool valid = false;
    double neg_log2_p = 0.0;
    uint64_t branches = 0;
    uint64_t nonzero = 0;
};

static HullResult compute_last2_hull(const uint64_t beta_penult[25], uint64_t max_branches = 4000000ULL) {
    HullResult res;
    struct RowOpt {
        int n;
        uint64_t y0[16][5];
    };
    std::vector<RowOpt> rows;
    uint64_t total_br = 1;
    int base_w = 0;

    // Precompute L(single bit) restricted to y=0 (lanes 0..4)
    for (int y = 0; y < 5; y++) {
        for (int z = 0; z < 64; z++) {
            int d = 0;
            for (int x = 0; x < 5; x++)
                if ((beta_penult[x + 5 * y] >> z) & 1ULL) d |= (1 << x);
            if (!d) continue;
            base_w += W_IN[d];
            RowOpt ro;
            ro.n = 0;
            uint64_t bit_y0[5][5];
            for (int x = 0; x < 5; x++) {
                uint64_t st[25] = {0}, out[25] = {0};
                st[x + 5 * y] = 1ULL << z;
                apply_L_u64(st, out);
                for (int k = 0; k < 5; k++) bit_y0[x][k] = out[k];
            }
            for (int o = 0; o < 32; o++) {
                if (DDT[d][o] > 0) {
                    for (int k = 0; k < 5; k++) ro.y0[ro.n][k] = 0;
                    for (int x = 0; x < 5; x++)
                        if ((o >> x) & 1)
                            for (int k = 0; k < 5; k++) ro.y0[ro.n][k] ^= bit_y0[x][k];
                    ro.n++;
                }
            }
            if (total_br > max_branches / (uint64_t)ro.n) {
                res.branches = max_branches + 1;
                return res;
            }
            total_br *= (uint64_t)ro.n;
            rows.push_back(ro);
        }
    }
    res.branches = total_br;
    int nr = (int)rows.size();
    double prob_sum = 0.0;
    uint64_t nz = 0;
    double inv_pen = ldexp(1.0, -base_w);

    auto dfs = [&](auto &&self, int i, uint64_t l0, uint64_t l1, uint64_t l2, uint64_t l3, uint64_t l4) -> void {
        if (i == nr) {
            if ((l0 & ~l2) | (l2 & ~l4) | (l1 & ~l3) | (l3 & ~l4)) return;
            int w5 = 2 * __builtin_popcountll(l4) + __builtin_popcountll(l2) + __builtin_popcountll(l3);
            prob_sum += inv_pen * ldexp(1.0, -w5);
            nz++;
            return;
        }
        const RowOpt &ro = rows[i];
        for (int j = 0; j < ro.n; j++) {
            self(self, i + 1, l0 ^ ro.y0[j][0], l1 ^ ro.y0[j][1], l2 ^ ro.y0[j][2], l3 ^ ro.y0[j][3], l4 ^ ro.y0[j][4]);
        }
    };
    dfs(dfs, 0, 0, 0, 0, 0, 0);
    res.nonzero = nz;
    if (prob_sum > 0.0) {
        res.valid = true;
        res.neg_log2_p = -log2(prob_sum);
    }
    return res;
}

class TimeTerminator : public CaDiCaL::Terminator {
public:
    std::chrono::steady_clock::time_point deadline;
    bool has_limit = false;
    bool timed_out = false;
    TimeTerminator(double seconds) {
        if (seconds > 0) {
            has_limit = true;
            deadline = std::chrono::steady_clock::now() +
                       std::chrono::milliseconds((int64_t)(seconds * 1000.0));
        }
    }
    bool terminate() override {
        if (!has_limit) return false;
        if (std::chrono::steady_clock::now() >= deadline) {
            timed_out = true;
            return true;
        }
        return false;
    }
};

// Reference to where an observed variable participates in weight constraints
struct VarUse {
    uint8_t kind; // 0: chi_in(r, row, bit), 1: chi_out(r, row, bit), 2: w1_row(row, bit),
                  // 3: last_y0(z, bit), 4: odd_col(r, col), 5: hw(r, idx)
    uint8_t r;
    uint16_t idx;
    uint8_t bit;
};

class KeccakProp : public CaDiCaL::ExternalPropagator {
public:
    int R; // number of rounds in trail (3 for r5, 4 for r6)
    int nvars;

    // State variable IDs
    std::vector<std::vector<int>> alpha; // [R][1600]
    std::vector<std::vector<int>> beta;  // [R-1][1600]
    std::vector<int> beta_last_y0;       // [320]
    std::vector<std::vector<int>> col_C; // [R][320] (empty if odd_cap[r] == 0)

    // Bounds (-1 means unbounded)
    int w1_max = -1;
    int a0_act_max = -1;
    int wtot_max = -1;
    std::vector<int> rcap;   // [R] per-round weight cap
    std::vector<int> ocap;   // [R] per-round odd-col cap
    std::vector<int> hwcap;  // [R] per-round hw(alpha[r]) cap

    // Assignment state: 0 = unassigned, +1 = true, -1 = false
    std::vector<int8_t> val;
    std::vector<int> trail;
    std::vector<size_t> lim;

    // Var -> uses
    std::vector<std::vector<VarUse>> uses;

    // Incremental row masks (positive 1-bit masks only, since all weights are monotone!)
    // chi rounds r = 0..R-2, row = 0..319
    std::vector<std::vector<uint8_t>> chi_dpos; // [R-1][320]
    std::vector<std::vector<uint8_t>> chi_opos; // [R-1][320]
    std::vector<std::vector<uint8_t>> chi_rw;   // [R-1][320] = max(W_IN[dpos], W1_OUT[opos])

    // w1_min on alpha[0], row = 0..319
    uint8_t w1_opos[320];
    uint8_t w1_rw[320];
    int cur_w1 = 0;
    int cur_a0_act = 0;

    // last round y=0, z = 0..63
    uint8_t last_dpos[64];
    uint8_t last_rw[64]; // 2*b4 + b2 + b3

    // Per-round weight sums & total
    std::vector<int> cur_w;   // [R]
    int cur_wtot = 0;
    std::vector<int> cur_odd; // [R]
    std::vector<int> cur_hw;  // [R]

    // Active-row lists / stats
    uint64_t confl_clauses = 0;
    uint64_t prop_lits = 0;

    // External clause staging
    std::vector<int> ext_clause;
    size_t ext_pos = 0;

    // Reason storage per propagated variable (indexed by var id)
    std::vector<std::vector<int>> reasons;
    std::vector<int> reason_cur;
    size_t reason_pos = 0;

    // Optional propagation queue
    std::vector<int> prop_queue;
    size_t prop_head = 0;

    KeccakProp(int R_, int nvars_) : R(R_), nvars(nvars_) {
        is_lazy = false;
        are_reasons_forgettable = true;
        val.assign(nvars + 1, 0);
        uses.resize(nvars + 1);
        reasons.resize(nvars + 1);
        rcap.assign(R, -1);
        ocap.assign(R, -1);
        hwcap.assign(R, -1);
        chi_dpos.assign(R - 1, std::vector<uint8_t>(320, 0));
        chi_opos.assign(R - 1, std::vector<uint8_t>(320, 0));
        chi_rw.assign(R - 1, std::vector<uint8_t>(320, 0));
        memset(w1_opos, 0, sizeof(w1_opos));
        memset(w1_rw, 0, sizeof(w1_rw));
        memset(last_dpos, 0, sizeof(last_dpos));
        memset(last_rw, 0, sizeof(last_rw));
        cur_w.assign(R, 0);
        cur_odd.assign(R, 0);
        cur_hw.assign(R, 0);
    }

    void register_uses(CaDiCaL::Solver *solver) {
        std::vector<uint8_t> obs(nvars + 1, 0);
        auto mark = [&](int v, VarUse u) {
            if (v <= 0) return;
            uses[v].push_back(u);
            if (!obs[v]) {
                obs[v] = 1;
                solver->add_observed_var(v);
            }
        };
        // chi rounds 0..R-2
        for (int r = 0; r < R - 1; r++) {
            for (int y = 0; y < 5; y++) {
                for (int z = 0; z < 64; z++) {
                    int row = 64 * y + z;
                    for (int x = 0; x < 5; x++) {
                        mark(beta[r][bit_idx(x, y, z)], {0, (uint8_t)r, (uint16_t)row, (uint8_t)x});
                        mark(alpha[r + 1][bit_idx(x, y, z)], {1, (uint8_t)r, (uint16_t)row, (uint8_t)x});
                    }
                }
            }
        }
        // w1_min & a0_act on alpha[0]
        if (w1_max >= 0 || a0_act_max >= 0) {
            for (int y = 0; y < 5; y++) {
                for (int z = 0; z < 64; z++) {
                    int row = 64 * y + z;
                    for (int x = 0; x < 5; x++) {
                        mark(alpha[0][bit_idx(x, y, z)], {2, 0, (uint16_t)row, (uint8_t)x});
                    }
                }
            }
        }
        // last round y=0 (bits 2, 3, 4 determine exact weight 2*b4 + b2 + b3)
        for (int z = 0; z < 64; z++) {
            for (int x = 2; x <= 4; x++) {
                mark(beta_last_y0[64 * x + z], {3, (uint8_t)(R - 1), (uint16_t)z, (uint8_t)x});
            }
        }
        // odd cols
        for (int r = 0; r < R; r++) {
            if (ocap[r] > 0 && !col_C[r].empty()) {
                for (int c = 0; c < 320; c++) {
                    mark(col_C[r][c], {4, (uint8_t)r, (uint16_t)c, 0});
                }
            }
        }
        // hw caps
        for (int r = 0; r < R; r++) {
            if (hwcap[r] >= 0) {
                for (int i = 0; i < 1600; i++) {
                    mark(alpha[r][i], {5, (uint8_t)r, (uint16_t)i, 0});
                }
            }
        }
    }

    inline void update_lit(int lit, bool assign) {
        int v = std::abs(lit);
        int8_t sgn = (lit > 0) ? 1 : -1;
        if (assign) {
            val[v] = sgn;
            if (sgn < 0) return; // false literals don't raise monotone positive masks
            for (const auto &u : uses[v]) {
                if (u.kind == 0) {
                    chi_dpos[u.r][u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_wtot += diff; }
                } else if (u.kind == 1) {
                    chi_opos[u.r][u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_wtot += diff; }
                } else if (u.kind == 2) {
                    bool was0 = (w1_opos[u.idx] == 0);
                    w1_opos[u.idx] |= (uint8_t)(1u << u.bit);
                    if (was0) cur_a0_act++;
                    uint8_t nw = W1_OUT[w1_opos[u.idx]];
                    int diff = (int)nw - (int)w1_rw[u.idx];
                    if (diff) { w1_rw[u.idx] = nw; cur_w1 += diff; }
                } else if (u.kind == 3) {
                    last_dpos[u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t m = last_dpos[u.idx];
                    uint8_t nw = (uint8_t)(2 * ((m >> 4) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1));
                    int diff = (int)nw - (int)last_rw[u.idx];
                    if (diff) { last_rw[u.idx] = nw; cur_w[R - 1] += diff; cur_wtot += diff; }
                } else if (u.kind == 4) {
                    cur_odd[u.r]++;
                } else if (u.kind == 5) {
                    cur_hw[u.r]++;
                }
            }
        } else {
            int8_t old = val[v];
            val[v] = 0;
            if (old < 0) return;
            for (const auto &u : uses[v]) {
                if (u.kind == 0) {
                    chi_dpos[u.r][u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_wtot += diff; }
                } else if (u.kind == 1) {
                    chi_opos[u.r][u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_wtot += diff; }
                } else if (u.kind == 2) {
                    w1_opos[u.idx] &= (uint8_t)~(1u << u.bit);
                    if (w1_opos[u.idx] == 0) cur_a0_act--;
                    uint8_t nw = W1_OUT[w1_opos[u.idx]];
                    int diff = (int)nw - (int)w1_rw[u.idx];
                    if (diff) { w1_rw[u.idx] = nw; cur_w1 += diff; }
                } else if (u.kind == 3) {
                    last_dpos[u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t m = last_dpos[u.idx];
                    uint8_t nw = (uint8_t)(2 * ((m >> 4) & 1) + ((m >> 2) & 1) + ((m >> 3) & 1));
                    int diff = (int)nw - (int)last_rw[u.idx];
                    if (diff) { last_rw[u.idx] = nw; cur_w[R - 1] += diff; cur_wtot += diff; }
                } else if (u.kind == 4) {
                    cur_odd[u.r]--;
                } else if (u.kind == 5) {
                    cur_hw[u.r]--;
                }
            }
        }
    }

    void notify_assignment(const std::vector<int> &lits) override {
        for (int lit : lits) {
            trail.push_back(lit);
            update_lit(lit, true);
        }
    }

    void notify_new_decision_level() override {
        lim.push_back(trail.size());
    }

    void notify_backtrack(size_t new_level) override {
        size_t target = lim[new_level];
        lim.resize(new_level);
        while (trail.size() > target) {
            int lit = trail.back();
            trail.pop_back();
            update_lit(lit, false);
        }
        prop_queue.clear();
        prop_head = 0;
        ext_clause.clear();
        ext_pos = 0;
    }

    // Helper: append minimal positive literals justifying row (r, row) weight chi_rw[r][row]
    void add_chi_row_reason(int r, int row, std::vector<int> &cl) const {
        uint8_t dm = chi_dpos[r][row];
        uint8_t om = chi_opos[r][row];
        uint8_t wd = W_IN[dm];
        uint8_t wo = W1_OUT[om];
        int y = row >> 6, z = row & 63;
        if (wd >= wo) {
            uint8_t sub = MIN_SUB_WIN[dm];
            for (int x = 0; x < 5; x++)
                if ((sub >> x) & 1) cl.push_back(-beta[r][bit_idx(x, y, z)]);
        } else {
            uint8_t sub = MIN_SUB_W1[om];
            for (int x = 0; x < 5; x++)
                if ((sub >> x) & 1) cl.push_back(-alpha[r + 1][bit_idx(x, y, z)]);
        }
    }

    void add_w1_row_reason(int row, std::vector<int> &cl) const {
        uint8_t sub = MIN_SUB_W1[w1_opos[row]];
        int y = row >> 6, z = row & 63;
        for (int x = 0; x < 5; x++)
            if ((sub >> x) & 1) cl.push_back(-alpha[0][bit_idx(x, y, z)]);
    }

    void add_last_row_reason(int z, std::vector<int> &cl) const {
        uint8_t m = last_dpos[z];
        for (int x = 2; x <= 4; x++)
            if ((m >> x) & 1) cl.push_back(-beta_last_y0[64 * x + z]);
    }

    // Check if any budget is violated; if so, construct minimal conflict clause in ext_clause.
    bool build_overflow_clause() {
        ext_clause.clear();
        ext_pos = 0;

        // 1. Odd col caps (cheapest/shortest conflicts first!)
        for (int r = 0; r < R; r++) {
            if (ocap[r] > 0 && cur_odd[r] > ocap[r]) {
                int need = ocap[r] + 1;
                for (int c = 0; c < 320 && need > 0; c++) {
                    int v = col_C[r][c];
                    if (val[v] > 0) { ext_clause.push_back(-v); need--; }
                }
                return true;
            }
        }
        // 2. HW caps
        for (int r = 0; r < R; r++) {
            if (hwcap[r] >= 0 && cur_hw[r] > hwcap[r]) {
                int need = hwcap[r] + 1;
                for (int i = 0; i < 1600 && need > 0; i++) {
                    int v = alpha[r][i];
                    if (val[v] > 0) { ext_clause.push_back(-v); need--; }
                }
                return true;
            }
        }
        // 3. Per-round weight caps
        for (int r = 0; r < R; r++) {
            if (rcap[r] >= 0 && cur_w[r] > rcap[r]) {
                int acc = 0;
                if (r < R - 1) {
                    for (int row = 0; row < 320 && acc <= rcap[r]; row++) {
                        if (chi_rw[r][row] > 0) {
                            add_chi_row_reason(r, row, ext_clause);
                            acc += chi_rw[r][row];
                        }
                    }
                } else {
                    for (int z = 0; z < 64 && acc <= rcap[r]; z++) {
                        if (last_rw[z] > 0) {
                            add_last_row_reason(z, ext_clause);
                            acc += last_rw[z];
                        }
                    }
                }
                return true;
            }
        }
        // 4. a0_act_max
        if (a0_act_max >= 0 && cur_a0_act > a0_act_max) {
            int need = a0_act_max + 1;
            for (int row = 0; row < 320 && need > 0; row++) {
                if (w1_opos[row]) {
                    int y = row >> 6, z = row & 63;
                    int x = __builtin_ctz(w1_opos[row]);
                    ext_clause.push_back(-alpha[0][bit_idx(x, y, z)]);
                    need--;
                }
            }
            return true;
        }
        // 5. w1_max
        if (w1_max >= 0 && cur_w1 > w1_max) {
            int acc = 0;
            for (int row = 0; row < 320 && acc <= w1_max; row++) {
                if (w1_rw[row] > 0) {
                    add_w1_row_reason(row, ext_clause);
                    acc += w1_rw[row];
                }
            }
            return true;
        }
        // 6. Total weight cap
        if (wtot_max >= 0 && cur_wtot > wtot_max) {
            int acc = 0;
            for (int r = 0; r < R - 1 && acc <= wtot_max; r++) {
                for (int row = 0; row < 320 && acc <= wtot_max; row++) {
                    if (chi_rw[r][row] > 0) {
                        add_chi_row_reason(r, row, ext_clause);
                        acc += chi_rw[r][row];
                    }
                }
            }
            for (int z = 0; z < 64 && acc <= wtot_max; z++) {
                if (last_rw[z] > 0) {
                    add_last_row_reason(z, ext_clause);
                    acc += last_rw[z];
                }
            }
            return true;
        }
        return false;
    }

    bool cb_has_external_clause(bool &is_forgettable) override {
        if (ext_pos < ext_clause.size()) {
            is_forgettable = true;
            return true;
        }
        if (build_overflow_clause()) {
            confl_clauses++;
            is_forgettable = true;
            return true;
        }
        return false;
    }

    int cb_add_external_clause_lit() override {
        if (ext_pos < ext_clause.size()) {
            return ext_clause[ext_pos++];
        }
        ext_clause.clear();
        ext_pos = 0;
        return 0;
    }

    // Tight boundary unit propagation: whenever slack <= 1 on any cap, force all
    // unassigned bits that would push weight > cap to FALSE!
    void scan_boundary_propagations() {
        // Check if already overflowing; if so let cb_has_external_clause emit the conflict!
        if (wtot_max >= 0 && cur_wtot > wtot_max) return;
        if (w1_max >= 0 && cur_w1 > w1_max) return;
        if (a0_act_max >= 0 && cur_a0_act > a0_act_max) return;
        for (int r = 0; r < R; r++) {
            if (rcap[r] >= 0 && cur_w[r] > rcap[r]) return;
            if (ocap[r] > 0 && cur_odd[r] > ocap[r]) return;
            if (hwcap[r] >= 0 && cur_hw[r] > hwcap[r]) return;
        }

        // Helper to push -v with a shared base reason
        auto enqueue_false = [&](int v, const std::vector<int> &base) {
            if (val[v] != 0) return;
            // Avoid duplicates already queued
            if (!reasons[v].empty() && reasons[v][0] == -v) return;
            reasons[v].clear();
            reasons[v].reserve(base.size() + 1);
            reasons[v].push_back(-v);
            for (int l : base) reasons[v].push_back(l);
            prop_queue.push_back(-v);
        };

        // 1. Odd col caps at slack == 0
        for (int r = 0; r < R; r++) {
            if (ocap[r] > 0 && cur_odd[r] == ocap[r]) {
                std::vector<int> base;
                for (int c = 0; c < 320; c++)
                    if (val[col_C[r][c]] > 0) base.push_back(-col_C[r][c]);
                for (int c = 0; c < 320; c++)
                    if (val[col_C[r][c]] == 0) enqueue_false(col_C[r][c], base);
                if (!prop_queue.empty()) return;
            }
        }
        // 2. HW caps at slack == 0
        for (int r = 0; r < R; r++) {
            if (hwcap[r] >= 0 && cur_hw[r] == hwcap[r]) {
                std::vector<int> base;
                for (int i = 0; i < 1600; i++)
                    if (val[alpha[r][i]] > 0) base.push_back(-alpha[r][i]);
                for (int i = 0; i < 1600; i++)
                    if (val[alpha[r][i]] == 0) enqueue_false(alpha[r][i], base);
                if (!prop_queue.empty()) return;
            }
        }
        // 3. Per-round weight caps at slack <= 1
        for (int r = 0; r < R - 1; r++) {
            if (rcap[r] >= 0 && cur_w[r] >= rcap[r] - 1) {
                int slack = rcap[r] - cur_w[r];
                std::vector<int> base;
                for (int row = 0; row < 320; row++)
                    if (chi_rw[r][row] > 0) add_chi_row_reason(r, row, base);
                for (int row = 0; row < 320; row++) {
                    int y = row >> 6, z = row & 63;
                    uint8_t cur_rw = chi_rw[r][row];
                    if (cur_rw == 0) {
                        // Any 1-bit adds +2 > slack (since slack <= 1)
                        for (int x = 0; x < 5; x++) {
                            enqueue_false(beta[r][bit_idx(x, y, z)], base);
                            enqueue_false(alpha[r + 1][bit_idx(x, y, z)], base);
                        }
                    } else if (slack == 0) {
                        uint8_t dm = chi_dpos[r][row];
                        uint8_t om = chi_opos[r][row];
                        for (int x = 0; x < 5; x++) {
                            int vb = beta[r][bit_idx(x, y, z)];
                            if (val[vb] == 0 && W_IN[dm | (1u << x)] > cur_rw)
                                enqueue_false(vb, base);
                            int va = alpha[r + 1][bit_idx(x, y, z)];
                            if (val[va] == 0 && W1_OUT[om | (1u << x)] > cur_rw)
                                enqueue_false(va, base);
                        }
                    }
                }
                if (!prop_queue.empty()) return;
            }
        }
        // 4. Last round weight cap at slack <= 1
        if (rcap[R - 1] >= 0 && cur_w[R - 1] >= rcap[R - 1] - 1) {
            int slack = rcap[R - 1] - cur_w[R - 1];
            std::vector<int> base;
            for (int z = 0; z < 64; z++)
                if (last_rw[z] > 0) add_last_row_reason(z, base);
            for (int z = 0; z < 64; z++) {
                int v4 = beta_last_y0[64 * 4 + z];
                if (val[v4] == 0 && slack <= 1) enqueue_false(v4, base);
                if (slack == 0) {
                    int v2 = beta_last_y0[64 * 2 + z];
                    int v3 = beta_last_y0[64 * 3 + z];
                    if (val[v2] == 0) enqueue_false(v2, base);
                    if (val[v3] == 0) enqueue_false(v3, base);
                }
            }
            if (!prop_queue.empty()) return;
        }
        // 5. Total weight cap at slack <= 1
        if (wtot_max >= 0 && cur_wtot >= wtot_max - 1) {
            int slack = wtot_max - cur_wtot;
            std::vector<int> base;
            for (int r = 0; r < R - 1; r++)
                for (int row = 0; row < 320; row++)
                    if (chi_rw[r][row] > 0) add_chi_row_reason(r, row, base);
            for (int z = 0; z < 64; z++)
                if (last_rw[z] > 0) add_last_row_reason(z, base);
            for (int r = 0; r < R - 1; r++) {
                for (int row = 0; row < 320; row++) {
                    int y = row >> 6, z = row & 63;
                    uint8_t cur_rw = chi_rw[r][row];
                    if (cur_rw == 0) {
                        for (int x = 0; x < 5; x++) {
                            enqueue_false(beta[r][bit_idx(x, y, z)], base);
                            enqueue_false(alpha[r + 1][bit_idx(x, y, z)], base);
                        }
                    } else if (slack == 0) {
                        uint8_t dm = chi_dpos[r][row];
                        uint8_t om = chi_opos[r][row];
                        for (int x = 0; x < 5; x++) {
                            int vb = beta[r][bit_idx(x, y, z)];
                            if (val[vb] == 0 && W_IN[dm | (1u << x)] > cur_rw) enqueue_false(vb, base);
                            int va = alpha[r + 1][bit_idx(x, y, z)];
                            if (val[va] == 0 && W1_OUT[om | (1u << x)] > cur_rw) enqueue_false(va, base);
                        }
                    }
                }
            }
            for (int z = 0; z < 64; z++) {
                int v4 = beta_last_y0[64 * 4 + z];
                if (val[v4] == 0 && slack <= 1) enqueue_false(v4, base);
                if (slack == 0) {
                    if (val[beta_last_y0[64 * 2 + z]] == 0) enqueue_false(beta_last_y0[64 * 2 + z], base);
                    if (val[beta_last_y0[64 * 3 + z]] == 0) enqueue_false(beta_last_y0[64 * 3 + z], base);
                }
            }
            if (!prop_queue.empty()) return;
        }
        // 6. a0_act_max at slack == 0
        if (a0_act_max >= 0 && cur_a0_act == a0_act_max) {
            std::vector<int> base;
            for (int row = 0; row < 320; row++) {
                if (w1_opos[row]) {
                    int y = row >> 6, z = row & 63;
                    int x = __builtin_ctz(w1_opos[row]);
                    base.push_back(-alpha[0][bit_idx(x, y, z)]);
                }
            }
            for (int row = 0; row < 320; row++) {
                if (w1_opos[row] == 0) {
                    int y = row >> 6, z = row & 63;
                    for (int x = 0; x < 5; x++) enqueue_false(alpha[0][bit_idx(x, y, z)], base);
                }
            }
            if (!prop_queue.empty()) return;
        }
        // 7. w1_max at slack <= 1
        if (w1_max >= 0 && cur_w1 >= w1_max - 1) {
            int slack = w1_max - cur_w1;
            std::vector<int> base;
            for (int row = 0; row < 320; row++)
                if (w1_rw[row] > 0) add_w1_row_reason(row, base);
            for (int row = 0; row < 320; row++) {
                int y = row >> 6, z = row & 63;
                uint8_t cur_rw = w1_rw[row];
                if (cur_rw == 0) {
                    for (int x = 0; x < 5; x++) enqueue_false(alpha[0][bit_idx(x, y, z)], base);
                } else if (slack == 0) {
                    uint8_t om = w1_opos[row];
                    for (int x = 0; x < 5; x++) {
                        int va = alpha[0][bit_idx(x, y, z)];
                        if (val[va] == 0 && W1_OUT[om | (1u << x)] > cur_rw) enqueue_false(va, base);
                    }
                }
            }
        }
    }

    int cb_propagate() override {
        // First drain any queued propagations that are still unassigned
        while (prop_head < prop_queue.size()) {
            int lit = prop_queue[prop_head++];
            int v = std::abs(lit);
            if (val[v] == 0) {
                prop_lits++;
                return lit;
            }
        }
        prop_queue.clear();
        prop_head = 0;
        // Clear old reason slots only lazily when overwriting
        scan_boundary_propagations();
        while (prop_head < prop_queue.size()) {
            int lit = prop_queue[prop_head++];
            int v = std::abs(lit);
            if (val[v] == 0) {
                prop_lits++;
                return lit;
            }
        }
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated_lit) override {
        if (reason_pos == 0 && reason_cur.empty()) {
            int v = std::abs(propagated_lit);
            reason_cur = reasons[v];
            // Ensure propagated_lit is present and no duplicates
            if (reason_cur.empty() || reason_cur[0] != propagated_lit) {
                fprintf(stderr, "FATAL: missing reason for %d\n", propagated_lit);
                std::abort();
            }
        }
        if (reason_pos < reason_cur.size()) {
            return reason_cur[reason_pos++];
        }
        reason_cur.clear();
        reason_pos = 0;
        return 0;
    }

    bool cb_check_found_model(const std::vector<int> &model) override {
        // Double-check every single bound directly on the complete model!
        // Note: all constrained variables are observed, so our incremental state should already
        // agree 100%, but checking here guarantees soundness.
        auto mval = [&](int v) -> int {
            return (v > 0 && v <= (int)model.size() && model[v - 1] > 0) ? 1 : 0;
        };
        int wtot = 0;
        for (int r = 0; r < R - 1; r++) {
            int wr = 0;
            for (int y = 0; y < 5; y++) {
                for (int z = 0; z < 64; z++) {
                    int d = 0;
                    for (int x = 0; x < 5; x++)
                        if (mval(beta[r][bit_idx(x, y, z)])) d |= (1 << x);
                    wr += W_IN[d];
                }
            }
            if (rcap[r] >= 0 && wr > rcap[r]) { build_overflow_clause(); return false; }
            wtot += wr;
        }
        int wlast = 0;
        for (int z = 0; z < 64; z++) {
            wlast += 2 * mval(beta_last_y0[64 * 4 + z]) + mval(beta_last_y0[64 * 2 + z]) + mval(beta_last_y0[64 * 3 + z]);
        }
        if (rcap[R - 1] >= 0 && wlast > rcap[R - 1]) { build_overflow_clause(); return false; }
        wtot += wlast;
        if (wtot_max >= 0 && wtot > wtot_max) { build_overflow_clause(); return false; }

        if (w1_max >= 0 || a0_act_max >= 0) {
            int w1 = 0, act = 0;
            for (int y = 0; y < 5; y++) {
                for (int z = 0; z < 64; z++) {
                    int o = 0;
                    for (int x = 0; x < 5; x++)
                        if (mval(alpha[0][bit_idx(x, y, z)])) o |= (1 << x);
                    if (o) { act++; w1 += W1_OUT[o]; }
                }
            }
            if (w1_max >= 0 && w1 > w1_max) { build_overflow_clause(); return false; }
            if (a0_act_max >= 0 && act > a0_act_max) { build_overflow_clause(); return false; }
        }
        return true;
    }
};

// CNF XOR helpers
static void add_xor2(CaDiCaL::Solver &S, int a, int b, int out) {
    S.clause(-a, -b, -out);
    S.clause(-a,  b,  out);
    S.clause( a, -b,  out);
    S.clause( a,  b, -out);
}

static void add_xor3(CaDiCaL::Solver &S, int a, int b, int c, int out) {
    S.clause( a,  b,  c, -out);
    S.clause( a,  b, -c,  out);
    S.clause( a, -b,  c,  out);
    S.clause( a, -b, -c, -out);
    S.clause(-a,  b,  c,  out);
    S.clause(-a,  b, -c, -out);
    S.clause(-a, -b,  c, -out);
    S.clause(-a, -b, -c,  out);
}

static void add_xor5_zero(CaDiCaL::Solver &S, int a0, int a1, int a2, int a3, int a4) {
    // 16 clauses directly on 5 vars: forbid odd popcount! Zero auxiliary vars!
    int v[5] = {a0, a1, a2, a3, a4};
    for (int m = 0; m < 32; m++) {
        if (__builtin_popcount(m) & 1) {
            std::vector<int> cl(5);
            for (int i = 0; i < 5; i++) cl[i] = ((m >> i) & 1) ? -v[i] : v[i];
            S.clause(cl);
        }
    }
}

static std::vector<int> parse_opt_list(const std::string &s, int R) {
    std::vector<int> out(R, -1);
    if (s.empty()) return out;
    std::stringstream ss(s);
    std::string tok;
    int i = 0;
    while (std::getline(ss, tok, ',') && i < R) {
        if (tok != "" && tok != "-" && tok != "none") out[i] = std::atoi(tok.c_str());
        i++;
    }
    return out;
}

int main(int argc, char **argv) {
    init_ddt();
    init_min_subs();

    int R = 4;
    int w1_max = -1;
    int a0_act_max = -1;
    int wtot_max = -1;
    std::string rcap_s, ocap_s, hwcap_s;
    std::string out_json;
    std::string fix_alpha_round_s;
    int fix_round = -1;
    std::vector<int> fix_bits; // bit indices 0..1599 set to 1 in alpha[fix_round]
    int timeout = 60;
    int seed = 1;
    int sym_round = -1;
    bool phase_false = true;
    bool minimize = false;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "--r-trail") R = std::atoi(next_s().c_str());
        else if (a == "--w1-max") w1_max = std::atoi(next_s().c_str());
        else if (a == "--a0-act-max") a0_act_max = std::atoi(next_s().c_str());
        else if (a == "--w-tot-max") wtot_max = std::atoi(next_s().c_str());
        else if (a == "--round-caps") rcap_s = next_s();
        else if (a == "--odd-caps") ocap_s = next_s();
        else if (a == "--hw-caps") hwcap_s = next_s();
        else if (a == "--timeout") timeout = std::atoi(next_s().c_str());
        else if (a == "--seed") seed = std::atoi(next_s().c_str());
        else if (a == "--sym-round") sym_round = std::atoi(next_s().c_str());
        else if (a == "--no-phase-false") phase_false = false;
        else if (a == "--minimize") minimize = true;
        else if (a == "--out") out_json = next_s();
        else if (a == "--fix-round") fix_round = std::atoi(next_s().c_str());
        else if (a == "--fix-bits") {
            std::stringstream ss(next_s());
            std::string tok;
            while (std::getline(ss, tok, ','))
                if (!tok.empty()) fix_bits.push_back(std::atoi(tok.c_str()));
        }
    }

    auto rcaps = parse_opt_list(rcap_s, R);
    auto ocaps = parse_opt_list(ocap_s, R);
    auto hwcaps = parse_opt_list(hwcap_s, R);

    auto t0 = std::chrono::steady_clock::now();
    CaDiCaL::Solver solver;
    solver.set("seed", seed);
    solver.set("quiet", 1);

    int next_var = 1;
    auto alloc = [&](int n) -> std::vector<int> {
        std::vector<int> v(n);
        for (int i = 0; i < n; i++) v[i] = next_var++;
        return v;
    };

    std::vector<std::vector<int>> alpha(R);
    std::vector<std::vector<int>> beta(R - 1);
    std::vector<std::vector<int>> col_C(R);
    std::vector<int> beta_last_y0(320, 0);

    for (int r = 0; r < R; r++) alpha[r] = alloc(1600);

    // Optional pinned round (e.g. exact fixed core!)
    if (fix_round >= 0 && fix_round < R) {
        std::vector<uint8_t> is1(1600, 0);
        for (int b : fix_bits) if (b >= 0 && b < 1600) is1[b] = 1;
        for (int b = 0; b < 1600; b++) {
            solver.clause(is1[b] ? alpha[fix_round][b] : -alpha[fix_round][b]);
        }
    } else {
        int sr = (sym_round >= 0) ? sym_round : std::max(0, R - 2);
        std::vector<int> z0;
        for (int lane = 0; lane < 25; lane++) z0.push_back(alpha[sr][64 * lane + 0]);
        solver.clause(z0);
    }

    // Encode linear layer L for rounds 0..R-2
    for (int r = 0; r < R - 1; r++) {
        if (ocaps[r] == 0) {
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 64; z++)
                    add_xor5_zero(solver,
                        alpha[r][bit_idx(x, 0, z)], alpha[r][bit_idx(x, 1, z)],
                        alpha[r][bit_idx(x, 2, z)], alpha[r][bit_idx(x, 3, z)],
                        alpha[r][bit_idx(x, 4, z)]);
            beta[r].assign(1600, 0);
            for (int y = 0; y < 5; y++)
                for (int x = 0; x < 5; x++) {
                    int lane = x + 5 * y;
                    int nx = y, ny = (2 * x + 3 * y) % 5, rot = RHO[lane];
                    for (int z = 0; z < 64; z++)
                        beta[r][bit_idx(nx, ny, (z + rot) & 63)] = alpha[r][bit_idx(x, y, z)];
                }
        } else {
            col_C[r] = alloc(320);
            auto H = alloc(320);
            auto D = alloc(320);
            for (int x = 0; x < 5; x++) {
                for (int z = 0; z < 64; z++) {
                    int cz = 64 * x + z;
                    add_xor3(solver, alpha[r][bit_idx(x, 0, z)], alpha[r][bit_idx(x, 1, z)], alpha[r][bit_idx(x, 2, z)], H[cz]);
                    add_xor3(solver, H[cz], alpha[r][bit_idx(x, 3, z)], alpha[r][bit_idx(x, 4, z)], col_C[r][cz]);
                }
            }
            for (int x = 0; x < 5; x++) {
                int xm1 = (x + 4) % 5, xp1 = (x + 1) % 5;
                for (int z = 0; z < 64; z++)
                    add_xor2(solver, col_C[r][64 * xm1 + z], col_C[r][64 * xp1 + ((z + 63) & 63)], D[64 * x + z]);
            }
            beta[r] = alloc(1600);
            for (int y = 0; y < 5; y++)
                for (int x = 0; x < 5; x++) {
                    int lane = x + 5 * y;
                    int nx = y, ny = (2 * x + 3 * y) % 5, rot = RHO[lane];
                    for (int z = 0; z < 64; z++)
                        add_xor2(solver, alpha[r][bit_idx(x, y, z)], D[64 * x + z], beta[r][bit_idx(nx, ny, (z + rot) & 63)]);
                }
        }
    }

    // Encode last round L (y=0 only: 5 diagonal lanes (x,x,z))
    {
        int r = R - 1;
        if (ocaps[r] == 0) {
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 64; z++)
                    add_xor5_zero(solver,
                        alpha[r][bit_idx(x, 0, z)], alpha[r][bit_idx(x, 1, z)],
                        alpha[r][bit_idx(x, 2, z)], alpha[r][bit_idx(x, 3, z)],
                        alpha[r][bit_idx(x, 4, z)]);
            for (int x = 0; x < 5; x++) {
                int rot = RHO[x + 5 * x];
                for (int z = 0; z < 64; z++)
                    beta_last_y0[64 * x + ((z + rot) & 63)] = alpha[r][bit_idx(x, x, z)];
            }
        } else {
            col_C[r] = alloc(320);
            auto H = alloc(320);
            auto D = alloc(320);
            for (int x = 0; x < 5; x++) {
                for (int z = 0; z < 64; z++) {
                    int cz = 64 * x + z;
                    add_xor3(solver, alpha[r][bit_idx(x, 0, z)], alpha[r][bit_idx(x, 1, z)], alpha[r][bit_idx(x, 2, z)], H[cz]);
                    add_xor3(solver, H[cz], alpha[r][bit_idx(x, 3, z)], alpha[r][bit_idx(x, 4, z)], col_C[r][cz]);
                }
            }
            for (int x = 0; x < 5; x++) {
                int xm1 = (x + 4) % 5, xp1 = (x + 1) % 5;
                for (int z = 0; z < 64; z++)
                    add_xor2(solver, col_C[r][64 * xm1 + z], col_C[r][64 * xp1 + ((z + 63) & 63)], D[64 * x + z]);
            }
            beta_last_y0 = alloc(320);
            for (int x = 0; x < 5; x++) {
                int rot = RHO[x + 5 * x];
                for (int z = 0; z < 64; z++)
                    add_xor2(solver, alpha[r][bit_idx(x, x, z)], D[64 * x + z], beta_last_y0[64 * x + ((z + rot) & 63)]);
            }
        }
    }

    // Encode exact 5-bit chi DDT clauses for r = 0..R-2
    for (int r = 0; r < R - 1; r++) {
        for (int y = 0; y < 5; y++) {
            for (int z = 0; z < 64; z++) {
                int vm[10];
                for (int x = 0; x < 5; x++) {
                    vm[x] = beta[r][bit_idx(x, y, z)];
                    vm[5 + x] = alpha[r + 1][bit_idx(x, y, z)];
                }
                for (const auto &cl : CL_DDT) {
                    std::vector<int> out(cl.size());
                    for (size_t k = 0; k < cl.size(); k++) {
                        int lit = cl[k];
                        out[k] = (lit > 0) ? vm[lit - 1] : -vm[-lit - 1];
                    }
                    solver.clause(out);
                }
            }
        }
    }

    // Last round y=0 digest-zero validity: b0 => b2 => b4 and b1 => b3 => b4
    for (int z = 0; z < 64; z++) {
        int b0 = beta_last_y0[64 * 0 + z];
        int b1 = beta_last_y0[64 * 1 + z];
        int b2 = beta_last_y0[64 * 2 + z];
        int b3 = beta_last_y0[64 * 3 + z];
        int b4 = beta_last_y0[64 * 4 + z];
        solver.clause(-b0, b2);
        solver.clause(-b2, b4);
        solver.clause(-b1, b3);
        solver.clause(-b3, b4);
    }

    int total_vars = next_var - 1;

    // Attach Keccak IPASIR-UP ExternalPropagator!
    KeccakProp prop(R, total_vars);
    prop.alpha = alpha;
    prop.beta = beta;
    prop.beta_last_y0 = beta_last_y0;
    prop.col_C = col_C;
    prop.w1_max = w1_max;
    prop.a0_act_max = a0_act_max;
    prop.wtot_max = wtot_max;
    prop.rcap = rcaps;
    prop.ocap = ocaps;
    prop.hwcap = hwcaps;

    solver.connect_external_propagator(&prop);
    prop.register_uses(&solver);

    if (phase_false) {
        for (int v = 1; v <= total_vars; v++) solver.phase(-v);
    }

    TimeTerminator term(timeout);
    solver.connect_terminator(&term);

    auto t_enc = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();

    int best_wtot = 1e9;
    bool ever_sat = false;
    std::string best_json;

    while (true) {
        int rc = solver.solve();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc == 10) {
            ever_sat = true;
            // Extract and independently verify!
            std::vector<std::array<uint64_t, 25>> res_a(R), res_b(R);
            std::vector<int> rw(R, 0), ocols(R, 0), hwa(R, 0), hwb(R, 0), actr(R, 0);
            for (int r = 0; r < R; r++) {
                res_a[r].fill(0);
                for (int lane = 0; lane < 25; lane++) {
                    uint64_t w = 0;
                    for (int z = 0; z < 64; z++)
                        if (solver.val(alpha[r][64 * lane + z]) > 0) w |= (1ULL << z);
                    res_a[r][lane] = w;
                    hwa[r] += __builtin_popcountll(w);
                }
                apply_L_u64(res_a[r].data(), res_b[r].data());
                for (int lane = 0; lane < 25; lane++) hwb[r] += __builtin_popcountll(res_b[r][lane]);
                for (int x = 0; x < 5; x++) {
                    uint64_t c = res_a[r][x] ^ res_a[r][x+5] ^ res_a[r][x+10] ^ res_a[r][x+15] ^ res_a[r][x+20];
                    ocols[r] += __builtin_popcountll(c);
                }
                for (int y = 0; y < 5; y++)
                    for (int z = 0; z < 64; z++) {
                        int v = 0;
                        for (int x = 0; x < 5; x++) if ((res_a[r][x + 5*y] >> z) & 1ULL) v |= (1 << x);
                        if (v) actr[r]++;
                    }
            }
            int wtot = 0;
            for (int r = 0; r < R - 1; r++) {
                int w = 0;
                for (int y = 0; y < 5; y++)
                    for (int z = 0; z < 64; z++) {
                        int d = 0, o = 0;
                        for (int x = 0; x < 5; x++) {
                            if ((res_b[r][x + 5*y] >> z) & 1ULL) d |= (1 << x);
                            if ((res_a[r+1][x + 5*y] >> z) & 1ULL) o |= (1 << x);
                        }
                        if (DDT[d][o] == 0) { fprintf(stderr, "FATAL DDT error r=%d\n", r); return 3; }
                        w += W_IN[d];
                    }
                rw[r] = w;
                wtot += w;
            }
            int wlast = 0;
            for (int z = 0; z < 64; z++) {
                int d = 0;
                for (int x = 0; x < 5; x++) if ((res_b[R-1][x] >> z) & 1ULL) d |= (1 << x);
                int cnt = DDT[d][0] + DDT[d][16];
                if (cnt == 0) { fprintf(stderr, "FATAL last round error z=%d d=%d\n", z, d); return 3; }
                wlast += 5 - __builtin_ctz(cnt);
            }
            rw[R - 1] = wlast;
            wtot += wlast;

            int w1 = 0;
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 64; z++) {
                    int o = 0;
                    for (int x = 0; x < 5; x++) if ((res_a[0][x + 5*y] >> z) & 1ULL) o |= (1 << x);
                    w1 += W1_OUT[o];
                }

            HullResult hull = compute_last2_hull(res_b[R - 2].data());
            double hull_tot = hull.valid ? ((wtot - rw[R-2] - rw[R-1]) + hull.neg_log2_p) : -1.0;

            std::ostringstream js;
            js << "{\n"
               << "  \"status\": \"SAT\",\n"
               << "  \"solver\": \"keccak_shaman_cadical_3.1.0\",\n"
               << "  \"r_trail\": " << R << ",\n"
               << "  \"nvars\": " << total_vars << ",\n"
               << "  \"t_enc\": " << t_enc << ",\n"
               << "  \"t_solve\": " << elapsed << ",\n"
               << "  \"ext_conflicts\": " << prop.confl_clauses << ",\n"
               << "  \"ext_props\": " << prop.prop_lits << ",\n"
               << "  \"w1_min\": " << w1 << ",\n"
               << "  \"a0_act_rows\": " << actr[0] << ",\n"
               << "  \"round_weights\": [";
            for (int r = 0; r < R; r++) js << (r ? "," : "") << rw[r];
            js << "],\n  \"total_weight\": " << wtot << ",\n";
            if (hull.valid) {
                js << "  \"last2_hull_weight\": " << hull.neg_log2_p << ",\n"
                   << "  \"hull_total_weight\": " << hull_tot << ",\n";
            } else {
                js << "  \"last2_hull_weight\": null,\n"
                   << "  \"hull_total_weight\": null,\n";
            }
            js << "  \"hull_branches\": " << hull.branches << ",\n"
               << "  \"hull_nonzero_terms\": " << hull.nonzero << ",\n"
               << "  \"odd_cols\": [";
            for (int r = 0; r < R; r++) js << (r ? "," : "") << ocols[r];
            js << "],\n  \"hw_alphas\": [";
            for (int r = 0; r < R; r++) js << (r ? "," : "") << hwa[r];
            js << "],\n  \"hw_betas\": [";
            for (int r = 0; r < R; r++) js << (r ? "," : "") << hwb[r];
            js << "],\n  \"act_rows_alphas\": [";
            for (int r = 0; r < R; r++) js << (r ? "," : "") << actr[r];
            js << "],\n  \"alphas_hex\": [";
            for (int r = 0; r < R; r++) {
                js << (r ? "," : "") << "[";
                for (int lane = 0; lane < 25; lane++) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "\"%016llx\"", (unsigned long long)res_a[r][lane]);
                    js << (lane ? "," : "") << buf;
                }
                js << "]";
            }
            js << "],\n  \"betas_hex\": [";
            for (int r = 0; r < R; r++) {
                js << (r ? "," : "") << "[";
                for (int lane = 0; lane < 25; lane++) {
                    char buf[32];
                    snprintf(buf, sizeof(buf), "\"%016llx\"", (unsigned long long)res_b[r][lane]);
                    js << (lane ? "," : "") << buf;
                }
                js << "]";
            }
            js << "]\n}\n";

            if (wtot < best_wtot) {
                best_wtot = wtot;
                best_json = js.str();
                if (!out_json.empty()) {
                    std::ofstream ofs(out_json);
                    ofs << best_json;
                }
            }
            fprintf(stderr, "[SAT t=%.2fs] w1=%d a0_act=%d rw=[", elapsed, w1, actr[0]);
            for (int r = 0; r < R; r++) fprintf(stderr, "%s%d", r ? "," : "", rw[r]);
            fprintf(stderr, "] wtot=%d hull=%.4f odd=[", wtot, hull_tot);
            for (int r = 0; r < R; r++) fprintf(stderr, "%s%d", r ? "," : "", ocols[r]);
            fprintf(stderr, "] hw_a=[");
            for (int r = 0; r < R; r++) fprintf(stderr, "%s%d", r ? "," : "", hwa[r]);
            fprintf(stderr, "] confl=%llu props=%llu\n", (unsigned long long)prop.confl_clauses, (unsigned long long)prop.prop_lits);

            if (!minimize) {
                std::cout << best_json;
                break;
            }
            // Tighten bound incrementally!
            prop.wtot_max = wtot - 1;
            if (prop.wtot_max < 2) break;
        } else if (rc == 20) {
            if (!ever_sat) {
                printf("{\"status\":\"UNSAT\",\"nvars\":%d,\"t_solve\":%.3f,\"ext_conflicts\":%llu,\"ext_props\":%llu}\n",
                       total_vars, elapsed, (unsigned long long)prop.confl_clauses, (unsigned long long)prop.prop_lits);
            } else {
                fprintf(stderr, "[OPT PROVEN UNSAT for wtot<=%d at t=%.2fs]\n", prop.wtot_max, elapsed);
                std::cout << best_json;
            }
            break;
        } else {
            if (!ever_sat) {
                printf("{\"status\":\"UNKNOWN\",\"nvars\":%d,\"t_solve\":%.3f,\"ext_conflicts\":%llu,\"ext_props\":%llu}\n",
                       total_vars, elapsed, (unsigned long long)prop.confl_clauses, (unsigned long long)prop.prop_lits);
            } else {
                fprintf(stderr, "[TIMEOUT at t=%.2fs, best wtot=%d]\n", elapsed, best_wtot);
                std::cout << best_json;
            }
            break;
        }
    }
    return 0;
}
