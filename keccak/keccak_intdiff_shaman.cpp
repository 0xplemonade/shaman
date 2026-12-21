// keccak_intdiff_shaman.cpp -- CaDiCaL 3.1.0 + IPASIR-UP Period-32 Internal Differential
// Trail Solver for 6-Round SHA3-256.
//
// Period-32 internal difference: Delta(S) = S[lo32] ^ S[hi32] in {0,1}^800.
// Satisfies Delta(L64(S)) = L32(Delta(S)) and exact 800-bit chi DDT (160 rows/round).
// Last round (r=5) requires NO chi conditions (w5 = 0); every trail yields a known
// (128 + K)-bit affine digest subspace where K = sum_{z=0..31} k4(Delta B_5[:,0,z]),
// giving Pollard-rho collision search complexity 2^(64.33 + w2 + w3 + w4 + K/2) trials
// with < 1 MiB RAM (memLog2 <= 20.00)!

#include "cadical.hpp"

#include <algorithm>
#include <array>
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

static const uint32_t DRC[6] = {
    0x00000001u, // RC[0] ^ (RC[0]>>32)
    0x00008082u, // RC[1] ^ (RC[1]>>32)
    0x8000808au, // RC[2] ^ (RC[2]>>32)
    0x00008000u, // RC[3] ^ (RC[3]>>32)  <-- ONLY 1 BIT (bit 15)!
    0x0000808bu, // RC[4] ^ (RC[4]>>32)
    0x80000001u, // RC[5] ^ (RC[5]>>32)  (after chi_5)
};

// Monotone 5-bit chi input weight w(d) in {0, 2, 3, 4}
static const uint8_t W_IN[32] = {
    0, 2, 2, 3, 2, 3, 3, 4, 2, 3, 3, 3, 3, 3, 4, 4,
    2, 3, 3, 4, 3, 3, 3, 4, 3, 4, 3, 4, 4, 4, 4, 4
};

// Monotone 5-bit chi minimum input weight for output o: w1_min(o) in {0, 2, 3}
static const uint8_t W1_OUT[32] = {
    0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 3, 2, 3, 2, 3,
    2, 2, 2, 2, 2, 3, 3, 3, 2, 2, 3, 3, 2, 3, 3, 3
};

// Monotone 5-bit free digest bits k4(d) in {0, 1, 2, 3, 4} for row y=0 of chi_5
static const uint8_t K4_IN[32] = {
    0, 1, 1, 2, 2, 3, 2, 3, 2, 2, 2, 2, 3, 3, 3, 3,
    2, 2, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3, 4, 4, 4, 4
};

// Exact minimal 46 CNF clauses for 5-bit chi DDT[d][o] > 0 (1..5 = d0..d4, 6..10 = o0..o4)
static const std::vector<std::vector<int>> CL_DDT = {
    {1, 3, -6, 7}, {2, 3, 4, -7}, {-1, 3, 6, 7}, {-3, 5, 8, 9},
    {1, -4, 9, 10}, {1, 4, 5, -9}, {2, -5, 6, 10}, {3, 5, -8, 9},
    {-2, 4, 7, 8}, {2, 5, 6, -10}, {-2, -3, 4, -5, -7, -8}, {-1, 2, -3, -5, -6, -10},
    {-1, -3, -4, 5, -8, -9}, {1, 2, -5, 10}, {1, -2, -4, -5, -9, -10}, {-1, -2, 3, -4, -6, -7},
    {1, 2, 5, -10}, {2, 4, -7, 8}, {-2, 3, 4, 7}, {1, -2, 3, -4, 6, -7},
    {-1, 2, -3, 5, -6, 10}, {-1, 3, -4, 5, 8, -9}, {1, 4, -9, 10}, {1, -2, 4, -5, 9, -10},
    {2, -3, 4, -5, 7, -8}, {1, 2, 3, -6}, {3, 4, 5, -8}, {-1, 2, 3, 6},
    {-3, 4, 5, 8}, {1, -4, 5, 9}, {-2, 6, 7, 8, 9, 10}, {-1, -2, -4, -5, -6, -7, -8, 9, -10},
    {-1, -4, 6, 7, -8, -9, 10}, {-1, -2, -3, -5, -6, 7, 8, -9, 10}, {-3, -5, 6, -7, -8, 9, 10},
    {-2, -4, -5, -6, -7, 8, -9, -10}, {-1, -2, -4, -6, -7, -8, -9, 10}, {-2, -3, -5, 6, -7, -8, -9, -10},
    {-2, -3, -4, -5, -6, 7, -8, 9, 10}, {-2, -3, -4, -5, -6, 7, -8, -9, -10},
    {-1, -2, -3, -4, 6, -7, 8, 9, -10}, {-2, -4, -6, -7, 8, 9, 10},
    {-1, -3, -4, -5, 6, -7, 8, -9, 10}, {-2, -5, 6, 7, 8, -9, -10},
    {-1, -3, -6, 7, 8, 9, -10}, {-1, -2, -4, -5, 6, 7, -8, 9, -10},
};

static inline int bidx32(int x, int y, int z) {
    return 32 * (x + 5 * y) + z;
}

static inline uint32_t rotl32(uint32_t v, int r) {
    r &= 31;
    return r == 0 ? v : ((v << r) | (v >> (32 - r)));
}

static void apply_L32(const uint32_t a[25], uint32_t b[25]) {
    uint32_t C[5], D[5];
    for (int x = 0; x < 5; x++)
        C[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
    for (int x = 0; x < 5; x++)
        D[x] = C[(x + 4) % 5] ^ rotl32(C[(x + 1) % 5], 1);
    for (int y = 0; y < 5; y++)
        for (int x = 0; x < 5; x++) {
            int idx = x + 5 * y;
            int dst = y + 5 * ((2 * x + 3 * y) % 5);
            b[dst] = rotl32(a[idx] ^ D[x], RHO[idx]);
        }
}

static int chi5(int v) {
    int out = 0;
    for (int i = 0; i < 5; i++)
        out |= (((v >> i) & 1) ^ ((1 ^ ((v >> ((i + 1) % 5)) & 1)) & ((v >> ((i + 2) % 5)) & 1))) << i;
    return out;
}

static int DDT[32][32];
static uint8_t MIN_SUB_WIN[32], MIN_SUB_W1[32], MIN_SUB_K4[32];

static void init_tables() {
    memset(DDT, 0, sizeof(DDT));
    for (int d = 0; d < 32; d++)
        for (int x = 0; x < 32; x++)
            DDT[d][chi5(x) ^ chi5(x ^ d)]++;
    auto fill_min = [](const uint8_t tbl[32], uint8_t out[32]) {
        for (int m = 0; m < 32; m++) {
            int t = tbl[m], best = m, bpc = __builtin_popcount(m);
            for (int s = 0; s <= m; s++) {
                if ((s & m) == s && tbl[s] >= t) {
                    int pc = __builtin_popcount(s);
                    if (pc < bpc) { bpc = pc; best = s; }
                }
            }
            out[m] = (uint8_t)best;
        }
    };
    fill_min(W_IN, MIN_SUB_WIN);
    fill_min(W1_OUT, MIN_SUB_W1);
    fill_min(K4_IN, MIN_SUB_K4);
}

class TimeTerminator : public CaDiCaL::Terminator {
public:
    std::chrono::steady_clock::time_point deadline;
    bool has_limit = false;
    TimeTerminator(double sec) {
        if (sec > 0) {
            has_limit = true;
            deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds((int64_t)(sec * 1000.0));
        }
    }
    bool terminate() override {
        return has_limit && (std::chrono::steady_clock::now() >= deadline);
    }
};

struct VarUse {
    uint8_t kind; // 0: chi_in(r, row, bit), 1: chi_out(r, row, bit), 2: w1_a2p(row, bit),
                  // 3: k4_b5(z, bit), 4: odd_col(r, col)
    uint8_t r;
    uint16_t idx;
    uint8_t bit;
};

// Models 4 rounds of Period-32 internal diff (r=0 -> Round 2, r=1 -> Round 3, r=2 -> Round 4, r=3 -> Round 5 y=0)
// a_pre[0] = Delta A_2' (before dRC[1]), a_in[0] = Delta A_2 = a_pre[0] ^ dRC[1]
// For k = 0, 1, 2 (Rounds 2, 3, 4):
//   beta[k] = L32(a_in[k])
//   beta[k] --chi--> a_pre[k+1]
//   a_in[k+1] = a_pre[k+1] ^ dRC[k+2]
// For k = 3 (Round 5):
//   beta5_y0 = L32(a_in[3])[y=0]  (160 vars: 5 lanes * 32 bits)
// Objective: OBJ = mult[0]*w2 + mult[1]*w3 + mult[2]*w4 + K4(beta5_y0) <= obj_max!
// (With mult = [2, 2, 2], 64.33 + OBJ/2 is the exact Pollard-rho trial exponent!)
class IntDiffProp : public CaDiCaL::ExternalPropagator {
public:
    int nvars;
    std::array<std::vector<int>, 4> a_pre; // a_pre[0]=A2', a_pre[1]=A3', a_pre[2]=A4', a_pre[3]=A5'
    std::array<std::vector<int>, 4> a_in;  // a_in[k] = a_pre[k] ^ dRC[k+1] (uses signed literals!)
    std::array<std::vector<int>, 3> beta;  // beta[0]=B2, beta[1]=B3, beta[2]=B4
    std::vector<int> beta5_y0;             // [160] = 32*x + z
    std::array<std::vector<int>, 4> col_C; // [160] if odd_cap > 0

    int mult[3] = {2, 2, 2};
    int w1_max = -1;
    int obj_max = -1;
    int k4_max = -1;
    int rcap[3] = {-1, -1, -1};
    int ocap[4] = {-1, -1, -1, -1};

    std::vector<int8_t> val;
    std::vector<int> trail;
    std::vector<size_t> lim;
    std::vector<std::vector<VarUse>> uses;

    uint8_t chi_dpos[3][160], chi_opos[3][160], chi_rw[3][160];
    uint8_t w1_opos[160], w1_rw[160];
    uint8_t k4_pos[32], k4_rw[32];

    int cur_w[3] = {0, 0, 0};
    int cur_k4 = 0;
    int cur_obj = 0;
    int cur_w1 = 0;
    int cur_odd[4] = {0, 0, 0, 0};

    uint64_t confl_clauses = 0, prop_lits = 0;
    std::vector<int> ext_clause;
    size_t ext_pos = 0;
    std::vector<std::vector<int>> reasons;
    std::vector<int> reason_cur;
    size_t reason_pos = 0;
    std::vector<int> prop_queue;
    size_t prop_head = 0;

    IntDiffProp(int nvars_) : nvars(nvars_) {
        is_lazy = false;
        are_reasons_forgettable = true;
        val.assign(nvars + 1, 0);
        uses.resize(nvars + 1);
        reasons.resize(nvars + 1);
        memset(chi_dpos, 0, sizeof(chi_dpos));
        memset(chi_opos, 0, sizeof(chi_opos));
        memset(chi_rw, 0, sizeof(chi_rw));
        memset(w1_opos, 0, sizeof(w1_opos));
        memset(w1_rw, 0, sizeof(w1_rw));
        memset(k4_pos, 0, sizeof(k4_pos));
        memset(k4_rw, 0, sizeof(k4_rw));
    }

    void register_uses(CaDiCaL::Solver *solver) {
        std::vector<uint8_t> obs(nvars + 1, 0);
        auto mark = [&](int v, VarUse u) {
            if (v <= 0) return;
            uses[v].push_back(u);
            if (!obs[v]) { obs[v] = 1; solver->add_observed_var(v); }
        };
        for (int r = 0; r < 3; r++) {
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 32; z++) {
                    int row = 32 * y + z;
                    for (int x = 0; x < 5; x++) {
                        mark(beta[r][bidx32(x, y, z)], {0, (uint8_t)r, (uint16_t)row, (uint8_t)x});
                        mark(a_pre[r + 1][bidx32(x, y, z)], {1, (uint8_t)r, (uint16_t)row, (uint8_t)x});
                    }
                }
        }
        if (w1_max >= 0) {
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 32; z++) {
                    int row = 32 * y + z;
                    for (int x = 0; x < 5; x++)
                        mark(a_pre[0][bidx32(x, y, z)], {2, 0, (uint16_t)row, (uint8_t)x});
                }
        }
        for (int z = 0; z < 32; z++)
            for (int x = 0; x < 5; x++)
                mark(beta5_y0[32 * x + z], {3, 3, (uint16_t)z, (uint8_t)x});
        for (int r = 0; r < 4; r++) {
            if (ocap[r] > 0 && !col_C[r].empty())
                for (int c = 0; c < 160; c++)
                    mark(col_C[r][c], {4, (uint8_t)r, (uint16_t)c, 0});
        }
    }

    inline void update_lit(int lit, bool assign) {
        int v = std::abs(lit);
        int8_t sgn = (lit > 0) ? 1 : -1;
        if (assign) {
            val[v] = sgn;
            if (sgn < 0) return;
            for (const auto &u : uses[v]) {
                if (u.kind == 0) {
                    chi_dpos[u.r][u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_obj += mult[u.r] * diff; }
                } else if (u.kind == 1) {
                    chi_opos[u.r][u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_obj += mult[u.r] * diff; }
                } else if (u.kind == 2) {
                    w1_opos[u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = W1_OUT[w1_opos[u.idx]];
                    int diff = (int)nw - (int)w1_rw[u.idx];
                    if (diff) { w1_rw[u.idx] = nw; cur_w1 += diff; }
                } else if (u.kind == 3) {
                    k4_pos[u.idx] |= (uint8_t)(1u << u.bit);
                    uint8_t nw = K4_IN[k4_pos[u.idx]];
                    int diff = (int)nw - (int)k4_rw[u.idx];
                    if (diff) { k4_rw[u.idx] = nw; cur_k4 += diff; cur_obj += diff; }
                } else if (u.kind == 4) {
                    cur_odd[u.r]++;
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
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_obj += mult[u.r] * diff; }
                } else if (u.kind == 1) {
                    chi_opos[u.r][u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t nw = std::max(W_IN[chi_dpos[u.r][u.idx]], W1_OUT[chi_opos[u.r][u.idx]]);
                    int diff = (int)nw - (int)chi_rw[u.r][u.idx];
                    if (diff) { chi_rw[u.r][u.idx] = nw; cur_w[u.r] += diff; cur_obj += mult[u.r] * diff; }
                } else if (u.kind == 2) {
                    w1_opos[u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t nw = W1_OUT[w1_opos[u.idx]];
                    int diff = (int)nw - (int)w1_rw[u.idx];
                    if (diff) { w1_rw[u.idx] = nw; cur_w1 += diff; }
                } else if (u.kind == 3) {
                    k4_pos[u.idx] &= (uint8_t)~(1u << u.bit);
                    uint8_t nw = K4_IN[k4_pos[u.idx]];
                    int diff = (int)nw - (int)k4_rw[u.idx];
                    if (diff) { k4_rw[u.idx] = nw; cur_k4 += diff; cur_obj += diff; }
                } else if (u.kind == 4) {
                    cur_odd[u.r]--;
                }
            }
        }
    }

    void notify_assignment(const std::vector<int> &lits) override {
        for (int lit : lits) { trail.push_back(lit); update_lit(lit, true); }
    }
    void notify_new_decision_level() override { lim.push_back(trail.size()); }
    void notify_backtrack(size_t new_level) override {
        size_t target = lim[new_level];
        lim.resize(new_level);
        while (trail.size() > target) { int lit = trail.back(); trail.pop_back(); update_lit(lit, false); }
        prop_queue.clear(); prop_head = 0; ext_clause.clear(); ext_pos = 0;
    }

    void add_chi_row_reason(int r, int row, std::vector<int> &cl) const {
        uint8_t dm = chi_dpos[r][row], om = chi_opos[r][row];
        int y = row >> 5, z = row & 31;
        if (W_IN[dm] >= W1_OUT[om]) {
            uint8_t sub = MIN_SUB_WIN[dm];
            for (int x = 0; x < 5; x++) if ((sub >> x) & 1) cl.push_back(-beta[r][bidx32(x, y, z)]);
        } else {
            uint8_t sub = MIN_SUB_W1[om];
            for (int x = 0; x < 5; x++) if ((sub >> x) & 1) cl.push_back(-a_pre[r + 1][bidx32(x, y, z)]);
        }
    }
    void add_w1_row_reason(int row, std::vector<int> &cl) const {
        uint8_t sub = MIN_SUB_W1[w1_opos[row]];
        int y = row >> 5, z = row & 31;
        for (int x = 0; x < 5; x++) if ((sub >> x) & 1) cl.push_back(-a_pre[0][bidx32(x, y, z)]);
    }
    void add_k4_row_reason(int z, std::vector<int> &cl) const {
        uint8_t sub = MIN_SUB_K4[k4_pos[z]];
        for (int x = 0; x < 5; x++) if ((sub >> x) & 1) cl.push_back(-beta5_y0[32 * x + z]);
    }

    bool build_overflow_clause() {
        ext_clause.clear(); ext_pos = 0;
        for (int r = 0; r < 4; r++) {
            if (ocap[r] > 0 && cur_odd[r] > ocap[r]) {
                int need = ocap[r] + 1;
                for (int c = 0; c < 160 && need > 0; c++)
                    if (val[col_C[r][c]] > 0) { ext_clause.push_back(-col_C[r][c]); need--; }
                return true;
            }
        }
        for (int r = 0; r < 3; r++) {
            if (rcap[r] >= 0 && cur_w[r] > rcap[r]) {
                int acc = 0;
                for (int row = 0; row < 160 && acc <= rcap[r]; row++)
                    if (chi_rw[r][row] > 0) { add_chi_row_reason(r, row, ext_clause); acc += chi_rw[r][row]; }
                return true;
            }
        }
        if (k4_max >= 0 && cur_k4 > k4_max) {
            int acc = 0;
            for (int z = 0; z < 32 && acc <= k4_max; z++)
                if (k4_rw[z] > 0) { add_k4_row_reason(z, ext_clause); acc += k4_rw[z]; }
            return true;
        }
        if (w1_max >= 0 && cur_w1 > w1_max) {
            int acc = 0;
            for (int row = 0; row < 160 && acc <= w1_max; row++)
                if (w1_rw[row] > 0) { add_w1_row_reason(row, ext_clause); acc += w1_rw[row]; }
            return true;
        }
        if (obj_max >= 0 && cur_obj > obj_max) {
            int acc = 0;
            for (int r = 0; r < 3 && acc <= obj_max; r++) {
                if (mult[r] == 0) continue;
                for (int row = 0; row < 160 && acc <= obj_max; row++)
                    if (chi_rw[r][row] > 0) { add_chi_row_reason(r, row, ext_clause); acc += mult[r] * chi_rw[r][row]; }
            }
            for (int z = 0; z < 32 && acc <= obj_max; z++)
                if (k4_rw[z] > 0) { add_k4_row_reason(z, ext_clause); acc += k4_rw[z]; }
            return true;
        }
        return false;
    }

    bool cb_has_external_clause(bool &is_forgettable) override {
        if (ext_pos < ext_clause.size()) { is_forgettable = true; return true; }
        if (build_overflow_clause()) { confl_clauses++; is_forgettable = true; return true; }
        return false;
    }
    int cb_add_external_clause_lit() override {
        if (ext_pos < ext_clause.size()) return ext_clause[ext_pos++];
        ext_clause.clear(); ext_pos = 0; return 0;
    }

    void scan_boundary_propagations() {
        if (obj_max >= 0 && cur_obj > obj_max) return;
        if (w1_max >= 0 && cur_w1 > w1_max) return;
        if (k4_max >= 0 && cur_k4 > k4_max) return;
        for (int r = 0; r < 3; r++) if (rcap[r] >= 0 && cur_w[r] > rcap[r]) return;
        for (int r = 0; r < 4; r++) if (ocap[r] > 0 && cur_odd[r] > ocap[r]) return;

        auto enqueue_false = [&](int v, const std::vector<int> &base) {
            if (val[v] != 0) return;
            if (!reasons[v].empty() && reasons[v][0] == -v) return;
            reasons[v].clear();
            reasons[v].reserve(base.size() + 1);
            reasons[v].push_back(-v);
            for (int l : base) reasons[v].push_back(l);
            prop_queue.push_back(-v);
        };

        for (int r = 0; r < 4; r++) {
            if (ocap[r] > 0 && cur_odd[r] == ocap[r]) {
                std::vector<int> base;
                for (int c = 0; c < 160; c++) if (val[col_C[r][c]] > 0) base.push_back(-col_C[r][c]);
                for (int c = 0; c < 160; c++) if (val[col_C[r][c]] == 0) enqueue_false(col_C[r][c], base);
                if (!prop_queue.empty()) return;
            }
        }
        if (obj_max >= 0 && cur_obj >= obj_max - 3) {
            int slack = obj_max - cur_obj;
            std::vector<int> base;
            for (int r = 0; r < 3; r++) {
                if (mult[r] == 0) continue;
                for (int row = 0; row < 160; row++)
                    if (chi_rw[r][row] > 0) add_chi_row_reason(r, row, base);
            }
            for (int z = 0; z < 32; z++)
                if (k4_rw[z] > 0) add_k4_row_reason(z, base);
            for (int r = 0; r < 3; r++) {
                if (mult[r] == 0) continue;
                for (int row = 0; row < 160; row++) {
                    int y = row >> 5, z = row & 31;
                    uint8_t rw = chi_rw[r][row];
                    if (rw == 0 && 2 * mult[r] > slack) {
                        for (int x = 0; x < 5; x++) {
                            enqueue_false(beta[r][bidx32(x, y, z)], base);
                            enqueue_false(a_pre[r + 1][bidx32(x, y, z)], base);
                        }
                    } else if (rw > 0 && mult[r] > slack) {
                        uint8_t dm = chi_dpos[r][row], om = chi_opos[r][row];
                        for (int x = 0; x < 5; x++) {
                            int vb = beta[r][bidx32(x, y, z)];
                            if (val[vb] == 0 && W_IN[dm | (1u << x)] > rw) enqueue_false(vb, base);
                            int va = a_pre[r + 1][bidx32(x, y, z)];
                            if (val[va] == 0 && W1_OUT[om | (1u << x)] > rw) enqueue_false(va, base);
                        }
                    }
                }
            }
            if (slack <= 1) {
                for (int z = 0; z < 32; z++) {
                    uint8_t km = k4_pos[z], kw = k4_rw[z];
                    for (int x = 0; x < 5; x++) {
                        int v = beta5_y0[32 * x + z];
                        if (val[v] == 0 && (int)K4_IN[km | (1u << x)] - (int)kw > slack)
                            enqueue_false(v, base);
                    }
                }
            }
            if (!prop_queue.empty()) return;
        }
        if (w1_max >= 0 && cur_w1 >= w1_max - 1) {
            int slack = w1_max - cur_w1;
            std::vector<int> base;
            for (int row = 0; row < 160; row++) if (w1_rw[row] > 0) add_w1_row_reason(row, base);
            for (int row = 0; row < 160; row++) {
                int y = row >> 5, z = row & 31;
                uint8_t rw = w1_rw[row];
                if (rw == 0) {
                    for (int x = 0; x < 5; x++) enqueue_false(a_pre[0][bidx32(x, y, z)], base);
                } else if (slack == 0) {
                    uint8_t om = w1_opos[row];
                    for (int x = 0; x < 5; x++) {
                        int va = a_pre[0][bidx32(x, y, z)];
                        if (val[va] == 0 && W1_OUT[om | (1u << x)] > rw) enqueue_false(va, base);
                    }
                }
            }
        }
    }

    int cb_propagate() override {
        while (prop_head < prop_queue.size()) {
            int lit = prop_queue[prop_head++];
            if (val[std::abs(lit)] == 0) { prop_lits++; return lit; }
        }
        prop_queue.clear(); prop_head = 0;
        scan_boundary_propagations();
        while (prop_head < prop_queue.size()) {
            int lit = prop_queue[prop_head++];
            if (val[std::abs(lit)] == 0) { prop_lits++; return lit; }
        }
        return 0;
    }

    int cb_add_reason_clause_lit(int propagated_lit) override {
        if (reason_pos == 0 && reason_cur.empty()) {
            reason_cur = reasons[std::abs(propagated_lit)];
            if (reason_cur.empty() || reason_cur[0] != propagated_lit) std::abort();
        }
        if (reason_pos < reason_cur.size()) return reason_cur[reason_pos++];
        reason_cur.clear(); reason_pos = 0; return 0;
    }

    bool cb_check_found_model(const std::vector<int> &model) override {
        auto mval = [&](int v) -> int { return (v > 0 && v <= (int)model.size() && model[v - 1] > 0) ? 1 : 0; };
        int obj = 0;
        for (int r = 0; r < 3; r++) {
            int wr = 0;
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 32; z++) {
                    int d = 0;
                    for (int x = 0; x < 5; x++) if (mval(beta[r][bidx32(x, y, z)])) d |= (1 << x);
                    wr += W_IN[d];
                }
            if (rcap[r] >= 0 && wr > rcap[r]) { build_overflow_clause(); return false; }
            obj += mult[r] * wr;
        }
        int k4 = 0;
        for (int z = 0; z < 32; z++) {
            int d = 0;
            for (int x = 0; x < 5; x++) if (mval(beta5_y0[32 * x + z])) d |= (1 << x);
            k4 += K4_IN[d];
        }
        if (k4_max >= 0 && k4 > k4_max) { build_overflow_clause(); return false; }
        obj += k4;
        if (obj_max >= 0 && obj > obj_max) { build_overflow_clause(); return false; }
        if (w1_max >= 0) {
            int w1 = 0;
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 32; z++) {
                    int o = 0;
                    for (int x = 0; x < 5; x++) if (mval(a_pre[0][bidx32(x, y, z)])) o |= (1 << x);
                    w1 += W1_OUT[o];
                }
            if (w1 > w1_max) { build_overflow_clause(); return false; }
        }
        return true;
    }
};

// Signed-literal XOR helpers (supports a_in[k] = a_pre[k] ^ dRC[k+1] with ZERO extra vars!)
static void add_xor2_lit(CaDiCaL::Solver &S, int a, int b, int out) {
    S.clause(-a, -b, -out);
    S.clause(-a,  b,  out);
    S.clause( a, -b,  out);
    S.clause( a,  b, -out);
}
static void add_xor3_lit(CaDiCaL::Solver &S, int a, int b, int c, int out) {
    S.clause( a,  b,  c, -out); S.clause( a,  b, -c,  out);
    S.clause( a, -b,  c,  out); S.clause( a, -b, -c, -out);
    S.clause(-a,  b,  c,  out); S.clause(-a,  b, -c, -out);
    S.clause(-a, -b,  c, -out); S.clause(-a, -b, -c,  out);
}
static void add_xor5_zero_lit(CaDiCaL::Solver &S, int a0, int a1, int a2, int a3, int a4) {
    int v[5] = {a0, a1, a2, a3, a4};
    for (int m = 0; m < 32; m++) {
        if (__builtin_popcount(m) & 1) {
            std::vector<int> cl(5);
            for (int i = 0; i < 5; i++) cl[i] = ((m >> i) & 1) ? -v[i] : v[i];
            S.clause(cl);
        }
    }
}

static void parse_int_list(const std::string &s, int *arr, int n) {
    if (s.empty()) return;
    std::stringstream ss(s);
    std::string tok;
    int i = 0;
    while (std::getline(ss, tok, ',') && i < n) {
        if (tok != "" && tok != "-" && tok != "none") arr[i] = std::atoi(tok.c_str());
        i++;
    }
}

int main(int argc, char **argv) {
    init_tables();

    std::string mode = "free2"; // "sym0" (Delta A_0=0 -> B_1=L32(dRC[0]) fixed!), "a1zero" (Delta A_2=dRC[1] fixed!), "free2"
    int w1_max = -1;
    int obj_max = 140;
    int k4_max = -1;
    int mult[3] = {2, 2, 2};
    int rcap[3] = {-1, -1, -1};
    int ocap[4] = {-1, -1, -1, -1};
    int timeout = 30;
    int seed = 1;
    bool minimize = false;
    bool phase_false = true;
    std::string out_json;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next_s = [&]() -> std::string { return (i + 1 < argc) ? std::string(argv[++i]) : ""; };
        if (a == "-h" || a == "--help") {
            printf("Usage: %s [OPTIONS]\n"
                   "Options:\n"
                   "  --mode free2|sym0|a1zero  Trail mode (default: free2)\n"
                   "  --w1-max N                Max Round-1 output weight\n"
                   "  --obj-max N               Max objective (default: 140)\n"
                   "  --k4-max N                Max Round-5 K4 free digest bits\n"
                   "  --mult m2,m3,m4           Objective weights (default: 2,2,2)\n"
                   "  --round-caps r2,r3,r4     Per-round chi weight caps\n"
                   "  --odd-caps o2,o3,o4,o5    Per-round odd-column caps\n"
                   "  --timeout SEC             Wall-time limit in seconds (default: 30)\n"
                   "  --seed N                  CaDiCaL RNG seed (default: 1)\n"
                   "  --minimize                Iteratively minimize objective\n"
                   "  --no-phase-false          Disable default false phase bias\n"
                   "  --out FILE.json           Write JSON witness output\n"
                   "  -h, --help                Show this help and exit\n",
                   argv[0]);
            return 0;
        }
        else if (a == "--mode") mode = next_s();
        else if (a == "--w1-max") w1_max = std::atoi(next_s().c_str());
        else if (a == "--obj-max") obj_max = std::atoi(next_s().c_str());
        else if (a == "--k4-max") k4_max = std::atoi(next_s().c_str());
        else if (a == "--mult") parse_int_list(next_s(), mult, 3);
        else if (a == "--round-caps") parse_int_list(next_s(), rcap, 3);
        else if (a == "--odd-caps") parse_int_list(next_s(), ocap, 4);
        else if (a == "--timeout") timeout = std::atoi(next_s().c_str());
        else if (a == "--seed") seed = std::atoi(next_s().c_str());
        else if (a == "--minimize") minimize = true;
        else if (a == "--no-phase-false") phase_false = false;
        else if (a == "--out") out_json = next_s();
    }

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

    std::array<std::vector<int>, 4> a_pre, a_in;
    std::array<std::vector<int>, 3> beta;
    std::array<std::vector<int>, 4> col_C;
    std::vector<int> beta5_y0(160, 0);

    for (int k = 0; k < 4; k++) {
        a_pre[k] = alloc(800);
        // a_in[k] = a_pre[k] ^ dRC[k+1] (literal negation on lane 0 where dRC[k+1] has 1-bits!)
        a_in[k] = a_pre[k];
        uint32_t rc = DRC[k + 1];
        for (int z = 0; z < 32; z++)
            if ((rc >> z) & 1u) a_in[k][bidx32(0, 0, z)] = -a_pre[k][bidx32(0, 0, z)];
    }

    // Mode-specific constraints on a_pre[0] (= Delta A_2')
    if (mode == "sym0") {
        // Delta A_0 = 0 => Delta A_1 = dRC[0] => Delta B_1 = L32(dRC[0]) fixed!
        // Constrain a_pre[0] = Delta A_2' to be DDT-compatible with Delta B_1!
        uint32_t a1[25] = {0}, b1[25] = {0};
        a1[0] = DRC[0];
        apply_L32(a1, b1);
        for (int y = 0; y < 5; y++) {
            for (int z = 0; z < 32; z++) {
                int d = 0;
                for (int x = 0; x < 5; x++) if ((b1[x + 5 * y] >> z) & 1u) d |= (1 << x);
                if (d == 0) {
                    for (int x = 0; x < 5; x++) solver.clause(-a_pre[0][bidx32(x, y, z)]);
                } else {
                    // Forbid outputs o with DDT[d][o] == 0
                    for (int o = 0; o < 32; o++) {
                        if (DDT[d][o] == 0) {
                            std::vector<int> cl(5);
                            for (int x = 0; x < 5; x++)
                                cl[x] = ((o >> x) & 1) ? -a_pre[0][bidx32(x, y, z)] : a_pre[0][bidx32(x, y, z)];
                            solver.clause(cl);
                        }
                    }
                }
            }
        }
    } else if (mode == "a1zero") {
        // Delta A_1 = 0 => Delta A_2' = 0 => Delta A_2 = dRC[1] fixed!
        for (int i = 0; i < 800; i++) solver.clause(-a_pre[0][i]);
    } else if (mode == "a2zero") {
        // Delta A_2 = 0 => a_in[0] = 0 => a_pre[0] = dRC[1]
        for (int i = 0; i < 800; i++) solver.clause(-a_in[0][i]);
    }

    // Encode L32 for k = 0, 1, 2 (Rounds 2, 3, 4)
    for (int k = 0; k < 3; k++) {
        if (ocap[k] == 0) {
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 32; z++)
                    add_xor5_zero_lit(solver,
                        a_in[k][bidx32(x,0,z)], a_in[k][bidx32(x,1,z)], a_in[k][bidx32(x,2,z)],
                        a_in[k][bidx32(x,3,z)], a_in[k][bidx32(x,4,z)]);
            // Need positive vars for beta[k] because propagator observes beta[k]
            beta[k] = alloc(800);
            for (int y = 0; y < 5; y++)
                for (int x = 0; x < 5; x++) {
                    int lane = x + 5 * y;
                    int nx = y, ny = (2 * x + 3 * y) % 5, rot = RHO[lane] & 31;
                    for (int z = 0; z < 32; z++) {
                        int src = a_in[k][bidx32(x, y, z)];
                        int dst = beta[k][bidx32(nx, ny, (z + rot) & 31)];
                        solver.clause(-src, dst);
                        solver.clause(src, -dst);
                    }
                }
        } else {
            col_C[k] = alloc(160);
            auto H = alloc(160);
            auto D = alloc(160);
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 32; z++) {
                    int cz = 32 * x + z;
                    add_xor3_lit(solver, a_in[k][bidx32(x,0,z)], a_in[k][bidx32(x,1,z)], a_in[k][bidx32(x,2,z)], H[cz]);
                    add_xor3_lit(solver, H[cz], a_in[k][bidx32(x,3,z)], a_in[k][bidx32(x,4,z)], col_C[k][cz]);
                }
            for (int x = 0; x < 5; x++) {
                int xm1 = (x + 4) % 5, xp1 = (x + 1) % 5;
                for (int z = 0; z < 32; z++)
                    add_xor2_lit(solver, col_C[k][32 * xm1 + z], col_C[k][32 * xp1 + ((z + 31) & 31)], D[32 * x + z]);
            }
            beta[k] = alloc(800);
            for (int y = 0; y < 5; y++)
                for (int x = 0; x < 5; x++) {
                    int lane = x + 5 * y;
                    int nx = y, ny = (2 * x + 3 * y) % 5, rot = RHO[lane] & 31;
                    for (int z = 0; z < 32; z++)
                        add_xor2_lit(solver, a_in[k][bidx32(x, y, z)], D[32 * x + z], beta[k][bidx32(nx, ny, (z + rot) & 31)]);
                }
        }
    }

    // Encode L32 for Round 5 (y=0 only: 5 diagonal lanes (x,x,z))
    {
        int k = 3;
        if (ocap[k] == 0) {
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 32; z++)
                    add_xor5_zero_lit(solver,
                        a_in[k][bidx32(x,0,z)], a_in[k][bidx32(x,1,z)], a_in[k][bidx32(x,2,z)],
                        a_in[k][bidx32(x,3,z)], a_in[k][bidx32(x,4,z)]);
            beta5_y0 = alloc(160);
            for (int x = 0; x < 5; x++) {
                int rot = RHO[x + 5 * x] & 31;
                for (int z = 0; z < 32; z++) {
                    int src = a_in[k][bidx32(x, x, z)];
                    int dst = beta5_y0[32 * x + ((z + rot) & 31)];
                    solver.clause(-src, dst);
                    solver.clause(src, -dst);
                }
            }
        } else {
            col_C[k] = alloc(160);
            auto H = alloc(160);
            auto D = alloc(160);
            for (int x = 0; x < 5; x++)
                for (int z = 0; z < 32; z++) {
                    int cz = 32 * x + z;
                    add_xor3_lit(solver, a_in[k][bidx32(x,0,z)], a_in[k][bidx32(x,1,z)], a_in[k][bidx32(x,2,z)], H[cz]);
                    add_xor3_lit(solver, H[cz], a_in[k][bidx32(x,3,z)], a_in[k][bidx32(x,4,z)], col_C[k][cz]);
                }
            for (int x = 0; x < 5; x++) {
                int xm1 = (x + 4) % 5, xp1 = (x + 1) % 5;
                for (int z = 0; z < 32; z++)
                    add_xor2_lit(solver, col_C[k][32 * xm1 + z], col_C[k][32 * xp1 + ((z + 31) & 31)], D[32 * x + z]);
            }
            beta5_y0 = alloc(160);
            for (int x = 0; x < 5; x++) {
                int rot = RHO[x + 5 * x] & 31;
                for (int z = 0; z < 32; z++)
                    add_xor2_lit(solver, a_in[k][bidx32(x, x, z)], D[32 * x + z], beta5_y0[32 * x + ((z + rot) & 31)]);
            }
        }
    }

    // Encode exact 5-bit chi DDT for Rounds 2, 3, 4 (k = 0, 1, 2)
    for (int k = 0; k < 3; k++) {
        for (int y = 0; y < 5; y++)
            for (int z = 0; z < 32; z++) {
                int vm[10];
                for (int x = 0; x < 5; x++) {
                    vm[x] = beta[k][bidx32(x, y, z)];
                    vm[5 + x] = a_pre[k + 1][bidx32(x, y, z)];
                }
                for (const auto &cl : CL_DDT) {
                    std::vector<int> out(cl.size());
                    for (size_t j = 0; j < cl.size(); j++) {
                        int lit = cl[j];
                        out[j] = (lit > 0) ? vm[lit - 1] : -vm[-lit - 1];
                    }
                    solver.clause(out);
                }
            }
    }

    int total_vars = next_var - 1;
    IntDiffProp prop(total_vars);
    prop.a_pre = a_pre; prop.a_in = a_in; prop.beta = beta;
    prop.beta5_y0 = beta5_y0; prop.col_C = col_C;
    for (int i = 0; i < 3; i++) { prop.mult[i] = mult[i]; prop.rcap[i] = rcap[i]; }
    for (int i = 0; i < 4; i++) prop.ocap[i] = ocap[i];
    prop.w1_max = w1_max; prop.obj_max = obj_max; prop.k4_max = k4_max;

    solver.connect_external_propagator(&prop);
    prop.register_uses(&solver);
    if (phase_false) {
        for (int v = 1; v <= total_vars; v++) solver.phase(-v);
    }
    TimeTerminator term(timeout);
    solver.connect_terminator(&term);

    int best_obj = 1e9;
    bool ever_sat = false;
    std::string best_json;

    while (true) {
        int rc = solver.solve();
        double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (rc == 10) {
            ever_sat = true;
            std::array<std::array<uint32_t, 25>, 4> ap, ai, bt;
            int odd[4] = {0}, hw_ai[4] = {0};
            for (int k = 0; k < 4; k++) {
                ap[k].fill(0); ai[k].fill(0); bt[k].fill(0);
                for (int lane = 0; lane < 25; lane++) {
                    uint32_t w = 0;
                    for (int z = 0; z < 32; z++)
                        if (solver.val(a_pre[k][32 * lane + z]) > 0) w |= (1u << z);
                    ap[k][lane] = w;
                    ai[k][lane] = (lane == 0) ? (w ^ DRC[k + 1]) : w;
                    hw_ai[k] += __builtin_popcount(ai[k][lane]);
                }
                apply_L32(ai[k].data(), bt[k].data());
                for (int x = 0; x < 5; x++)
                    odd[k] += __builtin_popcount(ai[k][x] ^ ai[k][x+5] ^ ai[k][x+10] ^ ai[k][x+15] ^ ai[k][x+20]);
            }
            int rw[3] = {0};
            for (int k = 0; k < 3; k++) {
                for (int y = 0; y < 5; y++)
                    for (int z = 0; z < 32; z++) {
                        int d = 0, o = 0;
                        for (int x = 0; x < 5; x++) {
                            if ((bt[k][x + 5*y] >> z) & 1u) d |= (1 << x);
                            if ((ap[k+1][x + 5*y] >> z) & 1u) o |= (1 << x);
                        }
                        if (DDT[d][o] == 0) { fprintf(stderr, "FATAL DDT k=%d\n", k); return 3; }
                        rw[k] += W_IN[d];
                    }
            }
            int k4 = 0;
            for (int z = 0; z < 32; z++) {
                int d = 0;
                for (int x = 0; x < 5; x++) if ((bt[3][x] >> z) & 1u) d |= (1 << x);
                k4 += K4_IN[d];
            }
            int w1 = 0, a2p_act = 0;
            for (int y = 0; y < 5; y++)
                for (int z = 0; z < 32; z++) {
                    int o = 0;
                    for (int x = 0; x < 5; x++) if ((ap[0][x + 5*y] >> z) & 1u) o |= (1 << x);
                    if (o) { a2p_act++; w1 += W1_OUT[o]; }
                }
            int obj = mult[0] * rw[0] + mult[1] * rw[1] + mult[2] * rw[2] + k4;
            double rho_exp = 64.33 + rw[0] + rw[1] + rw[2] + 0.5 * k4;

            std::ostringstream js;
            js << "{\n"
               << "  \"status\": \"SAT\",\n"
               << "  \"mode\": \"" << mode << "\",\n"
               << "  \"nvars\": " << total_vars << ",\n"
               << "  \"t_solve\": " << elapsed << ",\n"
               << "  \"w1_min_a2p\": " << w1 << ",\n"
               << "  \"a2p_act_rows\": " << a2p_act << ",\n"
               << "  \"rw_234\": [" << rw[0] << "," << rw[1] << "," << rw[2] << "],\n"
               << "  \"k4_r5\": " << k4 << ",\n"
               << "  \"obj\": " << obj << ",\n"
               << "  \"pollard_rho_trials_log2\": " << rho_exp << ",\n"
               << "  \"odd_cols_2345\": [" << odd[0] << "," << odd[1] << "," << odd[2] << "," << odd[3] << "],\n"
               << "  \"hw_ain_2345\": [" << hw_ai[0] << "," << hw_ai[1] << "," << hw_ai[2] << "," << hw_ai[3] << "],\n"
               << "  \"a_pre_hex\": [";
            for (int k = 0; k < 4; k++) {
                js << (k ? "," : "") << "[";
                for (int l = 0; l < 25; l++) {
                    char buf[16]; snprintf(buf, sizeof(buf), "\"%08x\"", ap[k][l]);
                    js << (l ? "," : "") << buf;
                }
                js << "]";
            }
            js << "],\n  \"a_in_hex\": [";
            for (int k = 0; k < 4; k++) {
                js << (k ? "," : "") << "[";
                for (int l = 0; l < 25; l++) {
                    char buf[16]; snprintf(buf, sizeof(buf), "\"%08x\"", ai[k][l]);
                    js << (l ? "," : "") << buf;
                }
                js << "]";
            }
            js << "]\n}\n";

            if (obj < best_obj) {
                best_obj = obj;
                best_json = js.str();
                if (!out_json.empty()) { std::ofstream ofs(out_json); ofs << best_json; }
            }
            fprintf(stderr, "[SAT t=%.2fs] w1=%d(act=%d) rw=[%d,%d,%d] K=%d obj=%d rho=2^%.2f odd=[%d,%d,%d,%d] hw=[%d,%d,%d,%d] confl=%llu\n",
                    elapsed, w1, a2p_act, rw[0], rw[1], rw[2], k4, obj, rho_exp,
                    odd[0], odd[1], odd[2], odd[3], hw_ai[0], hw_ai[1], hw_ai[2], hw_ai[3],
                    (unsigned long long)prop.confl_clauses);

            if (!minimize) { std::cout << best_json; break; }
            prop.obj_max = obj - 1;
            if (prop.obj_max < 0) break;
        } else if (rc == 20) {
            if (!ever_sat) printf("{\"status\":\"UNSAT\",\"mode\":\"%s\",\"t_solve\":%.3f,\"confl\":%llu}\n", mode.c_str(), elapsed, (unsigned long long)prop.confl_clauses);
            else { fprintf(stderr, "[OPT PROVEN UNSAT for obj<=%d at t=%.2fs]\n", prop.obj_max, elapsed); std::cout << best_json; }
            break;
        } else {
            if (!ever_sat) printf("{\"status\":\"UNKNOWN\",\"mode\":\"%s\",\"t_solve\":%.3f,\"confl\":%llu}\n", mode.c_str(), elapsed, (unsigned long long)prop.confl_clauses);
            else { fprintf(stderr, "[TIMEOUT at t=%.2fs, best obj=%d]\n", elapsed, best_obj); std::cout << best_json; }
            break;
        }
    }
    return 0;
}
