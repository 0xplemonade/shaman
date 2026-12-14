// gpu_elser_rrr_q2b.cu
// Massively Parallel CUDA sm_120 (RTX PRO 6000 Blackwell) Elser RRR
// Two-Manifold Divide-and-Concur Optical Projection Solver for 11-Round (Steps 8..18)
// SHA-256 Differential Trails & Cavities (Q2b k=3 + Table-23 Calibration).
//
// Each CUDA block (256 threads) runs ONE independent Elser RRR walker with diversified
// beta and multi-frequency continuation over the exact bit-level SHA-256 gate network
// (S0, S1, Ch, Maj, ripple-carry Adders on BOTH lanes + exact linear XOR Q2b schedule gates).
//
// Compile on g4:
//   nvcc -O3 -arch=sm_120 -std=c++17 gpu_elser_rrr_q2b.cu -o gpu_elser_rrr_q2b

#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

using u8  = uint8_t;
using u32 = uint32_t;
using u64 = uint64_t;

static constexpr u32 K256[64] = {
    0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
    0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
    0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
    0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
    0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
    0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
    0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
    0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
};

static inline u32 rotr(u32 x, int n) { return (x >> n) | (x << (32 - n)); }
static inline u32 S0_fn(u32 x) { return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22); }
static inline u32 S1_fn(u32 x) { return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25); }
static inline u32 s0_fn(u32 x) { return rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3); }
static inline u32 s1_fn(u32 x) { return rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10); }
static inline u32 Ch_fn(u32 e, u32 f, u32 g) { return (e & f) ^ ((~e) & g); }
static inline u32 Maj_fn(u32 a, u32 b, u32 c) { return (a & b) ^ (a & c) ^ (b & c); }

// 4BP mask bits: bit 0=(0,0), bit 1=(0,1 'n'), bit 2=(1,0 'u'), bit 3=(1,1)
static inline u8 char_to_4bp(char c) {
    switch (c) {
        case '0': return 1;
        case 'n': return 2;
        case 'u': return 4;
        case '1': return 8;
        case '-': case '=': return 9;   // 00 or 11
        case 'x': return 6;             // 01 or 10
        case '?': return 15;
        case '3': return 3;             // 00 or 01
        case '5': return 5;             // 00 or 10
        case '7': return 7;
        case 'a': case 'A': return 10;  // 01 or 11
        case 'b': case 'B': return 11;
        case 'c': case 'C': return 12;  // 10 or 11
        case 'd': case 'D': return 13;
        case 'e': case 'E': return 14;
        default:  return 15;
    }
}

struct Lit {
    int var;   // >= 0 real var, -1 const 0, -2 const 1
    int8_t sgn; // +1 normal, -1 negated
};
static inline Lit mk_const(int b) { return {b ? -2 : -1, +1}; }
static inline Lit mk_var(int v, int8_t s = +1) { return {v, s}; }

// Compact GPU Gate (32 bytes aligned!)
struct alignas(32) GpuGate {
    int32_t rep_off;
    int32_t var[5];
    uint8_t arity;
    uint8_t n_valid;
    uint8_t bit_pos;
    uint8_t kind;        // 0=ADD, 1=XOR, 2=CH, 3=MAJ, 4=MASK4BP, 5=SCHED
    uint8_t valid_bits[16];
};

struct NetworkBuilder {
    int n_vars = 0;
    int n_reps = 0;
    std::vector<GpuGate> gates;
    std::vector<int> var_rep_begin;
    std::vector<int> var_rep_idx;
    std::vector<float> rep_bit_decay;

    // Indexed by step t in [t_lo..t_hi] (offset = t - t_lo)
    int t_lo = 4, t_hi = 18;
    std::vector<std::array<Lit, 32>> AL, AR, EL, ER, WL, WR;

    int new_var() { return n_vars++; }

    std::array<Lit, 32> alloc_aux_word() {
        std::array<Lit, 32> w;
        for (int b = 0; b < 32; ++b) w[b] = mk_var(new_var());
        return w;
    }
    std::array<Lit, 32> make_const_word(u32 val) {
        std::array<Lit, 32> w;
        for (int b = 0; b < 32; ++b) w[b] = mk_const((val >> b) & 1u);
        return w;
    }
    bool is_const_word(const std::array<Lit, 32> &w, u32 &out) const {
        u32 v = 0;
        for (int b = 0; b < 32; ++b) {
            if (w[b].var >= 0) return false;
            if (w[b].var == -2) v |= (1u << b);
        }
        out = v;
        return true;
    }

    template <typename Pred>
    void add_gate(int k, const Lit *pins, int bit_pos, u8 kind, Pred valid_fn) {
        int act_vars[5];
        int n_act = 0;
        int pin_to_act[5];
        for (int i = 0; i < k; ++i) {
            if (pins[i].var < 0) {
                pin_to_act[i] = -1;
            } else {
                int found = -1;
                for (int j = 0; j < n_act; ++j) if (act_vars[j] == pins[i].var) { found = j; break; }
                if (found < 0) { found = n_act; act_vars[n_act++] = pins[i].var; }
                pin_to_act[i] = found;
            }
        }
        if (n_act == 0) return;

        GpuGate g{};
        g.arity = (u8)n_act;
        for (int j = 0; j < n_act; ++j) g.var[j] = act_vars[j];
        for (int j = n_act; j < 5; ++j) g.var[j] = -1;
        g.bit_pos = (u8)bit_pos;
        g.kind = kind;
        g.n_valid = 0;

        int n_comb = 1 << n_act;
        for (int mask = 0; mask < n_comb; ++mask) {
            int raw[5];
            for (int i = 0; i < k; ++i) {
                if (pins[i].var == -1) raw[i] = 0;
                else if (pins[i].var == -2) raw[i] = 1;
                else {
                    int b = (mask >> pin_to_act[i]) & 1;
                    raw[i] = (pins[i].sgn < 0) ? (b ^ 1) : b;
                }
            }
            if (valid_fn(raw)) {
                g.valid_bits[g.n_valid++] = (u8)mask;
            }
        }
        if (g.n_valid == 0) {
            fprintf(stderr, "FATAL: unsatisfiable constant gate (kind=%d bit=%d)!\n", kind, bit_pos);
            std::exit(2);
        }
        if (g.n_valid == n_comb) return;
        gates.push_back(g);
    }

    void alloc_pair_word(const std::string &pat, std::array<Lit, 32> &L, std::array<Lit, 32> &R) {
        for (int b = 0; b < 32; ++b) {
            u8 m = char_to_4bp(pat[31 - b]);
            if (m == 1) { L[b] = mk_const(0); R[b] = mk_const(0); }
            else if (m == 2) { L[b] = mk_const(0); R[b] = mk_const(1); }
            else if (m == 4) { L[b] = mk_const(1); R[b] = mk_const(0); }
            else if (m == 8) { L[b] = mk_const(1); R[b] = mk_const(1); }
            else if (m == 9) { int v = new_var(); L[b] = mk_var(v, +1); R[b] = mk_var(v, +1); }
            else if (m == 6) { int v = new_var(); L[b] = mk_var(v, +1); R[b] = mk_var(v, -1); }
            else if (m == 3) { L[b] = mk_const(0); R[b] = mk_var(new_var()); }
            else if (m == 5) { R[b] = mk_const(0); L[b] = mk_var(new_var()); }
            else if (m == 10) { R[b] = mk_const(1); L[b] = mk_var(new_var()); }
            else if (m == 12) { L[b] = mk_const(1); R[b] = mk_var(new_var()); }
            else {
                int vL = new_var(), vR = new_var();
                L[b] = mk_var(vL); R[b] = mk_var(vR);
                if (m != 15) {
                    Lit p[2] = {L[b], R[b]};
                    add_gate(2, p, b, 4, [m](const int *r) { return ((m >> ((r[0] << 1) | r[1])) & 1) != 0; });
                }
            }
        }
    }

    void add_u32_adder(const std::array<Lit, 32> &a, const std::array<Lit, 32> &b,
                       const std::array<Lit, 32> &out) {
        Lit cin = mk_const(0);
        for (int bit = 0; bit < 32; ++bit) {
            bool ac = a[bit].var < 0, bc = b[bit].var < 0, cc = cin.var < 0;
            if (ac && bc && cc) {
                int s = (a[bit].var == -2) + (b[bit].var == -2) + (cin.var == -2);
                Lit cout = mk_const((s >> 1) & 1);
                if (out[bit].var >= 0) {
                    int want = s & 1;
                    Lit p[1] = {out[bit]};
                    add_gate(1, p, bit, 0, [want](const int *r) { return r[0] == want; });
                }
                cin = cout;
            } else if (bit < 31) {
                Lit cout = mk_var(new_var());
                Lit p[5] = {a[bit], b[bit], cin, out[bit], cout};
                add_gate(5, p, bit, 0, [](const int *r) {
                    int s = r[0] + r[1] + r[2];
                    return ((s & 1) == r[3]) && (((s >> 1) & 1) == r[4]);
                });
                cin = cout;
            } else {
                Lit p[4] = {a[bit], b[bit], cin, out[bit]};
                add_gate(4, p, bit, 0, [](const int *r) {
                    return ((r[0] ^ r[1] ^ r[2]) == r[3]);
                });
            }
        }
    }

    void add_xor_parity(const std::vector<Lit> &vs, int rhs, int bit_pos) {
        Lit p[4];
        int k = (int)vs.size();
        for (int i = 0; i < k; ++i) p[i] = vs[i];
        add_gate(k, p, bit_pos, 5, [k, rhs](const int *r) {
            int par = 0;
            for (int i = 0; i < k; ++i) par ^= r[i];
            return par == rhs;
        });
    }

    void add_s0_bit(int step, int b, int rhs) {
        auto &W = WL[step - t_lo];
        std::vector<Lit> vs = {W[(b + 7) & 31], W[(b + 18) & 31]};
        if (b + 3 < 32) vs.push_back(W[b + 3]);
        add_xor_parity(vs, rhs, b);
    }

    void add_s1_bit(int step, int b, int rhs) {
        auto &W = WL[step - t_lo];
        std::vector<Lit> vs = {W[(b + 17) & 31], W[(b + 19) & 31]};
        if (b + 10 < 32) vs.push_back(W[b + 10]);
        add_xor_parity(vs, rhs, b);
    }

    void add_round_lane(int t, const std::vector<std::array<Lit, 32>> &A,
                        const std::vector<std::array<Lit, 32>> &E,
                        const std::vector<std::array<Lit, 32>> &W) {
        int w = t - t_lo;
        // T1: E[w] = A[w-4] + T1
        auto T1 = alloc_aux_word();
        add_u32_adder(A[w - 4], T1, E[w]);

        // S1 = Sigma1(E[w-1])
        std::array<Lit, 32> S1;
        u32 e1c = 0;
        if (is_const_word(E[w - 1], e1c)) {
            S1 = make_const_word(S1_fn(e1c));
        } else {
            S1 = alloc_aux_word();
            for (int b = 0; b < 32; ++b) {
                Lit p[4] = {E[w - 1][(b + 6) & 31], E[w - 1][(b + 11) & 31], E[w - 1][(b + 25) & 31], S1[b]};
                add_gate(4, p, b, 1, [](const int *r) { return (r[0] ^ r[1] ^ r[2]) == r[3]; });
            }
        }
        // Ch = Ch(E[w-1], E[w-2], E[w-3])
        std::array<Lit, 32> Ch;
        u32 c1, c2, c3;
        if (is_const_word(E[w - 1], c1) && is_const_word(E[w - 2], c2) && is_const_word(E[w - 3], c3)) {
            Ch = make_const_word(Ch_fn(c1, c2, c3));
        } else {
            Ch = alloc_aux_word();
            for (int b = 0; b < 32; ++b) {
                Lit p[4] = {E[w - 1][b], E[w - 2][b], E[w - 3][b], Ch[b]};
                add_gate(4, p, b, 2, [](const int *r) { return (r[0] ? r[1] : r[2]) == r[3]; });
            }
        }
        // T1 = E[w-4] + S1 + Ch + K[t] + W[w]
        u32 e4c = 0, wc = 0;
        bool e4_k = is_const_word(E[w - 4], e4c), w_k = is_const_word(W[w], wc);
        auto P2 = alloc_aux_word();
        add_u32_adder(S1, Ch, P2);
        if (e4_k && w_k) {
            auto P1 = make_const_word(e4c + wc + K256[t]);
            add_u32_adder(P1, P2, T1);
        } else if (w_k) {
            auto Kw = make_const_word(wc + K256[t]);
            auto P1 = alloc_aux_word();
            add_u32_adder(E[w - 4], Kw, P1);
            add_u32_adder(P1, P2, T1);
        } else if (e4_k) {
            auto Kw = make_const_word(e4c + K256[t]);
            auto P1 = alloc_aux_word();
            add_u32_adder(W[w], Kw, P1);
            add_u32_adder(P1, P2, T1);
        } else {
            auto Kw = make_const_word(K256[t]);
            auto Q = alloc_aux_word(), P1 = alloc_aux_word();
            add_u32_adder(W[w], Kw, Q);
            add_u32_adder(E[w - 4], Q, P1);
            add_u32_adder(P1, P2, T1);
        }

        // S0 = Sigma0(A[w-1])
        std::array<Lit, 32> S0;
        u32 a1c = 0;
        if (is_const_word(A[w - 1], a1c)) {
            S0 = make_const_word(S0_fn(a1c));
        } else {
            S0 = alloc_aux_word();
            for (int b = 0; b < 32; ++b) {
                Lit p[4] = {A[w - 1][(b + 2) & 31], A[w - 1][(b + 13) & 31], A[w - 1][(b + 22) & 31], S0[b]};
                add_gate(4, p, b, 1, [](const int *r) { return (r[0] ^ r[1] ^ r[2]) == r[3]; });
            }
        }
        // Maj = Maj(A[w-1], A[w-2], A[w-3])
        std::array<Lit, 32> Maj;
        u32 m1, m2, m3;
        if (is_const_word(A[w - 1], m1) && is_const_word(A[w - 2], m2) && is_const_word(A[w - 3], m3)) {
            Maj = make_const_word(Maj_fn(m1, m2, m3));
        } else {
            Maj = alloc_aux_word();
            for (int b = 0; b < 32; ++b) {
                Lit p[4] = {A[w - 1][b], A[w - 2][b], A[w - 3][b], Maj[b]};
                add_gate(4, p, b, 3, [](const int *r) { return ((r[0] + r[1] + r[2]) >= 2) == (r[3] != 0); });
            }
        }
        // A[w] = T1 + S0 + Maj
        u32 s0c, majc;
        if (is_const_word(S0, s0c) && is_const_word(Maj, majc)) {
            auto SM = make_const_word(s0c + majc);
            add_u32_adder(T1, SM, A[w]);
        } else {
            auto SM = alloc_aux_word();
            add_u32_adder(S0, Maj, SM);
            add_u32_adder(T1, SM, A[w]);
        }
    }

    void finalize() {
        n_reps = 0;
        std::vector<int> deg(n_vars, 0);
        for (auto &g : gates) {
            g.rep_off = n_reps;
            n_reps += g.arity;
            for (int j = 0; j < g.arity; ++j) deg[g.var[j]]++;
        }
        var_rep_begin.assign(n_vars + 1, 0);
        for (int v = 0; v < n_vars; ++v) var_rep_begin[v + 1] = var_rep_begin[v] + deg[v];
        var_rep_idx.assign(n_reps, 0);
        std::vector<int> cur = var_rep_begin;
        rep_bit_decay.assign(n_reps, 1.0f);
        for (const auto &g : gates) {
            float sc = (g.kind == 0 || g.kind == 1 || g.kind == 5) ? 1.0f : 0.65f;
            float dec = std::exp(-(float)g.bit_pos / 10.0f) * sc;
            for (int j = 0; j < g.arity; ++j) {
                int v = g.var[j];
                int rep = g.rep_off + j;
                var_rep_idx[cur[v]++] = rep;
                rep_bit_decay[rep] = dec;
            }
        }
    }

    u32 decode_word(const std::array<Lit, 32> &w, const std::vector<float> &vbar) const {
        u32 res = 0;
        for (int b = 0; b < 32; ++b) {
            u32 bit = 0;
            if (w[b].var == -2) bit = 1;
            else if (w[b].var >= 0) bit = ((vbar[w[b].var] * (float)w[b].sgn) >= 0.0f) ? 1u : 0u;
            res |= (bit << b);
        }
        return res;
    }
};

// ============================================================================
// CUDA sm_120 Massively Parallel Elser RRR Kernel (1 Block = 1 Walker, 256 Threads)
// ============================================================================
__device__ __forceinline__ float rng_pm1(uint64_t &s) {
    s += 0x9e3779b97f4a7c15ULL;
    uint64_t z = s;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (float)((int64_t)(z >> 40) - (1LL << 23)) * (1.0f / (float)(1LL << 23));
}

__global__ void elser_rrr_kernel(
    int n_vars,
    int n_reps,
    int n_gates,
    const GpuGate *__restrict__ gates,
    const int *__restrict__ var_rep_begin,
    const int *__restrict__ var_rep_idx,
    const float *__restrict__ rep_bit_decay,
    float *__restrict__ g_x,      // [n_walkers * n_reps]
    float *__restrict__ g_xB,     // [n_walkers * n_reps]
    float *__restrict__ g_vbar,   // [n_walkers * n_vars]
    int iters_per_launch,
    int init_random,
    uint64_t base_seed,
    int *__restrict__ d_found,    // 0 if not found, else walker_id + 1
    int *__restrict__ d_best_E    // per-walker best gate violation count
) {
    const int wid = blockIdx.x;
    const int tid = threadIdx.x;
    const int nthr = blockDim.x;

    float *x = g_x + (size_t)wid * (size_t)n_reps;
    float *xB = g_xB + (size_t)wid * (size_t)n_reps;
    float *vbar = g_vbar + (size_t)wid * (size_t)n_vars;

    // Diversified beta per walker in [0.40 .. 0.90]
    static constexpr float BETAS[8] = {0.42f, 0.50f, 0.58f, 0.65f, 0.72f, 0.78f, 0.85f, 0.92f};
    const float beta = BETAS[wid & 7];
    const bool use_freq = ((wid & 15) >= 8);

    if (init_random) {
        uint64_t s = base_seed ^ ((uint64_t)wid * 0x9e3779b97f4a7c15ULL) ^ ((uint64_t)tid * 0xbf58476d1ce4e5b9ULL);
        for (int r = tid; r < n_reps; r += nthr) {
            x[r] = rng_pm1(s);
        }
        __syncthreads();
    }

    __shared__ int s_err[256];
    __shared__ int s_stop;
    int my_best_E = 1000000;

    for (int it = 0; it < iters_per_launch; ++it) {
        if ((it & 63) == 0) {
            if (tid == 0) s_stop = atomicAdd(d_found, 0);
            __syncthreads();
            if (s_stop != 0) break;
        }

        const bool weighted = use_freq && (it < (iters_per_launch * 35) / 100);
        const float cont_alpha = weighted ? (2.5f * (1.0f - (float)it / (float)(iters_per_launch * 0.35f + 1.0f))) : 0.0f;

        // 1. P_B: Concur projection (box-clamped consensus mean)
        for (int v = tid; v < n_vars; v += nthr) {
            int beg = var_rep_begin[v];
            int end = var_rep_begin[v + 1];
            if (beg == end) { vbar[v] = 0.0f; continue; }
            float mean;
            if (!weighted) {
                float num = 0.0f;
                for (int p = beg; p < end; ++p) num += x[var_rep_idx[p]];
                mean = num / (float)(end - beg);
            } else {
                float num = 0.0f, den = 0.0f;
                for (int p = beg; p < end; ++p) {
                    int ridx = var_rep_idx[p];
                    float w = 1.0f + cont_alpha * rep_bit_decay[ridx];
                    num += w * x[ridx];
                    den += w;
                }
                mean = num / den;
            }
            mean = fminf(1.0f, fmaxf(-1.0f, mean));
            vbar[v] = mean;
            for (int p = beg; p < end; ++p) xB[var_rep_idx[p]] = mean;
        }
        __syncthreads();

        // 2. P_A + Elser RRR update: x <- x + beta * (P_A(2*xB - x) - xB)
        const bool check_bin = ((it & 127) == 127) || (it == iters_per_launch - 1);
        int local_err = 0;

        for (int gi = tid; gi < n_gates; gi += nthr) {
            const GpuGate g = gates[gi];
            const int ar = g.arity;
            const int ro = g.rep_off;
            float xr[5], xb[5];
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                if (j < ar) {
                    xb[j] = xB[ro + j];
                    xr[j] = 2.0f * xb[j] - x[ro + j];
                }
            }
            // Nearest valid truth-table vertex in Euclidean metric = max inner product with +-1!
            float best_dot = -1e30f;
            uint8_t best_m = g.valid_bits[0];
            for (int vi = 0; vi < g.n_valid; ++vi) {
                uint8_t m = g.valid_bits[vi];
                float dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    if (j < ar) {
                        dot += ((m >> j) & 1u) ? xr[j] : -xr[j];
                    }
                }
                if (dot > best_dot) { best_dot = dot; best_m = m; }
            }
            #pragma unroll
            for (int j = 0; j < 5; ++j) {
                if (j < ar) {
                    float xa = ((best_m >> j) & 1u) ? 1.0f : -1.0f;
                    x[ro + j] += beta * (xa - xb[j]);
                }
            }
            if (check_bin) {
                // Check if rounded vbar satisfies this gate!
                uint8_t bmask = 0;
                #pragma unroll
                for (int j = 0; j < 5; ++j) {
                    if (j < ar) {
                        if (vbar[g.var[j]] >= 0.0f) bmask |= (uint8_t)(1u << j);
                    }
                }
                bool ok = false;
                for (int vi = 0; vi < g.n_valid; ++vi) {
                    if (g.valid_bits[vi] == bmask) { ok = true; break; }
                }
                if (!ok) local_err++;
            }
        }
        __syncthreads();

        if (check_bin) {
            s_err[tid] = local_err;
            __syncthreads();
            for (int stride = nthr >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) s_err[tid] += s_err[tid + stride];
                __syncthreads();
            }
            if (tid == 0) {
                int tot_E = s_err[0];
                if (tot_E < my_best_E) my_best_E = tot_E;
                if (tot_E == 0) {
                    atomicCAS(d_found, 0, wid + 1);
                }
            }
            __syncthreads();
        }
    }
    if (tid == 0) d_best_E[wid] = my_best_E;
}

// ============================================================================
// Problem Specification Loader & Exact FIPS-180-4 Verifier
// ============================================================================
// Simple text spec format:
//   STEPS t_lo t_hi r_lo r_hi
//   A <t> <32-char-gc>
//   E <t> <32-char-gc>
//   W <t> <32-char-gc>
//   S0BIT <step> <bit> <rhs>
//   S1BIT <step> <bit> <rhs>
struct ProblemSpec {
    int t_lo = 4, t_hi = 18, r_lo = 8, r_hi = 18;
    std::vector<std::string> A_gc, E_gc, W_gc;
    std::vector<std::array<int, 3>> s0_bits, s1_bits;
};

static ProblemSpec load_spec(const std::string &path) {
    std::ifstream in(path);
    if (!in) { fprintf(stderr, "Cannot open %s\n", path.c_str()); std::exit(1); }
    ProblemSpec ps;
    std::string tok;
    while (in >> tok) {
        if (tok == "STEPS") {
            in >> ps.t_lo >> ps.t_hi >> ps.r_lo >> ps.r_hi;
            int n = ps.t_hi - ps.t_lo + 1;
            ps.A_gc.assign(n, std::string(32, '?'));
            ps.E_gc.assign(n, std::string(32, '?'));
            ps.W_gc.assign(n, std::string(32, '?'));
        } else if (tok == "A" || tok == "E" || tok == "W") {
            int t; std::string pat;
            in >> t >> pat;
            int idx = t - ps.t_lo;
            if (idx >= 0 && idx < (int)ps.A_gc.size()) {
                if (tok == "A") ps.A_gc[idx] = pat;
                else if (tok == "E") ps.E_gc[idx] = pat;
                else ps.W_gc[idx] = pat;
            }
        } else if (tok == "S0BIT") {
            int s, b, rhs; in >> s >> b >> rhs;
            ps.s0_bits.push_back({s, b, rhs});
        } else if (tok == "S1BIT") {
            int s, b, rhs; in >> s >> b >> rhs;
            ps.s1_bits.push_back({s, b, rhs});
        }
    }
    return ps;
}

static bool verify_solution(const ProblemSpec &ps, const NetworkBuilder &nb, const std::vector<float> &vbar, const char *out_json) {
    int n = ps.t_hi - ps.t_lo + 1;
    std::vector<u32> AL(n), AR(n), EL(n), ER(n), WL(n), WR(n);
    for (int i = 0; i < n; ++i) {
        AL[i] = nb.decode_word(nb.AL[i], vbar);
        AR[i] = nb.decode_word(nb.AR[i], vbar);
        EL[i] = nb.decode_word(nb.EL[i], vbar);
        ER[i] = nb.decode_word(nb.ER[i], vbar);
        WL[i] = nb.decode_word(nb.WL[i], vbar);
        WR[i] = nb.decode_word(nb.WR[i], vbar);
    }
    int bad = 0;
    for (int t = ps.r_lo; t <= ps.r_hi; ++t) {
        int w = t - ps.t_lo;
        u32 t1L = EL[w-4] + S1_fn(EL[w-1]) + Ch_fn(EL[w-1], EL[w-2], EL[w-3]) + K256[t] + WL[w];
        u32 t2L = S0_fn(AL[w-1]) + Maj_fn(AL[w-1], AL[w-2], AL[w-3]);
        u32 t1R = ER[w-4] + S1_fn(ER[w-1]) + Ch_fn(ER[w-1], ER[w-2], ER[w-3]) + K256[t] + WR[w];
        u32 t2R = S0_fn(AR[w-1]) + Maj_fn(AR[w-1], AR[w-2], AR[w-3]);
        if (EL[w] != AL[w-4] + t1L) bad++;
        if (AL[w] != t1L + t2L) bad++;
        if (ER[w] != AR[w-4] + t1R) bad++;
        if (AR[w] != t1R + t2R) bad++;
    }
    for (auto &c : ps.s0_bits) {
        if (((s0_fn(WL[c[0] - ps.t_lo]) >> c[1]) & 1u) != (u32)c[2]) bad++;
    }
    for (auto &c : ps.s1_bits) {
        if (((s1_fn(WL[c[0] - ps.t_lo]) >> c[1]) & 1u) != (u32)c[2]) bad++;
    }
    printf("EXACT FIPS-180-4 VERIFICATION: bad_eqs=%d\n", bad);
    if (bad == 0 && out_json) {
        FILE *f = fopen(out_json, "w");
        fprintf(f, "{\n  \"t_lo\": %d, \"t_hi\": %d, \"r_lo\": %d, \"r_hi\": %d,\n", ps.t_lo, ps.t_hi, ps.r_lo, ps.r_hi);
        auto dump = [&](const char *k, const std::vector<u32> &v, bool comma) {
            fprintf(f, "  \"%s\": [", k);
            for (size_t i = 0; i < v.size(); ++i) fprintf(f, "\"%08x\"%s", v[i], i + 1 < v.size() ? ", " : "");
            fprintf(f, "]%s\n", comma ? "," : "");
        };
        dump("AL", AL, true); dump("AR", AR, true);
        dump("EL", EL, true); dump("ER", ER, true);
        dump("WL", WL, true); dump("WR", WR, false);
        fprintf(f, "}\n");
        fclose(f);
        printf("WROTE VERIFIED WITNESS TO %s\n", out_json);
    }
    return bad == 0;
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s <spec.txt> [n_walkers=2048] [iters_per_round=4096] [rounds=10] [out_json] [seed=42]\n", argv[0]);
        return 1;
    }
    std::string spec_path = argv[1];
    int n_walkers = (argc >= 3) ? atoi(argv[2]) : 2048;
    int iters_per_round = (argc >= 4) ? atoi(argv[3]) : 4096;
    int n_rounds = (argc >= 5) ? atoi(argv[4]) : 10;
    const char *out_json = (argc >= 6 && strlen(argv[5]) > 0) ? argv[5] : nullptr;
    uint64_t seed = (argc >= 7) ? strtoull(argv[6], nullptr, 10) : 42ULL;

    ProblemSpec ps = load_spec(spec_path);
    NetworkBuilder nb;
    nb.t_lo = ps.t_lo; nb.t_hi = ps.t_hi;
    int n = ps.t_hi - ps.t_lo + 1;
    nb.AL.resize(n); nb.AR.resize(n); nb.EL.resize(n); nb.ER.resize(n); nb.WL.resize(n); nb.WR.resize(n);
    for (int i = 0; i < n; ++i) {
        nb.alloc_pair_word(ps.A_gc[i], nb.AL[i], nb.AR[i]);
        nb.alloc_pair_word(ps.E_gc[i], nb.EL[i], nb.ER[i]);
        nb.alloc_pair_word(ps.W_gc[i], nb.WL[i], nb.WR[i]);
    }
    for (int t = ps.r_lo; t <= ps.r_hi; ++t) {
        nb.add_round_lane(t, nb.AL, nb.EL, nb.WL);
        nb.add_round_lane(t, nb.AR, nb.ER, nb.WR);
    }
    for (auto &c : ps.s0_bits) nb.add_s0_bit(c[0], c[1], c[2]);
    for (auto &c : ps.s1_bits) nb.add_s1_bit(c[0], c[1], c[2]);
    nb.finalize();

    printf("Network: vars=%d gates=%zu reps=%d | walkers=%d iters/rnd=%d rounds=%d (VRAM=%.1f MiB)\n",
           nb.n_vars, nb.gates.size(), nb.n_reps, n_walkers, iters_per_round, n_rounds,
           (double)n_walkers * (2.0 * nb.n_reps + nb.n_vars) * 4.0 / (1024.0 * 1024.0));

    GpuGate *d_gates; int *d_vrb, *d_vri, *d_found, *d_best_E;
    float *d_decay, *d_x, *d_xB, *d_vbar;
    cudaMalloc(&d_gates, nb.gates.size() * sizeof(GpuGate));
    cudaMalloc(&d_vrb, nb.var_rep_begin.size() * sizeof(int));
    cudaMalloc(&d_vri, nb.var_rep_idx.size() * sizeof(int));
    cudaMalloc(&d_decay, nb.rep_bit_decay.size() * sizeof(float));
    cudaMalloc(&d_x, (size_t)n_walkers * nb.n_reps * sizeof(float));
    cudaMalloc(&d_xB, (size_t)n_walkers * nb.n_reps * sizeof(float));
    cudaMalloc(&d_vbar, (size_t)n_walkers * nb.n_vars * sizeof(float));
    cudaMalloc(&d_found, sizeof(int));
    cudaMalloc(&d_best_E, n_walkers * sizeof(int));

    cudaMemcpy(d_gates, nb.gates.data(), nb.gates.size() * sizeof(GpuGate), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vrb, nb.var_rep_begin.data(), nb.var_rep_begin.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_vri, nb.var_rep_idx.data(), nb.var_rep_idx.size() * sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(d_decay, nb.rep_bit_decay.data(), nb.rep_bit_decay.size() * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(d_found, 0, sizeof(int));

    auto t0 = std::chrono::steady_clock::now();
    std::vector<int> h_best_E(n_walkers);
    int found = 0;
    for (int rnd = 0; rnd < n_rounds; ++rnd) {
        // Restart every 2 rounds to combine deep mixing with fresh random starts!
        int do_init = ((rnd & 1) == 0) ? 1 : 0;
        elser_rrr_kernel<<<n_walkers, 256>>>(
            nb.n_vars, nb.n_reps, (int)nb.gates.size(),
            d_gates, d_vrb, d_vri, d_decay, d_x, d_xB, d_vbar,
            iters_per_round, do_init, seed + (uint64_t)rnd * 0x1000003ULL,
            d_found, d_best_E
        );
        cudaDeviceSynchronize();
        cudaMemcpy(&found, d_found, sizeof(int), cudaMemcpyDeviceToHost);
        cudaMemcpy(h_best_E.data(), d_best_E, n_walkers * sizeof(int), cudaMemcpyDeviceToHost);
        int gmin = *std::min_element(h_best_E.begin(), h_best_E.end());
        double el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        printf("  [rnd %2d/%2d] elapsed=%6.2fs | best_gate_E=%4d | found=%d\n", rnd + 1, n_rounds, el, gmin, found);
        fflush(stdout);
        if (found > 0) {
            int wid = found - 1;
            std::vector<float> h_vbar(nb.n_vars);
            cudaMemcpy(h_vbar.data(), d_vbar + (size_t)wid * nb.n_vars, nb.n_vars * sizeof(float), cudaMemcpyDeviceToHost);
            printf("*** GPU ELSER RRR HIT E=0 AT WALKER %d (rnd %d, %.2fs)!! ***\n", wid, rnd + 1, el);
            bool ok = verify_solution(ps, nb, h_vbar, out_json);
            return ok ? 0 : 3;
        }
    }
    return 1;
}
