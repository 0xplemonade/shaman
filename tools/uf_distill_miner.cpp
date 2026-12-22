#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Standalone BCP + Backtrackable Parity Union-Find Engine ("uf_sat_miner")
// General DIMACS SAT miner: extracts EQ2, binary SCC, XOR3, ITE(Ch), MAJ3, AND2
// directly from raw DIMACS clauses (zero hardcoded SHA-256 assumptions).

namespace {

inline int lit_var(int lit) { return lit > 0 ? lit : -lit; }
inline int lit_sign(int lit) { return lit > 0 ? 1 : 0; } // 1 = positive literal (true iff val==1)
inline int make_lit(int v, int s) { return s ? v : -v; }
inline int lit_idx(int lit) {
    int v = lit_var(lit);
    return (v << 1) | (lit > 0 ? 0 : 1); // even=pos(v), odd=neg(-v)
}
inline int neg_idx(int li) { return li ^ 1; }
inline int idx_var(int li) { return li >> 1; }
inline int idx_val(int li) { return (li & 1) ? 0 : 1; } // value of var making li TRUE

struct WordName {
    int base;
    std::string name;
};

struct Xor3Gate {
    int v[3];
    int parity; // v[0]^v[1]^v[2] == parity
};

struct IteGate {
    int e, se;   // selector var, polarity (true when val[e]==se)
    int f, sf;   // then-branch
    int g, sg;   // else-branch
    int o, so;   // output: (val[o]==so) == ((val[e]==se) ? (val[f]==sf) : (val[g]==sg))
};

struct Maj3Gate {
    int a[3];
    int sa[3];
    int o, so;   // (val[o]==so) == maj(val[a[i]]==sa[i])
};

struct And2Gate {
    int a, sa;
    int b, sb;
    int o, so;   // (val[o]==so) == ((val[a]==sa) & (val[b]==sb))
};

struct UfUndo {
    int ru;
    int rv;
    int old_sz_rv;
    int old_tail_rv;
};

struct Clause {
    int offset;
    int len;
};

struct TrailMark {
    size_t assign_sz;
    size_t uf_sz;
    int unassigned_cnt;
    int free_comp_cnt;
    int equiv_merges;
    int bcp_units;
    int uf_units;
    int gate_merges;
};

struct Engine {
    int nv = 0;
    int nc_raw = 0;
    std::vector<WordName> word_names;
    std::vector<int> cl_hist; // len 0..6, 7=7+

    // Raw clauses stored flat for 2-WL (len >= 3)
    std::vector<int> lit_pool;
    std::vector<Clause> clauses;
    std::vector<std::vector<int>> watches; // indexed by lit_idx

    // Unit clauses from DIMACS
    std::vector<int> raw_units;

    // Deduplicated binary clauses: stored as (li, lj) and adjacency bin_adj[li] contains lj (meaning li FALSE -> lj TRUE)
    // Wait: clause (a v b) means: if a is FALSE, b is TRUE -> adj[neg(a)].push_back(b), adj[neg(b)].push_back(a)
    std::vector<std::pair<int, int>> bin_clauses;
    std::vector<std::vector<int>> bin_imp; // indexed by lit_idx(trigger_lit_being_TRUE) -> implied lit_idx
    std::vector<std::vector<std::pair<int, int>>> bin_by_var; // (other_var, self_sign ^ other_sign) for same-root check:
    // Actually store exact (s_self, other_var, s_other) so clause is ((val[self]==s_self) v (val[other]==s_other))!
    struct BinEdge {
        int other_v;
        uint8_t s_self;
        uint8_t s_other;
    };
    std::vector<std::vector<BinEdge>> bin_by_var_e;

    // Static EQ2 from binary pairs + Tarjan SCC
    std::vector<std::tuple<int, int, int>> static_eq2; // (u, v, diff)
    int n_bin_scc_edges = 0;
    std::vector<int> scc_units; // lit_idx forced by x -> ~x

    // Extracted gates
    std::vector<Xor3Gate> xor3s;
    std::vector<IteGate> ites;
    std::vector<Maj3Gate> majs;
    std::vector<And2Gate> ands;
    std::vector<std::vector<int>> xor3_adj;
    std::vector<std::vector<int>> ite_adj;
    std::vector<std::vector<int>> maj_adj;
    std::vector<std::vector<int>> and_adj;

    // Backtrackable state (CONST0 = 0 is fixed to value 0)
    std::vector<int8_t> assign; // -1, 0, 1
    std::vector<int> assign_trail;
    std::vector<int> parent;
    std::vector<uint8_t> diff;
    std::vector<int> sz;
    std::vector<int> head;
    std::vector<int> tail;
    std::vector<int> nxt;
    std::vector<UfUndo> uf_trail;

    // Counters
    int unassigned_cnt = 0;
    int free_comp_cnt = 0;
    int equiv_merges = 0;
    int bcp_units = 0;
    int uf_units = 0;
    int gate_merges = 0;

    // Conflict tracking: 0=none, 1=BCP, 2=UF_PARITY, 3=GATE
    int conflict = 0;

    // Propagation queues
    size_t qhead = 0;
    struct UfScanItem {
        int start_node;
        int count;
    };
    std::vector<UfScanItem> uf_scan_q;
    size_t uf_scan_head = 0;

    std::string var_label(int v) const {
        for (const auto& wn : word_names) {
            if (v >= wn.base && v < wn.base + 32) {
                return wn.name + "[" + std::to_string(v - wn.base) + "]";
            }
        }
        return "v" + std::to_string(v);
    }

    static bool is_valid_word_name(const std::string& s) {
        if (s.empty()) return false;
        // e.g. A_0_f, W_10_g, DEL_sym_f, S0_3_f
        for (char c : s) {
            if (!(isalnum(static_cast<unsigned char>(c)) || c == '_')) return false;
        }
        return true;
    }

    bool load_dimacs(const std::string& path) {
        std::ifstream fin(path);
        if (!fin) {
            std::cerr << "ERROR: cannot open " << path << "\n";
            return false;
        }
        cl_hist.assign(8, 0);
        std::string line;
        std::vector<int> lits;
        std::vector<std::array<int, 3>> tern_raw;
        std::unordered_set<uint64_t> bin_seen;
        bool got_p = false;

        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            if (line[0] == 'c') {
                // Parse "c <NAME> <BASE>" word mapping lines
                std::istringstream iss(line.substr(1));
                std::string nm, extra;
                int base = -1;
                if ((iss >> nm >> base) && !(iss >> extra) && base >= 1 && is_valid_word_name(nm)) {
                    // Filter out non-word comments like "c foo 1" only loosely; check known prefixes or len>=3
                    if (nm.find('_') != std::string::npos || nm.size() >= 2) {
                        word_names.push_back({base, nm});
                    }
                }
                continue;
            }
            if (line[0] == 'p') {
                std::istringstream iss(line);
                std::string p, fmt;
                iss >> p >> fmt >> nv >> nc_raw;
                got_p = true;
                watches.assign(2 * nv + 2, {});
                bin_imp.assign(2 * nv + 2, {});
                bin_by_var_e.assign(nv + 1, {});
                xor3_adj.assign(nv + 1, {});
                ite_adj.assign(nv + 1, {});
                maj_adj.assign(nv + 1, {});
                and_adj.assign(nv + 1, {});
                continue;
            }
            if (!got_p) continue;
            lits.clear();
            const char* p = line.c_str();
            while (*p) {
                while (*p == ' ' || *p == '\t' || *p == '\r') ++p;
                if (!*p) break;
                char* endp = nullptr;
                long v = std::strtol(p, &endp, 10);
                if (endp == p) break;
                p = endp;
                if (v == 0) break;
                lits.push_back(static_cast<int>(v));
            }
            // Remove duplicate lits and check tautology
            std::sort(lits.begin(), lits.end(), [](int a, int b) {
                int va = lit_var(a), vb = lit_var(b);
                if (va != vb) return va < vb;
                return a < b;
            });
            bool taut = false;
            size_t w = 0;
            for (size_t i = 0; i < lits.size(); ++i) {
                if (w > 0 && lit_var(lits[i]) == lit_var(lits[w - 1])) {
                    if (lits[i] == -lits[w - 1]) {
                        taut = true;
                        break;
                    }
                    continue;
                }
                lits[w++] = lits[i];
            }
            if (taut) continue;
            lits.resize(w);

            int hl = std::min<int>(static_cast<int>(lits.size()), 7);
            cl_hist[hl]++;

            if (lits.empty()) {
                conflict = 1;
            } else if (lits.size() == 1) {
                raw_units.push_back(lits[0]);
            } else if (lits.size() == 2) {
                int a = lit_idx(lits[0]), b = lit_idx(lits[1]);
                if (a > b) std::swap(a, b);
                uint64_t key = (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
                if (bin_seen.insert(key).second) {
                    bin_clauses.push_back({a, b});
                    bin_imp[neg_idx(a)].push_back(b);
                    bin_imp[neg_idx(b)].push_back(a);
                    int va = idx_var(a), vb = idx_var(b);
                    uint8_t sa = static_cast<uint8_t>(idx_val(a));
                    uint8_t sb = static_cast<uint8_t>(idx_val(b));
                    bin_by_var_e[va].push_back({vb, sa, sb});
                    bin_by_var_e[vb].push_back({va, sb, sa});
                }
            } else {
                int off = static_cast<int>(lit_pool.size());
                int ia = lit_idx(lits[0]), ib = lit_idx(lits[1]);
                for (int x : lits) lit_pool.push_back(lit_idx(x));
                int cid = static_cast<int>(clauses.size());
                clauses.push_back({off, static_cast<int>(lits.size())});
                watches[ia].push_back(cid);
                watches[ib].push_back(cid);
                if (lits.size() == 3) {
                    // lits already sorted by var ascending!
                    tern_raw.push_back({lit_idx(lits[0]), lit_idx(lits[1]), lit_idx(lits[2])});
                }
            }
        }
        // Sort word_names by base and deduplicate (keep first if dup)
        std::sort(word_names.begin(), word_names.end(), [](const WordName& a, const WordName& b) {
            return a.base < b.base;
        });

        extract_structures(bin_seen, tern_raw);
        init_state();
        return got_p;
    }

    static uint64_t pack_pair(int a, int b) {
        if (a > b) std::swap(a, b);
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint32_t>(b);
    }

    static uint64_t pack_var_triple(int v0, int v1, int v2) {
        // v0 < v1 < v2, each <= 2^20
        return (static_cast<uint64_t>(v0) << 42) | (static_cast<uint64_t>(v1) << 21) | static_cast<uint64_t>(v2);
    }

    void extract_structures(const std::unordered_set<uint64_t>& bin_seen,
                            const std::vector<std::array<int, 3>>& tern_raw) {
        // 1. Static EQ2 pairs from binary clauses
        for (const auto& [a, b] : bin_clauses) {
            int na = neg_idx(a), nb = neg_idx(b);
            if (bin_seen.count(pack_pair(na, nb))) {
                // Only add once when a < na (i.e. a is positive)
                if ((a & 1) == 0) {
                    int va = idx_var(a), vb = idx_var(b);
                    int d = (idx_val(a) == idx_val(b)) ? 1 : 0; // (va v vb) & (~va v ~vb) => va != vb (d=1)
                    static_eq2.push_back({va, vb, d});
                }
            }
        }

        // 2. Iterative Tarjan SCC on binary implication graph (2*nv+2 nodes)
        int N = 2 * nv + 2;
        std::vector<int> disc(N, -1), low(N, 0), comp(N, -1), st;
        std::vector<uint8_t> in_st(N, 0);
        int timer = 0, ncomp = 0;
        struct Frame { int u; size_t ei; };
        std::vector<Frame> call;
        for (int s = 2; s < N; ++s) {
            if (disc[s] != -1) continue;
            call.push_back({s, 0});
            disc[s] = low[s] = timer++;
            st.push_back(s);
            in_st[s] = 1;
            while (!call.empty()) {
                auto& fr = call.back();
                int u = fr.u;
                if (fr.ei < bin_imp[u].size()) {
                    int w = bin_imp[u][fr.ei++];
                    if (disc[w] == -1) {
                        disc[w] = low[w] = timer++;
                        st.push_back(w);
                        in_st[w] = 1;
                        call.push_back({w, 0});
                    } else if (in_st[w]) {
                        low[u] = std::min(low[u], disc[w]);
                    }
                } else {
                    if (low[u] == disc[u]) {
                        while (true) {
                            int x = st.back(); st.pop_back();
                            in_st[x] = 0;
                            comp[x] = ncomp;
                            if (x == u) break;
                        }
                        ++ncomp;
                    }
                    call.pop_back();
                    if (!call.empty()) {
                        low[call.back().u] = std::min(low[call.back().u], low[u]);
                    }
                }
            }
        }
        // Check x -> ~x reachability via SCC topological order (Tarjan emits reverse topo: u->w implies comp[u] >= comp[w])
        std::vector<int> rep(ncomp, -1);
        for (int v = 1; v <= nv; ++v) {
            int cp = comp[v << 1], cn = comp[(v << 1) | 1];
            if (cp == cn) {
                conflict = 1; // UNSAT from binary SCC alone!
            } else {
                // If comp[pos] > comp[neg], wait: pos might reach neg (not guaranteed just by comp id!).
                // Instead, collect equivalence edges within each SCC!
                int li_p = v << 1, li_n = (v << 1) | 1;
                if (rep[cp] == -1) rep[cp] = li_p;
                else {
                    int r = rep[cp];
                    int vr = idx_var(r);
                    int d = (idx_val(r) == 1) ? 0 : 1; // r <=> pos(v)
                    static_eq2.push_back({vr, v, d});
                    n_bin_scc_edges++;
                }
                if (rep[cn] == -1) rep[cn] = li_n;
                else {
                    int r = rep[cn];
                    int vr = idx_var(r);
                    int d = (idx_val(r) == 0) ? 0 : 1; // r <=> neg(v)
                    static_eq2.push_back({vr, v, d});
                    n_bin_scc_edges++;
                }
            }
        }
        // Also detect direct self-contradictions: if pos(v) -> neg(v) via 1-step in bin_imp or same-SCC of a unit;
        // Wait: checking full 2-SAT failed literals is ALSO done by Stage 1 probing in seconds!
        // Here just check immediate 1-step: (x v x) impossible since deduped, and check direct 2-step x -> y, x -> ~y
        std::vector<int> mark(N, -1);
        for (int v = 1; v <= nv; ++v) {
            for (int side = 0; side < 2; ++side) {
                int src = (v << 1) | side;
                int stamp = src;
                bool bad = false;
                for (int w : bin_imp[src]) {
                    if (comp[w] == comp[neg_idx(src)]) { bad = true; break; }
                    mark[w] = stamp;
                }
                if (!bad) {
                    for (int w : bin_imp[src]) {
                        if (mark[neg_idx(w)] == stamp) { bad = true; break; }
                    }
                }
                if (bad) scc_units.push_back(neg_idx(src));
            }
        }

        // 3. Group ternary clauses by sorted variable triple (v0 < v1 < v2)
        // Each triple gets an 8-bit mask of which assignments (b0,b1,b2) are FORBIDDEN by clauses!
        // Clause (l0 v l1 v l2) forbids the single row where b_i = 1 - idx_val(l_i).
        std::unordered_map<uint64_t, uint8_t> triple_mask;
        triple_mask.reserve(tern_raw.size() / 2 + 16);
        for (const auto& t : tern_raw) {
            int v0 = idx_var(t[0]), v1 = idx_var(t[1]), v2 = idx_var(t[2]);
            int fb0 = 1 - idx_val(t[0]), fb1 = 1 - idx_val(t[1]), fb2 = 1 - idx_val(t[2]);
            int bit = (fb0 << 2) | (fb1 << 1) | fb2;
            uint64_t key = pack_var_triple(v0, v1, v2);
            triple_mask[key] |= static_cast<uint8_t>(1u << bit);
        }

        // Helper: check if a 3-var mask encodes XOR3
        for (const auto& [key, mask] : triple_mask) {
            int v0 = static_cast<int>((key >> 42) & 0x1FFFFF);
            int v1 = static_cast<int>((key >> 21) & 0x1FFFFF);
            int v2 = static_cast<int>(key & 0x1FFFFF);
            // Odd-parity forbidden (mask == 0x96 -> rows 1,2,4,7 forbidden => b0^b1^b2 == 0)
            // Even-parity forbidden (mask == 0x69 -> rows 0,3,5,6 forbidden => b0^b1^b2 == 1)
            // Check: 0b10010110 = 0x96, 0b01101001 = 0x69
            if (mask == 0x96 || mask == 0x69) {
                int p = (mask == 0x96) ? 0 : 1;
                int gid = static_cast<int>(xor3s.size());
                xor3s.push_back({{v0, v1, v2}, p});
                xor3_adj[v0].push_back(gid);
                xor3_adj[v1].push_back(gid);
                xor3_adj[v2].push_back(gid);
            }
        }

        // 4. Detect AND2 gates: clause (l0 v l1 v l2) plus binaries (~l0 v ~l2) and (~l1 v ~l2)
        // Meaning (val==idx_val(l2)) == ((val==1-idx_val(l0)) & (val==1-idx_val(l1)))!
        // Specifically: clause (la v lb v lc) forbids (~la, ~lb, ~lc). Let o = lc (val[o]==so means lc TRUE),
        // a = ~la (sa = 1-idx_val(la)), b = ~lb (sb = 1-idx_val(lb)):
        // (a & b) -> o is (~a v ~b v o) = (la v lb v lc).
        // o -> a is (~o v a) = (~lc v ~la).
        // o -> b is (~o v b) = (~lc v ~lb).
        std::unordered_set<uint64_t> and_seen;
        for (const auto& t : tern_raw) {
            for (int oi = 0; oi < 3; ++oi) {
                int lc = t[oi];
                int la = t[(oi + 1) % 3];
                int lb = t[(oi + 2) % 3];
                if (bin_seen.count(pack_pair(neg_idx(lc), neg_idx(la))) &&
                    bin_seen.count(pack_pair(neg_idx(lc), neg_idx(lb)))) {
                    int a = idx_var(la), sa = 1 - idx_val(la);
                    int b = idx_var(lb), sb = 1 - idx_val(lb);
                    int o = idx_var(lc), so = idx_val(lc);
                    if (a > b) { std::swap(a, b); std::swap(sa, sb); }
                    uint64_t k = pack_var_triple(a, b, 0) ^ (static_cast<uint64_t>(o) * 0x9e3779b97f4a7c15ULL);
                    if (and_seen.insert(k).second) {
                        int gid = static_cast<int>(ands.size());
                        ands.push_back({a, sa, b, sb, o, so});
                        and_adj[a].push_back(gid);
                        and_adj[b].push_back(gid);
                        and_adj[o].push_back(gid);
                    }
                }
            }
        }

        // 5. Detect ITE(e, f, g) = o and MAJ3(a, b, c) = o using exact triple_mask!
        // Group ternary clauses touching each pair (u, v) -> map to list of third literals (for O(deg) lookup)
        // Wait: even simpler! For ITE(e, f, g) = o, we have two triples (e, f, o) and (e, g, o)!
        // In triple (e, f, o) with e=se, o = f^flip: forbidden rows have (be == se) and (bo != (bf^flip)),
        // which is 2 bits set in the 8-bit mask!
        // Build index: (u, v) -> list of (w, mask_with_order_u_v_w) for all triples with popcount(mask) >= 2!
        auto has_forb = [&](int v0, int b0, int v1, int b1, int v2, int b2) -> bool {
            // sort (v0,b0),(v1,b1),(v2,b2) by v ascending
            if (v0 > v1) { std::swap(v0, v1); std::swap(b0, b1); }
            if (v1 > v2) { std::swap(v1, v2); std::swap(b1, b2); }
            if (v0 > v1) { std::swap(v0, v1); std::swap(b0, b1); }
            auto it = triple_mask.find(pack_var_triple(v0, v1, v2));
            if (it == triple_mask.end()) return false;
            int bit = (b0 << 2) | (b1 << 1) | b2;
            return ((it->second >> bit) & 1) != 0;
        };
        auto check_pair_eq_cond = [&](int e, int se, int f, int sf, int o, int so) -> bool {
            // (e==se) => (o==so <=> f==sf): forbids (e=se, f=sf, o=1-so) and (e=se, f=1-sf, o=so)
            return has_forb(e, se, f, sf, o, 1 - so) && has_forb(e, se, f, 1 - sf, o, so);
        };
        auto check_maj_pair = [&](int x, int sx, int y, int sy, int o, int so) -> bool {
            // (x==sx && y==sy) => (o==so) AND (~x && ~y) => (~o)
            return has_forb(x, sx, y, sy, o, 1 - so) && has_forb(x, 1 - sx, y, 1 - sy, o, so);
        };

        // For each triple with popcount(mask) >= 2, index by each pair of vars -> third var
        std::unordered_map<uint64_t, std::vector<int>> pair_to_third;
        pair_to_third.reserve(triple_mask.size());
        std::vector<uint64_t> active_triples;
        for (const auto& [key, mask] : triple_mask) {
            if (mask == 0x96 || mask == 0x69) continue; // skip XOR3
            int pc = __builtin_popcount(mask);
            if (pc < 2) continue;
            active_triples.push_back(key);
            int v0 = static_cast<int>((key >> 42) & 0x1FFFFF);
            int v1 = static_cast<int>((key >> 21) & 0x1FFFFF);
            int v2 = static_cast<int>(key & 0x1FFFFF);
            pair_to_third[pack_pair(v0, v1)].push_back(v2);
            pair_to_third[pack_pair(v0, v2)].push_back(v1);
            pair_to_third[pack_pair(v1, v2)].push_back(v0);
        }

        std::unordered_set<uint64_t> maj_seen;
        std::unordered_set<std::string> ite_seen;
        for (const auto& [pk, thirds] : pair_to_third) {
            if (thirds.size() < 2) continue;
            int u = static_cast<int>(pk >> 32);
            int v = static_cast<int>(pk & 0xFFFFFFFF);
            if (thirds.size() > 64) continue; // avoid blowup on weird dense pairs
            for (size_t i = 0; i < thirds.size(); ++i) {
                for (size_t j = i + 1; j < thirds.size(); ++j) {
                    int w1 = thirds[i], w2 = thirds[j];
                    if (w1 == w2) continue;
                    // Check ITE with selector+output = {u, v} (both directions: u=e,v=o or v=e,u=o)
                    for (int dir = 0; dir < 2; ++dir) {
                        int e = dir ? v : u;
                        int o = dir ? u : v;
                        int f = w1, g = w2;
                        for (int se = 0; se <= 1; ++se) {
                            for (int sf = 0; sf <= 1; ++sf) {
                                if (!check_pair_eq_cond(e, se, f, sf, o, 1)) continue;
                                for (int sg = 0; sg <= 1; ++sg) {
                                    if (check_pair_eq_cond(e, 1 - se, g, sg, o, 1)) {
                                        // Canonicalize (se=1 by swapping f,g if needed)
                                        int ce = e, cf = f, cg = g, co = o, cse = se, csf = sf, csg = sg, cso = 1;
                                        if (cse == 0) {
                                            cse = 1;
                                            std::swap(cf, cg);
                                            std::swap(csf, csg);
                                        }
                                        // Dedup key
                                        std::string ik = std::to_string(ce) + "," + std::to_string(cf) + "," + std::to_string(cg) + "," + std::to_string(co);
                                        if (ite_seen.insert(ik).second) {
                                            int gid = static_cast<int>(ites.size());
                                            ites.push_back({ce, cse, cf, csf, cg, csg, co, cso});
                                            ite_adj[ce].push_back(gid);
                                            ite_adj[cf].push_back(gid);
                                            ite_adj[cg].push_back(gid);
                                            ite_adj[co].push_back(gid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    // Check MAJ3 with o in {u, v} and other 3 in {u/v, w1, w2}
                    for (int dir = 0; dir < 2; ++dir) {
                        int o = dir ? v : u;
                        int x = dir ? u : v;
                        int y = w1, z = w2;
                        // Check if triple (y, z, o) also has >=2 clauses
                        if (!check_maj_pair(y, 1, z, 1, o, 1) &&
                            !check_maj_pair(y, 1, z, 0, o, 1) &&
                            !check_maj_pair(y, 0, z, 1, o, 1) &&
                            !check_maj_pair(y, 0, z, 0, o, 1)) continue;
                        for (int sx = 0; sx <= 1; ++sx) {
                            for (int sy = 0; sy <= 1; ++sy) {
                                if (!check_maj_pair(x, sx, y, sy, o, 1)) continue;
                                for (int sz = 0; sz <= 1; ++sz) {
                                    if (check_maj_pair(x, sx, z, sz, o, 1) &&
                                        check_maj_pair(y, sy, z, sz, o, 1)) {
                                        int aa[3] = {x, y, z}, ss[3] = {sx, sy, sz};
                                        // Sort by var
                                        for (int p = 0; p < 3; ++p)
                                            for (int q = p + 1; q < 3; ++q)
                                                if (aa[p] > aa[q]) { std::swap(aa[p], aa[q]); std::swap(ss[p], ss[q]); }
                                        uint64_t mk = pack_var_triple(aa[0], aa[1], aa[2]) ^ (static_cast<uint64_t>(o) * 0x9e3779b97f4a7c15ULL);
                                        if (maj_seen.insert(mk).second) {
                                            int gid = static_cast<int>(majs.size());
                                            majs.push_back({{aa[0], aa[1], aa[2]}, {ss[0], ss[1], ss[2]}, o, 1});
                                            maj_adj[aa[0]].push_back(gid);
                                            maj_adj[aa[1]].push_back(gid);
                                            maj_adj[aa[2]].push_back(gid);
                                            maj_adj[o].push_back(gid);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    void init_state() {
        assign.assign(nv + 1, -1);
        assign[0] = 0; // CONST0
        assign_trail.clear();
        parent.resize(nv + 1);
        diff.assign(nv + 1, 0);
        sz.assign(nv + 1, 1);
        head.resize(nv + 1);
        tail.resize(nv + 1);
        nxt.assign(nv + 1, -1);
        uf_trail.clear();
        parent[0] = 0;
        sz[0] = nv + 1;
        head[0] = -1;
        tail[0] = -1;
        for (int v = 1; v <= nv; ++v) {
            parent[v] = v;
            head[v] = v;
            tail[v] = v;
        }
        unassigned_cnt = nv;
        free_comp_cnt = nv;
        equiv_merges = 0;
        bcp_units = 0;
        uf_units = 0;
        gate_merges = 0;
        qhead = 0;
        uf_scan_q.clear();
        uf_scan_head = 0;
    }

    inline std::pair<int, uint8_t> find(int x) const {
        uint8_t p = 0;
        while (parent[x] != x) {
            p ^= diff[x];
            x = parent[x];
        }
        return {x, p};
    }

    inline TrailMark mark() const {
        return {assign_trail.size(), uf_trail.size(), unassigned_cnt, free_comp_cnt,
                equiv_merges, bcp_units, uf_units, gate_merges};
    }

    void rollback(const TrailMark& m) {
        while (uf_trail.size() > m.uf_sz) {
            const UfUndo u = uf_trail.back();
            uf_trail.pop_back();
            if (u.rv != 0) {
                nxt[u.old_tail_rv] = -1;
                tail[u.rv] = u.old_tail_rv;
            }
            sz[u.rv] = u.old_sz_rv;
            parent[u.ru] = u.ru;
            diff[u.ru] = 0;
        }
        while (assign_trail.size() > m.assign_sz) {
            int v = assign_trail.back();
            assign_trail.pop_back();
            assign[v] = -1;
        }
        unassigned_cnt = m.unassigned_cnt;
        free_comp_cnt = m.free_comp_cnt;
        equiv_merges = m.equiv_merges;
        bcp_units = m.bcp_units;
        uf_units = m.uf_units;
        gate_merges = m.gate_merges;
        qhead = assign_trail.size();
        uf_scan_q.clear();
        uf_scan_head = 0;
        conflict = 0;
    }

    // src: 1=BCP, 2=UF_PARITY, 3=GATE
    bool uf_merge(int u, int v, uint8_t p, int src) {
        if (conflict) return false;
        auto [ru, pu] = find(u);
        auto [rv, pv] = find(v);
        uint8_t rp = static_cast<uint8_t>(pu ^ pv ^ p);
        if (ru == rv) {
            if (rp != 0) {
                conflict = (src == 1 ? 1 : 2);
                return false;
            }
            return true;
        }
        // Keep CONST0 (0) as rv whenever present; otherwise merge smaller into larger
        if (ru == 0 || (rv != 0 && sz[ru] > sz[rv])) {
            std::swap(ru, rv);
        }
        int start_node = head[ru];
        int cnt = sz[ru];
        uf_trail.push_back({ru, rv, sz[rv], tail[rv]});
        parent[ru] = rv;
        diff[ru] = rp;
        sz[rv] += cnt;

        if (rv == 0) {
            // Entire free component ru is now assigned to concrete values!
            free_comp_cnt -= 1;
            int x = start_node;
            for (int i = 0; i < cnt; ++i) {
                int nx = nxt[x];
                auto [rr, px] = find(x);
                (void)rr;
                if (assign[x] == -1) {
                    assign[x] = static_cast<int8_t>(px);
                    assign_trail.push_back(x);
                    unassigned_cnt -= 1;
                    if (src == 1) bcp_units += 1;
                    else uf_units += 1;
                } else if (assign[x] != static_cast<int8_t>(px)) {
                    conflict = 2;
                    return false;
                }
                x = nx;
            }
        } else {
            // Splice ru's member list onto rv
            nxt[tail[rv]] = start_node;
            tail[rv] = tail[ru];
            free_comp_cnt -= 1;
            equiv_merges += 1;
            if (src == 3) gate_merges += 1;
            uf_scan_q.push_back({start_node, cnt});
        }
        return true;
    }

    inline bool assign_var(int v, uint8_t val, int src) {
        if (assign[v] != -1) {
            if (assign[v] != static_cast<int8_t>(val)) {
                conflict = src;
                return false;
            }
            return true;
        }
        return uf_merge(v, 0, val, src);
    }

    inline bool assign_lit(int li, int src) {
        return assign_var(idx_var(li), static_cast<uint8_t>(idx_val(li)), src);
    }

    inline void check_xor3(int gid) {
        const auto& g = xor3s[gid];
        int v0 = g.v[0], v1 = g.v[1], v2 = g.v[2];
        auto [r0, p0] = find(v0);
        auto [r1, p1] = find(v1);
        auto [r2, p2] = find(v2);
        if (r0 == r1) {
            // v0^v1 == p0^p1 => v2 == g.parity ^ p0 ^ p1
            uf_merge(v2, 0, static_cast<uint8_t>(g.parity ^ p0 ^ p1), 2);
        } else if (r0 == r2) {
            uf_merge(v1, 0, static_cast<uint8_t>(g.parity ^ p0 ^ p2), 2);
        } else if (r1 == r2) {
            uf_merge(v0, 0, static_cast<uint8_t>(g.parity ^ p1 ^ p2), 2);
        }
    }

    inline void check_ite(int gid) {
        const auto& g = ites[gid];
        auto [re, pe] = find(g.e);
        auto [rf, pf] = find(g.f);
        auto [rg, pg] = find(g.g);
        auto [ro, po] = find(g.o);
        // Active polarities: ae = (val[e]==se) = (val[re] ^ pe ^ (1-se))
        uint8_t me = pe ^ (1 - g.se);
        uint8_t mf = pf ^ (1 - g.sf);
        uint8_t mg = pg ^ (1 - g.sg);
        uint8_t mo = po ^ (1 - g.so);
        if (re == 0) {
            if (me == 1) uf_merge(g.o, g.f, static_cast<uint8_t>(g.so ^ g.sf), 3);
            else uf_merge(g.o, g.g, static_cast<uint8_t>(g.so ^ g.sg), 3);
            return;
        }
        if (rf == rg && mf == mg) {
            // f == g => o == f regardless of e!
            uf_merge(g.o, g.f, static_cast<uint8_t>(g.so ^ g.sf), 3);
            return;
        }
        if (rf == ro && mf != mo) {
            // o == ~f => e cannot be se! (ae must be 0, and o == g)
            if (!uf_merge(g.e, 0, static_cast<uint8_t>(1 - g.se), 2)) return;
            uf_merge(g.o, g.g, static_cast<uint8_t>(g.so ^ g.sg), 3);
            return;
        }
        if (rg == ro && mg != mo) {
            // o == ~g => e cannot be ~se! (ae must be 1, and o == f)
            if (!uf_merge(g.e, 0, static_cast<uint8_t>(g.se), 2)) return;
            uf_merge(g.o, g.f, static_cast<uint8_t>(g.so ^ g.sf), 3);
            return;
        }
    }

    inline void check_maj(int gid) {
        const auto& g = majs[gid];
        int r[3]; uint8_t m[3];
        for (int i = 0; i < 3; ++i) {
            auto [ri, pi] = find(g.a[i]);
            r[i] = ri;
            m[i] = pi ^ (1 - g.sa[i]);
        }
        auto [ro, po] = find(g.o);
        uint8_t mo = po ^ (1 - g.so);
        // Any pair equal -> o equals them; any pair opposite -> o equals the third!
        for (int i = 0; i < 3; ++i) {
            int j = (i + 1) % 3;
            int k = (i + 2) % 3;
            if (r[i] == r[j]) {
                if (m[i] == m[j]) {
                    uf_merge(g.o, g.a[i], static_cast<uint8_t>(g.so ^ g.sa[i]), 3);
                } else {
                    uf_merge(g.o, g.a[k], static_cast<uint8_t>(g.so ^ g.sa[k]), 3);
                }
                return;
            }
        }
        // If o == ~a[i], then both a[j] and a[k] must equal o!
        for (int i = 0; i < 3; ++i) {
            if (r[i] == ro && m[i] != mo) {
                int j = (i + 1) % 3;
                int k = (i + 2) % 3;
                if (!uf_merge(g.a[j], g.o, static_cast<uint8_t>(g.sa[j] ^ g.so), 3)) return;
                uf_merge(g.a[k], g.o, static_cast<uint8_t>(g.sa[k] ^ g.so), 3);
                return;
            }
        }
    }

    inline void check_and(int gid) {
        const auto& g = ands[gid];
        auto [ra, pa] = find(g.a);
        auto [rb, pb] = find(g.b);
        auto [ro, po] = find(g.o);
        uint8_t ma = pa ^ (1 - g.sa);
        uint8_t mb = pb ^ (1 - g.sb);
        uint8_t mo = po ^ (1 - g.so);
        if (ra == rb) {
            if (ma == mb) uf_merge(g.o, g.a, static_cast<uint8_t>(g.so ^ g.sa), 3);
            else uf_merge(g.o, 0, static_cast<uint8_t>(1 - g.so), 2);
            return;
        }
        if (ro == 0 && mo == 1) {
            if (!uf_merge(g.a, 0, static_cast<uint8_t>(g.sa), 2)) return;
            uf_merge(g.b, 0, static_cast<uint8_t>(g.sb), 2);
            return;
        }
        if (ra == 0 && ma == 1) {
            uf_merge(g.o, g.b, static_cast<uint8_t>(g.so ^ g.sb), 3);
            return;
        }
        if (rb == 0 && mb == 1) {
            uf_merge(g.o, g.a, static_cast<uint8_t>(g.so ^ g.sa), 3);
            return;
        }
        if (ra == ro && ma != mo) {
            // active(o) == ~active(a) in o = a & b => active(a)=1, active(o)=0, active(b)=0!
            if (!uf_merge(g.a, 0, static_cast<uint8_t>(g.sa), 2)) return;
            if (!uf_merge(g.o, 0, static_cast<uint8_t>(1 - g.so), 2)) return;
            uf_merge(g.b, 0, static_cast<uint8_t>(1 - g.sb), 2);
            return;
        }
        if (rb == ro && mb != mo) {
            if (!uf_merge(g.b, 0, static_cast<uint8_t>(g.sb), 2)) return;
            if (!uf_merge(g.o, 0, static_cast<uint8_t>(1 - g.so), 2)) return;
            uf_merge(g.a, 0, static_cast<uint8_t>(1 - g.sa), 2);
            return;
        }
    }

    inline void trigger_gates_for_var(int v) {
        for (int gid : xor3_adj[v]) {
            check_xor3(gid);
            if (conflict) return;
        }
        for (int gid : ite_adj[v]) {
            check_ite(gid);
            if (conflict) return;
        }
        for (int gid : maj_adj[v]) {
            check_maj(gid);
            if (conflict) return;
        }
        for (int gid : and_adj[v]) {
            check_and(gid);
            if (conflict) return;
        }
    }

    bool propagate() {
        while (!conflict && (qhead < assign_trail.size() || uf_scan_head < uf_scan_q.size())) {
            // 1. Drain unit BCP queue first
            while (!conflict && qhead < assign_trail.size()) {
                int v = assign_trail[qhead++];
                int val = assign[v];
                int true_li = (v << 1) | (val ? 0 : 1);
                int false_li = neg_idx(true_li);

                // Binary implications
                for (int imp : bin_imp[true_li]) {
                    if (!assign_lit(imp, 1)) return false;
                }

                // 2-WL clauses watching false_li
                auto& wl = watches[false_li];
                size_t wi = 0, wout = 0;
                while (wi < wl.size()) {
                    int cid = wl[wi++];
                    Clause& cl = clauses[cid];
                    int* lits = lit_pool.data() + cl.offset;
                    if (lits[0] == false_li) std::swap(lits[0], lits[1]);
                    // Now lits[1] == false_li
                    int first = lits[0];
                    int fv = idx_var(first);
                    int fval = assign[fv];
                    if (fval != -1 && fval == idx_val(first)) {
                        wl[wout++] = cid; // satisfied
                        continue;
                    }
                    bool found = false;
                    for (int k = 2; k < cl.len; ++k) {
                        int lk = lits[k];
                        int kv = idx_var(lk);
                        int kval = assign[kv];
                        if (kval == -1 || kval == idx_val(lk)) {
                            std::swap(lits[1], lits[k]);
                            watches[lits[1]].push_back(cid);
                            found = true;
                            break;
                        }
                    }
                    if (found) continue;
                    wl[wout++] = cid;
                    if (fval == -1) {
                        if (!assign_lit(first, 1)) {
                            while (wi < wl.size()) wl[wout++] = wl[wi++];
                            wl.resize(wout);
                            return false;
                        }
                    } else {
                        conflict = 1;
                        while (wi < wl.size()) wl[wout++] = wl[wi++];
                        wl.resize(wout);
                        return false;
                    }
                }
                wl.resize(wout);

                // Trigger XOR3 / ITE / MAJ3 / AND2 gates touching v
                trigger_gates_for_var(v);
            }

            // 2. Drain newly merged UF component scan queue
            if (!conflict && uf_scan_head < uf_scan_q.size()) {
                UfScanItem item = uf_scan_q[uf_scan_head++];
                int x = item.start_node;
                for (int i = 0; i < item.count && !conflict; ++i) {
                    int nx = nxt[x];
                    if (assign[x] == -1) {
                        auto [rx, px] = find(x);
                        // Check static binary edges for same-root collapse: (x==sx v y==sy)
                        for (const auto& be : bin_by_var_e[x]) {
                            if (assign[be.other_v] != -1) continue;
                            auto [ry, py] = find(be.other_v);
                            if (rx == ry) {
                                uint8_t vx_req = px ^ be.s_self;
                                uint8_t vy_req = py ^ be.s_other;
                                if (vx_req == vy_req) {
                                    // Same literal twice -> unit!
                                    if (!uf_merge(rx, 0, vx_req, 2)) return false;
                                    break;
                                }
                            }
                        }
                        if (conflict) return false;
                        trigger_gates_for_var(x);
                    }
                    x = nx;
                }
            }
        }
        return !conflict;
    }

    bool apply_l0_closure() {
        for (int lit : raw_units) {
            if (!assign_lit(lit_idx(lit), 1)) return false;
        }
        for (int li : scc_units) {
            if (!assign_lit(li, 2)) return false;
        }
        for (const auto& [u, v, d] : static_eq2) {
            if (!uf_merge(u, v, static_cast<uint8_t>(d), 3)) return false;
        }
        return propagate();
    }

    struct Witness {
        std::string path;
        std::vector<int8_t> vals; // 1..nv
    };

    Witness load_witness(const std::string& path) const {
        Witness w;
        w.path = path;
        w.vals.assign(nv + 1, -1);
        std::ifstream fin(path);
        if (!fin) {
            std::cerr << "ERROR: cannot open witness " << path << "\n";
            return w;
        }
        std::string line;
        while (std::getline(fin, line)) {
            if (line.size() >= 2 && line[0] == 'v' && line[1] == ' ') {
                std::istringstream iss(line.substr(2));
                int lit;
                while (iss >> lit) {
                    if (lit == 0) break;
                    int v = lit_var(lit);
                    if (v >= 1 && v <= nv) w.vals[v] = (lit > 0) ? 1 : 0;
                }
            }
        }
        return w;
    }

    std::pair<int, int> check_state_against_witness(const Witness& w) const {
        int unit_bad = 0, uf_bad = 0;
        for (int v = 1; v <= nv; ++v) {
            if (w.vals[v] == -1) continue;
            if (assign[v] != -1 && assign[v] != w.vals[v]) unit_bad++;
            auto [r, p] = find(v);
            if (r != 0 && r != v && w.vals[r] != -1) {
                if ((w.vals[v] ^ w.vals[r]) != p) uf_bad++;
            }
        }
        return {unit_bad, uf_bad};
    }

    int largest_free_component() const {
        std::vector<int> cnt(nv + 1, 0);
        int mx = 0;
        for (int v = 1; v <= nv; ++v) {
            if (assign[v] != -1) continue;
            auto [r, p] = find(v);
            (void)p;
            if (r != 0) {
                int c = ++cnt[r];
                if (c > mx) mx = c;
            }
        }
        return mx;
    }
};

std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

int run_stage1(const std::string& cnf_path, const std::string& out_json,
               const std::vector<std::string>& wit_paths) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    Engine eng;
    if (!eng.load_dimacs(cnf_path)) return 2;
    auto t_load = clk::now();

    bool l0_ok = eng.apply_l0_closure();
    auto t_l0 = clk::now();

    std::vector<Engine::Witness> wits;
    for (const auto& wp : wit_paths) wits.push_back(eng.load_witness(wp));

    int l0_unit_bad = 0, l0_uf_bad = 0;
    if (l0_ok) {
        for (const auto& w : wits) {
            auto [ub, fb] = eng.check_state_against_witness(w);
            l0_unit_bad += ub;
            l0_uf_bad += fb;
        }
    }

    int l0_assigned = eng.nv - eng.unassigned_cnt;
    int l0_equiv_merges = eng.equiv_merges;
    int l0_free_comp = eng.free_comp_cnt;
    int l0_largest_comp = l0_ok ? eng.largest_free_component() : 0;

    std::vector<int> cand_vars;
    for (int v = 1; v <= eng.nv; ++v) {
        if (eng.assign[v] == -1) cand_vars.push_back(v);
    }

    struct ProbeRec {
        int v;
        int min_merges;
        int max_merges;
        int min_units;
        int max_units;
        int min_collapse;
        int min_free_comp_drop;
        int min_resid_free_comp;
        int n_common_units;
    };
    struct BackboneRec {
        int v;
        int forced_val; // 0 or 1
        int fail_src;   // 1=BCP, 2=UF_PARITY
        int pass;
    };

    std::vector<ProbeRec> prec;
    prec.reserve(cand_vars.size());
    std::vector<BackboneRec> bb_pass1;
    std::vector<int> stamp(eng.nv + 1, 0);
    std::vector<int8_t> val0(eng.nv + 1, -1);
    int cur_stamp = 0;
    bool unsat_proven = !l0_ok;
    int fl_bcp = 0, fl_uf = 0, fl_both = 0;
    long long total_probes = 0;

    if (l0_ok) {
        TrailMark base = eng.mark();
        for (int v : cand_vars) {
            if (eng.assign[v] != -1) continue;
            int du[2] = {0, 0}, dm[2] = {0, 0}, dfc[2] = {0, 0}, rfc[2] = {0, 0};
            int conf[2] = {0, 0};
            int common_u = 0;

            ++cur_stamp;
            for (int val = 0; val <= 1; ++val) {
                total_probes++;
                bool ok = eng.assign_var(v, static_cast<uint8_t>(val), 1) && eng.propagate();
                if (!ok) {
                    conf[val] = eng.conflict ? eng.conflict : 1;
                } else {
                    du[val] = static_cast<int>(eng.assign_trail.size() - base.assign_sz);
                    dm[val] = eng.equiv_merges - base.equiv_merges;
                    dfc[val] = base.free_comp_cnt - eng.free_comp_cnt;
                    rfc[val] = eng.free_comp_cnt;
                    if (val == 0) {
                        for (size_t i = base.assign_sz; i < eng.assign_trail.size(); ++i) {
                            int av = eng.assign_trail[i];
                            stamp[av] = cur_stamp;
                            val0[av] = eng.assign[av];
                        }
                    } else if (!conf[0]) {
                        for (size_t i = base.assign_sz; i < eng.assign_trail.size(); ++i) {
                            int av = eng.assign_trail[i];
                            if (stamp[av] == cur_stamp && val0[av] == eng.assign[av]) {
                                common_u++;
                            }
                        }
                    }
                }
                eng.rollback(base);
            }

            if (conf[0] && conf[1]) {
                unsat_proven = true;
                fl_both++;
                bb_pass1.push_back({v, -1, std::max(conf[0], conf[1]), 1});
            } else if (conf[0]) {
                bb_pass1.push_back({v, 1, conf[0], 1});
                if (conf[0] == 1) fl_bcp++; else fl_uf++;
            } else if (conf[1]) {
                bb_pass1.push_back({v, 0, conf[1], 1});
                if (conf[1] == 1) fl_bcp++; else fl_uf++;
            } else {
                prec.push_back({
                    v,
                    std::min(dm[0], dm[1]),
                    std::max(dm[0], dm[1]),
                    std::min(du[0], du[1]),
                    std::max(du[0], du[1]),
                    std::min(du[0] + dm[0], du[1] + dm[1]),
                    std::min(dfc[0], dfc[1]),
                    std::max(rfc[0], rfc[1]),
                    common_u
                });
            }
        }
    }
    auto t_p1 = clk::now();

    // Check Pass-1 backbone units against witnesses
    int bb_wit_bad = 0;
    for (const auto& b : bb_pass1) {
        if (b.forced_val < 0) continue;
        for (const auto& w : wits) {
            if (w.vals[b.v] != -1 && w.vals[b.v] != b.forced_val) bb_wit_bad++;
        }
    }

    // Commit Pass-1 backbone units and run iterative fixpoint (Pass 2, 3, ...)
    std::vector<BackboneRec> bb_all = bb_pass1;
    std::vector<int> pass_new_units;
    pass_new_units.push_back(static_cast<int>(bb_pass1.size()));
    int post_assigned = l0_assigned, post_equiv_merges = l0_equiv_merges, post_free_comp = l0_free_comp;
    if (l0_ok && !unsat_proven && !bb_pass1.empty()) {
        for (const auto& b : bb_pass1) {
            if (!eng.assign_var(b.v, static_cast<uint8_t>(b.forced_val), 2)) {
                unsat_proven = true;
                break;
            }
        }
        if (!unsat_proven && !eng.propagate()) unsat_proven = true;

        int pass = 2;
        while (!unsat_proven && pass <= 8) {
            TrailMark base = eng.mark();
            int found_this = 0;
            // Re-probe unassigned vars only while finding new units
            std::vector<int> newly;
            std::vector<BackboneRec> nb;
            for (int v : cand_vars) {
                if (eng.assign[v] != -1) continue;
                int conf[2] = {0, 0};
                for (int val = 0; val <= 1; ++val) {
                    bool ok = eng.assign_var(v, static_cast<uint8_t>(val), 1) && eng.propagate();
                    if (!ok) conf[val] = eng.conflict ? eng.conflict : 1;
                    eng.rollback(base);
                }
                if (conf[0] && conf[1]) { unsat_proven = true; break; }
                if (conf[0]) { nb.push_back({v, 1, conf[0], pass}); found_this++; }
                else if (conf[1]) { nb.push_back({v, 0, conf[1], pass}); found_this++; }
            }
            pass_new_units.push_back(found_this);
            if (found_this == 0 || unsat_proven) break;
            for (const auto& b : nb) {
                bb_all.push_back(b);
                if (!eng.assign_var(b.v, static_cast<uint8_t>(b.forced_val), 2)) {
                    unsat_proven = true; break;
                }
            }
            if (!unsat_proven && !eng.propagate()) unsat_proven = true;
            pass++;
        }
        post_assigned = eng.nv - eng.unassigned_cnt;
        post_equiv_merges = eng.equiv_merges;
        post_free_comp = eng.free_comp_cnt;
    }

    int bb_all_wit_bad = 0;
    int post_uf_bad = 0;
    if (!unsat_proven) {
        for (const auto& w : wits) {
            auto [ub, fb] = eng.check_state_against_witness(w);
            bb_all_wit_bad += ub;
            post_uf_bad += fb;
        }
    }
    auto t_end = clk::now();

    // Sort top-64 by percolation_score (min_merges) AND by min_collapse (min(du+dm))
    // Build BOTH raw lists AND UF-root-deduplicated (distinct equivalence class) lists!
    auto root_of = [&](int v) -> int {
        return eng.find(v).first;
    };
    auto dedup_by_uf_root = [&](const std::vector<ProbeRec>& src, bool require_merge) -> std::vector<ProbeRec> {
        std::vector<ProbeRec> out;
        std::unordered_set<int> seen_r;
        for (const auto& r : src) {
            if (require_merge && r.min_merges <= 0) continue;
            int rt = root_of(r.v);
            if (seen_r.insert(rt).second) out.push_back(r);
            if (out.size() >= 64) break;
        }
        return out;
    };

    std::vector<ProbeRec> top_merges = prec;
    std::sort(top_merges.begin(), top_merges.end(), [](const ProbeRec& a, const ProbeRec& b) {
        if (a.min_merges != b.min_merges) return a.min_merges > b.min_merges;
        if (a.min_collapse != b.min_collapse) return a.min_collapse > b.min_collapse;
        if (a.min_units != b.min_units) return a.min_units > b.min_units;
        return a.v < b.v;
    });
    std::vector<ProbeRec> top_collapse = prec;
    std::sort(top_collapse.begin(), top_collapse.end(), [](const ProbeRec& a, const ProbeRec& b) {
        if (a.min_collapse != b.min_collapse) return a.min_collapse > b.min_collapse;
        if (a.min_merges != b.min_merges) return a.min_merges > b.min_merges;
        return a.v < b.v;
    });
    std::vector<ProbeRec> top_distinct_merges = dedup_by_uf_root(top_merges, false);
    std::vector<ProbeRec> top_distinct_collapse = dedup_by_uf_root(top_collapse, false);
    std::vector<ProbeRec> top_distinct_merge_ge1 = dedup_by_uf_root(top_collapse, true);

    // Save backbone units file for shaman_v27_pgo --implied verification
    std::string units_path = out_json + ".units.txt";
    {
        std::ofstream uf(units_path);
        for (const auto& b : bb_all) {
            if (b.forced_val >= 0) uf << make_lit(b.v, b.forced_val) << " 0\n";
        }
    }

    // Write JSON
    std::ofstream jf(out_json);
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    jf << "{\n";
    jf << "  \"cnf\": \"" << json_escape(cnf_path) << "\",\n";
    jf << "  \"nv\": " << eng.nv << ",\n";
    jf << "  \"nc_raw\": " << eng.nc_raw << ",\n";
    jf << "  \"cl_hist_0_to_7p\": [";
    for (int i = 0; i < 8; ++i) jf << (i ? ", " : "") << eng.cl_hist[i];
    jf << "],\n";
    jf << "  \"gates\": {\n";
    jf << "    \"bin_clauses_dedup\": " << eng.bin_clauses.size() << ",\n";
    jf << "    \"static_eq2_and_scc\": " << eng.static_eq2.size() << ",\n";
    jf << "    \"bin_scc_extra_edges\": " << eng.n_bin_scc_edges << ",\n";
    jf << "    \"scc_failed_units\": " << eng.scc_units.size() << ",\n";
    jf << "    \"xor3\": " << eng.xor3s.size() << ",\n";
    jf << "    \"ite_ch\": " << eng.ites.size() << ",\n";
    jf << "    \"maj3\": " << eng.majs.size() << ",\n";
    jf << "    \"and2\": " << eng.ands.size() << "\n";
    jf << "  },\n";
    jf << "  \"timing_ms\": {\n";
    jf << "    \"load_extract\": " << ms(t0, t_load) << ",\n";
    jf << "    \"l0_closure\": " << ms(t_load, t_l0) << ",\n";
    jf << "    \"pass1_fl_uf\": " << ms(t_l0, t_p1) << ",\n";
    jf << "    \"total\": " << ms(t0, t_end) << "\n";
    jf << "  },\n";
    jf << "  \"l0\": {\n";
    jf << "    \"ok\": " << (l0_ok ? "true" : "false") << ",\n";
    jf << "    \"raw_units\": " << eng.raw_units.size() << ",\n";
    jf << "    \"assigned_units\": " << l0_assigned << ",\n";
    jf << "    \"equiv_merges\": " << l0_equiv_merges << ",\n";
    jf << "    \"free_components\": " << l0_free_comp << ",\n";
    jf << "    \"largest_free_component\": " << l0_largest_comp << ",\n";
    jf << "    \"unassigned\": " << (eng.nv - l0_assigned) << ",\n";
    jf << "    \"witness_count\": " << wits.size() << ",\n";
    jf << "    \"witness_unit_bad\": " << l0_unit_bad << ",\n";
    jf << "    \"witness_uf_bad\": " << l0_uf_bad << "\n";
    jf << "  },\n";
    jf << "  \"fl_uf\": {\n";
    jf << "    \"vars_probed\": " << cand_vars.size() << ",\n";
    jf << "    \"total_branch_probes\": " << total_probes << ",\n";
    jf << "    \"unsat_proven\": " << (unsat_proven ? "true" : "false") << ",\n";
    jf << "    \"pass1_backbone_units\": " << bb_pass1.size() << ",\n";
    jf << "    \"pass1_by_bcp_conflict\": " << fl_bcp << ",\n";
    jf << "    \"pass1_by_uf_parity_conflict\": " << fl_uf << ",\n";
    jf << "    \"pass1_both_conflict\": " << fl_both << ",\n";
    jf << "    \"pass1_witness_bad\": " << bb_wit_bad << ",\n";
    jf << "    \"fixpoint_new_units_by_pass\": [";
    for (size_t i = 0; i < pass_new_units.size(); ++i) jf << (i ? ", " : "") << pass_new_units[i];
    jf << "],\n";
    jf << "    \"fixpoint_total_new_backbone_units\": " << bb_all.size() << ",\n";
    jf << "    \"post_closure_assigned_units\": " << post_assigned << ",\n";
    jf << "    \"post_closure_equiv_merges\": " << post_equiv_merges << ",\n";
    jf << "    \"post_closure_free_components\": " << post_free_comp << ",\n";
    jf << "    \"post_closure_witness_unit_bad\": " << bb_all_wit_bad << ",\n";
    jf << "    \"post_closure_witness_uf_bad\": " << post_uf_bad << ",\n";
    jf << "    \"units_file\": \"" << json_escape(units_path) << "\"\n";
    jf << "  },\n";

    // Also save all pass1 backbone units in a sidecar? We already put them in JSON below!
    auto emit_top = [&](const char* key, const std::vector<ProbeRec>& vec) {
        int lim = std::min<int>(32, static_cast<int>(vec.size()));
        jf << "  \"" << key << "\": [\n";
        for (int i = 0; i < lim; ++i) {
            const auto& r = vec[i];
            jf << "    {\"v\": " << r.v
               << ", \"uf_root\": " << root_of(r.v)
               << ", \"name\": \"" << json_escape(eng.var_label(r.v)) << "\""
               << ", \"min_merges\": " << r.min_merges
               << ", \"max_merges\": " << r.max_merges
               << ", \"min_units\": " << r.min_units
               << ", \"max_units\": " << r.max_units
               << ", \"min_collapse\": " << r.min_collapse
               << ", \"min_free_comp_drop\": " << r.min_free_comp_drop
               << ", \"max_resid_free_comp\": " << r.min_resid_free_comp
               << ", \"common_units\": " << r.n_common_units
               << "}" << (i + 1 < lim ? "," : "") << "\n";
        }
        jf << "  ],\n";
    };
    emit_top("top32_by_min_merges", top_merges);
    emit_top("top32_by_min_collapse", top_collapse);
    emit_top("top32_distinct_uf_by_min_merges", top_distinct_merges);
    emit_top("top32_distinct_uf_by_min_collapse", top_distinct_collapse);
    emit_top("top32_distinct_uf_merge_ge1_by_collapse", top_distinct_merge_ge1);

    jf << "  \"backbone_all\": [\n";
    for (size_t i = 0; i < bb_all.size(); ++i) {
        const auto& b = bb_all[i];
        jf << "    {\"lit\": " << (b.forced_val >= 0 ? make_lit(b.v, b.forced_val) : 0)
           << ", \"name\": \"" << json_escape(eng.var_label(b.v)) << "\""
           << ", \"src\": \"" << (b.fail_src == 1 ? "BCP" : "UF_PARITY") << "\""
           << ", \"pass\": " << b.pass
           << "}" << (i + 1 < bb_all.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";

    std::cout << "STAGE1 " << cnf_path
              << " nv=" << eng.nv
              << " l0_units=" << l0_assigned
              << " l0_merges=" << l0_equiv_merges
              << " l0_comp=" << l0_free_comp
              << " l0_maxc=" << l0_largest_comp
              << " gates(xor3=" << eng.xor3s.size() << ",ite=" << eng.ites.size()
              << ",maj=" << eng.majs.size() << ",and=" << eng.ands.size() << ")"
              << " fl_bb_p1=" << bb_pass1.size() << "(bcp=" << fl_bcp << ",uf=" << fl_uf << ")"
              << " fl_bb_all=" << bb_all.size()
              << " post_units=" << post_assigned
              << " post_merges=" << post_equiv_merges
              << " wit_bad=" << (l0_unit_bad + l0_uf_bad + bb_wit_bad + bb_all_wit_bad + post_uf_bad)
              << " time_ms=" << ms(t0, t_end) << "\n";
    return 0;
}

int run_score_cubes(const std::string& cnf_path, const std::string& out_json,
                    const std::vector<int>& bits, int k, int n_samples, uint64_t seed,
                    bool commit_backbone, int include_all_k_if_small) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    Engine eng;
    if (!eng.load_dimacs(cnf_path)) return 2;
    if (!eng.apply_l0_closure()) {
        std::cerr << "ERROR: L0 UNSAT in score_cubes\n";
        return 3;
    }

    int bb_committed = 0;
    if (commit_backbone) {
        TrailMark base = eng.mark();
        std::vector<std::pair<int, int>> found;
        for (int v = 1; v <= eng.nv; ++v) {
            if (eng.assign[v] != -1) continue;
            int conf[2] = {0, 0};
            for (int val = 0; val <= 1; ++val) {
                bool ok = eng.assign_var(v, static_cast<uint8_t>(val), 1) && eng.propagate();
                if (!ok) conf[val] = eng.conflict ? eng.conflict : 1;
                eng.rollback(base);
            }
            if (conf[0] && conf[1]) { std::cerr << "UNSAT during bb commit\n"; return 3; }
            if (conf[0]) found.push_back({v, 1});
            else if (conf[1]) found.push_back({v, 0});
        }
        for (const auto& [v, fv] : found) {
            if (!eng.assign_var(v, static_cast<uint8_t>(fv), 2)) return 3;
            bb_committed++;
        }
        if (!eng.propagate()) return 3;
    }

    // Filter bits to unassigned vars (dedup)
    std::vector<int> pool;
    std::unordered_set<int> seen_b;
    for (int v : bits) {
        if (v >= 1 && v <= eng.nv && eng.assign[v] == -1 && seen_b.insert(v).second) {
            pool.push_back(v);
        }
    }
    if (static_cast<int>(pool.size()) < k) {
        std::cerr << "ERROR: pool size " << pool.size() << " < k=" << k << "\n";
        return 4;
    }

    TrailMark base = eng.mark();
    int base_free_comp = eng.free_comp_cnt;
    int base_unassigned = eng.unassigned_cnt;

    struct CubeRec {
        std::vector<int> lits;
        bool alive;
        int dead_src; // 0=alive, 1=BCP, 2=UF_PARITY
        int delta_units;
        int delta_merges;
        int collapse;
        int resid_free_comp;
        int resid_unassigned;
        int free_comp_drop;
    };

    std::mt19937_64 rng(seed);
    std::vector<CubeRec> cubes;
    cubes.reserve(n_samples);
    std::unordered_set<std::string> seen_cubes;
    auto t_sc0 = clk::now();

    std::vector<int> perm(pool.size());
    std::iota(perm.begin(), perm.end(), 0);

    int attempts = 0;
    int dead_bcp = 0, dead_uf = 0;
    if (include_all_k_if_small && k == static_cast<int>(pool.size()) && k <= 12) {
        int total = 1 << k;
        for (int m = 0; m < total; ++m) {
            CubeRec cr;
            cr.lits.reserve(k);
            for (int i = 0; i < k; ++i) cr.lits.push_back(make_lit(pool[i], (m >> i) & 1));
            bool ok = true;
            for (int li : cr.lits) {
                if (!eng.assign_lit(lit_idx(li), 1)) { ok = false; break; }
            }
            if (ok) ok = eng.propagate();
            cr.alive = ok;
            cr.dead_src = ok ? 0 : (eng.conflict == 1 ? 1 : 2);
            if (!ok) {
                if (cr.dead_src == 1) dead_bcp++; else dead_uf++;
                cr.delta_units = 0; cr.delta_merges = 0; cr.collapse = 0;
                cr.resid_free_comp = base_free_comp; cr.resid_unassigned = base_unassigned; cr.free_comp_drop = 0;
            } else {
                cr.delta_units = static_cast<int>(eng.assign_trail.size() - base.assign_sz);
                cr.delta_merges = eng.equiv_merges - base.equiv_merges;
                cr.collapse = cr.delta_units + cr.delta_merges;
                cr.resid_free_comp = eng.free_comp_cnt;
                cr.resid_unassigned = eng.unassigned_cnt;
                cr.free_comp_drop = base_free_comp - eng.free_comp_cnt;
            }
            eng.rollback(base);
            cubes.push_back(std::move(cr));
        }
    } else {
        while (static_cast<int>(cubes.size()) < n_samples && attempts < n_samples * 10) {
            attempts++;
            // Partial Fisher-Yates to pick k distinct indices
            for (int i = 0; i < k; ++i) {
                std::uniform_int_distribution<int> d(i, static_cast<int>(perm.size()) - 1);
                std::swap(perm[i], perm[d(rng)]);
            }
            std::vector<int> chosen(perm.begin(), perm.begin() + k);
            std::sort(chosen.begin(), chosen.end());
            CubeRec cr;
            cr.lits.reserve(k);
            std::string key;
            for (int idx : chosen) {
                int val = static_cast<int>(rng() & 1ULL);
                int lit = make_lit(pool[idx], val);
                cr.lits.push_back(lit);
                key += std::to_string(lit) + ",";
            }
            if (!seen_cubes.insert(key).second) continue;
            bool ok = true;
            for (int li : cr.lits) {
                if (!eng.assign_lit(lit_idx(li), 1)) { ok = false; break; }
            }
            if (ok) ok = eng.propagate();
            cr.alive = ok;
            cr.dead_src = ok ? 0 : (eng.conflict == 1 ? 1 : 2);
            if (!ok) {
                if (cr.dead_src == 1) dead_bcp++; else dead_uf++;
                cr.delta_units = 0; cr.delta_merges = 0; cr.collapse = 0;
                cr.resid_free_comp = base_free_comp; cr.resid_unassigned = base_unassigned; cr.free_comp_drop = 0;
            } else {
                cr.delta_units = static_cast<int>(eng.assign_trail.size() - base.assign_sz);
                cr.delta_merges = eng.equiv_merges - base.equiv_merges;
                cr.collapse = cr.delta_units + cr.delta_merges;
                cr.resid_free_comp = eng.free_comp_cnt;
                cr.resid_unassigned = eng.unassigned_cnt;
                cr.free_comp_drop = base_free_comp - eng.free_comp_cnt;
            }
            eng.rollback(base);
            cubes.push_back(std::move(cr));
        }
    }
    auto t_sc1 = clk::now();

    std::vector<const CubeRec*> alive;
    for (const auto& c : cubes) if (c.alive) alive.push_back(&c);
    std::sort(alive.begin(), alive.end(), [](const CubeRec* a, const CubeRec* b) {
        if (a->collapse != b->collapse) return a->collapse > b->collapse;
        if (a->delta_merges != b->delta_merges) return a->delta_merges > b->delta_merges;
        return a->resid_free_comp < b->resid_free_comp;
    });

    // Build uniform random sample of surviving cubes (independent RNG)
    std::vector<const CubeRec*> rand_alive = alive;
    std::mt19937_64 rrng(seed ^ 0xA5A55A5A12345678ULL);
    std::shuffle(rand_alive.begin(), rand_alive.end(), rrng);

    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    int n_tot = static_cast<int>(cubes.size());
    int n_dead = dead_bcp + dead_uf;
    int n_alive = static_cast<int>(alive.size());
    double prune_pct = n_tot ? (100.0 * n_dead / n_tot) : 0.0;
    double us_per_cube = n_tot ? (1000.0 * ms(t_sc0, t_sc1) / n_tot) : 0.0;

    auto emit_list = [&](std::ofstream& jf, const char* key, const std::vector<const CubeRec*>& vec, int start, int count) {
        jf << "  \"" << key << "\": [\n";
        int end = std::min<int>(static_cast<int>(vec.size()), start + count);
        for (int i = start; i < end; ++i) {
            const auto* c = vec[i];
            jf << "    {\"rank\": " << i
               << ", \"collapse\": " << c->collapse
               << ", \"delta_units\": " << c->delta_units
               << ", \"delta_merges\": " << c->delta_merges
               << ", \"resid_free_comp\": " << c->resid_free_comp
               << ", \"resid_unassigned\": " << c->resid_unassigned
               << ", \"free_comp_drop\": " << c->free_comp_drop
               << ", \"lits\": [";
            for (size_t j = 0; j < c->lits.size(); ++j) jf << (j ? ", " : "") << c->lits[j];
            jf << "]}" << (i + 1 < end ? "," : "") << "\n";
        }
        jf << "  ]";
    };

    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"cnf\": \"" << json_escape(cnf_path) << "\",\n";
    jf << "  \"k\": " << k << ",\n";
    jf << "  \"pool_size\": " << pool.size() << ",\n";
    jf << "  \"bb_committed\": " << bb_committed << ",\n";
    jf << "  \"base_unassigned\": " << base_unassigned << ",\n";
    jf << "  \"base_free_comp\": " << base_free_comp << ",\n";
    jf << "  \"n_sampled\": " << n_tot << ",\n";
    jf << "  \"n_dead\": " << n_dead << ",\n";
    jf << "  \"n_dead_bcp\": " << dead_bcp << ",\n";
    jf << "  \"n_dead_uf_parity\": " << dead_uf << ",\n";
    jf << "  \"n_alive\": " << n_alive << ",\n";
    jf << "  \"prune_pct\": " << prune_pct << ",\n";
    jf << "  \"score_ms\": " << ms(t_sc0, t_sc1) << ",\n";
    jf << "  \"us_per_cube\": " << us_per_cube << ",\n";
    jf << "  \"collapse_stats\": {\n";
    if (n_alive > 0) {
        jf << "    \"max\": " << alive.front()->collapse << ",\n";
        jf << "    \"p90\": " << alive[n_alive / 10]->collapse << ",\n";
        jf << "    \"median\": " << alive[n_alive / 2]->collapse << ",\n";
        jf << "    \"p10\": " << alive[(9 * n_alive) / 10]->collapse << ",\n";
        jf << "    \"min\": " << alive.back()->collapse << ",\n";
        jf << "    \"max_delta_merges\": " << (*std::max_element(alive.begin(), alive.end(),
            [](const CubeRec* a, const CubeRec* b){ return a->delta_merges < b->delta_merges; }))->delta_merges << ",\n";
        jf << "    \"median_delta_merges\": " << alive[n_alive / 2]->delta_merges << ",\n";
        jf << "    \"min_resid_free_comp\": " << (*std::min_element(alive.begin(), alive.end(),
            [](const CubeRec* a, const CubeRec* b){ return a->resid_free_comp < b->resid_free_comp; }))->resid_free_comp << "\n";
    } else {
        jf << "    \"max\": 0\n";
    }
    jf << "  },\n";
    emit_list(jf, "top16", alive, 0, 16); jf << ",\n";
    int mid_start = std::max(0, n_alive / 2 - 6);
    emit_list(jf, "mid12", alive, mid_start, 12); jf << ",\n";
    emit_list(jf, "rand12", rand_alive, 0, 12); jf << "\n";
    jf << "}\n";

    std::cout << "SCORE_CUBES k=" << k << " pool=" << pool.size()
              << " n=" << n_tot << " dead=" << n_dead
              << "(" << prune_pct << "%, bcp=" << dead_bcp << ", uf=" << dead_uf << ")"
              << " alive=" << n_alive
              << " max_col=" << (n_alive ? alive.front()->collapse : 0)
              << " med_col=" << (n_alive ? alive[n_alive / 2]->collapse : 0)
              << " min_col=" << (n_alive ? alive.back()->collapse : 0)
              << " us/cube=" << us_per_cube << " total_ms=" << ms(t0, t_sc1) << "\n";
    return 0;
}

struct DistillClause {
    std::vector<int> lits;
    int len;
    uint32_t vmask;
    uint32_t rval;
    int direct_fail; // 0=case_split_only, 1=BCP, 2=UF_PARITY
    int covered_dead;
    int uf_dead_in_subcube;
};

struct DistillBlockResult {
    std::string label;
    std::vector<int> vars;
    std::vector<std::string> var_names;
    int k = 0;
    int n_total = 0;
    int n_dead = 0;
    int n_dead_bcp = 0;
    int n_dead_uf = 0;
    int n_alive = 0;
    bool unsat_proven = false;
    double enum_ms = 0.0;
    double qm_ms = 0.0;
    double us_per_cube = 0.0;
    std::array<int, 5> all_primes_by_len = {0, 0, 0, 0, 0};
    std::array<int, 5> cover_by_len = {0, 0, 0, 0, 0};
    int dead_covered_by_all_primes = 0;
    int dead_covered_by_cover = 0;
    int direct_bcp = 0;
    int direct_uf = 0;
    int case_split_only = 0;
    int wit_bad_clauses = 0;
    std::vector<DistillClause> cover_clauses;
};

DistillBlockResult distill_one_block(Engine& eng, const TrailMark& base,
                                     const std::string& label,
                                     const std::vector<int>& vars,
                                     int max_len,
                                     const std::vector<Engine::Witness>& wits) {
    using clk = std::chrono::steady_clock;
    DistillBlockResult res;
    res.label = label;
    res.vars = vars;
    res.k = static_cast<int>(vars.size());
    for (int v : vars) res.var_names.push_back(eng.var_label(v));
    const int k = res.k;
    if (k <= 0 || k > 16) return res;
    const uint32_t total = 1u << k;
    res.n_total = static_cast<int>(total);

    std::vector<uint8_t> dead_src(total, 0); // 0=alive, 1=BCP, 2=UF_PARITY
    std::vector<uint32_t> alive_masks;
    std::vector<uint32_t> dead_masks;

    auto t0 = clk::now();
    for (uint32_t m = 0; m < total; ++m) {
        bool ok = true;
        for (int i = 0; i < k; ++i) {
            int val = (m >> i) & 1;
            if (!eng.assign_var(vars[i], static_cast<uint8_t>(val), 1)) {
                ok = false;
                break;
            }
        }
        if (ok) ok = eng.propagate();
        if (!ok) {
            uint8_t ds = (eng.conflict == 1) ? 1 : 2;
            dead_src[m] = ds;
            if (ds == 1) res.n_dead_bcp++; else res.n_dead_uf++;
            dead_masks.push_back(m);
        } else {
            alive_masks.push_back(m);
        }
        eng.rollback(base);
    }
    auto t1 = clk::now();
    res.n_dead = res.n_dead_bcp + res.n_dead_uf;
    res.n_alive = static_cast<int>(alive_masks.size());
    res.enum_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    res.us_per_cube = total ? (1000.0 * res.enum_ms / total) : 0.0;

    if (res.n_alive == 0) {
        res.unsat_proven = true;
        return res;
    }

    // Build bitsets over alive_masks if needed (fast for large n_alive)
    const bool use_bs = (alive_masks.size() > 256);
    const size_t n_words = (alive_masks.size() + 63) / 64;
    std::vector<std::vector<uint64_t>> pos_bs, neg_bs;
    if (use_bs) {
        pos_bs.assign(k, std::vector<uint64_t>(n_words, 0));
        neg_bs.assign(k, std::vector<uint64_t>(n_words, 0));
        for (size_t idx = 0; idx < alive_masks.size(); ++idx) {
            uint32_t am = alive_masks[idx];
            size_t wi = idx >> 6;
            uint64_t bit = 1ULL << (idx & 63);
            for (int i = 0; i < k; ++i) {
                if ((am >> i) & 1u) pos_bs[i][wi] |= bit;
                else neg_bs[i][wi] |= bit;
            }
        }
    }

    auto has_alive_1 = [&](int i, int vi) -> bool {
        if (!use_bs) {
            uint32_t vm = 1u << i, rv = static_cast<uint32_t>(vi) << i;
            for (uint32_t am : alive_masks) if ((am & vm) == rv) return true;
            return false;
        }
        const auto& b = vi ? pos_bs[i] : neg_bs[i];
        for (size_t w = 0; w < n_words; ++w) if (b[w]) return true;
        return false;
    };
    auto has_alive_2 = [&](int i, int vi, int j, int vj) -> bool {
        if (!use_bs) {
            uint32_t vm = (1u << i) | (1u << j);
            uint32_t rv = (static_cast<uint32_t>(vi) << i) | (static_cast<uint32_t>(vj) << j);
            for (uint32_t am : alive_masks) if ((am & vm) == rv) return true;
            return false;
        }
        const auto& b0 = vi ? pos_bs[i] : neg_bs[i];
        const auto& b1 = vj ? pos_bs[j] : neg_bs[j];
        for (size_t w = 0; w < n_words; ++w) if (b0[w] & b1[w]) return true;
        return false;
    };
    auto has_alive_3 = [&](int i, int vi, int j, int vj, int l, int vl) -> bool {
        if (!use_bs) {
            uint32_t vm = (1u << i) | (1u << j) | (1u << l);
            uint32_t rv = (static_cast<uint32_t>(vi) << i) | (static_cast<uint32_t>(vj) << j) |
                          (static_cast<uint32_t>(vl) << l);
            for (uint32_t am : alive_masks) if ((am & vm) == rv) return true;
            return false;
        }
        const auto& b0 = vi ? pos_bs[i] : neg_bs[i];
        const auto& b1 = vj ? pos_bs[j] : neg_bs[j];
        const auto& b2 = vl ? pos_bs[l] : neg_bs[l];
        for (size_t w = 0; w < n_words; ++w) if (b0[w] & b1[w] & b2[w]) return true;
        return false;
    };
    auto has_alive_4 = [&](int i, int vi, int j, int vj, int l, int vl, int r, int vr) -> bool {
        if (!use_bs) {
            uint32_t vm = (1u << i) | (1u << j) | (1u << l) | (1u << r);
            uint32_t rv = (static_cast<uint32_t>(vi) << i) | (static_cast<uint32_t>(vj) << j) |
                          (static_cast<uint32_t>(vl) << l) | (static_cast<uint32_t>(vr) << r);
            for (uint32_t am : alive_masks) if ((am & vm) == rv) return true;
            return false;
        }
        const auto& b0 = vi ? pos_bs[i] : neg_bs[i];
        const auto& b1 = vj ? pos_bs[j] : neg_bs[j];
        const auto& b2 = vl ? pos_bs[l] : neg_bs[l];
        const auto& b3 = vr ? pos_bs[r] : neg_bs[r];
        for (size_t w = 0; w < n_words; ++w) if (b0[w] & b1[w] & b2[w] & b3[w]) return true;
        return false;
    };

    // Exact level-by-level Quine-McCluskey prime implicate extraction (len 1..max_len)
    struct RawPrime {
        int len;
        uint32_t vmask;
        uint32_t rval;
        std::vector<int> lits; // clause lits: forbidding (m & vmask == rval)
    };
    std::vector<RawPrime> primes;
    std::array<std::vector<uint8_t>, 2> d1;
    d1[0].assign(k, 0); d1[1].assign(k, 0);
    // Flat lookup tables for subsumption checking (k <= 16 -> max 16*16*4=1024, 16^3*8=32768)
    std::vector<uint8_t> d2(k * k * 4, 0);
    auto idx2 = [k](int i, int j, int vi, int vj) {
        return (((i * k) + j) << 2) | (vi << 1) | vj;
    };
    std::vector<uint8_t> d3;
    auto idx3 = [](int i, int j, int l, int vi, int vj, int vl, int k_) {
        return (((((i * k_) + j) * k_) + l) << 3) | (vi << 2) | (vj << 1) | vl;
    };
    if (max_len >= 4) d3.assign(k * k * k * 8, 0);

    // w = 1
    if (max_len >= 1) {
        for (int i = 0; i < k; ++i) {
            for (int vi = 0; vi <= 1; ++vi) {
                if (!has_alive_1(i, vi)) {
                    d1[vi][i] = 1;
                    uint32_t vm = 1u << i;
                    uint32_t rv = static_cast<uint32_t>(vi) << i;
                    primes.push_back({1, vm, rv, {make_lit(vars[i], 1 - vi)}});
                    res.all_primes_by_len[1]++;
                }
            }
        }
    }
    // w = 2
    if (max_len >= 2) {
        for (int i = 0; i < k; ++i) {
            for (int j = i + 1; j < k; ++j) {
                for (int vi = 0; vi <= 1; ++vi) {
                    if (d1[vi][i]) continue;
                    for (int vj = 0; vj <= 1; ++vj) {
                        if (d1[vj][j]) continue;
                        if (!has_alive_2(i, vi, j, vj)) {
                            d2[idx2(i, j, vi, vj)] = 1;
                            uint32_t vm = (1u << i) | (1u << j);
                            uint32_t rv = (static_cast<uint32_t>(vi) << i) | (static_cast<uint32_t>(vj) << j);
                            primes.push_back({2, vm, rv, {
                                make_lit(vars[i], 1 - vi),
                                make_lit(vars[j], 1 - vj)
                            }});
                            res.all_primes_by_len[2]++;
                        }
                    }
                }
            }
        }
    }
    // w = 3
    if (max_len >= 3) {
        for (int i = 0; i < k; ++i) {
            for (int j = i + 1; j < k; ++j) {
                for (int l = j + 1; l < k; ++l) {
                    for (int p = 0; p < 8; ++p) {
                        int vi = (p >> 2) & 1, vj = (p >> 1) & 1, vl = p & 1;
                        if (d1[vi][i] || d1[vj][j] || d1[vl][l]) continue;
                        if (d2[idx2(i, j, vi, vj)] || d2[idx2(i, l, vi, vl)] || d2[idx2(j, l, vj, vl)]) continue;
                        if (!has_alive_3(i, vi, j, vj, l, vl)) {
                            if (max_len >= 4) d3[idx3(i, j, l, vi, vj, vl, k)] = 1;
                            uint32_t vm = (1u << i) | (1u << j) | (1u << l);
                            uint32_t rv = (static_cast<uint32_t>(vi) << i) |
                                          (static_cast<uint32_t>(vj) << j) |
                                          (static_cast<uint32_t>(vl) << l);
                            primes.push_back({3, vm, rv, {
                                make_lit(vars[i], 1 - vi),
                                make_lit(vars[j], 1 - vj),
                                make_lit(vars[l], 1 - vl)
                            }});
                            res.all_primes_by_len[3]++;
                        }
                    }
                }
            }
        }
    }
    // w = 4
    if (max_len >= 4) {
        for (int i = 0; i < k; ++i) {
            for (int j = i + 1; j < k; ++j) {
                for (int l = j + 1; l < k; ++l) {
                    for (int r = l + 1; r < k; ++r) {
                        for (int p = 0; p < 16; ++p) {
                            int vi = (p >> 3) & 1, vj = (p >> 2) & 1, vl = (p >> 1) & 1, vr = p & 1;
                            if (d1[vi][i] || d1[vj][j] || d1[vl][l] || d1[vr][r]) continue;
                            if (d2[idx2(i, j, vi, vj)] || d2[idx2(i, l, vi, vl)] || d2[idx2(i, r, vi, vr)] ||
                                d2[idx2(j, l, vj, vl)] || d2[idx2(j, r, vj, vr)] || d2[idx2(l, r, vl, vr)]) continue;
                            if (d3[idx3(i, j, l, vi, vj, vl, k)] || d3[idx3(i, j, r, vi, vj, vr, k)] ||
                                d3[idx3(i, l, r, vi, vl, vr, k)] || d3[idx3(j, l, r, vj, vl, vr, k)]) continue;
                            if (!has_alive_4(i, vi, j, vj, l, vl, r, vr)) {
                                uint32_t vm = (1u << i) | (1u << j) | (1u << l) | (1u << r);
                                uint32_t rv = (static_cast<uint32_t>(vi) << i) |
                                              (static_cast<uint32_t>(vj) << j) |
                                              (static_cast<uint32_t>(vl) << l) |
                                              (static_cast<uint32_t>(vr) << r);
                                primes.push_back({4, vm, rv, {
                                    make_lit(vars[i], 1 - vi),
                                    make_lit(vars[j], 1 - vj),
                                    make_lit(vars[l], 1 - vl),
                                    make_lit(vars[r], 1 - vr)
                                }});
                                res.all_primes_by_len[4]++;
                            }
                        }
                    }
                }
            }
        }
    }

    // Build bitset over dead_masks to compute exact coverage & greedy minimal cover (preferring shorter clauses first!)
    const size_t nd = dead_masks.size();
    const size_t dw = (nd + 63) / 64;
    std::vector<uint64_t> union_cov(dw, 0);
    std::vector<std::vector<uint64_t>> p_cov(primes.size());
    std::vector<uint64_t> rem_dead(dw, 0);
    for (size_t di = 0; di < nd; ++di) rem_dead[di >> 6] |= 1ULL << (di & 63);

    // Precompute index lookup for fast dead-mask marking (only iterate prime's matching subcube if small, else scan dead_masks)
    // Actually scan dead_masks using bitset per variable!
    std::vector<std::vector<uint64_t>> d_pos_bs(k, std::vector<uint64_t>(dw, 0));
    std::vector<std::vector<uint64_t>> d_neg_bs(k, std::vector<uint64_t>(dw, 0));
    std::vector<uint64_t> d_uf_bs(dw, 0);
    for (size_t di = 0; di < nd; ++di) {
        uint32_t dm = dead_masks[di];
        size_t wi = di >> 6;
        uint64_t bit = 1ULL << (di & 63);
        if (dead_src[dm] == 2) d_uf_bs[wi] |= bit;
        for (int i = 0; i < k; ++i) {
            if ((dm >> i) & 1u) d_pos_bs[i][wi] |= bit;
            else d_neg_bs[i][wi] |= bit;
        }
    }
    for (size_t pi = 0; pi < primes.size(); ++pi) {
        const auto& pr = primes[pi];
        p_cov[pi].assign(dw, ~0ULL);
        if (nd & 63) p_cov[pi].back() = (1ULL << (nd & 63)) - 1ULL;
        for (int i = 0; i < k; ++i) {
            if ((pr.vmask >> i) & 1u) {
                const auto& b = ((pr.rval >> i) & 1u) ? d_pos_bs[i] : d_neg_bs[i];
                for (size_t w = 0; w < dw; ++w) p_cov[pi][w] &= b[w];
            }
        }
        for (size_t w = 0; w < dw; ++w) {
            union_cov[w] |= p_cov[pi][w];
        }
    }
    for (size_t w = 0; w < dw; ++w) res.dead_covered_by_all_primes += __builtin_popcountll(union_cov[w]);

    // Greedy shortest-first set cover: iterate w=1, then w=2, w=3, w=4, greedily picking max newly-covered dead points!
    std::vector<uint8_t> used(primes.size(), 0);
    std::vector<uint64_t> cur_rem = rem_dead;
    for (int target_len = 1; target_len <= max_len; ++target_len) {
        while (true) {
            int best_pi = -1;
            int best_gain = 0;
            for (size_t pi = 0; pi < primes.size(); ++pi) {
                if (used[pi] || primes[pi].len != target_len) continue;
                int gain = 0;
                for (size_t w = 0; w < dw; ++w) gain += __builtin_popcountll(p_cov[pi][w] & cur_rem[w]);
                if (gain > best_gain) {
                    best_gain = gain;
                    best_pi = static_cast<int>(pi);
                }
            }
            if (best_pi < 0 || best_gain == 0) break;
            used[best_pi] = 1;
            int uf_cnt = 0;
            for (size_t w = 0; w < dw; ++w) {
                cur_rem[w] &= ~p_cov[best_pi][w];
                uf_cnt += __builtin_popcountll(p_cov[best_pi][w] & d_uf_bs[w]);
            }
            res.dead_covered_by_cover += best_gain;
            const auto& pr = primes[best_pi];
            // Check direct BCP+UF refutation of ~pr
            int dfail = 0;
            bool ok = true;
            for (int lit : pr.lits) {
                if (!eng.assign_lit(neg_idx(lit_idx(lit)), 1)) { ok = false; break; }
            }
            if (ok) ok = eng.propagate();
            if (!ok) dfail = (eng.conflict == 1) ? 1 : 2;
            eng.rollback(base);

            if (dfail == 1) res.direct_bcp++;
            else if (dfail == 2) res.direct_uf++;
            else res.case_split_only++;

            // Verify against witnesses
            for (const auto& wt : wits) {
                bool sat = false;
                for (int lit : pr.lits) {
                    int v = lit_var(lit);
                    int s = lit_sign(lit);
                    if (wt.vals[v] == s) { sat = true; break; }
                }
                if (!sat) res.wit_bad_clauses++;
            }

            res.cover_by_len[pr.len]++;
            res.cover_clauses.push_back({pr.lits, pr.len, pr.vmask, pr.rval, dfail, best_gain, uf_cnt});
        }
    }
    auto t2 = clk::now();
    res.qm_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    return res;
}

int run_exhaustive_distill(const std::string& cnf_path, const std::string& out_json,
                           const std::string& out_clauses_path,
                           const std::vector<int>& top_ks,
                           int n_disjoint_blocks, int block_k,
                           const std::string& pool_mode,
                           int max_len,
                           const std::vector<std::string>& wit_paths) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    Engine eng;
    if (!eng.load_dimacs(cnf_path)) return 2;
    if (!eng.apply_l0_closure()) {
        std::cerr << "ERROR: L0 UNSAT in distill\n";
        return 3;
    }
    std::vector<Engine::Witness> wits;
    for (const auto& wp : wit_paths) wits.push_back(eng.load_witness(wp));

    // Step 1: Iterative fixpoint Failed-Literal Parity-UF Backbone Probing
    int l0_assigned = eng.nv - eng.unassigned_cnt;
    int l0_merges = eng.equiv_merges;
    int l0_free_comp = eng.free_comp_cnt;
    std::vector<int> cand_vars;
    for (int v = 1; v <= eng.nv; ++v) if (eng.assign[v] == -1) cand_vars.push_back(v);

    struct BbRec { int v; int fv; int src; int pass; };
    std::vector<BbRec> bb_all;
    int bb_bcp = 0, bb_uf = 0;
    bool unsat_bb = false;
    auto t_bb0 = clk::now();
    for (int pass = 1; pass <= 8 && !unsat_bb; ++pass) {
        TrailMark base = eng.mark();
        std::vector<BbRec> nb;
        for (int v : cand_vars) {
            if (eng.assign[v] != -1) continue;
            int conf[2] = {0, 0};
            for (int val = 0; val <= 1; ++val) {
                bool ok = eng.assign_var(v, static_cast<uint8_t>(val), 1) && eng.propagate();
                if (!ok) conf[val] = eng.conflict ? eng.conflict : 1;
                eng.rollback(base);
            }
            if (conf[0] && conf[1]) { unsat_bb = true; break; }
            if (conf[0]) nb.push_back({v, 1, conf[0], pass});
            else if (conf[1]) nb.push_back({v, 0, conf[1], pass});
        }
        if (nb.empty() || unsat_bb) break;
        for (const auto& b : nb) {
            bb_all.push_back(b);
            if (b.src == 1) bb_bcp++; else bb_uf++;
            if (!eng.assign_var(b.v, static_cast<uint8_t>(b.fv), 2)) { unsat_bb = true; break; }
        }
        if (!unsat_bb && !eng.propagate()) unsat_bb = true;
    }
    auto t_bb1 = clk::now();
    if (unsat_bb) {
        std::cerr << "UNSAT proven during backbone probing!\n";
        return 3;
    }

    int bb_wit_bad = 0;
    for (const auto& w : wits) {
        auto [ub, fb] = eng.check_state_against_witness(w);
        bb_wit_bad += ub + fb;
    }

    // Step 2: Rank remaining unassigned variables by percolation score (post-backbone!)
    struct RankRec { int v; int min_m; int min_u; int min_col; int uf_root; };
    std::vector<RankRec> ranked;
    TrailMark base = eng.mark();
    for (int v : cand_vars) {
        if (eng.assign[v] != -1) continue;
        int du[2] = {0, 0}, dm[2] = {0, 0};
        for (int val = 0; val <= 1; ++val) {
            bool ok = eng.assign_var(v, static_cast<uint8_t>(val), 1) && eng.propagate();
            if (!ok) {
                du[val] = 999999; dm[val] = 999999;
            } else {
                du[val] = static_cast<int>(eng.assign_trail.size() - base.assign_sz);
                dm[val] = eng.equiv_merges - base.equiv_merges;
            }
            eng.rollback(base);
        }
        ranked.push_back({v, std::min(dm[0], dm[1]), std::min(du[0], du[1]),
                          std::min(du[0] + dm[0], du[1] + dm[1]), eng.find(v).first});
    }

    auto make_pool = [&](const std::string& mode) -> std::vector<int> {
        std::vector<RankRec> rr = ranked;
        if (mode == "merges") {
            std::sort(rr.begin(), rr.end(), [](const RankRec& a, const RankRec& b) {
                if (a.min_m != b.min_m) return a.min_m > b.min_m;
                if (a.min_col != b.min_col) return a.min_col > b.min_col;
                return a.v < b.v;
            });
        } else {
            std::sort(rr.begin(), rr.end(), [](const RankRec& a, const RankRec& b) {
                if (a.min_col != b.min_col) return a.min_col > b.min_col;
                if (a.min_m != b.min_m) return a.min_m > b.min_m;
                return a.v < b.v;
            });
        }
        std::vector<int> out;
        std::unordered_set<int> seen_r;
        for (const auto& x : rr) {
            if (mode == "mm" && x.min_m <= 0) continue;
            if (seen_r.insert(x.uf_root).second) out.push_back(x.v);
            if (out.size() >= 128) break;
        }
        return out;
    };

    std::vector<std::string> modes;
    if (pool_mode == "both") { modes = {"col", "mm"}; }
    else { modes = {pool_mode}; }

    std::vector<DistillBlockResult> block_results;
    for (const auto& md : modes) {
        std::vector<int> pool = make_pool(md);
        for (int tk : top_ks) {
            if (static_cast<int>(pool.size()) < tk) continue;
            std::vector<int> bv(pool.begin(), pool.begin() + tk);
            std::string lbl = md + "_top_k" + std::to_string(tk);
            block_results.push_back(distill_one_block(eng, base, lbl, bv, max_len, wits));
        }
        for (int bi = 0; bi < n_disjoint_blocks; ++bi) {
            int start = bi * block_k;
            if (start + block_k > static_cast<int>(pool.size())) break;
            std::vector<int> bv(pool.begin() + start, pool.begin() + start + block_k);
            std::string lbl = md + "_blk" + std::to_string(bi) + "_k" + std::to_string(block_k) +
                              "_off" + std::to_string(start);
            block_results.push_back(distill_one_block(eng, base, lbl, bv, max_len, wits));
        }
    }

    // Deduplicate all emitted backbone units + cover clauses across all blocks!
    std::set<std::vector<int>> seen_cl;
    std::vector<std::vector<int>> uniq_bb_units;
    std::vector<std::vector<int>> uniq_prime_clauses;
    std::array<int, 5> uniq_by_len = {0, 0, 0, 0, 0};
    int uniq_direct_bcp = 0, uniq_direct_uf = 0, uniq_case_split = 0;
    int total_wit_bad = bb_wit_bad;

    for (const auto& b : bb_all) {
        std::vector<int> u = {make_lit(b.v, b.fv)};
        if (seen_cl.insert(u).second) {
            uniq_bb_units.push_back(u);
        }
    }
    for (const auto& br : block_results) {
        total_wit_bad += br.wit_bad_clauses;
        for (const auto& dc : br.cover_clauses) {
            std::vector<int> cl = dc.lits;
            std::sort(cl.begin(), cl.end(), [](int a, int b) {
                return lit_var(a) != lit_var(b) ? lit_var(a) < lit_var(b) : a < b;
            });
            if (seen_cl.insert(cl).second) {
                uniq_prime_clauses.push_back(cl);
                uniq_by_len[cl.size()]++;
                if (dc.direct_fail == 1) uniq_direct_bcp++;
                else if (dc.direct_fail == 2) uniq_direct_uf++;
                else uniq_case_split++;
            }
        }
    }

    auto t_end = clk::now();
    auto ms = [](clk::time_point a, clk::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    if (!out_clauses_path.empty()) {
        std::ofstream cf(out_clauses_path);
        for (const auto& cl : uniq_bb_units) {
            cf << cl[0] << " 0\n";
        }
        for (const auto& cl : uniq_prime_clauses) {
            for (size_t i = 0; i < cl.size(); ++i) cf << (i ? " " : "") << cl[i];
            cf << " 0\n";
        }
    }

    std::ofstream jf(out_json);
    jf << "{\n";
    jf << "  \"cnf\": \"" << json_escape(cnf_path) << "\",\n";
    jf << "  \"nv\": " << eng.nv << ",\n";
    jf << "  \"nc_raw\": " << eng.nc_raw << ",\n";
    jf << "  \"max_len\": " << max_len << ",\n";
    jf << "  \"pool_mode\": \"" << json_escape(pool_mode) << "\",\n";
    jf << "  \"timing_ms\": {\n";
    jf << "    \"bb_fixpoint\": " << ms(t_bb0, t_bb1) << ",\n";
    jf << "    \"total\": " << ms(t0, t_end) << "\n";
    jf << "  },\n";
    jf << "  \"l0\": {\n";
    jf << "    \"assigned_units\": " << l0_assigned << ",\n";
    jf << "    \"equiv_merges\": " << l0_merges << ",\n";
    jf << "    \"free_components\": " << l0_free_comp << "\n";
    jf << "  },\n";
    jf << "  \"backbone\": {\n";
    jf << "    \"total_units\": " << bb_all.size() << ",\n";
    jf << "    \"bcp_units\": " << bb_bcp << ",\n";
    jf << "    \"uf_parity_units\": " << bb_uf << ",\n";
    jf << "    \"post_assigned_units\": " << (eng.nv - eng.unassigned_cnt) << ",\n";
    jf << "    \"post_equiv_merges\": " << eng.equiv_merges << ",\n";
    jf << "    \"witness_bad\": " << bb_wit_bad << ",\n";
    jf << "    \"units\": [";
    for (size_t i = 0; i < bb_all.size(); ++i) {
        jf << (i ? ", " : "") << make_lit(bb_all[i].v, bb_all[i].fv);
    }
    jf << "]\n";
    jf << "  },\n";
    jf << "  \"unique_summary\": {\n";
    jf << "    \"n_bb_units\": " << uniq_bb_units.size() << ",\n";
    jf << "    \"n_prime_clauses\": " << uniq_prime_clauses.size() << ",\n";
    jf << "    \"prime_by_len\": {\"1\": " << uniq_by_len[1]
       << ", \"2\": " << uniq_by_len[2]
       << ", \"3\": " << uniq_by_len[3]
       << ", \"4\": " << uniq_by_len[4] << "},\n";
    jf << "    \"direct_bcp\": " << uniq_direct_bcp << ",\n";
    jf << "    \"direct_uf_parity\": " << uniq_direct_uf << ",\n";
    jf << "    \"case_split_only\": " << uniq_case_split << ",\n";
    jf << "    \"witness_count\": " << wits.size() << ",\n";
    jf << "    \"total_witness_bad\": " << total_wit_bad << ",\n";
    jf << "    \"clauses_file\": \"" << json_escape(out_clauses_path) << "\"\n";
    jf << "  },\n";
    jf << "  \"blocks\": [\n";
    for (size_t bi = 0; bi < block_results.size(); ++bi) {
        const auto& br = block_results[bi];
        double prune_pct = br.n_total ? (100.0 * br.n_dead / br.n_total) : 0.0;
        double cov_pct = br.n_total ? (100.0 * br.dead_covered_by_cover / br.n_total) : 0.0;
        double cov_of_dead = br.n_dead ? (100.0 * br.dead_covered_by_cover / br.n_dead) : 0.0;
        jf << "    {\n";
        jf << "      \"label\": \"" << json_escape(br.label) << "\",\n";
        jf << "      \"k\": " << br.k << ",\n";
        jf << "      \"n_total\": " << br.n_total << ",\n";
        jf << "      \"n_dead\": " << br.n_dead << ",\n";
        jf << "      \"n_dead_bcp\": " << br.n_dead_bcp << ",\n";
        jf << "      \"n_dead_uf_parity\": " << br.n_dead_uf << ",\n";
        jf << "      \"n_alive\": " << br.n_alive << ",\n";
        jf << "      \"unsat_proven\": " << (br.unsat_proven ? "true" : "false") << ",\n";
        jf << "      \"prune_pct\": " << prune_pct << ",\n";
        jf << "      \"enum_ms\": " << br.enum_ms << ",\n";
        jf << "      \"qm_ms\": " << br.qm_ms << ",\n";
        jf << "      \"us_per_cube\": " << br.us_per_cube << ",\n";
        jf << "      \"all_primes_by_len\": {\"1\": " << br.all_primes_by_len[1]
           << ", \"2\": " << br.all_primes_by_len[2]
           << ", \"3\": " << br.all_primes_by_len[3]
           << ", \"4\": " << br.all_primes_by_len[4] << "},\n";
        jf << "      \"cover_by_len\": {\"1\": " << br.cover_by_len[1]
           << ", \"2\": " << br.cover_by_len[2]
           << ", \"3\": " << br.cover_by_len[3]
           << ", \"4\": " << br.cover_by_len[4] << "},\n";
        jf << "      \"dead_covered_by_all_primes\": " << br.dead_covered_by_all_primes << ",\n";
        jf << "      \"dead_covered_by_cover\": " << br.dead_covered_by_cover << ",\n";
        jf << "      \"space_pruned_by_clauses_pct\": " << cov_pct << ",\n";
        jf << "      \"dead_captured_by_clauses_pct\": " << cov_of_dead << ",\n";
        jf << "      \"direct_bcp\": " << br.direct_bcp << ",\n";
        jf << "      \"direct_uf_parity\": " << br.direct_uf << ",\n";
        jf << "      \"case_split_only\": " << br.case_split_only << ",\n";
        jf << "      \"wit_bad_clauses\": " << br.wit_bad_clauses << ",\n";
        jf << "      \"vars\": [";
        for (size_t i = 0; i < br.vars.size(); ++i) jf << (i ? ", " : "") << br.vars[i];
        jf << "],\n";
        jf << "      \"var_names\": [";
        for (size_t i = 0; i < br.var_names.size(); ++i) jf << (i ? ", " : "") << "\"" << json_escape(br.var_names[i]) << "\"";
        jf << "]\n";
        jf << "    }" << (bi + 1 < block_results.size() ? "," : "") << "\n";
    }
    jf << "  ]\n}\n";

    std::cout << "DISTILL " << cnf_path
              << " bb=" << bb_all.size() << "(bcp=" << bb_bcp << ",uf=" << bb_uf << ")"
              << " uniq_primes=" << uniq_prime_clauses.size()
              << "[1:" << uniq_by_len[1] << ",2:" << uniq_by_len[2]
              << ",3:" << uniq_by_len[3] << ",4:" << uniq_by_len[4] << "]"
              << "(dir_bcp=" << uniq_direct_bcp << ",dir_uf=" << uniq_direct_uf
              << ",cs=" << uniq_case_split << ")"
              << " wit_bad=" << total_wit_bad
              << " total_ms=" << ms(t0, t_end) << "\n";
    for (const auto& br : block_results) {
        double prune_pct = br.n_total ? (100.0 * br.n_dead / br.n_total) : 0.0;
        double cov_pct = br.n_total ? (100.0 * br.dead_covered_by_cover / br.n_total) : 0.0;
        std::cout << "  BLK " << br.label << " k=" << br.k
                  << " dead=" << br.n_dead << "/" << br.n_total << "(" << prune_pct << "%)"
                  << " bcp=" << br.n_dead_bcp << " uf=" << br.n_dead_uf
                  << " cov_by_len<=4=" << br.dead_covered_by_cover << "(" << cov_pct << "%)"
                  << " cover=[1:" << br.cover_by_len[1] << ",2:" << br.cover_by_len[2]
                  << ",3:" << br.cover_by_len[3] << ",4:" << br.cover_by_len[4] << "]"
                  << " all=[1:" << br.all_primes_by_len[1] << ",2:" << br.all_primes_by_len[2]
                  << ",3:" << br.all_primes_by_len[3] << ",4:" << br.all_primes_by_len[4] << "]"
                  << " cs=" << br.case_split_only
                  << " enum=" << br.enum_ms << "ms qm=" << br.qm_ms << "ms\n";
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 4) {
        std::cerr << "Usage:\n"
                  << "  uf_distill_miner stage1 <cnf> <out.json> [wit1.raw.txt ...]\n"
                  << "  uf_distill_miner score_cubes <cnf> <out.json> --bits v1,v2,... --k K --n N --seed S [--commit-bb] [--all]\n"
                  << "  uf_distill_miner distill <cnf> <out.json> --out-clauses F [--top-k 12,14] [--disjoint-blocks 4] [--block-k 10] [--max-len 4] [--pool-mode col|mm|both] [--wit w1 ...]\n";
        return 1;
    }
    std::string mode = argv[1];
    std::string cnf = argv[2];
    std::string outj = argv[3];
    if (mode == "stage1") {
        std::vector<std::string> wits;
        for (int i = 4; i < argc; ++i) wits.push_back(argv[i]);
        return run_stage1(cnf, outj, wits);
    } else if (mode == "score_cubes") {
        std::vector<int> bits;
        int k = 8, n = 2000;
        uint64_t seed = 665001;
        bool commit_bb = false;
        int all_flag = 0;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--bits" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) bits.push_back(std::stoi(tok));
                }
            } else if (a == "--k" && i + 1 < argc) k = std::stoi(argv[++i]);
            else if (a == "--n" && i + 1 < argc) n = std::stoi(argv[++i]);
            else if (a == "--seed" && i + 1 < argc) seed = std::stoull(argv[++i]);
            else if (a == "--commit-bb") commit_bb = true;
            else if (a == "--all") all_flag = 1;
        }
        return run_score_cubes(cnf, outj, bits, k, n, seed, commit_bb, all_flag);
    } else if (mode == "distill") {
        std::vector<int> top_ks;
        int n_disjoint = 4, block_k = 10, max_len = 4;
        std::string pool_mode = "col", out_clauses;
        std::vector<std::string> wits;
        for (int i = 4; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--top-k" && i + 1 < argc) {
                std::stringstream ss(argv[++i]);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    if (!tok.empty()) top_ks.push_back(std::stoi(tok));
                }
            } else if (a == "--disjoint-blocks" && i + 1 < argc) n_disjoint = std::stoi(argv[++i]);
            else if (a == "--block-k" && i + 1 < argc) block_k = std::stoi(argv[++i]);
            else if (a == "--max-len" && i + 1 < argc) max_len = std::stoi(argv[++i]);
            else if (a == "--pool-mode" && i + 1 < argc) pool_mode = argv[++i];
            else if (a == "--out-clauses" && i + 1 < argc) out_clauses = argv[++i];
            else if (a == "--wit") {
                while (i + 1 < argc && std::string(argv[i + 1]).rfind("--", 0) != 0) {
                    wits.push_back(argv[++i]);
                }
            }
        }
        return run_exhaustive_distill(cnf, outj, out_clauses, top_ks, n_disjoint, block_k, pool_mode, max_len, wits);
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 1;
}
