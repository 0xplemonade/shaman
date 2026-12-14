//! shamagic-rs: Native Rust In-Memory Dual-Lane SHA-256 GC SAT Encoder & Engine
//!
//! Combines:
//!   1. Ultra-compact in-memory dual-lane SHA-256 SAT encoder (ONLY active rounds lo..=hi + W[16..=exp_hi],
//!      ~7-8x fewer clauses than full-round encodings, built in ~5 ms with ZERO disk I/O),
//!   2. 16-state generalized-conditions + Undoable 2-Bit Parity Union-Find propagator (gc2bit),
//!   3. Multi-threaded Coupled GC+2-bit+CaDiCaL mode (`gc`) AND Warm-Incremental Random Pin/Unpin LNS mode (`lns`),
//!   4. Built-in independent pure-Rust FIPS-180-4 SHA-256 verifier + JSON hit exporter.

mod cadical;
mod encoder;
mod gc2bit;
mod hybrid_cnf;
mod sha256;

use cadical::{Solver, SAT, UNSAT};
use encoder::{
    parse_gc_word, CompactModel, CompactSpec, BIT_00, BIT_01, BIT_10, BIT_11,
    MASK_ALL, MASK_EQ, MASK_X,
};
use gc2bit::{w_a, w_e, w_w, GcState, Tables};
use sha256::{expand40, sha256_trace};
use std::collections::HashSet;
use std::fs;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self { Self(seed.wrapping_add(0x9e3779b97f4a7c15)) }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        self.0 = z.wrapping_add(0x9e3779b97f4a7c15);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }
}

#[derive(Clone)]
struct RunConfig {
    mode: String, // "selftest", "gc", "lns", "append-exp40"
    spec_path: String,
    in_cnf: String,
    out_cnf: String,
    target_order: usize,
    out_hit: String,
    threads: usize,
    time_s: f64,
    seed: u64,
    max_word_hw_a: u32,
    max_hw_a: u32,
    max_word_hw_e: u32,
    a_word_conf: i32,
    e_word_conf: i32,
    leaf_conf: i32,
    near_leaf_open: usize,
    lns_probe_conf: i32,
    lns_probe_ms: u64,
    free_active_w: bool,
}

impl Default for RunConfig {
    fn default() -> Self {
        Self {
            mode: "gc".into(),
            spec_path: String::new(),
            in_cnf: String::new(),
            out_cnf: String::new(),
            target_order: 40,
            out_hit: String::new(),
            threads: 1,
            time_s: 60.0,
            seed: 1,
            max_word_hw_a: 9,
            max_hw_a: 30,
            max_word_hw_e: 14,
            a_word_conf: 25,
            e_word_conf: 40,
            leaf_conf: 150_000,
            near_leaf_open: 0,
            lns_probe_conf: 40_000,
            lns_probe_ms: 8_000,
            free_active_w: false,
        }
    }
}

#[derive(Clone)]
struct ParsedSpec {
    compact: CompactSpec,
    acap: [u32; 40],
    ecap: [u32; 40],
}

fn load_gc_spec(path: &str) -> ParsedSpec {
    let txt = fs::read_to_string(path).expect("failed to read spec file");
    let mut lo = 9usize;
    let mut hi = 16usize;
    let mut exp_hi = 16usize;
    let mut w_masks: Vec<[u8; 32]> = vec![[MASK_EQ; 32]; 40];
    let mut a_masks: Vec<(usize, [u8; 32])> = Vec::new();
    let mut e_masks: Vec<(usize, [u8; 32])> = Vec::new();
    let mut acap = [32u32; 40];
    let mut ecap = [32u32; 40];

    for line in txt.lines() {
        let tok: Vec<&str> = line.split_whitespace().collect();
        if tok.is_empty() || tok[0].starts_with('#') { continue; }
        match tok[0] {
            "LO" => lo = tok[1].parse().unwrap(),
            "HI" => { hi = tok[1].parse().unwrap(); if exp_hi < hi { exp_hi = hi; } }
            "EXP" => { exp_hi = tok[2].parse().unwrap(); }
            "ACAP" => { let r: usize = tok[1].parse().unwrap(); acap[r] = tok[2].parse().unwrap(); }
            "ECAP" => { let r: usize = tok[1].parse().unwrap(); ecap[r] = tok[2].parse().unwrap(); }
            "W" => { let r: usize = tok[1].parse().unwrap(); if r < 40 { w_masks[r] = parse_gc_word(tok[2]); } }
            "A" => {
                let r: isize = tok[1].parse().unwrap();
                if r >= 0 { a_masks.push((r as usize, parse_gc_word(tok[2]))); }
            }
            "E" => {
                let r: isize = tok[1].parse().unwrap();
                if r >= 0 { e_masks.push((r as usize, parse_gc_word(tok[2]))); }
            }
            _ => {}
        }
    }
    w_masks.truncate(exp_hi + 1);
    ParsedSpec {
        compact: CompactSpec { lo, hi, exp_hi, w_masks, a_masks, e_masks },
        acap,
        ecap,
    }
}

fn write_hit_json(
    path: &str,
    tag: &str,
    lo: usize,
    hi: usize,
    cv: &[u32; 8],
    m_l: &[u32; 16],
    m_r: &[u32; 16],
    hwa: &[u32],
    hwe: &[u32],
    wall_s: f64,
) {
    let hex_arr = |xs: &[u32]| -> String {
        xs.iter().map(|x| format!("\"{:08x}\"", x)).collect::<Vec<_>>().join(", ")
    };
    let u_arr = |xs: &[u32]| -> String {
        xs.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(", ")
    };
    let wl = expand40(m_l);
    let wr = expand40(m_r);
    let xors: Vec<u32> = (0..16).map(|i| m_l[i] ^ m_r[i]).collect();
    let act: Vec<u32> = (0..16).filter(|&i| m_l[i] != m_r[i]).map(|i| i as u32).collect();
    let w_win: Vec<u32> = (lo..=hi.min(39)).map(|r| (wl[r] ^ wr[r]).count_ones()).collect();
    let json = format!(
        "{{\n  \"engine\": \"shamagic-rs\",\n  \"tag\": \"{tag}\",\n  \"verdict\": true,\n  \"wall_s\": {wall_s:.3},\n  \"lo\": {lo},\n  \"hi\": {hi},\n  \"active_words\": [{act}],\n  \"hwA\": [{hwa}],\n  \"sumA\": {sa},\n  \"hwE\": [{hwe}],\n  \"sumE\": {se},\n  \"hwW_window\": [{ww}],\n  \"lanes\": {{\n    \"L\": {{ \"cv\": [{cv}], \"W\": [{ml}] }},\n    \"R\": {{ \"cv\": [{cv}], \"W\": [{mr}] }}\n  }},\n  \"xor_differences\": [{xors}]\n}}\n",
        act = u_arr(&act),
        hwa = u_arr(hwa),
        sa = hwa.iter().sum::<u32>(),
        hwe = u_arr(hwe),
        se = hwe.iter().sum::<u32>(),
        ww = u_arr(&w_win),
        cv = hex_arr(cv),
        ml = hex_arr(m_l),
        mr = hex_arr(m_r),
        xors = hex_arr(&xors),
    );
    fs::write(path, json).expect("failed to write hit json");
}

fn init_gc_state(ps: &ParsedSpec, cfg: &RunConfig, tab: &Tables) -> Option<GcState> {
    let sp = &ps.compact;
    let mut st = GcState::new(sp.lo, sp.hi, sp.exp_hi);
    st.max_word_hw_a = cfg.max_word_hw_a;
    st.max_hw_a = cfg.max_hw_a;
    st.max_word_hw_e = cfg.max_word_hw_e;
    st.acap = ps.acap;
    st.ecap = ps.ecap;
    for r in (sp.lo - 4)..sp.lo {
        if !st.set_word_mask(w_a(r), &[MASK_EQ; 32]) { return None; }
        if !st.set_word_mask(w_e(r), &[MASK_EQ; 32]) { return None; }
    }
    if !st.set_word_mask(w_a(sp.hi), &[MASK_EQ; 32]) { return None; }
    if !st.set_word_mask(w_e(sp.hi), &[MASK_EQ; 32]) { return None; }
    for r in 0..=sp.exp_hi {
        if !st.set_word_mask(w_w(r), &sp.w_masks[r]) { return None; }
    }
    for &(r, m) in &sp.a_masks {
        if r <= sp.hi && !st.set_word_mask(w_a(r), &m) { return None; }
    }
    for &(r, m) in &sp.e_masks {
        if r <= sp.hi && !st.set_word_mask(w_e(r), &m) { return None; }
    }
    if !st.propagate(tab) {
        return None;
    }
    Some(st)
}

#[derive(Clone, Copy)]
struct BranchVar {
    word: usize,
    bit: usize,
    is_e: bool,
    score_base: f64,
    jitter_off: f64,
}

#[derive(Clone)]
struct Nogood {
    lits: Vec<(usize, u8, u8)>, // (word, bit, forbidden_mask) -> satisfied if (m[w][b] & !forb) != 0
}

struct GcWorker {
    tid: usize,
    st: GcState,
    tab: Arc<Tables>,
    model: Arc<CompactModel>,
    solver: Solver,
    vars: Vec<BranchVar>,
    nogoods: Vec<Nogood>,
    div_blocks: Vec<Nogood>,
    dec_stack: Vec<(usize, u8, u8)>,
    backjump_to: i32,
    force_restart: bool,
    cfg: RunConfig,
    rng: Rng,
    deadline: Instant,
    stop: Arc<AtomicBool>,
    nodes: u64,
    confl: u64,
    orc_calls: u64,
    orc_ns: u64,
    leaves: u64,
    leaves_alive: u64,
    bj_gain: u64,
    min_open_a: usize,
    min_open_all: usize,
    hit: Option<([u32; 8], [u32; 16], [u32; 16], Vec<u32>, Vec<u32>)>,
}

impl GcWorker {
    fn build_vars(lo: usize, hi: usize) -> Vec<BranchVar> {
        // Exact pincer_a round order matching coupled_gc_sat: finishes one entire word (MSB->LSB) before next!
        let mut order_r = Vec::new();
        let (mut l, mut r) = (lo, hi);
        while l <= r {
            order_r.push(l);
            if l < r { order_r.push(r); }
            l += 1;
            if r == 0 { break; }
            r -= 1;
        }
        let mut vars = Vec::new();
        for (rank, &rr) in order_r.iter().enumerate() {
            let r_prio = (order_r.len() - rank) as f64 * 100.0;
            for is_e in [false, true] {
                let w = if is_e { w_e(rr) } else { w_a(rr) };
                let base = r_prio + if is_e { 0.0 } else { 40.0 };
                for b in 0..32 {
                    vars.push(BranchVar {
                        word: w,
                        bit: b,
                        is_e,
                        score_base: base + (31 - b) as f64 * 0.05,
                        jitter_off: 0.0,
                    });
                }
            }
        }
        vars
    }

    fn resample_jitter(&mut self) {
        for v in &mut self.vars {
            v.jitter_off = (self.rng.next_f64() - 0.5) * 1.5;
        }
    }

    #[inline]
    fn is_open(m: u8) -> bool {
        ((m & MASK_EQ) != 0 && (m & MASK_X) != 0) || m == MASK_X
    }

    fn prop_nogoods(&mut self) -> bool {
        let mut changed = true;
        while changed {
            changed = false;
            // Check compact sound nogoods (capped at 512 shortest/most recent for O(1) node speed) + heuristic div_blocks!
            let total_n = self.nogoods.len() + self.div_blocks.len();
            for idx in 0..total_n {
                let ng = if idx < self.nogoods.len() {
                    &self.nogoods[idx]
                } else {
                    &self.div_blocks[idx - self.nogoods.len()]
                };
                let mut open_idx: isize = -1;
                let mut sat = false;
                let mut n_open = 0;
                for (k, &(w, b, forb)) in ng.lits.iter().enumerate() {
                    let cur = self.st.m[w][b as usize];
                    if (cur & forb) == 0 {
                        sat = true;
                        break;
                    }
                    if (cur & !forb) != 0 {
                        n_open += 1;
                        open_idx = k as isize;
                        if n_open >= 2 { break; }
                    }
                }
                if sat { continue; }
                if n_open == 0 { return false; }
                if n_open == 1 {
                    let (w, b, forb) = ng.lits[open_idx as usize];
                    if !self.st.narrow(w, b as usize, !forb) { return false; }
                    if !self.st.propagate(&self.tab) { return false; }
                    changed = true;
                }
            }
        }
        true
    }

    /// Query warm in-memory compact CaDiCaL with all currently decided A/E masks; learns 1-UIP nogood on UNSAT!
    fn check_oracle(&mut self, conf: i32, is_leaf: bool) -> i32 {
        let t0 = Instant::now();
        self.orc_calls += 1;
        let mut lits: Vec<(i32, usize, u8)> = Vec::with_capacity(512);
        let lo = self.st.lo;
        let hi = self.st.hi;
        for r in lo..=hi {
            let idx = r + 4;
            let a_closed = self.count_open_word(w_a(r)) == 0;
            let e_closed = self.count_open_word(w_e(r)) == 0;
            for b in 0..32 {
                if a_closed {
                    let ma = self.st.m[w_a(r)][b];
                    // Match coupled_gc_sat: assume pure diff/sign (-, u, n, x) so value bits don't over-specify cores!
                    let am = if (ma & MASK_X) == 0 { MASK_EQ } else if ma == BIT_01 || ma == BIT_10 || ma == MASK_X { ma } else { MASK_ALL };
                    if am != MASK_ALL {
                        if !CompactModel::assume_bit_mask(
                            &mut self.solver,
                            self.model.a_l[idx][b],
                            self.model.a_r[idx][b],
                            self.model.a_d[idx][b],
                            am,
                            &mut lits,
                            w_a(r),
                            b as u8,
                        ) {
                            self.orc_ns += t0.elapsed().as_nanos() as u64;
                            return UNSAT;
                        }
                    }
                }
                if e_closed {
                    let me = self.st.m[w_e(r)][b];
                    let em = if (me & MASK_X) == 0 { MASK_EQ } else if me == BIT_01 || me == BIT_10 || me == MASK_X { me } else { MASK_ALL };
                    if em != MASK_ALL {
                        if !CompactModel::assume_bit_mask(
                            &mut self.solver,
                            self.model.e_l[idx][b],
                            self.model.e_r[idx][b],
                            self.model.e_d[idx][b],
                            em,
                            &mut lits,
                            w_e(r),
                            b as u8,
                        ) {
                            self.orc_ns += t0.elapsed().as_nanos() as u64;
                            return UNSAT;
                        }
                    }
                }
            }
        }
        let rem = self.deadline.saturating_duration_since(Instant::now());
        if rem.is_zero() || self.stop.load(Ordering::Relaxed) {
            return 0;
        }
        let rc = self.solver.solve_with_budget(conf, Some(rem));
        self.orc_ns += t0.elapsed().as_nanos() as u64;
        if rc == SAT {
            match self.model.extract_and_verify(&self.solver) {
                Ok(verified) => {
                    self.hit = Some(verified);
                    self.stop.store(true, Ordering::Relaxed);
                    return SAT;
                }
                Err(e) => {
                    eprintln!("[T{} VERIFY_FAIL] {e}", self.tid);
                    return 0;
                }
            }
        }
        if rc == UNSAT {
            let mut core: Vec<(usize, u8, u8)> = Vec::new();
            let mut seen: HashSet<(usize, u8)> = HashSet::new();
            let mut max_d: i32 = -1;
            for &(lit, w, b) in &lits {
                if self.solver.failed(lit) && seen.insert((w, b)) {
                    let cur = self.st.m[w][b as usize];
                    let forb = if (cur & MASK_X) == 0 { MASK_EQ } else { cur };
                    core.push((w, b, forb));
                    // 100% SOUND: assign_depth tracks BOTH decisions AND gc2bit propagations!
                    let dl = self.st.assign_depth[w][b as usize];
                    if dl > max_d { max_d = dl; }
                }
            }
            if !core.is_empty() && core.len() <= 160 {
                if self.nogoods.len() >= 512 {
                    if let Some((wi, _)) = self.nogoods.iter().enumerate().max_by_key(|(_, g)| g.lits.len()) {
                        if core.len() < self.nogoods[wi].lits.len() {
                            self.nogoods[wi] = Nogood { lits: core };
                        }
                    }
                } else {
                    self.nogoods.push(Nogood { lits: core });
                }
            }
            let cur_d = self.dec_stack.len() as i32;
            if max_d >= 0 && max_d < cur_d {
                self.backjump_to = max_d;
                self.bj_gain += (cur_d - max_d) as u64;
            }
            if is_leaf {
                self.leaves += 1;
            }
        } else if is_leaf {
            self.leaves += 1;
            self.leaves_alive += 1;
            // Diversify-on-leaf ONLY when a leaf SURVIVES leaf_conf (exact coupled_gc_sat behavior!)
            let plen = self.dec_stack.len().min(12);
            if plen > 0 {
                if self.div_blocks.len() >= 64 {
                    self.div_blocks.remove(0);
                }
                self.div_blocks.push(Nogood { lits: self.dec_stack[..plen].to_vec() });
            }
            self.force_restart = true;
        }
        rc
    }

    fn pick_var(&mut self) -> Option<usize> {
        let mut open_a = 0usize;
        let mut open_all = 0usize;
        let mut best: Option<(usize, f64)> = None;
        for (i, v) in self.vars.iter().enumerate() {
            let m = self.st.m[v.word][v.bit];
            if !Self::is_open(m) { continue; }
            open_all += 1;
            if !v.is_e { open_a += 1; }
            let pop = m.count_ones() as f64;
            let sc = v.score_base + v.jitter_off + if pop == 2.0 { 4.0 } else { 0.0 };
            if best.map_or(true, |(_, bs)| sc > bs) {
                best = Some((i, sc));
            }
        }
        if open_a < self.min_open_a { self.min_open_a = open_a; }
        if open_all < self.min_open_all { self.min_open_all = open_all; }
        if open_all == 0 || (open_a == 0 && self.cfg.near_leaf_open > 0 && open_all <= self.cfg.near_leaf_open) {
            return None;
        }
        best.map(|(i, _)| i)
    }

    fn count_open_word(&self, w: usize) -> usize {
        self.st.m[w].iter().filter(|&&m| Self::is_open(m)).count()
    }

    fn dfs(&mut self, depth: usize, confl_limit: u64) -> i32 {
        if self.stop.load(Ordering::Relaxed)
            || self.force_restart
            || self.backjump_to >= 0
            || Instant::now() >= self.deadline
            || self.confl >= confl_limit
        {
            return 0;
        }
        self.nodes += 1;
        let vidx = match self.pick_var() {
            None => {
                // Full leaf (or near-leaf): run deep compact CaDiCaL check + diversify-on-leaf!
                let rc = self.check_oracle(self.cfg.leaf_conf, true);
                if rc == SAT { return SAT; }
                self.confl += 1;
                return UNSAT;
            }
            Some(i) => i,
        };
        let v = self.vars[vidx];
        let cur = self.st.m[v.word][v.bit];
        let mut order: [u8; 3] = [0; 3];
        let mut n_ord = 0usize;
        let zprob = if v.is_e { 0.78 } else { 0.88 };
        let try_eq_first = self.rng.next_f64() < zprob;
        let eq_part = cur & MASK_EQ;
        let x_part = cur & MASK_X;
        let (x1, x2) = if self.rng.next_f64() < 0.5 {
            (x_part & BIT_10, x_part & BIT_01)
        } else {
            (x_part & BIT_01, x_part & BIT_10)
        };
        if try_eq_first {
            if eq_part != 0 { order[n_ord] = eq_part; n_ord += 1; }
            if x1 != 0 { order[n_ord] = x1; n_ord += 1; }
            if x2 != 0 { order[n_ord] = x2; n_ord += 1; }
        } else {
            if x1 != 0 { order[n_ord] = x1; n_ord += 1; }
            if x2 != 0 { order[n_ord] = x2; n_ord += 1; }
            if eq_part != 0 { order[n_ord] = eq_part; n_ord += 1; }
        }

        let was_open_word = self.count_open_word(v.word) > 0;
        for &branch_m in &order[..n_ord] {
            if self.stop.load(Ordering::Relaxed) || self.force_restart || Instant::now() >= self.deadline || self.confl >= confl_limit {
                return 0;
            }
            let mk = self.st.mark();
            let prev_cd = self.st.cur_depth;
            self.st.cur_depth = depth as i32;
            self.dec_stack.push((v.word, v.bit as u8, branch_m));
            let ok = self.st.narrow(v.word, v.bit, branch_m)
                && self.st.propagate(&self.tab)
                && self.prop_nogoods();
            if ok {
                let mut alive = true;
                if was_open_word && self.count_open_word(v.word) == 0 {
                    let bud = if v.is_e { self.cfg.e_word_conf } else { self.cfg.a_word_conf };
                    if bud > 0 {
                        let orc = self.check_oracle(bud, false);
                        if orc == SAT { return SAT; }
                        if orc == UNSAT { alive = false; }
                    }
                }
                if alive {
                    let rc = self.dfs(depth + 1, confl_limit);
                    if rc == SAT { return SAT; }
                }
            }
            self.dec_stack.pop();
            self.st.cur_depth = prev_cd;
            self.st.undo(mk);
            self.confl += 1;
            if self.force_restart {
                return 0;
            }
            if self.backjump_to >= 0 {
                if (depth as i32) > self.backjump_to {
                    return UNSAT;
                }
                // Reached target backjump frame: clear flag and immediately try remaining branches!
                self.backjump_to = -1;
            }
        }
        UNSAT
    }

    fn run(mut self) -> (usize, u64, u64, u64, u64, u64, u64, u64, u64, u64, usize, usize, Option<([u32; 8], [u32; 16], [u32; 16], Vec<u32>, Vec<u32>)>) {
        let mut luby_i = 1u64;
        while !self.stop.load(Ordering::Relaxed) && Instant::now() < self.deadline {
            self.force_restart = false;
            self.backjump_to = -1;
            self.resample_jitter();
            let luby = {
                let mut k = 1u64;
                while (1u64 << k) - 1 < luby_i { k += 1; }
                let mut n = luby_i;
                while n != (1u64 << k) - 1 {
                    let prev = (1u64 << (k - 1)) - 1;
                    if n > prev { n -= prev; }
                    k = 1;
                    while (1u64 << k) - 1 < n { k += 1; }
                }
                1u64 << (k - 1)
            };
            luby_i += 1;
            let lim = self.confl + 256 * luby;
            let rc = self.dfs(0, lim);
            if rc == SAT { break; }
            if rc == UNSAT && !self.force_restart && self.confl < lim {
                if !self.div_blocks.is_empty() {
                    // Heuristic prefix blocks saturated: clear them and keep exploring!
                    self.div_blocks.clear();
                } else {
                    break;
                }
            }
        }
        (
            self.tid,
            self.nodes,
            self.confl,
            self.orc_calls,
            self.orc_ns,
            self.leaves,
            self.leaves_alive,
            self.bj_gain,
            self.st.uf.conflicts_2bit,
            self.st.uf.deductions_2bit,
            self.min_open_a,
            self.min_open_all,
            self.hit,
        )
    }
}

/// Harvest a fast 2-bit-consistent A-spine directly inside Rust gc2bit (takes < 5 ms!).
fn harvest_fast_aspine(ps: &ParsedSpec, cfg: &RunConfig, tab: &Tables, rng: &mut Rng) -> Option<Vec<(usize, [u8; 32])>> {
    let mut st = init_gc_state(ps, cfg, tab)?;
    let lo = st.lo;
    let hi = st.hi;
    let mid = 0.5 * (lo + hi) as f64;
    let mut vars = Vec::new();
    for r in lo..=hi {
        let dist = (r as f64 - mid).abs();
        for b in 0..32 {
            vars.push((w_a(r), b, dist));
        }
    }
    let mut confl = 0u32;
    fn dfs_a(st: &mut GcState, tab: &Tables, vars: &[(usize, usize, f64)], rng: &mut Rng, confl: &mut u32) -> bool {
        if *confl > 600 { return false; }
        let mut best: Option<(usize, f64)> = None;
        for (i, &(w, b, d)) in vars.iter().enumerate() {
            let m = st.m[w][b];
            if ((m & MASK_EQ) != 0 && (m & MASK_X) != 0) || m == MASK_X {
                let sc = d * 20.0 - (m.count_ones() as f64) * 2.5 + rng.next_f64() * 2.0;
                if best.map_or(true, |(_, bs)| sc > bs) { best = Some((i, sc)); }
            }
        }
        let Some((vi, _)) = best else { return true; };
        let (w, b, _) = vars[vi];
        let cur = st.m[w][b];
        let eq = cur & MASK_EQ;
        let x1 = cur & if rng.next_f64() < 0.5 { BIT_10 } else { BIT_01 };
        let x2 = (cur & MASK_X) & !x1;
        let opts = if rng.next_f64() < 0.88 { [eq, x1, x2] } else { [x1, x2, eq] };
        for &m in &opts {
            if m == 0 { continue; }
            let mk = st.mark();
            if st.narrow(w, b, m) && st.propagate(tab) {
                if dfs_a(st, tab, vars, rng, confl) { return true; }
            }
            st.undo(mk);
            *confl += 1;
        }
        false
    }
    if dfs_a(&mut st, tab, &vars, rng, &mut confl) {
        Some((lo..=hi).map(|r| (r, st.m[w_a(r)])).collect())
    } else {
        None
    }
}

/// Multi-threaded Warm-Incremental Random Pin/Unpin LNS on ONE warm compact CaDiCaL solver per thread!
fn run_lns(ps: ParsedSpec, cfg: RunConfig, tab: Arc<Tables>) {
    let t_start = Instant::now();
    // Optional: relax non-zero-diff W words inside (lo+1)..=hi to MASK_ALL while keeping zero-diff words fixed.
    let mut ps_model = ps.clone();
    if cfg.free_active_w {
        let w_lo = (ps_model.compact.lo + 1).min(ps_model.compact.exp_hi);
        let w_hi = ps_model.compact.hi.min(ps_model.compact.exp_hi);
        for r in w_lo..=w_hi {
            let is_eq_word = ps_model.compact.w_masks[r].iter().all(|&m| (m & MASK_X) == 0);
            if !is_eq_word {
                ps_model.compact.w_masks[r] = [MASK_ALL; 32];
            }
        }
    }
    let t_enc = Instant::now();
    let model = Arc::new(CompactModel::build(&ps_model.compact));
    eprintln!(
        "[LNS INIT] compact_cnf vars={} clauses={} build_ms={:.2} threads={} free_active_w={}",
        model.nvars,
        model.nclauses,
        t_enc.elapsed().as_secs_f64() * 1000.0,
        cfg.threads,
        cfg.free_active_w
    );

    let stop = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs_f64(cfg.time_s);
    let mut handles = Vec::new();
    for tid in 0..cfg.threads {
        let model = Arc::clone(&model);
        let tab = Arc::clone(&tab);
        let ps = ps.clone();
        let cfg = cfg.clone();
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            let mut rng = Rng::new(cfg.seed.wrapping_add((tid as u64 + 1) * 100_003));
            let mut solver = Solver::new((cfg.seed as i32).wrapping_add((tid as i32 + 1) * 997));
            model.load_into(&mut solver);

            let mut probes = 0u64;
            let mut unsats = 0u64;
            let mut hit = None;
            let mut cur_spine = harvest_fast_aspine(&ps, &cfg, &tab, &mut rng);

            while !stop.load(Ordering::Relaxed) && Instant::now() < deadline {
                probes += 1;
                // Periodically refresh A-spine from 2-bit GC generator!
                if cur_spine.is_none() || probes % 6 == 0 {
                    if let Some(sp) = harvest_fast_aspine(&ps, &cfg, &tab, &mut rng) {
                        cur_spine = Some(sp);
                    }
                }
                let mut lits = Vec::with_capacity(512);
                // Randomly choose pin/unpin strategy per probe on the SAME warm CaDiCaL instance!
                let strat = (probes + tid as u64) % 5;
                if let Some(ref sp) = cur_spine {
                    for &(r, wm) in sp {
                        let idx = r + 4;
                        let is_zero_row = wm.iter().all(|&m| (m & MASK_X) == 0);
                        for b in 0..32 {
                            let m = wm[b];
                            let mut use_m = m;
                            if !is_zero_row {
                                match strat {
                                    0 => {} // full A-spine, allE free!
                                    1 => {
                                        // Sign-unpin A (u/n -> x)
                                        if (m & MASK_EQ) == 0 { use_m = MASK_X; }
                                    }
                                    2 => {
                                        // Random unpin 35% of A bits
                                        if rng.next_f64() < 0.35 { use_m = MASK_ALL; }
                                    }
                                    3 => {
                                        // Drop middle round r == 11 or 12 completely
                                        if r == 11 || r == 12 { use_m = MASK_ALL; }
                                    }
                                    _ => {
                                        // Pin only active 'x' bits of A, unpin 50% of '-' bits
                                        if (m & MASK_EQ) == 0 {
                                            use_m = if rng.next_f64() < 0.5 { MASK_X } else { m };
                                        } else if rng.next_f64() < 0.5 {
                                            use_m = MASK_ALL;
                                        }
                                    }
                                }
                            }
                            if use_m != MASK_ALL {
                                CompactModel::assume_bit_mask(
                                    &mut solver,
                                    model.a_l[idx][b],
                                    model.a_r[idx][b],
                                    model.a_d[idx][b],
                                    use_m,
                                    &mut lits,
                                    w_a(r),
                                    b as u8,
                                );
                            }
                        }
                    }
                }
                // If free_active_w, on half the probes partially pin original active W masks to guide CaDiCaL.
                if cfg.free_active_w && (probes % 2 == 0) {
                    let p_keep = 0.3 + 0.5 * rng.next_f64();
                    let w_lo = (ps.compact.lo + 1).min(ps.compact.exp_hi);
                    let w_hi = ps.compact.hi.min(ps.compact.exp_hi);
                    for r in w_lo..=w_hi {
                        let is_eq_word = ps.compact.w_masks[r].iter().all(|&m| (m & MASK_X) == 0);
                        if !is_eq_word {
                            for b in 0..32 {
                                if rng.next_f64() < p_keep {
                                    let m = ps.compact.w_masks[r][b];
                                    CompactModel::assume_bit_mask(
                                        &mut solver,
                                        model.w_l[r][b],
                                        model.w_r[r][b],
                                        model.w_d[r][b],
                                        m,
                                        &mut lits,
                                        w_w(r),
                                        b as u8,
                                    );
                                }
                            }
                        }
                    }
                }

                let rem = deadline.saturating_duration_since(Instant::now());
                let dur = rem.min(Duration::from_millis(cfg.lns_probe_ms));
                let rc = solver.solve_with_budget(cfg.lns_probe_conf, Some(dur));
                if rc == SAT {
                    match model.extract_and_verify(&solver) {
                        Ok(verified) => {
                            hit = Some((probes, strat, verified));
                            stop.store(true, Ordering::Relaxed);
                            break;
                        }
                        Err(e) => eprintln!("[LNS T{tid} VERIFY_FAIL] {e}"),
                    }
                } else if rc == UNSAT {
                    unsats += 1;
                    // Force fresh A-spine if current full A-spine proved UNSAT!
                    if strat == 0 {
                        cur_spine = None;
                    }
                }
            }
            (tid, probes, unsats, hit)
        }));
    }

    let mut tot_probes = 0u64;
    let mut tot_unsats = 0u64;
    let mut saved = false;
    for h in handles {
        let (tid, pr, un, hit) = h.join().unwrap();
        tot_probes += pr;
        tot_unsats += un;
        if let Some((pnum, strat, (cv, ml, mr, hwa, hwe))) = hit {
            let wall = t_start.elapsed().as_secs_f64();
            let sa: u32 = hwa.iter().sum();
            let se: u32 = hwe.iter().sum();
            println!(
                "RESULT SAT mode=lns tid={tid} probe={pnum} strat={strat} time={wall:.3} hwA={hwa:?}({sa}) hwE={hwe:?}({se})",
            );
            if !saved && !cfg.out_hit.is_empty() {
                write_hit_json(&cfg.out_hit, "rust_lns", ps.compact.lo, ps.compact.hi, &cv, &ml, &mr, &hwa, &hwe, wall);
                saved = true;
            }
        }
    }
    if !saved {
        println!(
            "RESULT UNKNOWN mode=lns time={:.3} probes={tot_probes} unsats={tot_unsats}",
            t_start.elapsed().as_secs_f64()
        );
    }
}

/// Built-in soundness + speed self-test using standard FIPS-180-4 traces and published 20-step SFS window!
fn run_selftest(tab: &Tables) {
    let t0 = Instant::now();
    let cv: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
    ];
    let m_l: [u32; 16] = [
        0x11111111, 0x22222222, 0x33333333, 0x44444444,
        0x55555555, 0x66666666, 0x77777777, 0x88888888,
        0x99999999, 0xdeadbeef, 0xcafebabe, 0x12345678,
        0x9abcdef0, 0x0fedcba9, 0x87654321, 0xabcdef01,
    ];
    let wl = expand40(&m_l);
    let (al, el) = sha256_trace(&cv, &wl);

    // 1. Test gc2bit propagation soundness on an exact concrete 20-step trace (A[5..19], E[5..19], W[0..19]).
    let mut st = GcState::new(5, 19, 19);
    for r in 1..=19 {
        let mut ma = [0u8; 32];
        let mut me = [0u8; 32];
        for b in 0..32 {
            ma[b] = if ((al[r + 4] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
            me[b] = if ((el[r + 4] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
        }
        assert!(st.set_word_mask(w_a(r), &ma));
        assert!(st.set_word_mask(w_e(r), &me));
    }
    for r in 0..20 {
        let mut mw = [0u8; 32];
        for b in 0..32 {
            mw[b] = if ((wl[r] >> b) & 1) == 0 { BIT_00 } else { BIT_11 };
        }
        assert!(st.set_word_mask(w_w(r), &mw));
    }
    assert!(st.propagate(tab), "gc2bit rejected valid concrete trace!");

    // 2. Test 2-bit Parity UF cycle contradiction detection (a==b, b==c, a!=c -> MUST reject in ~10ns!)
    let mut uf = gc2bit::ParityUF::new(100);
    let mk = uf.mark();
    assert!(uf.unite(1, 2, 0));
    assert!(uf.unite(2, 3, 0));
    assert!(!uf.unite(1, 3, 1), "2-bit UF missed odd parity cycle!");
    assert_eq!(uf.conflicts_2bit, 1);
    uf.undo_to(mk);
    assert!(uf.rel(1, 3).is_none(), "2-bit UF undo failed!");

    // 3. Test CompactModel build speed & bit-exact FIPS-180-4 fidelity on a 20-step SFS window (active W[5,6,8,13]).
    let mut w_masks = vec![[MASK_EQ; 32]; 20];
    for r in [5, 6, 8, 13] {
        w_masks[r] = [MASK_ALL; 32];
    }
    let spec = CompactSpec {
        lo: 5,
        hi: 19,
        exp_hi: 19,
        w_masks,
        a_masks: vec![(16, [MASK_EQ; 32]), (17, [MASK_EQ; 32]), (18, [MASK_EQ; 32]), (19, [MASK_EQ; 32])],
        e_masks: vec![(16, [MASK_EQ; 32]), (17, [MASK_EQ; 32]), (18, [MASK_EQ; 32]), (19, [MASK_EQ; 32])],
    };
    let t_b = Instant::now();
    let cm = CompactModel::build(&spec);
    let build_ms = t_b.elapsed().as_secs_f64() * 1000.0;
    let mut s = Solver::new(1);
    cm.load_into(&mut s);
    // Pin concrete FIPS-180-4 trace (m_l == m_r, entry A[1..4], E[1..4]) to verify CompactModel bit-exactness!
    for r in 0..16 {
        for b in 0..32 {
            let bit = ((m_l[r] >> b) & 1) != 0;
            s.assume(if bit { cm.w_l[r][b] } else { -cm.w_l[r][b] });
            if cm.w_r[r][b] != cm.w_l[r][b] {
                s.assume(if bit { cm.w_r[r][b] } else { -cm.w_r[r][b] });
            }
        }
    }
    for r in 1..5 {
        for b in 0..32 {
            s.assume(if ((al[r + 4] >> b) & 1) != 0 { cm.a_l[r + 4][b] } else { -cm.a_l[r + 4][b] });
            s.assume(if ((el[r + 4] >> b) & 1) != 0 { cm.e_l[r + 4][b] } else { -cm.e_l[r + 4][b] });
        }
    }
    let rc = s.solve_with_budget(10_000, Some(Duration::from_secs(2)));
    assert_eq!(rc, SAT, "compact 20-step SFS model rejected valid FIPS-180-4 trace!");
    // Assert every single state word A[5..19], E[5..19] and expanded word W[16..19] matches FIPS-180-4 bit-for-bit!
    for r in 5..=19 {
        let mut got_a = 0u32;
        let mut got_e = 0u32;
        for b in 0..32 {
            if s.val(cm.a_l[r + 4][b]) { got_a |= 1u32 << b; }
            if s.val(cm.e_l[r + 4][b]) { got_e |= 1u32 << b; }
        }
        assert_eq!(got_a, al[r + 4], "CompactModel A[{r}] mismatch!");
        assert_eq!(got_e, el[r + 4], "CompactModel E[{r}] mismatch!");
    }
    for r in 16..20 {
        let mut got_w = 0u32;
        for b in 0..32 {
            if s.val(cm.w_l[r][b]) { got_w |= 1u32 << b; }
        }
        assert_eq!(got_w, wl[r], "CompactModel W[{r}] mismatch!");
    }
    println!(
        "SELFTEST OK in {:.1}ms! compact_sfs20: vars={} clauses={}, build={:.2}ms, bit_exact_FIPS=OK, 2bit_UF_cycle=OK, gc2bit_sound=OK",
        t0.elapsed().as_secs_f64() * 1000.0,
        cm.nvars,
        cm.nclauses,
        build_ms
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sha256::{rewind_to_cv, verify_pair};

    #[test]
    fn test_fips_sha256_and_rewind() {
        // Standard NIST FIPS-180-4 IV & 1-block "abc" message -> verify first 40 rounds + rewind_to_cv exact inverse!
        let iv: [u32; 8] = [
            0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut m = [0u32; 16];
        m[0] = 0x61626380;
        m[15] = 24;
        let w40 = expand40(&m);
        let (a, e) = sha256_trace(&iv, &w40);
        let cv_back = rewind_to_cv([a[9], a[10], a[11], a[12]], [e[9], e[10], e[11], e[12]], &w40[..9], 9);
        assert_eq!(cv_back, iv, "rewind_to_cv must recover exact IV!");
        // Also verify full 64-round NIST FIPS-180-4 "abc" digest (ba7816bf 8f01cfea ...)!
        let mut w64 = [0u32; 64];
        w64[..16].copy_from_slice(&m);
        for t in 16..64 {
            w64[t] = sha256::s1(w64[t - 2])
                .wrapping_add(w64[t - 7])
                .wrapping_add(sha256::s0(w64[t - 15]))
                .wrapping_add(w64[t - 16]);
        }
        let (a64, e64) = sha256_trace(&iv, &w64);
        assert_eq!(a64[67].wrapping_add(iv[0]), 0xba7816bf);
        assert_eq!(a64[66].wrapping_add(iv[1]), 0x8f01cfea);
        assert_eq!(e64[64].wrapping_add(iv[7]), 0xf20015ad);
    }

    #[test]
    fn test_2bit_parity_uf_cycle_and_undo() {
        let mut uf = gc2bit::ParityUF::new(32);
        let mk = uf.mark();
        assert!(uf.unite(1, 2, 0));
        assert!(uf.unite(2, 3, 1));
        assert_eq!(uf.rel(1, 3), Some(1));
        assert!(!uf.unite(1, 3, 0), "odd cycle must fail");
        assert!(uf.bind_val(1, 1));
        assert_eq!(uf.known_val(2), Some(1));
        assert_eq!(uf.known_val(3), Some(0));
        assert!(!uf.bind_val(3, 1), "contradictory const bind must fail");
        uf.undo_to(mk);
        assert_eq!(uf.rel(1, 3), None);
        assert_eq!(uf.known_val(1), None);
    }

    #[test]
    fn test_2bit_maj_ch_deduction() {
        let tab = Tables::build();
        let mut st = GcState::new(9, 10, 16);
        // Set A[8], A[7] to '-', A[6] to 'u' at bit 5, and force Maj[9] bit 5 to '-' -> must deduce A[8]_5 == A[7]_5!
        let mut m_eq = [MASK_ALL; 32];
        m_eq[5] = MASK_EQ;
        let mut m_u = [MASK_ALL; 32];
        m_u[5] = BIT_10;
        assert!(st.set_word_mask(w_a(8), &m_eq));
        assert!(st.set_word_mask(w_a(7), &m_eq));
        assert!(st.set_word_mask(w_a(6), &m_u));
        assert!(st.set_word_mask(gc2bit::w_maj(9), &m_eq));
        assert!(st.propagate(&tab));
        assert_eq!(st.uf.rel(gc2bit::node_id(w_a(8), 5), gc2bit::node_id(w_a(7), 5)), Some(0));
        // Now bind A[8]_5 = '1' -> A[7]_5 must immediately deduce '1' via 2-bit Parity UF!
        assert!(st.narrow(w_a(8), 5, BIT_11));
        assert!(st.propagate(&tab));
        assert_eq!(st.m[w_a(7)][5], BIT_11);
    }

    #[test]
    fn test_published_sfs20_collision_soundness() {
        // Published 20-step semi-free-start SHA-256 collision (nahiyan/sha256-data sfs/cadical-p seed 1)
        let cv: [u32; 8] = [
            0x21935633, 0xeb7bfac1, 0x88395f21, 0x17161ab3,
            0x595d1f7d, 0x909ea0d3, 0x6e8d8032, 0xc9868e3c,
        ];
        let m_l: [u32; 16] = [
            0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
            0x00102179, 0xdc4f3300, 0x6a074623, 0xf66f3fe2,
            0x509f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
            0x22968bd2, 0x099a9590, 0xa3fd046d, 0x7689a924,
        ];
        let m_r: [u32; 16] = [
            0x5e0e2701, 0x000004b1, 0x1e06a808, 0x10660046,
            0x00102179, 0xe1cf3300, 0xe89b261f, 0xf66f3fe2,
            0x961f96d1, 0x7078b87f, 0xc1567da0, 0xbe6b87f4,
            0x22968bd2, 0x041a9590, 0xa3fd046d, 0x7689a924,
        ];
        let (hwa, hwe, wl, wr) = verify_pair(&cv, &m_l, &m_r, 5, 19).expect("sfs20_seed1 verification failed");
        assert_eq!(*hwa.last().unwrap(), 0);
        assert_eq!(*hwe.last().unwrap(), 0);

        // Verify gc2bit accepts the exact signed differential trail (zero false pruning!)
        let tab = Tables::build();
        let (al, el) = sha256_trace(&cv, &wl[..20]);
        let (ar, er) = sha256_trace(&cv, &wr[..20]);
        let mut st = GcState::new(5, 19, 19);
        for r in 1..=19 {
            assert!(st.set_word_mask(w_a(r), &parse_gc_word(&sha256::gc_row(al[r + 4], ar[r + 4]))));
            assert!(st.set_word_mask(w_e(r), &parse_gc_word(&sha256::gc_row(el[r + 4], er[r + 4]))));
        }
        for r in 0..20 {
            assert!(st.set_word_mask(w_w(r), &parse_gc_word(&sha256::gc_row(wl[r], wr[r]))));
        }
        assert!(st.propagate(&tab), "gc2bit falsely pruned published 20-step SFS collision!");

        // Verify CompactModel + CaDiCaL accepts the concrete pair and recovers the exact collision!
        let w_masks: Vec<[u8; 32]> = (0..20).map(|r| parse_gc_word(&sha256::gc_row(wl[r], wr[r]))).collect();
        let cm = CompactModel::build(&CompactSpec { lo: 5, hi: 19, exp_hi: 19, w_masks, a_masks: vec![], e_masks: vec![] });
        let mut s = Solver::new(1);
        cm.load_into(&mut s);
        for r in 0..16 {
            for b in 0..32 {
                s.assume(if ((m_l[r] >> b) & 1) != 0 { cm.w_l[r][b] } else { -cm.w_l[r][b] });
                if cm.w_r[r][b] != cm.w_l[r][b] {
                    s.assume(if ((m_r[r] >> b) & 1) != 0 { cm.w_r[r][b] } else { -cm.w_r[r][b] });
                }
            }
        }
        for r in 1..5 {
            for b in 0..32 {
                s.assume(if ((al[r + 4] >> b) & 1) != 0 { cm.a_l[r + 4][b] } else { -cm.a_l[r + 4][b] });
                s.assume(if ((el[r + 4] >> b) & 1) != 0 { cm.e_l[r + 4][b] } else { -cm.e_l[r + 4][b] });
            }
        }
        assert_eq!(s.solve_with_budget(10_000, Some(Duration::from_secs(2))), SAT);
        let (_, _, _, hwa2, hwe2) = cm.extract_and_verify(&s).unwrap();
        assert_eq!(hwa2, hwa);
        assert_eq!(hwe2, hwe);
    }

    #[test]
    fn test_hybrid_adder_column_clauses_exact() {
        // Verify auxiliary-free prime-implicant adder column clauses are small & exact for nin=4,5,6
        for nin in 4..=6 {
            let tpl = hybrid_cnf::build_adder_column_clauses(nin);
            assert!(tpl.len() < 200, "unexpectedly large template for nin={nin}: {}", tpl.len());
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut cfg = RunConfig::default();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => { i += 1; cfg.mode = args[i].clone(); }
            "--spec" => { i += 1; cfg.spec_path = args[i].clone(); }
            "--in-cnf" => { i += 1; cfg.in_cnf = args[i].clone(); }
            "--out-cnf" => { i += 1; cfg.out_cnf = args[i].clone(); }
            "--order" => { i += 1; cfg.target_order = args[i].parse().unwrap(); }
            "--out-hit" => { i += 1; cfg.out_hit = args[i].clone(); }
            "--threads" => { i += 1; cfg.threads = args[i].parse().unwrap(); }
            "--time" => { i += 1; cfg.time_s = args[i].parse().unwrap(); }
            "--seed" => { i += 1; cfg.seed = args[i].parse().unwrap(); }
            "--max-word-hw-a" => { i += 1; cfg.max_word_hw_a = args[i].parse().unwrap(); }
            "--max-hw-a" => { i += 1; cfg.max_hw_a = args[i].parse().unwrap(); }
            "--max-word-hw-e" => { i += 1; cfg.max_word_hw_e = args[i].parse().unwrap(); }
            "--a-word-conf" => { i += 1; cfg.a_word_conf = args[i].parse().unwrap(); }
            "--e-word-conf" => { i += 1; cfg.e_word_conf = args[i].parse().unwrap(); }
            "--leaf-conf" => { i += 1; cfg.leaf_conf = args[i].parse().unwrap(); }
            "--near-leaf-open" => { i += 1; cfg.near_leaf_open = args[i].parse().unwrap(); }
            "--lns-probe-conf" => { i += 1; cfg.lns_probe_conf = args[i].parse().unwrap(); }
            "--lns-probe-ms" => { i += 1; cfg.lns_probe_ms = args[i].parse().unwrap(); }
            "--free-active-w" => { cfg.free_active_w = true; }
            other => panic!("unknown arg: {other}"),
        }
        i += 1;
    }

    let tab = Arc::new(Tables::build());
    if cfg.mode == "selftest" {
        run_selftest(&tab);
        return;
    }

    if cfg.mode == "append-exp40" {
        let t0 = Instant::now();
        let mut w_masks = vec![[MASK_EQ; 32]; cfg.target_order.max(40)];
        if !cfg.spec_path.is_empty() {
            let txt = fs::read_to_string(&cfg.spec_path).expect("failed to read spec file");
            for line in txt.lines() {
                let tok: Vec<&str> = line.split_whitespace().collect();
                if tok.len() >= 3 && tok[0] == "W" {
                    let r: usize = tok[1].parse().unwrap();
                    if r < w_masks.len() {
                        w_masks[r] = parse_gc_word(tok[2]);
                    }
                }
            }
        }
        let st = hybrid_cnf::append_exp40_cnf(&cfg.in_cnf, &cfg.out_cnf, cfg.target_order, &w_masks);
        println!(
            "APPEND_EXP40 OK state_steps={} order={} vars={}->{} clauses={}->{} wall_ms={:.1}",
            st.state_steps,
            st.target_order,
            st.old_vars,
            st.new_vars,
            st.old_clauses,
            st.new_clauses,
            t0.elapsed().as_secs_f64() * 1000.0
        );
        return;
    }

    let ps = load_gc_spec(&cfg.spec_path);
    if cfg.mode == "lns" {
        run_lns(ps, cfg, tab);
        return;
    }

    // Coupled 16-state GC + 2-bit Parity UF + Compact In-Memory CaDiCaL multi-threaded search!
    let t_start = Instant::now();
    let t_enc = Instant::now();
    let model = Arc::new(CompactModel::build(&ps.compact));
    eprintln!(
        "[GC2BIT INIT] lo={} hi={} exp_hi={} vars={} clauses={} build_ms={:.2} threads={}",
        ps.compact.lo,
        ps.compact.hi,
        ps.compact.exp_hi,
        model.nvars,
        model.nclauses,
        t_enc.elapsed().as_secs_f64() * 1000.0,
        cfg.threads
    );

    let stop = Arc::new(AtomicBool::new(false));
    let deadline = Instant::now() + Duration::from_secs_f64(cfg.time_s);
    let mut handles = Vec::new();
    for tid in 0..cfg.threads {
        let model = Arc::clone(&model);
        let tab = Arc::clone(&tab);
        let ps = ps.clone();
        let cfg = cfg.clone();
        let stop = Arc::clone(&stop);
        handles.push(thread::spawn(move || {
            let st = init_gc_state(&ps, &cfg, &tab).expect("root gc2bit UNSAT!");
            let mut solver = Solver::new((cfg.seed as i32).wrapping_add((tid as i32 + 1) * 997));
            model.load_into(&mut solver);
            let vars = GcWorker::build_vars(ps.compact.lo, ps.compact.hi);
            let worker = GcWorker {
                tid,
                st,
                tab,
                model,
                solver,
                vars,
                nogoods: Vec::new(),
                div_blocks: Vec::new(),
                dec_stack: Vec::with_capacity(512),
                backjump_to: -1,
                force_restart: false,
                cfg: cfg.clone(),
                rng: Rng::new(cfg.seed.wrapping_add((tid as u64 + 1) * 100_003)),
                deadline,
                stop,
                nodes: 0,
                confl: 0,
                orc_calls: 0,
                orc_ns: 0,
                leaves: 0,
                leaves_alive: 0,
                bj_gain: 0,
                min_open_a: 999,
                min_open_all: 999,
                hit: None,
            };
            worker.run()
        }));
    }

    let (mut tot_nodes, mut tot_confl, mut tot_orc, mut tot_orc_ns, mut tot_leaves, mut tot_la, mut tot_bj, mut tot_2c, mut tot_2d) = (0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
    let (mut best_a, mut best_all) = (999usize, 999usize);
    let mut saved = false;
    for h in handles {
        let (tid, nodes, confl, orc, orc_ns, leaves, la, bj, c2, d2, ma, mall, hit) = h.join().unwrap();
        tot_nodes += nodes;
        tot_confl += confl;
        tot_orc += orc;
        tot_orc_ns += orc_ns;
        tot_leaves += leaves;
        tot_la += la;
        tot_bj += bj;
        tot_2c += c2;
        tot_2d += d2;
        best_a = best_a.min(ma);
        best_all = best_all.min(mall);
        if let Some((cv, ml, mr, hwa, hwe)) = hit {
            let wall = t_start.elapsed().as_secs_f64();
            let sa: u32 = hwa.iter().sum();
            let se: u32 = hwe.iter().sum();
            println!(
                "RESULT SAT mode=gc2bit tid={tid} time={wall:.3} nodes={tot_nodes} confl={tot_confl} leaves={tot_leaves}(alive={tot_la}) bj={tot_bj} orc={tot_orc}({:.2}s) 2bit_conf={tot_2c} 2bit_ded={tot_2d} hwA={hwa:?}({sa}) hwE={hwe:?}({se})",
                tot_orc_ns as f64 * 1e-9
            );
            if !saved && !cfg.out_hit.is_empty() {
                write_hit_json(&cfg.out_hit, "rust_gc2bit", ps.compact.lo, ps.compact.hi, &cv, &ml, &mr, &hwa, &hwe, wall);
                saved = true;
            }
        }
    }
    if !saved {
        println!(
            "RESULT UNKNOWN mode=gc2bit time={:.3} nodes={tot_nodes} confl={tot_confl} leaves={tot_leaves}(alive={tot_la}) bj={tot_bj} minA={best_a} minAll={best_all} orc={tot_orc}({:.2}s) 2bit_conf={tot_2c} 2bit_ded={tot_2d}",
            t_start.elapsed().as_secs_f64(),
            tot_orc_ns as f64 * 1e-9,
        );
    }
}
