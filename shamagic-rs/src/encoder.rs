//! Ultra-compact in-memory Dual-Lane SHA-256 SAT Encoder (ZERO pairspec / nejati / espresso / disk I/O!).
//!
//! Encodes ONLY:
//!   - Active compression rounds `lo..=hi` only (zero dead prefix/suffix compression rounds!),
//!   - Shared single-lane variables for entry state (A[lo-4..lo-1], E[lo-4..lo-1]), exit collision (A[hi], E[hi]),
//!     and all common W words (zero-difference message words),
//!   - Exact message expansion W[16..=exp_hi] (skipping redundant R-lane adders when all inputs & output are common!).
//!
//! Typical size for an active 11-round core + 40-step schedule: ~19k vars, ~145k clauses (~7-8x smaller than encoding all rounds),
//! built directly in RAM in ~5 milliseconds!

use crate::cadical::Solver;
use crate::sha256::{rewind_to_cv, verify_pair, K};

pub const BIT_00: u8 = 1; // (0, 0) '0'
pub const BIT_01: u8 = 2; // (0, 1) 'n'
pub const BIT_10: u8 = 4; // (1, 0) 'u'
pub const BIT_11: u8 = 8; // (1, 1) '1'
pub const MASK_EQ: u8 = BIT_00 | BIT_11;
pub const MASK_X: u8 = BIT_01 | BIT_10;
pub const MASK_ALL: u8 = 15;

pub fn parse_gc_char(c: char) -> u8 {
    match c {
        '0' => BIT_00,
        'n' => BIT_01,
        'u' => BIT_10,
        '1' => BIT_11,
        '-' | '=' => MASK_EQ,
        'x' => MASK_X,
        '?' => MASK_ALL,
        '3' => BIT_00 | BIT_01,
        '5' => BIT_00 | BIT_10,
        '7' => BIT_00 | BIT_01 | BIT_10,
        'A' => BIT_01 | BIT_11,
        'B' => BIT_00 | BIT_01 | BIT_11,
        'C' => BIT_10 | BIT_11,
        'D' => BIT_00 | BIT_10 | BIT_11,
        'E' => BIT_01 | BIT_10 | BIT_11,
        _ => MASK_ALL,
    }
}

pub fn parse_gc_word(s: &str) -> [u8; 32] {
    let mut out = [MASK_ALL; 32];
    let bytes = s.as_bytes();
    assert_eq!(bytes.len(), 32, "gc word must have 32 chars, got '{}'", s);
    for (i, &ch) in bytes.iter().enumerate() {
        out[31 - i] = parse_gc_char(ch as char);
    }
    out
}

#[allow(dead_code)]
pub fn format_gc_word(m: &[u8; 32]) -> String {
    let mut s = String::with_capacity(32);
    for b in (0..32).rev() {
        s.push(match m[b] {
            BIT_00 => '0',
            BIT_01 => 'n',
            BIT_10 => 'u',
            BIT_11 => '1',
            MASK_EQ => '-',
            MASK_X => 'x',
            MASK_ALL => '?',
            3 => '3',
            5 => '5',
            7 => '7',
            10 => 'A',
            11 => 'B',
            12 => 'C',
            13 => 'D',
            14 => 'E',
            0 => '#',
            _ => '?',
        });
    }
    s
}

#[derive(Clone)]
pub struct CompactSpec {
    pub lo: usize,
    pub hi: usize,
    pub exp_hi: usize, // e.g. 16 for 8R-r17, 39 for full 40R expand40
    pub w_masks: Vec<[u8; 32]>, // length exp_hi + 1
    pub a_masks: Vec<(usize, [u8; 32])>,
    pub e_masks: Vec<(usize, [u8; 32])>,
}

pub struct CompactModel {
    pub lo: usize,
    pub hi: usize,
    pub exp_hi: usize,
    pub nvars: i32,
    pub nclauses: usize,
    #[allow(dead_code)]
    pub const_true: i32,
    // Indexed by r + 4 (so r = lo-4..=hi lives at indices lo..=hi+4)
    pub a_l: Vec<[i32; 32]>,
    pub a_r: Vec<[i32; 32]>,
    pub a_d: Vec<[i32; 32]>, // 0 if shared common
    pub e_l: Vec<[i32; 32]>,
    pub e_r: Vec<[i32; 32]>,
    pub e_d: Vec<[i32; 32]>,
    // Indexed by r = 0..=exp_hi
    pub w_l: Vec<[i32; 32]>,
    pub w_r: Vec<[i32; 32]>,
    pub w_d: Vec<[i32; 32]>,
    pub clauses: Vec<Vec<i32>>,
}

struct Builder {
    nvars: i32,
    clauses: Vec<Vec<i32>>,
    const_true: i32,
}

impl Builder {
    fn new() -> Self {
        let mut b = Self {
            nvars: 0,
            clauses: Vec::with_capacity(200_000),
            const_true: 0,
        };
        let t = b.new_var();
        b.add(&[t]);
        b.const_true = t;
        b
    }

    #[inline]
    fn new_var(&mut self) -> i32 {
        self.nvars += 1;
        self.nvars
    }

    #[inline]
    fn new_word(&mut self) -> [i32; 32] {
        let mut w = [0i32; 32];
        for v in &mut w {
            *v = self.new_var();
        }
        w
    }

    #[inline]
    fn add(&mut self, lits: &[i32]) {
        self.clauses.push(lits.to_vec());
    }

    /// Encode z = a ^ b (4 clauses)
    #[inline]
    fn xor2(&mut self, a: i32, b: i32) -> i32 {
        let z = self.new_var();
        self.add(&[-a, -b, -z]);
        self.add(&[a, b, -z]);
        self.add(&[a, -b, z]);
        self.add(&[-a, b, z]);
        z
    }

    /// Encode z = a ^ b ^ c (8 clauses)
    #[inline]
    fn xor3(&mut self, a: i32, b: i32, c: i32) -> i32 {
        let z = self.new_var();
        self.add(&[a, b, c, -z]);
        self.add(&[a, -b, -c, -z]);
        self.add(&[-a, b, -c, -z]);
        self.add(&[-a, -b, c, -z]);
        self.add(&[-a, -b, -c, z]);
        self.add(&[-a, b, c, z]);
        self.add(&[a, -b, c, z]);
        self.add(&[a, b, -c, z]);
        z
    }

    /// Encode z = Ch(x, y, w) = (x & y) ^ (!x & w) (6 clauses, exact + redundant consensus)
    #[inline]
    fn ch_bit(&mut self, x: i32, y: i32, w: i32) -> i32 {
        let z = self.new_var();
        self.add(&[-x, y, -z]);
        self.add(&[-x, -y, z]);
        self.add(&[x, w, -z]);
        self.add(&[x, -w, z]);
        self.add(&[y, w, -z]);
        self.add(&[-y, -w, z]);
        z
    }

    /// Encode z = Maj(x, y, w) (6 clauses)
    #[inline]
    fn maj_bit(&mut self, x: i32, y: i32, w: i32) -> i32 {
        let z = self.new_var();
        self.add(&[-x, -y, z]);
        self.add(&[-x, -w, z]);
        self.add(&[-y, -w, z]);
        self.add(&[x, y, -z]);
        self.add(&[x, w, -z]);
        self.add(&[y, w, -z]);
        z
    }

    /// Half adder: (s, c) = a + b
    #[allow(dead_code)]
    #[inline]
    fn half_adder(&mut self, a: i32, b: i32) -> (i32, i32) {
        let s = self.xor2(a, b);
        let c = self.new_var();
        self.add(&[-a, -b, c]);
        self.add(&[a, -c]);
        self.add(&[b, -c]);
        (s, c)
    }

    /// Full adder: (s, c) = a + b + cin
    #[inline]
    fn full_adder(&mut self, a: i32, b: i32, cin: i32) -> (i32, i32) {
        let s = self.xor3(a, b, cin);
        let c = self.maj_bit(a, b, cin);
        (s, c)
    }

    /// Exact multi-operand 32-bit modular addition: out = sum(ops) + const_k (mod 2^32) via Wallace/CSA reduction!
    fn add_words(&mut self, ops: &[[i32; 32]], const_k: u32, out: [i32; 32]) {
        let mut cols: [Vec<i32>; 32] = std::array::from_fn(|_| Vec::with_capacity(8));
        for op in ops {
            for b in 0..32 {
                cols[b].push(op[b]);
            }
        }
        if const_k != 0 {
            for b in 0..32 {
                if (const_k >> b) & 1 != 0 {
                    cols[b].push(self.const_true);
                }
            }
        }
        for b in 0..32 {
            while cols[b].len() > 3 {
                let x = cols[b].pop().unwrap();
                let y = cols[b].pop().unwrap();
                let z = cols[b].pop().unwrap();
                let (s, c) = self.full_adder(x, y, z);
                cols[b].push(s);
                if b + 1 < 32 {
                    cols[b + 1].push(c);
                }
            }
            match cols[b].len() {
                0 => {
                    self.add(&[-out[b]]);
                }
                1 => {
                    let x = cols[b][0];
                    self.add(&[-x, out[b]]);
                    self.add(&[x, -out[b]]);
                }
                2 => {
                    let x = cols[b][0];
                    let y = cols[b][1];
                    // out[b] = x ^ y, carry = x & y
                    self.add(&[-x, -y, -out[b]]);
                    self.add(&[x, y, -out[b]]);
                    self.add(&[x, -y, out[b]]);
                    self.add(&[-x, y, out[b]]);
                    if b + 1 < 32 {
                        let c = self.new_var();
                        self.add(&[-x, -y, c]);
                        self.add(&[x, -c]);
                        self.add(&[y, -c]);
                        cols[b + 1].push(c);
                    }
                }
                3 => {
                    let x = cols[b][0];
                    let y = cols[b][1];
                    let z = cols[b][2];
                    // out[b] = x ^ y ^ z
                    self.add(&[x, y, z, -out[b]]);
                    self.add(&[x, -y, -z, -out[b]]);
                    self.add(&[-x, y, -z, -out[b]]);
                    self.add(&[-x, -y, z, -out[b]]);
                    self.add(&[-x, -y, -z, out[b]]);
                    self.add(&[-x, y, z, out[b]]);
                    self.add(&[x, -y, z, out[b]]);
                    self.add(&[x, y, -z, out[b]]);
                    if b + 1 < 32 {
                        let c = self.maj_bit(x, y, z);
                        cols[b + 1].push(c);
                    }
                }
                _ => unreachable!(),
            }
        }
    }

    fn cap_s0_word(&mut self, x: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            out[b] = self.xor3(x[(b + 2) & 31], x[(b + 13) & 31], x[(b + 22) & 31]);
        }
        out
    }

    fn cap_s1_word(&mut self, x: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            out[b] = self.xor3(x[(b + 6) & 31], x[(b + 11) & 31], x[(b + 25) & 31]);
        }
        out
    }

    fn s0_word(&mut self, x: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            if b + 3 < 32 {
                out[b] = self.xor3(x[(b + 7) & 31], x[(b + 18) & 31], x[b + 3]);
            } else {
                out[b] = self.xor2(x[(b + 7) & 31], x[(b + 18) & 31]);
            }
        }
        out
    }

    fn s1_word(&mut self, x: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            if b + 10 < 32 {
                out[b] = self.xor3(x[(b + 17) & 31], x[(b + 19) & 31], x[b + 10]);
            } else {
                out[b] = self.xor2(x[(b + 17) & 31], x[(b + 19) & 31]);
            }
        }
        out
    }

    fn ch_word(&mut self, x: &[i32; 32], y: &[i32; 32], z: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            out[b] = self.ch_bit(x[b], y[b], z[b]);
        }
        out
    }

    fn maj_word(&mut self, x: &[i32; 32], y: &[i32; 32], z: &[i32; 32]) -> [i32; 32] {
        let mut out = [0i32; 32];
        for b in 0..32 {
            out[b] = self.maj_bit(x[b], y[b], z[b]);
        }
        out
    }

    fn enforce_gc_word(&mut self, l: &[i32; 32], r: &[i32; 32], d: &[i32; 32], m: &[u8; 32]) {
        for b in 0..32 {
            let mask = m[b];
            assert_ne!(mask, 0, "empty GC mask in spec");
            if mask == MASK_ALL {
                continue;
            }
            if l[b] == r[b] {
                // Shared common bit (only 00 or 11 possible)
                let eq = mask & MASK_EQ;
                assert_ne!(eq, 0, "contradictory diff constraint on common bit");
                if eq == BIT_00 {
                    self.add(&[-l[b]]);
                } else if eq == BIT_11 {
                    self.add(&[l[b]]);
                }
                continue;
            }
            // Directly forbid disallowed (L, R) pairs — minimal & exact!
            if (mask & BIT_00) == 0 {
                self.add(&[l[b], r[b]]);
            }
            if (mask & BIT_01) == 0 {
                self.add(&[l[b], -r[b]]);
            }
            if (mask & BIT_10) == 0 {
                self.add(&[-l[b], r[b]]);
            }
            if (mask & BIT_11) == 0 {
                self.add(&[-l[b], -r[b]]);
            }
            // Also propagate unit on d[b] for fast BCP!
            if d[b] != 0 {
                if (mask & MASK_X) == 0 {
                    self.add(&[-d[b]]);
                } else if (mask & MASK_EQ) == 0 {
                    self.add(&[d[b]]);
                }
            }
        }
    }
}

impl CompactModel {
    pub fn build(spec: &CompactSpec) -> Self {
        let lo = spec.lo;
        let hi = spec.hi;
        let exp_hi = spec.exp_hi;
        assert!(lo >= 4 && hi >= lo && exp_hi >= hi);
        assert_eq!(spec.w_masks.len(), exp_hi + 1);

        let mut b = Builder::new();
        let nstate = hi + 5;
        let mut a_l = vec![[0i32; 32]; nstate];
        let mut a_r = vec![[0i32; 32]; nstate];
        let mut a_d = vec![[0i32; 32]; nstate];
        let mut e_l = vec![[0i32; 32]; nstate];
        let mut e_r = vec![[0i32; 32]; nstate];
        let mut e_d = vec![[0i32; 32]; nstate];

        // Identify pinned-all-zero A/E words so we can share single-lane vars immediately!
        let mut a_is_common = vec![false; nstate];
        let mut e_is_common = vec![false; nstate];
        for r in (lo - 4)..lo {
            a_is_common[r + 4] = true;
            e_is_common[r + 4] = true;
        }
        let hi_a_has_diff = spec
            .a_masks
            .iter()
            .any(|&(r, m)| r == hi && m.iter().any(|&x| (x & MASK_X) != 0));
        let hi_e_has_diff = spec
            .e_masks
            .iter()
            .any(|&(r, m)| r == hi && m.iter().any(|&x| (x & MASK_X) != 0));
        a_is_common[hi + 4] = !hi_a_has_diff;
        e_is_common[hi + 4] = !hi_e_has_diff;
        for &(r, m) in &spec.a_masks {
            if r <= hi && m.iter().all(|&x| (x & MASK_X) == 0) {
                a_is_common[r + 4] = true;
            }
        }
        for &(r, m) in &spec.e_masks {
            if r <= hi && m.iter().all(|&x| (x & MASK_X) == 0) {
                e_is_common[r + 4] = true;
            }
        }

        // Allocate state vars ONLY for r = lo-4..=hi (ZERO dead rounds 0..lo-5 or hi+1..39!)
        for r in (lo - 4)..=hi {
            let idx = r + 4;
            a_l[idx] = b.new_word();
            if a_is_common[idx] {
                a_r[idx] = a_l[idx];
            } else {
                a_r[idx] = b.new_word();
                for bit in 0..32 {
                    a_d[idx][bit] = b.xor2(a_l[idx][bit], a_r[idx][bit]);
                }
            }
            e_l[idx] = b.new_word();
            if e_is_common[idx] {
                e_r[idx] = e_l[idx];
            } else {
                e_r[idx] = b.new_word();
                for bit in 0..32 {
                    e_d[idx][bit] = b.xor2(e_l[idx][bit], e_r[idx][bit]);
                }
            }
        }

        // Allocate W[0..=exp_hi], sharing single-lane vars for every common W word!
        let mut w_l = vec![[0i32; 32]; exp_hi + 1];
        let mut w_r = vec![[0i32; 32]; exp_hi + 1];
        let mut w_d = vec![[0i32; 32]; exp_hi + 1];
        let mut w_common = vec![false; exp_hi + 1];
        for r in 0..=exp_hi {
            let is_c = spec.w_masks[r].iter().all(|&x| (x & MASK_X) == 0);
            w_common[r] = is_c;
            w_l[r] = b.new_word();
            if is_c {
                w_r[r] = w_l[r];
            } else {
                w_r[r] = b.new_word();
                for bit in 0..32 {
                    w_d[r][bit] = b.xor2(w_l[r][bit], w_r[r][bit]);
                }
            }
            b.enforce_gc_word(&w_l[r], &w_r[r], &w_d[r], &spec.w_masks[r]);
        }

        // Enforce A & E spec constraints
        for &(r, m) in &spec.a_masks {
            if r <= hi {
                b.enforce_gc_word(&a_l[r + 4], &a_r[r + 4], &a_d[r + 4], &m);
            }
        }
        for &(r, m) in &spec.e_masks {
            if r <= hi {
                b.enforce_gc_word(&e_l[r + 4], &e_r[r + 4], &e_d[r + 4], &m);
            }
        }

        // Encode message expansion W[16..=exp_hi] (skipping R-lane if all 4 inputs & output are shared common!)
        for t in 16..=exp_hi {
            let s0_l = b.s0_word(&w_l[t - 15]);
            let s1_l = b.s1_word(&w_l[t - 2]);
            b.add_words(&[w_l[t - 16], s0_l, w_l[t - 7], s1_l], 0, w_l[t]);

            let all_c = w_common[t]
                && w_common[t - 16]
                && w_common[t - 15]
                && w_common[t - 7]
                && w_common[t - 2];
            if !all_c {
                let s0_r = if w_common[t - 15] {
                    s0_l
                } else {
                    b.s0_word(&w_r[t - 15])
                };
                let s1_r = if w_common[t - 2] {
                    s1_l
                } else {
                    b.s1_word(&w_r[t - 2])
                };
                b.add_words(&[w_r[t - 16], s0_r, w_r[t - 7], s1_r], 0, w_r[t]);
            }
        }

        // Encode ONLY compression rounds r = lo..=hi (ZERO dead rounds 0..lo-1 or hi+1..39!)
        for r in lo..=hi {
            let idx = r + 4;
            // Left lane
            let sg1_l = b.cap_s1_word(&e_l[idx - 1]);
            let ch_l = b.ch_word(&e_l[idx - 1], &e_l[idx - 2], &e_l[idx - 3]);
            let t1_l = b.new_word();
            b.add_words(&[e_l[idx - 4], sg1_l, ch_l, w_l[r]], K[r], t1_l);

            let sg0_l = b.cap_s0_word(&a_l[idx - 1]);
            let maj_l = b.maj_word(&a_l[idx - 1], &a_l[idx - 2], &a_l[idx - 3]);
            let t2_l = b.new_word();
            b.add_words(&[sg0_l, maj_l], 0, t2_l);

            b.add_words(&[a_l[idx - 4], t1_l], 0, e_l[idx]);
            b.add_words(&[t1_l, t2_l], 0, a_l[idx]);
            // Redundant T1-eliminated direct A-E relation: A[r] + A[r-4] == E[r] + T2[r] (mod 2^32)
            let ae_l = b.new_word();
            b.add_words(&[a_l[idx], a_l[idx - 4]], 0, ae_l);
            b.add_words(&[e_l[idx], t2_l], 0, ae_l);

            // Right lane (reusing identical shared subwords whenever inputs are shared common!)
            let sg1_r = if e_is_common[idx - 1] {
                sg1_l
            } else {
                b.cap_s1_word(&e_r[idx - 1])
            };
            let ch_r = if e_is_common[idx - 1] && e_is_common[idx - 2] && e_is_common[idx - 3] {
                ch_l
            } else {
                b.ch_word(&e_r[idx - 1], &e_r[idx - 2], &e_r[idx - 3])
            };
            let t1_r = b.new_word();
            b.add_words(&[e_r[idx - 4], sg1_r, ch_r, w_r[r]], K[r], t1_r);

            let sg0_r = if a_is_common[idx - 1] {
                sg0_l
            } else {
                b.cap_s0_word(&a_r[idx - 1])
            };
            let maj_r = if a_is_common[idx - 1] && a_is_common[idx - 2] && a_is_common[idx - 3] {
                maj_l
            } else {
                b.maj_word(&a_r[idx - 1], &a_r[idx - 2], &a_r[idx - 3])
            };
            let t2_r = b.new_word();
            b.add_words(&[sg0_r, maj_r], 0, t2_r);

            b.add_words(&[a_r[idx - 4], t1_r], 0, e_r[idx]);
            b.add_words(&[t1_r, t2_r], 0, a_r[idx]);
            let ae_r = b.new_word();
            b.add_words(&[a_r[idx], a_r[idx - 4]], 0, ae_r);
            b.add_words(&[e_r[idx], t2_r], 0, ae_r);
        }

        let nclauses = b.clauses.len();
        Self {
            lo,
            hi,
            exp_hi,
            nvars: b.nvars,
            nclauses,
            const_true: b.const_true,
            a_l,
            a_r,
            a_d,
            e_l,
            e_r,
            e_d,
            w_l,
            w_r,
            w_d,
            clauses: b.clauses,
        }
    }

    /// Load all clauses directly into an in-memory CaDiCaL solver and freeze all A/E/W assumption vars!
    pub fn load_into(&self, s: &mut Solver) {
        for cl in &self.clauses {
            s.add_clause(cl);
        }
        for r in self.lo..=self.hi {
            let idx = r + 4;
            for bit in 0..32 {
                s.freeze(self.a_l[idx][bit]);
                if self.a_r[idx][bit] != self.a_l[idx][bit] {
                    s.freeze(self.a_r[idx][bit]);
                    s.freeze(self.a_d[idx][bit]);
                }
                s.freeze(self.e_l[idx][bit]);
                if self.e_r[idx][bit] != self.e_l[idx][bit] {
                    s.freeze(self.e_r[idx][bit]);
                    s.freeze(self.e_d[idx][bit]);
                }
            }
        }
        for r in 0..=self.exp_hi {
            for bit in 0..32 {
                s.freeze(self.w_l[r][bit]);
                if self.w_r[r][bit] != self.w_l[r][bit] {
                    s.freeze(self.w_r[r][bit]);
                    s.freeze(self.w_d[r][bit]);
                }
            }
        }
    }

    /// Push exact assumptions for a 4-bit GC mask on a single `(l, r, d)` bit triple.
    /// Returns the literals assumed (so callers can inspect `solver.failed(lit)` for 1-UIP nogood extraction!).
    #[inline]
    pub fn assume_bit_mask(
        s: &mut Solver,
        l: i32,
        r: i32,
        d: i32,
        mask: u8,
        out_lits: &mut Vec<(i32, usize, u8)>,
        tag_word: usize,
        tag_bit: u8,
    ) -> bool {
        if mask == MASK_ALL {
            return true;
        }
        if l == r {
            let eq = mask & MASK_EQ;
            if eq == 0 {
                return false;
            }
            if eq == BIT_00 {
                s.assume(-l);
                out_lits.push((-l, tag_word, tag_bit));
            } else if eq == BIT_11 {
                s.assume(l);
                out_lits.push((l, tag_word, tag_bit));
            }
            return true;
        }
        match mask {
            BIT_00 => {
                s.assume(-l);
                s.assume(-r);
                out_lits.push((-l, tag_word, tag_bit));
                out_lits.push((-r, tag_word, tag_bit));
            }
            BIT_01 => {
                s.assume(-l);
                s.assume(r);
                out_lits.push((-l, tag_word, tag_bit));
                out_lits.push((r, tag_word, tag_bit));
            }
            BIT_10 => {
                s.assume(l);
                s.assume(-r);
                out_lits.push((l, tag_word, tag_bit));
                out_lits.push((-r, tag_word, tag_bit));
            }
            BIT_11 => {
                s.assume(l);
                s.assume(r);
                out_lits.push((l, tag_word, tag_bit));
                out_lits.push((r, tag_word, tag_bit));
            }
            MASK_EQ => {
                s.assume(-d);
                out_lits.push((-d, tag_word, tag_bit));
            }
            MASK_X => {
                s.assume(d);
                out_lits.push((d, tag_word, tag_bit));
            }
            3 => {
                // {00, 01} => l == 0
                s.assume(-l);
                out_lits.push((-l, tag_word, tag_bit));
            }
            12 => {
                // {10, 11} => l == 1
                s.assume(l);
                out_lits.push((l, tag_word, tag_bit));
            }
            5 => {
                // {00, 10} => r == 0
                s.assume(-r);
                out_lits.push((-r, tag_word, tag_bit));
            }
            10 => {
                // {01, 11} => r == 1
                s.assume(r);
                out_lits.push((r, tag_word, tag_bit));
            }
            _ => {}
        }
        true
    }

    fn read_word(s: &Solver, w: &[i32; 32]) -> u32 {
        let mut v = 0u32;
        for b in 0..32 {
            if s.val(w[b]) {
                v |= 1u32 << b;
            }
        }
        v
    }

    /// Extracts concrete `(cv_shared, m_l, m_r)` from a SAT CaDiCaL assignment and strictly verifies it via FIPS-180-4!
    pub fn extract_and_verify(
        &self,
        s: &Solver,
    ) -> Result<([u32; 8], [u32; 16], [u32; 16], Vec<u32>, Vec<u32>), String> {
        let mut m_l = [0u32; 16];
        let mut m_r = [0u32; 16];
        for r in 0..16 {
            m_l[r] = Self::read_word(s, &self.w_l[r]);
            m_r[r] = Self::read_word(s, &self.w_r[r]);
        }
        let mut a_ent = [0u32; 4];
        let mut e_ent = [0u32; 4];
        for k in 0..4 {
            let idx = (self.lo - 4 + k) + 4;
            a_ent[k] = Self::read_word(s, &self.a_l[idx]);
            e_ent[k] = Self::read_word(s, &self.e_l[idx]);
        }
        let cv = rewind_to_cv(a_ent, e_ent, &m_l[..self.lo], self.lo);
        let (hwa, hwe, _, _) = verify_pair(&cv, &m_l, &m_r, self.lo, self.hi)?;
        Ok((cv, m_l, m_r, hwa, hwe))
    }
}
