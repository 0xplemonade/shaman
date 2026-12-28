//! Ultra-compact in-memory Dual-Lane SHA-256 SAT Encoder (ZERO pairspec / nejati / espresso / disk I/O!).
//!
//! v0.2 upgrades:
//!   - Full `MAX_ROUNDS = 64` support (`R=40..64`), explicit `ExitMode` (`FullState8`, `OpenTail`, `ExitAEOnly`)
//!     and `EntryMode` (`SharedCv`, `PairCv`).
//!   - Strict validation: rejects `r < lo - 4` / `r > hi` (never emits empty clause `[]`), merges duplicate
//!     masks cleanly, rejects invalid GC characters (never widens silently to `MASK_ALL`).
//!   - Complete `assume_bit_mask` covering ALL 16 4-bit masks (including `0`, `7`, `11`, `13`, `14`).
//!   - Freezes entry-state variables `(lo - 4)..lo` in `load_into`.
//!   - Shares common right-lane `T1`/`T2`/`AE` subwords when all inputs are common.
//!   - Supports dynamic per-`W[16]` `dW[11]` (`w_masks[11]=MASK_ALL` + `dW[18]==0x80000000` + `HitRecord.dw11`)
//!     and exact GF(2) parity clauses (including verified `R42_05FE` `F_14` pop-2 XOR parities).

use crate::cadical::Solver;
use crate::sha256::{
    check_dynamic_dw11, expand_rounds, rewind_to_cv, verify_pair_ext, EntryMode, ExitMode,
    VerifyOptions, K, MAX_ROUNDS,
};

pub const BIT_00: u8 = 1; // (0, 0) '0'
pub const BIT_01: u8 = 2; // (0, 1) 'n'
pub const BIT_10: u8 = 4; // (1, 0) 'u'
pub const BIT_11: u8 = 8; // (1, 1) '1'
pub const MASK_EQ: u8 = BIT_00 | BIT_11;
pub const MASK_X: u8 = BIT_01 | BIT_10;
pub const MASK_ALL: u8 = 15;

/// Strict parser for a single 16-state generalized-condition character.
/// Rejects unknown characters rather than silently widening to `MASK_ALL`.
pub fn try_parse_gc_char(c: char) -> Result<u8, String> {
    match c {
        '0' => Ok(BIT_00),
        'n' => Ok(BIT_01),
        'u' => Ok(BIT_10),
        '1' => Ok(BIT_11),
        '-' | '=' => Ok(MASK_EQ),
        'x' => Ok(MASK_X),
        '?' => Ok(MASK_ALL),
        '3' => Ok(BIT_00 | BIT_01),
        '5' => Ok(BIT_00 | BIT_10),
        '7' => Ok(BIT_00 | BIT_01 | BIT_10),
        'A' => Ok(BIT_01 | BIT_11),
        'B' => Ok(BIT_00 | BIT_01 | BIT_11),
        'C' => Ok(BIT_10 | BIT_11),
        'D' => Ok(BIT_00 | BIT_10 | BIT_11),
        'E' => Ok(BIT_01 | BIT_10 | BIT_11),
        _ => Err(format!("invalid GC character '{c}'")),
    }
}

pub fn parse_gc_char(c: char) -> u8 {
    try_parse_gc_char(c).unwrap_or_else(|e| panic!("{e}"))
}

/// Strict parser for a 32-character MSB-first ASCII GC word string.
pub fn try_parse_gc_word(s: &str) -> Result<[u8; 32], String> {
    if !s.is_ascii() {
        return Err(format!("gc word must be ASCII, got '{s}'"));
    }
    let bytes = s.as_bytes();
    if bytes.len() != 32 {
        return Err(format!(
            "gc word must have 32 ASCII chars, got {} ('{s}')",
            bytes.len()
        ));
    }
    let mut out = [MASK_ALL; 32];
    for (i, &ch) in bytes.iter().enumerate() {
        out[31 - i] = try_parse_gc_char(ch as char)?;
    }
    Ok(out)
}

pub fn parse_gc_word(s: &str) -> [u8; 32] {
    try_parse_gc_word(s).unwrap_or_else(|e| panic!("{e}"))
}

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

/// Exact modular difference equation `W_R[word] == W_L[word] + delta (mod 2^32)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ModDiffEq {
    pub word: usize,
    pub delta: u32,
}

/// Exact GF(2) linear parity equation on `W_L[word]` (`is_r = false`) or `W_R[word]` (`is_r = true`):
///   `popcount(W[word] & mask) mod 2 == rhs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ParityEq {
    pub is_r: bool,
    pub word: usize,
    pub mask: u32,
    pub rhs: u8,
}

/// Verified `R42_05FE` (`dW[14] = 0x0137be70`) `F_14` affine-hull parity mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum F14ParityMode {
    None,
    /// `F_14a` (`ds0(W[14], 0x0137be70) == 0x00406000`): 9 exact pop-2 XOR parities.
    BranchA,
    /// `F_14b` (`ds0(W[14], 0x0137be70) == 0x003fe000`): 9 exact pop-2 XOR parities.
    BranchB,
    /// `F_14a U F_14b`: 7 shared pop-2 XOR parities + 1 combined pop-4 parity (`0x30240000:1`).
    UnionAB,
}

/// Verified fixed-bit mask and values for `W_L[14]` across both `F_14a` and `F_14b` of `R42_05FE`.
pub const R42_05FE_DW14: u32 = 0x0137_be70;
pub const R42_05FE_F14_FIXED_MASK: u32 = 0x02cb_be70;
pub const R42_05FE_F14_FIXED_VAL: u32 = 0x00ca_0000;

/// Returns the verified exact `F_14` GF(2) parity equations for `R42_05FE` on `W_L[14]`.
/// All pop-2 equations compile into just 2 binary clauses each (zero auxiliary variables!).
pub fn r42_05fe_f14_parity_eqs(mode: F14ParityMode) -> Vec<ParityEq> {
    let raw: &[(u32, u8)] = match mode {
        F14ParityMode::None => &[],
        F14ParityMode::BranchA => &[
            (0x1000_0001, 1),
            (0x2000_0002, 1),
            (0x4000_0004, 0),
            (0x2000_0100, 1),
            (0x2004_0000, 0),
            (0x8010_0000, 0),
            (0x1020_0000, 1),
            (0x4400_0000, 1),
            (0x8800_0000, 1),
        ],
        F14ParityMode::BranchB => &[
            (0x1000_0001, 1),
            (0x2000_0002, 1),
            (0x4000_0004, 0),
            (0x2000_0100, 1),
            (0x2004_0000, 1),
            (0x8010_0000, 0),
            (0x1020_0000, 0),
            (0x4400_0000, 1),
            (0x8800_0000, 1),
        ],
        F14ParityMode::UnionAB => &[
            (0x1000_0001, 1),
            (0x2000_0002, 1),
            (0x4000_0004, 0),
            (0x2000_0100, 1),
            (0x8010_0000, 0),
            (0x4400_0000, 1),
            (0x8800_0000, 1),
            (0x3024_0000, 1),
        ],
    };
    raw.iter()
        .map(|&(mask, rhs)| ParityEq {
            is_r: false,
            word: 14,
            mask,
            rhs,
        })
        .collect()
}

/// Verified concrete hit record returned by `CompactModel::extract_hit`.
#[derive(Clone, Debug)]
pub struct HitRecord {
    pub cv_l: [u32; 8],
    pub cv_r: [u32; 8],
    pub m_l: [u32; 16],
    pub m_r: [u32; 16],
    pub hwa: Vec<u32>,
    pub hwe: Vec<u32>,
    /// Recomputed `m_r[11].wrapping_sub(m_l[11])` (never hardcoded to a global constant!).
    pub dw11: u32,
    /// Recomputed `W_R[18].wrapping_sub(W_L[18])` when `exp_hi >= 18`, else `0`.
    pub dw18: u32,
}

#[derive(Clone)]
pub struct CompactSpec {
    pub lo: usize,
    pub hi: usize,
    pub exp_hi: usize,
    pub w_masks: Vec<[u8; 32]>, // length exp_hi + 1
    pub a_masks: Vec<(usize, [u8; 32])>,
    pub e_masks: Vec<(usize, [u8; 32])>,
    pub exit_mode: ExitMode,
    pub entry_mode: EntryMode,
    /// When `true`, preserves `w_masks[11] = [MASK_ALL; 32]`, enforces `dW[18] == 0x80000000`
    /// directly via schedule coupling, and verifies/recomputes dynamic `dw11` in `HitRecord`.
    pub dynamic_dw11: bool,
    pub mod_diff_eqs: Vec<ModDiffEq>,
    pub parity_eqs: Vec<ParityEq>,
}

impl CompactSpec {
    pub fn new(
        lo: usize,
        hi: usize,
        exp_hi: usize,
        w_masks: Vec<[u8; 32]>,
        a_masks: Vec<(usize, [u8; 32])>,
        e_masks: Vec<(usize, [u8; 32])>,
    ) -> Self {
        Self {
            lo,
            hi,
            exp_hi,
            w_masks,
            a_masks,
            e_masks,
            exit_mode: ExitMode::FullState8,
            entry_mode: EntryMode::SharedCv,
            dynamic_dw11: false,
            mod_diff_eqs: Vec::new(),
            parity_eqs: Vec::new(),
        }
    }
}

pub struct CompactModel {
    pub lo: usize,
    pub hi: usize,
    pub exp_hi: usize,
    pub exit_mode: ExitMode,
    pub entry_mode: EntryMode,
    pub dynamic_dw11: bool,
    pub mod_diff_eqs: Vec<ModDiffEq>,
    pub parity_eqs: Vec<ParityEq>,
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
        self.nvars = self
            .nvars
            .checked_add(1)
            .expect("CompactModel variable count overflowed i32::MAX");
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
        debug_assert!(
            lits.iter().all(|&l| l != 0 && l != i32::MIN),
            "attempted to emit invalid literal in Builder::add: {lits:?}"
        );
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

    /// Encode exact GF(2) parity `XOR(vars) == rhs` (`rhs in {0, 1}`).
    /// Uses 2 binary clauses for `k = 2`, direct `2^(k-1)` clauses for `k in 3..=4`, and chained XOR for `k >= 5`.
    fn encode_parity(&mut self, vars: &[i32], rhs: u8) -> Result<(), String> {
        let rhs = rhs & 1;
        match vars.len() {
            0 => {
                if rhs != 0 {
                    return Err("contradictory empty parity equation 0 == 1".into());
                }
            }
            1 => {
                let v = vars[0];
                assert_ne!(v, 0, "unallocated var in encode_parity");
                self.add(&[if rhs == 1 { v } else { -v }]);
            }
            2 => {
                let (a, b) = (vars[0], vars[1]);
                assert!(a != 0 && b != 0, "unallocated var in encode_parity");
                if rhs == 0 {
                    self.add(&[-a, b]);
                    self.add(&[a, -b]);
                } else {
                    self.add(&[a, b]);
                    self.add(&[-a, -b]);
                }
            }
            3 | 4 => {
                let k = vars.len();
                let mut buf = [0i32; 4];
                for assign in 0..(1usize << k) {
                    if ((assign.count_ones() as u8) & 1) != rhs {
                        for (j, &v) in vars.iter().enumerate() {
                            assert_ne!(v, 0, "unallocated var in encode_parity");
                            buf[j] = if ((assign >> j) & 1) != 0 { -v } else { v };
                        }
                        self.add(&buf[..k]);
                    }
                }
            }
            _ => {
                let mut cur = self.xor2(vars[0], vars[1]);
                for &v in &vars[2..vars.len() - 1] {
                    cur = self.xor2(cur, v);
                }
                let last = *vars.last().unwrap();
                self.encode_parity(&[cur, last], rhs)?;
            }
        }
        Ok(())
    }

    fn enforce_gc_word(
        &mut self,
        l: &[i32; 32],
        r: &[i32; 32],
        d: &[i32; 32],
        m: &[u8; 32],
    ) -> Result<(), String> {
        for b in 0..32 {
            assert!(
                l[b] != 0 && r[b] != 0,
                "enforce_gc_word called on unallocated variable slot (bit {b})"
            );
            let mask = m[b];
            if mask == 0 {
                return Err(format!("empty GC mask in spec at bit {b}"));
            }
            if mask == MASK_ALL {
                continue;
            }
            if l[b] == r[b] {
                let eq = mask & MASK_EQ;
                if eq == 0 {
                    return Err(format!(
                        "contradictory diff constraint on shared common bit {b}"
                    ));
                }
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
        Ok(())
    }
}

impl CompactModel {
    /// Fallible validated builder (rejects `r < lo - 4`, `hi >= 64`, `exp_hi < 15`, contradictory masks).
    pub fn try_build(spec: &CompactSpec) -> Result<Self, String> {
        let lo = spec.lo;
        let hi = spec.hi;
        let exp_hi = spec.exp_hi;
        if lo < 4 {
            return Err(format!("invalid lo={lo}: must be >= 4"));
        }
        if hi < lo || hi >= MAX_ROUNDS {
            return Err(format!(
                "invalid hi={hi}: must satisfy lo({lo}) <= hi < {MAX_ROUNDS}"
            ));
        }
        if exp_hi < hi || exp_hi < 15 || exp_hi >= MAX_ROUNDS {
            return Err(format!(
                "invalid exp_hi={exp_hi}: must satisfy max(15, hi={hi}) <= exp_hi < {MAX_ROUNDS}"
            ));
        }
        if spec.w_masks.len() != exp_hi + 1 {
            return Err(format!(
                "w_masks length {} != exp_hi + 1 ({})",
                spec.w_masks.len(),
                exp_hi + 1
            ));
        }
        if spec.dynamic_dw11 && exp_hi < 18 {
            return Err(format!(
                "dynamic_dw11 requires exp_hi >= 18 (got exp_hi={exp_hi})"
            ));
        }

        // Validate ALL A/E mask round indices strictly inside [(lo - 4)..=hi] (fixes C3: never touch unallocated [0; 32]!)
        // and merge duplicate round entries by bitwise intersection (fixes M3).
        let nstate = hi + 5;
        let mut merged_a: Vec<Option<[u8; 32]>> = vec![None; nstate];
        let mut merged_e: Vec<Option<[u8; 32]>> = vec![None; nstate];

        for &(r, m) in &spec.a_masks {
            if r < lo - 4 || r > hi {
                return Err(format!(
                    "A mask round r={r} outside active window {}..={hi}",
                    lo - 4
                ));
            }
            let idx = r + 4;
            match &mut merged_a[idx] {
                None => merged_a[idx] = Some(m),
                Some(cur) => {
                    for bit in 0..32 {
                        cur[bit] &= m[bit];
                        if cur[bit] == 0 {
                            return Err(format!(
                                "contradictory duplicate A mask at round {r} bit {bit}"
                            ));
                        }
                    }
                }
            }
        }
        for &(r, m) in &spec.e_masks {
            if r < lo - 4 || r > hi {
                return Err(format!(
                    "E mask round r={r} outside active window {}..={hi}",
                    lo - 4
                ));
            }
            let idx = r + 4;
            match &mut merged_e[idx] {
                None => merged_e[idx] = Some(m),
                Some(cur) => {
                    for bit in 0..32 {
                        cur[bit] &= m[bit];
                        if cur[bit] == 0 {
                            return Err(format!(
                                "contradictory duplicate E mask at round {r} bit {bit}"
                            ));
                        }
                    }
                }
            }
        }

        // Prepare effective W masks & modular difference equations.
        let mut eff_w_masks = spec.w_masks.clone();
        let mut eff_mod_diffs = spec.mod_diff_eqs.clone();
        if spec.dynamic_dw11 {
            // Preserve W[11] fully free so W[18] schedule equation derives per-W[16] dynamic dW[11].
            eff_w_masks[11] = [MASK_ALL; 32];
            if !eff_mod_diffs.iter().any(|eq| eq.word == 18) {
                eff_mod_diffs.push(ModDiffEq {
                    word: 18,
                    delta: 0x8000_0000,
                });
            }
        }
        for eq in &eff_mod_diffs {
            if eq.word > exp_hi {
                return Err(format!(
                    "ModDiffEq word {} exceeds exp_hi={exp_hi}",
                    eq.word
                ));
            }
            if eq.delta == 0x8000_0000 {
                // Ensure W[word] isn't prematurely collapsed to common (bit 31 must allow MASK_X).
                if (eff_w_masks[eq.word][31] & MASK_X) == 0 {
                    return Err(format!(
                        "ModDiffEq W[{}] delta=0x80000000 contradicts w_masks[{}][31]={:#x}",
                        eq.word, eq.word, eff_w_masks[eq.word][31]
                    ));
                }
            }
        }
        for eq in &spec.parity_eqs {
            if eq.word > exp_hi {
                return Err(format!(
                    "ParityEq word {} exceeds exp_hi={exp_hi}",
                    eq.word
                ));
            }
        }

        let mut b = Builder::new();
        let mut a_l = vec![[0i32; 32]; nstate];
        let mut a_r = vec![[0i32; 32]; nstate];
        let mut a_d = vec![[0i32; 32]; nstate];
        let mut e_l = vec![[0i32; 32]; nstate];
        let mut e_r = vec![[0i32; 32]; nstate];
        let mut e_d = vec![[0i32; 32]; nstate];

        // Identify shared single-lane A/E words respecting EntryMode & ExitMode explicitly!
        let mut a_is_common = vec![false; nstate];
        let mut e_is_common = vec![false; nstate];

        if spec.entry_mode == EntryMode::SharedCv {
            for r in (lo - 4)..lo {
                a_is_common[r + 4] = true;
                e_is_common[r + 4] = true;
            }
        }
        match spec.exit_mode {
            ExitMode::FullState8 => {
                for r in (hi - 3)..=hi {
                    a_is_common[r + 4] = true;
                    e_is_common[r + 4] = true;
                }
            }
            ExitMode::ExitAEOnly => {
                a_is_common[hi + 4] = true;
                e_is_common[hi + 4] = true;
            }
            ExitMode::OpenTail => {}
        }

        for r in (lo - 4)..=hi {
            let idx = r + 4;
            if let Some(m) = merged_a[idx] {
                if m.iter().all(|&x| (x & MASK_X) == 0) {
                    a_is_common[idx] = true;
                }
            }
            if let Some(m) = merged_e[idx] {
                if m.iter().all(|&x| (x & MASK_X) == 0) {
                    e_is_common[idx] = true;
                }
            }
        }

        // Allocate state vars ONLY for r = lo-4..=hi.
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
            let has_nonzero_mod_diff = eff_mod_diffs.iter().any(|eq| eq.word == r && eq.delta != 0);
            let is_c = !has_nonzero_mod_diff
                && eff_w_masks[r].iter().all(|&x| (x & MASK_X) == 0);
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
            b.enforce_gc_word(&w_l[r], &w_r[r], &w_d[r], &eff_w_masks[r])?;
        }

        // Enforce modular-difference equations (including dynamic_dw11's dW[18] == 0x80000000).
        for eq in &eff_mod_diffs {
            let r = eq.word;
            if eq.delta == 0 {
                if !w_common[r] {
                    for bit in 0..32 {
                        b.add(&[-w_l[r][bit], w_r[r][bit]]);
                        b.add(&[w_l[r][bit], -w_r[r][bit]]);
                        if w_d[r][bit] != 0 {
                            b.add(&[-w_d[r][bit]]);
                        }
                    }
                }
            } else if eq.delta == 0x8000_0000 {
                // Exact carry-free MSB flip: W_R == W_L + 2^31 (mod 2^32) <=> W_R == W_L ^ 0x80000000.
                for bit in 0..31 {
                    b.add(&[-w_l[r][bit], w_r[r][bit]]);
                    b.add(&[w_l[r][bit], -w_r[r][bit]]);
                    if w_d[r][bit] != 0 {
                        b.add(&[-w_d[r][bit]]);
                    }
                }
                b.add(&[w_l[r][31], w_r[r][31]]);
                b.add(&[-w_l[r][31], -w_r[r][31]]);
                if w_d[r][31] != 0 {
                    b.add(&[w_d[r][31]]);
                }
            } else {
                b.add_words(&[w_l[r]], eq.delta, w_r[r]);
            }
        }

        // Enforce GF(2) affine-hull parity equations (e.g., R42_05FE F_14 pop-2 XOR parities).
        for eq in &spec.parity_eqs {
            let word_vars = if eq.is_r {
                &w_r[eq.word]
            } else {
                &w_l[eq.word]
            };
            let mut active = Vec::with_capacity(eq.mask.count_ones() as usize);
            for bit in 0..32 {
                if ((eq.mask >> bit) & 1) != 0 {
                    active.push(word_vars[bit]);
                }
            }
            b.encode_parity(&active, eq.rhs)?;
        }

        // Enforce merged A & E spec constraints strictly inside (lo-4)..=hi.
        for r in (lo - 4)..=hi {
            let idx = r + 4;
            if let Some(m) = merged_a[idx] {
                b.enforce_gc_word(&a_l[idx], &a_r[idx], &a_d[idx], &m)?;
            }
            if let Some(m) = merged_e[idx] {
                b.enforce_gc_word(&e_l[idx], &e_r[idx], &e_d[idx], &m)?;
            }
        }

        // Encode message expansion W[16..=exp_hi] (skipping R-lane when all inputs & output are common).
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

        // Encode ONLY compression rounds r = lo..=hi (reusing common subwords across L/R lanes!).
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

            // Right lane (reusing shared T1/T2/AE subwords when all inputs are common!)
            let e_ch_common = e_is_common[idx - 1] && e_is_common[idx - 2] && e_is_common[idx - 3];
            let t1_common = e_is_common[idx - 4] && e_ch_common && w_common[r];
            let t1_r = if t1_common {
                t1_l
            } else {
                let sg1_r = if e_is_common[idx - 1] {
                    sg1_l
                } else {
                    b.cap_s1_word(&e_r[idx - 1])
                };
                let ch_r = if e_ch_common {
                    ch_l
                } else {
                    b.ch_word(&e_r[idx - 1], &e_r[idx - 2], &e_r[idx - 3])
                };
                let w = b.new_word();
                b.add_words(&[e_r[idx - 4], sg1_r, ch_r, w_r[r]], K[r], w);
                w
            };

            let a_maj_common = a_is_common[idx - 1] && a_is_common[idx - 2] && a_is_common[idx - 3];
            let t2_r = if a_maj_common {
                t2_l
            } else {
                let sg0_r = if a_is_common[idx - 1] {
                    sg0_l
                } else {
                    b.cap_s0_word(&a_r[idx - 1])
                };
                let maj_r = b.maj_word(&a_r[idx - 1], &a_r[idx - 2], &a_r[idx - 3]);
                let w = b.new_word();
                b.add_words(&[sg0_r, maj_r], 0, w);
                w
            };

            if !(a_is_common[idx - 4] && t1_common && e_is_common[idx]) {
                b.add_words(&[a_r[idx - 4], t1_r], 0, e_r[idx]);
            }
            if !(t1_common && a_maj_common && a_is_common[idx]) {
                b.add_words(&[t1_r, t2_r], 0, a_r[idx]);
            }
            if !(a_is_common[idx] && a_is_common[idx - 4] && e_is_common[idx] && a_maj_common) {
                let ae_r = b.new_word();
                b.add_words(&[a_r[idx], a_r[idx - 4]], 0, ae_r);
                b.add_words(&[e_r[idx], t2_r], 0, ae_r);
            }
        }

        let nclauses = b.clauses.len();
        Ok(Self {
            lo,
            hi,
            exp_hi,
            exit_mode: spec.exit_mode,
            entry_mode: spec.entry_mode,
            dynamic_dw11: spec.dynamic_dw11,
            mod_diff_eqs: eff_mod_diffs,
            parity_eqs: spec.parity_eqs.clone(),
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
        })
    }

    pub fn build(spec: &CompactSpec) -> Self {
        Self::try_build(spec).unwrap_or_else(|e| panic!("CompactModel::build failed: {e}"))
    }

    /// Load all clauses directly into an in-memory CaDiCaL solver and freeze ALL entry/active A/E/W vars!
    pub fn load_into(&self, s: &mut Solver) {
        for cl in &self.clauses {
            s.add_clause(cl);
        }
        // Freeze entry-state A[lo-4..lo-1], E[lo-4..lo-1] AS WELL AS active A[lo..=hi], E[lo..=hi]!
        for r in (self.lo - 4)..=self.hi {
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

    /// Push exact assumptions for ALL 16 4-bit GC masks (`0..=15`) on a `(l, r, d)` bit triple.
    /// Returns `false` if the mask is contradictory (`0`, invalid `> 15`, or diff on a common bit).
    /// For 3-value masks `{7, 11, 13, 14}`, uses cached selector literals via `Solver::assume_binary_clause`.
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
        if mask == 0 || mask > MASK_ALL {
            return false;
        }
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
            7 => {
                // {00, 01, 10} => forbid (1, 1) => (-l | -r)
                let sel = s.assume_binary_clause(-l, -r);
                out_lits.push((sel, tag_word, tag_bit));
            }
            11 => {
                // {00, 01, 11} => forbid (1, 0) => (-l | r)
                let sel = s.assume_binary_clause(-l, r);
                out_lits.push((sel, tag_word, tag_bit));
            }
            13 => {
                // {00, 10, 11} => forbid (0, 1) => (l | -r)
                let sel = s.assume_binary_clause(l, -r);
                out_lits.push((sel, tag_word, tag_bit));
            }
            14 => {
                // {01, 10, 11} => forbid (0, 0) => (l | r)
                let sel = s.assume_binary_clause(l, r);
                out_lits.push((sel, tag_word, tag_bit));
            }
            _ => return false,
        }
        true
    }

    fn read_word(s: &mut Solver, w: &[i32; 32]) -> u32 {
        let mut v = 0u32;
        for b in 0..32 {
            if s.val(w[b]) {
                v |= 1u32 << b;
            }
        }
        v
    }

    /// Extracts a concrete `HitRecord` from a SAT CaDiCaL assignment and strictly verifies it
    /// against FIPS-180-4, `ExitMode`, `EntryMode`, dynamic `dW[11]`, `ModDiffEq`, and `ParityEq`!
    pub fn extract_hit(&self, s: &mut Solver) -> Result<HitRecord, String> {
        let mut m_l = [0u32; 16];
        let mut m_r = [0u32; 16];
        for r in 0..16 {
            m_l[r] = Self::read_word(s, &self.w_l[r]);
            m_r[r] = Self::read_word(s, &self.w_r[r]);
        }
        let wl = expand_rounds(&m_l, (self.exp_hi + 1).max(16));
        let wr = expand_rounds(&m_r, (self.exp_hi + 1).max(16));

        let mut a_ent_l = [0u32; 4];
        let mut e_ent_l = [0u32; 4];
        let mut a_ent_r = [0u32; 4];
        let mut e_ent_r = [0u32; 4];
        for k in 0..4 {
            let idx = (self.lo - 4 + k) + 4;
            a_ent_l[k] = Self::read_word(s, &self.a_l[idx]);
            e_ent_l[k] = Self::read_word(s, &self.e_l[idx]);
            a_ent_r[k] = Self::read_word(s, &self.a_r[idx]);
            e_ent_r[k] = Self::read_word(s, &self.e_r[idx]);
        }
        let cv_l = rewind_to_cv(a_ent_l, e_ent_l, &wl[..self.lo], self.lo);
        let cv_r = if self.entry_mode == EntryMode::SharedCv {
            cv_l
        } else {
            rewind_to_cv(a_ent_r, e_ent_r, &wr[..self.lo], self.lo)
        };

        let opts = VerifyOptions {
            exit_mode: self.exit_mode,
            entry_mode: self.entry_mode,
            exp_hi: self.exp_hi,
            check_davies_meyer: false,
        };
        let vp = verify_pair_ext(&cv_l, &cv_r, &m_l, &m_r, self.lo, self.hi, &opts)?;

        if self.dynamic_dw11 {
            let dw11_chk = check_dynamic_dw11(&m_l, &m_r, 0x8000_0000)?;
            if dw11_chk != vp.dw11 {
                return Err(format!(
                    "dynamic dw11 inconsistency: {dw11_chk:#010x} != {:#010x}",
                    vp.dw11
                ));
            }
        }
        for eq in &self.mod_diff_eqs {
            let got = vp.wr[eq.word].wrapping_sub(vp.wl[eq.word]);
            if got != eq.delta {
                return Err(format!(
                    "ModDiffEq W[{}] failed: got {got:#010x}, expected {:#010x}",
                    eq.word, eq.delta
                ));
            }
        }
        for eq in &self.parity_eqs {
            let wv = if eq.is_r {
                vp.wr[eq.word]
            } else {
                vp.wl[eq.word]
            };
            let got = ((wv & eq.mask).count_ones() as u8) & 1;
            if got != (eq.rhs & 1) {
                return Err(format!(
                    "ParityEq W_{}[{}] mask={:#010x} failed: got {got}, expected {}",
                    if eq.is_r { "R" } else { "L" },
                    eq.word,
                    eq.mask,
                    eq.rhs & 1
                ));
            }
        }

        Ok(HitRecord {
            cv_l: vp.cv_l,
            cv_r: vp.cv_r,
            m_l: vp.m_l,
            m_r: vp.m_r,
            hwa: vp.hwa,
            hwe: vp.hwe,
            dw11: vp.dw11,
            dw18: vp.dw18,
        })
    }

    /// Compatibility wrapper returning `(cv_l, m_l, m_r, hwa, hwe)`.
    pub fn extract_and_verify(
        &self,
        s: &mut Solver,
    ) -> Result<([u32; 8], [u32; 16], [u32; 16], Vec<u32>, Vec<u32>), String> {
        let hit = self.extract_hit(s)?;
        Ok((hit.cv_l, hit.m_l, hit.m_r, hit.hwa, hit.hwe))
    }
}
