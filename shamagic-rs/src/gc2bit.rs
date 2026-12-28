//! Native Rust 16-State Generalized-Conditions + Parameterized k-Bit Parity Union-Find Propagator!
//!
//! v0.2 upgrades:
//!   - Full `MAX_ROUNDS = 64` word layout (`NUM_WORDS = 776`, zero aliasing across R=40..63) +
//!     explicit runtime bounds assertions (`lo >= 4`, `lo <= hi < 64`, `exp_hi < 64`, `2 <= n <= 4`).
//!   - `StateMark` preserves `dirty_q`, `dirty_word`, and `cur_depth` across `mark()`/`undo()`
//!     (zero-allocation on the empty-queue fast path via a compact snapshot stack).
//!   - `ParityUF::unite` enqueues touched words on merge so `propagate()` reaches true fixpoint.
//!   - `prop_add` backward sweep accumulates and narrows `allow_o_bwd` + fast `DIV6`/`MOD6` LUTs.
//!   - `check_hw_caps(&mut self)` actively tightens open bits to `MASK_EQ` upon hitting any cap.
//!   - Clean parameterized `--uf-k 1|2|3|4` (`ParityUfK<const K: usize>`, `AffineElem<const K: usize>`,
//!     `UfMaskK<const K: usize>`, `UfMode`):
//!       * `k=1`: single-bit `x ^ y = c` (`GF(2)^1`)
//!       * `k=2`: dual-lane 2-bit Parity UF (default, zero regression + full `GF(2)^2` rules)
//!       * `k=3`: 3-bit `(x^L, x^R, c)` `GF(2)^3` linear-relation UF + 2-op adder carry-parity layer
//!       * `k=4`: 4-bit `(x^L, x^R, c^L, c^R)` `u16`-mask-backed `GF(2)^4` carry-coupled UF (zero LUT blowup!)

use crate::encoder::{BIT_00, BIT_01, BIT_10, BIT_11, MASK_ALL, MASK_EQ, MASK_X};
use crate::sha256::K;

pub const MAX_ROUNDS: usize = 64;

// Non-aliasing 64-round word layout:
//   0..68    : A[r]      at r + 4        (r = -4..63)
//   68..136  : E[r]      at 68 + r + 4   (r = -4..63)
//   136..200 : W[r]      at 136 + r      (r = 0..63)
//   200..264 : T1[r]     at 200 + r
//   264..328 : T2[r]     at 264 + r
//   328..392 : Ch[r]     at 328 + r
//   392..456 : Maj[r]    at 392 + r
//   456..520 : S0[r]     at 456 + r
//   520..584 : S1[r]     at 520 + r
//   584..648 : s0[r]     at 584 + r
//   648..712 : s1[r]     at 648 + r
//   712..776 : AE_sum[r] at 712 + r
const BASE_E: usize = MAX_ROUNDS + 4; // 68
const BASE_W: usize = 2 * (MAX_ROUNDS + 4); // 136
const BASE_T1: usize = BASE_W + MAX_ROUNDS; // 200
const BASE_T2: usize = BASE_T1 + MAX_ROUNDS; // 264
const BASE_CH: usize = BASE_T2 + MAX_ROUNDS; // 328
const BASE_MAJ: usize = BASE_CH + MAX_ROUNDS; // 392
const BASE_S0: usize = BASE_MAJ + MAX_ROUNDS; // 456
const BASE_S1: usize = BASE_S0 + MAX_ROUNDS; // 520
const BASE_LS0: usize = BASE_S1 + MAX_ROUNDS; // 584
const BASE_LS1: usize = BASE_LS0 + MAX_ROUNDS; // 648
const BASE_AE: usize = BASE_LS1 + MAX_ROUNDS; // 712
pub const NUM_WORDS: usize = BASE_AE + MAX_ROUNDS; // 776
pub const NUM_NODES: usize = NUM_WORDS * 32; // 24_832

// Dedicated carry-node slots for the 4 two-operand adders per round (T2, E, A, AE).
const NUM_ADD2_SLOTS: usize = 4 * MAX_ROUNDS; // 256
const CARRY_NODES_TOTAL: usize = NUM_ADD2_SLOTS * 32; // 8_192

const DIV6: [u8; 36] = [
    0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2,
    3, 3, 3, 3, 3, 3, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5,
];
const MOD6: [u8; 36] = [
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
    0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5,
];

#[inline] pub const fn w_a(r: usize) -> usize { r + 4 }
#[inline] pub const fn w_e(r: usize) -> usize { BASE_E + r + 4 }
#[inline] pub const fn w_w(r: usize) -> usize { BASE_W + r }
#[inline] pub const fn w_t1(r: usize) -> usize { BASE_T1 + r }
#[inline] pub const fn w_t2(r: usize) -> usize { BASE_T2 + r }
#[inline] pub const fn w_ch(r: usize) -> usize { BASE_CH + r }
#[inline] pub const fn w_maj(r: usize) -> usize { BASE_MAJ + r }
#[inline] pub const fn w_s0(r: usize) -> usize { BASE_S0 + r }
#[inline] pub const fn w_s1(r: usize) -> usize { BASE_S1 + r }
#[inline] pub const fn w_ls0(r: usize) -> usize { BASE_LS0 + r }
#[inline] pub const fn w_ls1(r: usize) -> usize { BASE_LS1 + r }
#[inline] pub const fn w_ae(r: usize) -> usize { BASE_AE + r }

#[inline] pub const fn node_id(w: usize, b: usize) -> usize { (w << 5) | b }

#[inline]
const fn pair_bit_l(idx: u8) -> u8 { (idx >> 1) & 1 }
#[inline]
const fn pair_bit_r(idx: u8) -> u8 { idx & 1 }
#[inline]
const fn pair_mask(l: u8, r: u8) -> u8 { 1u8 << ((l << 1) | r) }

/// Maps a 2-bit pair `v2 = (L<<1)|R` into the linear embedding `(L, R, L^R)` in `GF(2)^3`.
#[inline]
const fn embed_v2_to_v3(v2: u8) -> u8 {
    let d = ((v2 >> 1) ^ v2) & 1;
    (d << 2) | (v2 & 3)
}

#[inline]
const fn singleton_pair_idx(m: u8) -> Option<u8> {
    match m {
        BIT_00 => Some(0),
        BIT_01 => Some(1),
        BIT_10 => Some(2),
        BIT_11 => Some(3),
        _ => None,
    }
}

/// Precomputed 4096-entry lookup tables for exact forward/backward 16-state bit-slice propagation!
pub struct Tables {
    pub ch_fwd: Box<[u8; 4096]>,
    pub maj_fwd: Box<[u8; 4096]>,
    pub xor3_fwd: Box<[u8; 4096]>,
    pub maj_bwd: Box<[u8; 4096]>,
    pub xor3_bwd: Box<[u8; 4096]>,
    pub ch_bwd_x: Box<[u8; 4096]>,
    pub ch_bwd_y: Box<[u8; 4096]>,
    pub ch_bwd_z: Box<[u8; 4096]>,
}

impl Tables {
    pub fn build() -> Self {
        let mut ch_fwd = Box::new([0u8; 4096]);
        let mut maj_fwd = Box::new([0u8; 4096]);
        let mut xor3_fwd = Box::new([0u8; 4096]);
        let mut maj_bwd = Box::new([0u8; 4096]);
        let mut xor3_bwd = Box::new([0u8; 4096]);
        let mut ch_bwd_x = Box::new([0u8; 4096]);
        let mut ch_bwd_y = Box::new([0u8; 4096]);
        let mut ch_bwd_z = Box::new([0u8; 4096]);

        let mut ch_atom = [0u8; 64];
        let mut maj_atom = [0u8; 64];
        let mut xor_atom = [0u8; 64];
        for x in 0..4u8 {
            for y in 0..4u8 {
                for z in 0..4u8 {
                    let xl = pair_bit_l(x); let xr = pair_bit_r(x);
                    let yl = pair_bit_l(y); let yr = pair_bit_r(y);
                    let zl = pair_bit_l(z); let zr = pair_bit_r(z);
                    let cl = (xl & yl) ^ ((1 - xl) & zl);
                    let cr = (xr & yr) ^ ((1 - xr) & zr);
                    let ml = (xl & yl) ^ (xl & zl) ^ (yl & zl);
                    let mr = (xr & yr) ^ (xr & zr) ^ (yr & zr);
                    let ol = xl ^ yl ^ zl;
                    let or = xr ^ yr ^ zr;
                    let idx = ((x as usize) << 4) | ((y as usize) << 2) | (z as usize);
                    ch_atom[idx] = pair_mask(cl, cr);
                    maj_atom[idx] = pair_mask(ml, mr);
                    xor_atom[idx] = pair_mask(ol, or);
                }
            }
        }

        for a in 0..16usize {
            for b in 0..16usize {
                for c in 0..16usize {
                    let ti = (a << 8) | (b << 4) | c;
                    let (mut cf, mut mf, mut xf) = (0u8, 0u8, 0u8);
                    let (mut mb, mut xb, mut cbx, mut cby, mut cbz) = (0u8, 0u8, 0u8, 0u8, 0u8);
                    for i in 0..4u8 {
                        if (a & (1 << i)) == 0 { continue; }
                        for j in 0..4u8 {
                            if (b & (1 << j)) == 0 { continue; }
                            for k in 0..4u8 {
                                if (c & (1 << k)) == 0 { continue; }
                                let ai = ((i as usize) << 4) | ((j as usize) << 2) | (k as usize);
                                cf |= ch_atom[ai];
                                mf |= maj_atom[ai];
                                xf |= xor_atom[ai];
                            }
                        }
                    }
                    for t in 0..4u8 {
                        let tm = 1u8 << t;
                        'm_chk: for i in 0..4u8 {
                            if (a & (1 << i)) == 0 { continue; }
                            for j in 0..4u8 {
                                if (b & (1 << j)) == 0 { continue; }
                                let ai = ((t as usize) << 4) | ((i as usize) << 2) | (j as usize);
                                if (maj_atom[ai] & (c as u8)) != 0 { mb |= tm; break 'm_chk; }
                            }
                        }
                        'x_chk: for i in 0..4u8 {
                            if (a & (1 << i)) == 0 { continue; }
                            for j in 0..4u8 {
                                if (b & (1 << j)) == 0 { continue; }
                                let ai = ((t as usize) << 4) | ((i as usize) << 2) | (j as usize);
                                if (xor_atom[ai] & (c as u8)) != 0 { xb |= tm; break 'x_chk; }
                            }
                        }
                        'cx_chk: for i in 0..4u8 {
                            if (a & (1 << i)) == 0 { continue; }
                            for j in 0..4u8 {
                                if (b & (1 << j)) == 0 { continue; }
                                let ai = ((t as usize) << 4) | ((i as usize) << 2) | (j as usize);
                                if (ch_atom[ai] & (c as u8)) != 0 { cbx |= tm; break 'cx_chk; }
                            }
                        }
                        'cy_chk: for i in 0..4u8 {
                            if (a & (1 << i)) == 0 { continue; }
                            for j in 0..4u8 {
                                if (b & (1 << j)) == 0 { continue; }
                                let ai = ((i as usize) << 4) | ((t as usize) << 2) | (j as usize);
                                if (ch_atom[ai] & (c as u8)) != 0 { cby |= tm; break 'cy_chk; }
                            }
                        }
                        'cz_chk: for i in 0..4u8 {
                            if (a & (1 << i)) == 0 { continue; }
                            for j in 0..4u8 {
                                if (b & (1 << j)) == 0 { continue; }
                                let ai = ((i as usize) << 4) | ((j as usize) << 2) | (t as usize);
                                if (ch_atom[ai] & (c as u8)) != 0 { cbz |= tm; break 'cz_chk; }
                            }
                        }
                    }
                    ch_fwd[ti] = cf;
                    maj_fwd[ti] = mf;
                    xor3_fwd[ti] = xf;
                    maj_bwd[ti] = mb;
                    xor3_bwd[ti] = xb;
                    ch_bwd_x[ti] = cbx;
                    ch_bwd_y[ti] = cby;
                    ch_bwd_z[ti] = cbz;
                }
            }
        }
        Self { ch_fwd, maj_fwd, xor3_fwd, maj_bwd, xor3_bwd, ch_bwd_x, ch_bwd_y, ch_bwd_z }
    }
}

/// Parameterized Union-Find bit-width mode (`--uf-k 1|2|3|4`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UfMode {
    /// `k=1`: single-bit `x ^ y = c` parity UF over `MASK_EQ` bits.
    Bits1 = 1,
    /// `k=2`: dual-lane 2-bit `(x^L, x^R)` Parity UF (default, zero regression).
    Bits2 = 2,
    /// `k=3`: 3-bit `(x^L, x^R, c)` `GF(2)^3` parity UF + 2-op adder carry-parity coupling.
    Bits3 = 3,
    /// `k=4`: 4-bit `(x^L, x^R, c^L, c^R)` `u16`-mask-backed `GF(2)^4` carry-coupled UF.
    Bits4 = 4,
}

impl UfMode {
    pub fn from_u8(k: u8) -> Result<Self, String> {
        match k {
            1 => Ok(UfMode::Bits1),
            2 => Ok(UfMode::Bits2),
            3 => Ok(UfMode::Bits3),
            4 => Ok(UfMode::Bits4),
            _ => Err(format!("invalid --uf-k {k}: expected 1, 2, 3, or 4")),
        }
    }

    #[inline]
    pub const fn k(self) -> usize {
        self as usize
    }
}

/// `u16`-backed subset mask over `GF(2)^K` (`K in 1..=4`, zero combinatorial LUT blowup).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UfMaskK<const K: usize>(pub u16);

impl<const K: usize> UfMaskK<K> {
    pub const DOMAIN: usize = 1usize << K;
    pub const ALL_BITS: u16 = if K == 4 { 0xFFFF } else { ((1u32 << (1usize << K)) - 1) as u16 };

    #[inline]
    pub const fn all() -> Self {
        Self(Self::ALL_BITS)
    }

    #[inline]
    pub const fn empty() -> Self {
        Self(0)
    }

    #[inline]
    pub const fn singleton(v: u8) -> Self {
        Self(1u16 << (v as usize))
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub fn is_singleton(self) -> Option<u8> {
        if self.0.count_ones() == 1 {
            Some(self.0.trailing_zeros() as u8)
        } else {
            None
        }
    }
}

/// Compact element of the affine group `AGL(K, 2)` (`y = A*x ^ b`, `A in GL(K, 2)`, `b in GF(2)^K`)
/// for `K in 1..=4`, enabling invertible affine UF relations without `S_{2^K}` blowup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AffineElem<const K: usize> {
    /// Row `i` of the `K x K` binary matrix `A` occupies bits `(i*K)..((i+1)*K)`.
    pub rows: [u8; 4],
    /// Bias vector `b` in `0..(1 << K)`.
    pub bias: u8,
}

impl<const K: usize> AffineElem<K> {
    pub const MASK: u8 = ((1u16 << K) - 1) as u8;

    #[inline]
    pub const fn identity() -> Self {
        Self {
            rows: [1, 2, 4, 8],
            bias: 0,
        }
    }

    #[inline]
    pub const fn translation(b: u8) -> Self {
        Self {
            rows: [1, 2, 4, 8],
            bias: b & Self::MASK,
        }
    }

    #[inline]
    pub fn apply(self, x: u8) -> u8 {
        let x = x & Self::MASK;
        let mut y = self.bias & Self::MASK;
        for i in 0..K {
            if ((self.rows[i] & x).count_ones() & 1) != 0 {
                y ^= 1u8 << i;
            }
        }
        y
    }

    /// Transforms a `u16` subset mask over `GF(2)^K` under `self` (no large LUTs!).
    #[inline]
    pub fn apply_mask(self, mut mask: u16) -> u16 {
        let mut out = 0u16;
        while mask != 0 {
            let v = mask.trailing_zeros() as u8;
            mask &= mask - 1;
            out |= 1u16 << (self.apply(v) as usize);
        }
        out
    }

    /// Composition `(self o other)(x) = self(other(x))`.
    pub fn compose(self, other: Self) -> Self {
        let mut rows = [0u8; 4];
        for i in 0..K {
            let mut r = 0u8;
            for j in 0..K {
                if ((self.rows[i] >> j) & 1) != 0 {
                    r ^= other.rows[j];
                }
            }
            rows[i] = r & Self::MASK;
        }
        let bias = self.apply(other.bias);
        Self { rows, bias }
    }

    /// Exact Gauss-Jordan inverse in `AGL(K, 2)` (returns `None` if `A` is singular).
    pub fn invert(self) -> Option<Self> {
        let mut a = [0u8; 4];
        let mut inv = [0u8; 4];
        for i in 0..K {
            a[i] = self.rows[i] & Self::MASK;
            inv[i] = 1u8 << i;
        }
        for col in 0..K {
            let bit = 1u8 << col;
            let mut piv = None;
            for r in col..K {
                if (a[r] & bit) != 0 {
                    piv = Some(r);
                    break;
                }
            }
            let piv = piv?;
            a.swap(col, piv);
            inv.swap(col, piv);
            for r in 0..K {
                if r != col && (a[r] & bit) != 0 {
                    a[r] ^= a[col];
                    inv[r] ^= inv[col];
                }
            }
        }
        let lin_inv = Self { rows: inv, bias: 0 };
        let inv_bias = lin_inv.apply(self.bias);
        Some(Self {
            rows: inv,
            bias: inv_bias,
        })
    }
}

#[derive(Clone, Copy)]
struct UfUndo {
    kind: u8, // 0 = link child->root, 1 = set root_val
    node: u32,
    old_size_or_val: u32,
    root: u32,
}

/// Undoable `O(1)`-rollback `GF(2)^K` Parity Union-Find (`K in 1..=4`, zero path compression).
pub struct ParityUfK<const K: usize> {
    parent: Vec<u32>,
    parity: Vec<u8>,   // XOR offset in 0..(1 << K)
    size: Vec<u32>,
    root_val: Vec<u8>, // 0 = unknown, 1 + v = known v in 0..(1 << K)
    trail: Vec<UfUndo>,
    pub conflicts: u64,
    pub deductions: u64,
}

impl<const K: usize> ParityUfK<K> {
    pub const MASK: u8 = ((1u16 << K) - 1) as u8;

    pub fn new(n: usize) -> Self {
        assert!((1..=4).contains(&K), "ParityUfK supports K in 1..=4, got {K}");
        Self {
            parent: (0..n as u32).collect(),
            parity: vec![0; n],
            size: vec![1; n],
            root_val: vec![0; n],
            trail: Vec::with_capacity(4096),
            conflicts: 0,
            deductions: 0,
        }
    }

    #[inline]
    pub fn mark(&self) -> usize {
        self.trail.len()
    }

    pub fn undo_to(&mut self, mark: usize) {
        while self.trail.len() > mark {
            let u = self.trail.pop().unwrap();
            if u.kind == 0 {
                let c = u.node as usize;
                let r = u.root as usize;
                self.parent[c] = c as u32;
                self.parity[c] = 0;
                self.size[r] = u.old_size_or_val;
            } else {
                self.root_val[u.root as usize] = u.old_size_or_val as u8;
            }
        }
    }

    /// Returns `(root, xor_offset_to_root)` without mutating tree (exact undo-safe `O(log N)`).
    #[inline]
    pub fn find(&self, mut x: usize) -> (usize, u8) {
        let mut p = 0u8;
        while self.parent[x] as usize != x {
            p ^= self.parity[x];
            x = self.parent[x] as usize;
        }
        (x, p)
    }

    /// Returns `Some(u ^ v)` in `0..(1 << K)` if related or both constant, else `None`.
    #[inline]
    pub fn rel(&self, u: usize, v: usize) -> Option<u8> {
        let (ru, pu) = self.find(u);
        let (rv, pv) = self.find(v);
        if ru == rv {
            Some(pu ^ pv)
        } else {
            let vu = self.root_val[ru];
            let vv = self.root_val[rv];
            if vu != 0 && vv != 0 {
                Some(((vu - 1) ^ pu) ^ ((vv - 1) ^ pv))
            } else {
                None
            }
        }
    }

    /// Returns known constant value in `0..(1 << K)` deduced from parity class.
    #[inline]
    pub fn known_val(&self, u: usize) -> Option<u8> {
        let (ru, pu) = self.find(u);
        let rv = self.root_val[ru];
        if rv != 0 {
            Some((rv - 1) ^ pu)
        } else {
            None
        }
    }

    /// Bind constant `val` in `0..(1 << K)` to node `u`. Returns `false` on contradiction.
    #[inline]
    pub fn bind_val(&mut self, u: usize, val: u8) -> bool {
        debug_assert!(val <= Self::MASK, "ParityUfK<{K}>::bind_val out of range: {val}");
        let val = val & Self::MASK;
        let (r, p) = self.find(u);
        let need = (val ^ p) + 1;
        let cur = self.root_val[r];
        if cur != 0 {
            if cur != need {
                self.conflicts += 1;
                return false;
            }
            return true;
        }
        self.trail.push(UfUndo {
            kind: 1,
            node: u as u32,
            old_size_or_val: cur as u32,
            root: r as u32,
        });
        self.root_val[r] = need;
        true
    }

    /// Assert `u ^ v == diff` in `GF(2)^K`. Returns `false` on contradiction.
    #[inline]
    pub fn unite(&mut self, u: usize, v: usize, diff: u8) -> bool {
        debug_assert!(diff <= Self::MASK, "ParityUfK<{K}>::unite diff out of range: {diff}");
        let diff = diff & Self::MASK;
        let (mut ru, pu) = self.find(u);
        let (mut rv, pv) = self.find(v);
        let rel = pu ^ pv ^ diff;
        if ru == rv {
            if rel != 0 {
                self.conflicts += 1;
                return false;
            }
            return true;
        }
        if self.size[ru] < self.size[rv] {
            std::mem::swap(&mut ru, &mut rv);
        }
        let vu = self.root_val[ru];
        let vv = self.root_val[rv];
        if vu != 0 && vv != 0 {
            if ((vu - 1) ^ (vv - 1)) != rel {
                self.conflicts += 1;
                return false;
            }
        } else if vu == 0 && vv != 0 {
            let new_vu = ((vv - 1) ^ rel) + 1;
            self.trail.push(UfUndo {
                kind: 1,
                node: ru as u32,
                old_size_or_val: 0,
                root: ru as u32,
            });
            self.root_val[ru] = new_vu;
        }
        self.trail.push(UfUndo {
            kind: 0,
            node: rv as u32,
            old_size_or_val: self.size[ru],
            root: ru as u32,
        });
        self.parent[rv] = ru as u32;
        self.parity[rv] = rel;
        self.size[ru] += self.size[rv];
        true
    }
}

/// Undoable Parity Union-Find for 2-bit conditions (`u == v` and `u != v`) over `MASK_EQ` bits.
/// Backed directly by `ParityUfK<1>` with backward-compatible field names.
pub struct ParityUF {
    inner: ParityUfK<1>,
    pub conflicts_2bit: u64,
    pub deductions_2bit: u64,
}

impl ParityUF {
    pub fn new(n: usize) -> Self {
        Self {
            inner: ParityUfK::<1>::new(n),
            conflicts_2bit: 0,
            deductions_2bit: 0,
        }
    }

    #[inline]
    pub fn mark(&self) -> usize {
        self.inner.mark()
    }

    #[inline]
    pub fn undo_to(&mut self, mark: usize) {
        self.inner.undo_to(mark);
    }

    #[inline]
    pub fn find(&self, x: usize) -> (usize, u8) {
        self.inner.find(x)
    }

    #[inline]
    pub fn rel(&self, u: usize, v: usize) -> Option<u8> {
        self.inner.rel(u, v)
    }

    #[inline]
    pub fn known_val(&self, u: usize) -> Option<u8> {
        self.inner.known_val(u)
    }

    #[inline]
    pub fn bind_val(&mut self, u: usize, val: u8) -> bool {
        debug_assert!(val <= 1, "ParityUF::bind_val expects 0 or 1, got {val}");
        let ok = self.inner.bind_val(u, val);
        if !ok {
            self.conflicts_2bit += 1;
        }
        ok
    }

    #[inline]
    pub fn unite(&mut self, u: usize, v: usize, diff: u8) -> bool {
        debug_assert!(diff <= 1, "ParityUF::unite expects 0 or 1, got {diff}");
        let ok = self.inner.unite(u, v, diff);
        if !ok {
            self.conflicts_2bit += 1;
        }
        ok
    }
}

pub struct GcState {
    pub lo: usize,
    pub hi: usize,
    pub exp_hi: usize,
    pub uf_mode: UfMode,
    pub m: [[u8; 32]; NUM_WORDS],
    pub assign_depth: [[i32; 32]; NUM_WORDS],
    pub cur_depth: i32,
    pub uf: ParityUF,
    uf_k2: Option<ParityUfK<2>>,
    uf_k3: Option<ParityUfK<3>>,
    uf_k4: Option<ParityUfK<4>>,
    // For UfMode::Bits4: u16 joint mask over (out^L, out^R, cout^L, cout^R) for 2-op adders!
    carry_u16: Vec<[u16; 32]>,
    carry_trail: Vec<(u16, u8, u16)>,
    trail: Vec<(u16, u8, u8, i32)>, // (word, bit, old_mask, old_assign_depth)
    dirty_word: [bool; NUM_WORDS],
    dirty_q: Vec<u16>,
    dirty_snapshots: Vec<u16>,
    // Optional weight caps (64-round sized)
    pub max_word_hw_a: u32,
    pub max_hw_a: u32,
    pub max_word_hw_e: u32,
    pub acap: [u32; MAX_ROUNDS],
    pub ecap: [u32; MAX_ROUNDS],
    pub prop_calls: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct StateMark {
    pub trail_len: usize,
    pub uf_mark: usize,
    pub ufk_mark: usize,
    pub carry_trail_len: usize,
    pub cur_depth: i32,
    pub dirty_snap_start: usize,
    pub dirty_snap_len: usize,
}

impl GcState {
    pub fn new(lo: usize, hi: usize, exp_hi: usize) -> Self {
        Self::new_with_uf(lo, hi, exp_hi, UfMode::Bits2)
    }

    pub fn new_with_uf(lo: usize, hi: usize, exp_hi: usize, uf_mode: UfMode) -> Self {
        assert!(
            lo >= 4 && lo <= hi && hi < MAX_ROUNDS && exp_hi < MAX_ROUNDS,
            "invalid GcState bounds: lo={lo} hi={hi} exp_hi={exp_hi} (MAX_ROUNDS={MAX_ROUNDS})"
        );
        let uf_k2 = if uf_mode == UfMode::Bits2 {
            Some(ParityUfK::<2>::new(NUM_NODES))
        } else {
            None
        };
        let uf_k3 = if uf_mode == UfMode::Bits3 {
            Some(ParityUfK::<3>::new(NUM_NODES + CARRY_NODES_TOTAL))
        } else {
            None
        };
        let uf_k4 = if uf_mode == UfMode::Bits4 {
            Some(ParityUfK::<4>::new(NUM_NODES + CARRY_NODES_TOTAL))
        } else {
            None
        };
        let carry_u16 = if uf_mode == UfMode::Bits4 {
            vec![[UfMaskK::<4>::ALL_BITS; 32]; NUM_ADD2_SLOTS]
        } else {
            Vec::new()
        };
        Self {
            lo,
            hi,
            exp_hi,
            uf_mode,
            m: [[MASK_ALL; 32]; NUM_WORDS],
            assign_depth: [[-1; 32]; NUM_WORDS],
            cur_depth: -1,
            uf: ParityUF::new(NUM_NODES),
            uf_k2,
            uf_k3,
            uf_k4,
            carry_u16,
            carry_trail: Vec::new(),
            trail: Vec::with_capacity(8192),
            dirty_word: [false; NUM_WORDS],
            dirty_q: Vec::with_capacity(512),
            dirty_snapshots: Vec::new(),
            max_word_hw_a: 32,
            max_hw_a: 999,
            max_word_hw_e: 32,
            acap: [32; MAX_ROUNDS],
            ecap: [32; MAX_ROUNDS],
            prop_calls: 0,
        }
    }

    #[inline]
    fn ufk_mark(&self) -> usize {
        if let Some(ref u) = self.uf_k2 {
            u.mark()
        } else if let Some(ref u) = self.uf_k3 {
            u.mark()
        } else if let Some(ref u) = self.uf_k4 {
            u.mark()
        } else {
            0
        }
    }

    #[inline]
    pub fn total_uf_conflicts(&self) -> u64 {
        self.uf.conflicts_2bit
            + self.uf_k2.as_ref().map_or(0, |u| u.conflicts)
            + self.uf_k3.as_ref().map_or(0, |u| u.conflicts)
            + self.uf_k4.as_ref().map_or(0, |u| u.conflicts)
    }

    #[inline]
    pub fn total_uf_deductions(&self) -> u64 {
        self.uf.deductions_2bit
            + self.uf_k2.as_ref().map_or(0, |u| u.deductions)
            + self.uf_k3.as_ref().map_or(0, |u| u.deductions)
            + self.uf_k4.as_ref().map_or(0, |u| u.deductions)
    }

    /// Snapshot state including `cur_depth` and any pending `dirty_q`/`dirty_word` entries.
    /// Zero allocations/copies on the common fixpoint path (`dirty_q.is_empty()`).
    #[inline]
    pub fn mark(&mut self) -> StateMark {
        let dirty_snap_start = self.dirty_snapshots.len();
        let dirty_snap_len = self.dirty_q.len();
        if dirty_snap_len > 0 {
            self.dirty_snapshots.extend_from_slice(&self.dirty_q);
        }
        StateMark {
            trail_len: self.trail.len(),
            uf_mark: self.uf.mark(),
            ufk_mark: self.ufk_mark(),
            carry_trail_len: self.carry_trail.len(),
            cur_depth: self.cur_depth,
            dirty_snap_start,
            dirty_snap_len,
        }
    }

    pub fn undo(&mut self, mk: StateMark) {
        while self.trail.len() > mk.trail_len {
            let (w, b, old, old_d) = self.trail.pop().unwrap();
            self.m[w as usize][b as usize] = old;
            self.assign_depth[w as usize][b as usize] = old_d;
        }
        while self.carry_trail.len() > mk.carry_trail_len {
            let (slot, b, old_m) = self.carry_trail.pop().unwrap();
            self.carry_u16[slot as usize][b as usize] = old_m;
        }
        self.uf.undo_to(mk.uf_mark);
        if let Some(ref mut u) = self.uf_k2 {
            u.undo_to(mk.ufk_mark);
        } else if let Some(ref mut u) = self.uf_k3 {
            u.undo_to(mk.ufk_mark);
        } else if let Some(ref mut u) = self.uf_k4 {
            u.undo_to(mk.ufk_mark);
        }
        self.cur_depth = mk.cur_depth;

        for &w in &self.dirty_q {
            self.dirty_word[w as usize] = false;
        }
        self.dirty_q.clear();
        if mk.dirty_snap_len > 0 {
            let end = mk.dirty_snap_start + mk.dirty_snap_len;
            for idx in mk.dirty_snap_start..end {
                let w = self.dirty_snapshots[idx];
                if !self.dirty_word[w as usize] {
                    self.dirty_word[w as usize] = true;
                    self.dirty_q.push(w);
                }
            }
        }
        self.dirty_snapshots.truncate(mk.dirty_snap_start);
    }

    #[inline]
    pub fn dirty_len(&self) -> usize {
        self.dirty_q.len()
    }

    #[inline]
    fn enqueue(&mut self, w: usize) {
        if !self.dirty_word[w] {
            self.dirty_word[w] = true;
            self.dirty_q.push(w as u16);
        }
    }

    /// Unite two `MASK_EQ` nodes in `self.uf` and dirty both words whenever a merge occurred.
    #[inline]
    fn unite_eq_and_dirty(&mut self, w1: usize, b1: usize, w2: usize, b2: usize, diff: u8) -> bool {
        let before = self.uf.mark();
        if !self.uf.unite(node_id(w1, b1), node_id(w2, b2), diff) {
            return false;
        }
        if self.uf.mark() != before {
            self.enqueue(w1);
            self.enqueue(w2);
        }
        // Mirror into k>=2 UF (where MASK_EQ equal is diff=0 and opposite is diff=3 in GF(2)^2).
        let diff2 = if diff == 0 { 0u8 } else { 3u8 };
        self.unite_pair_and_dirty(w1, b1, w2, b2, diff2)
    }

    /// Unite two dual-lane `(x^L, x^R)` nodes in the active `k >= 2` UF and dirty both words on merge.
    #[inline]
    fn unite_pair_and_dirty(&mut self, w1: usize, b1: usize, w2: usize, b2: usize, diff2: u8) -> bool {
        let n1 = node_id(w1, b1);
        let n2 = node_id(w2, b2);
        let merged = if let Some(ref mut u) = self.uf_k2 {
            let before = u.mark();
            if !u.unite(n1, n2, diff2) {
                return false;
            }
            u.mark() != before
        } else if let Some(ref mut u) = self.uf_k3 {
            let before = u.mark();
            if !u.unite(n1, n2, embed_v2_to_v3(diff2)) {
                return false;
            }
            u.mark() != before
        } else if let Some(ref mut u) = self.uf_k4 {
            let before = u.mark();
            if !u.unite(n1, n2, diff2 & 3) {
                return false;
            }
            u.mark() != before
        } else {
            false
        };
        if merged {
            self.enqueue(w1);
            self.enqueue(w2);
        }
        true
    }

    #[inline]
    fn rel_pair(&self, n1: usize, n2: usize) -> Option<u8> {
        if let Some(ref u) = self.uf_k2 {
            u.rel(n1, n2)
        } else if let Some(ref u) = self.uf_k3 {
            u.rel(n1, n2).map(|d| d & 3)
        } else if let Some(ref u) = self.uf_k4 {
            u.rel(n1, n2).map(|d| d & 3)
        } else {
            None
        }
    }

    #[inline]
    fn known_pair(&self, n: usize) -> Option<u8> {
        if let Some(ref u) = self.uf_k2 {
            u.known_val(n)
        } else if let Some(ref u) = self.uf_k3 {
            u.known_val(n).map(|v| v & 3)
        } else if let Some(ref u) = self.uf_k4 {
            u.known_val(n).map(|v| v & 3)
        } else {
            None
        }
    }

    #[inline]
    pub fn narrow(&mut self, w: usize, b: usize, allowed: u8) -> bool {
        let old = self.m[w][b];
        let nw = old & allowed;
        if nw == old {
            return true;
        }
        if nw == 0 {
            return false;
        }
        let old_d = self.assign_depth[w][b];
        self.trail.push((w as u16, b as u8, old, old_d));
        self.m[w][b] = nw;
        if self.cur_depth >= 0 {
            self.assign_depth[w][b] = self.cur_depth;
        }
        self.enqueue(w);
        let nid = node_id(w, b);
        if nw == BIT_00 {
            if !self.uf.bind_val(nid, 0) {
                return false;
            }
        } else if nw == BIT_11 {
            if !self.uf.bind_val(nid, 1) {
                return false;
            }
        }
        if let Some(v2) = singleton_pair_idx(nw) {
            if let Some(ref mut u) = self.uf_k2 {
                if !u.bind_val(nid, v2) {
                    return false;
                }
            } else if let Some(ref mut u) = self.uf_k3 {
                if !u.bind_val(nid, embed_v2_to_v3(v2)) {
                    return false;
                }
            } else if let Some(ref mut u) = self.uf_k4 {
                if !u.bind_val(nid, v2) {
                    return false;
                }
            }
        }
        true
    }

    pub fn set_word_mask(&mut self, w: usize, wm: &[u8; 32]) -> bool {
        for b in 0..32 {
            if !self.narrow(w, b, wm[b]) {
                return false;
            }
        }
        true
    }

    /// Sync parity-derived constants from `uf` (and `uf_k2`/`uf_k3`/`uf_k4`) back to `m[w][b]`.
    #[inline]
    fn sync_uf_val(&mut self, w: usize, b: usize) -> bool {
        let cur = self.m[w][b];
        let nid = node_id(w, b);
        if cur == MASK_EQ {
            if let Some(v) = self.uf.known_val(nid) {
                self.uf.deductions_2bit += 1;
                return self.narrow(w, b, if v == 0 { BIT_00 } else { BIT_11 });
            }
        }
        if cur.count_ones() > 1 {
            if let Some(v2) = self.known_pair(nid) {
                let want = 1u8 << v2;
                if (cur & !want) != 0 {
                    if let Some(ref mut u) = self.uf_k2 {
                        u.deductions += 1;
                    } else if let Some(ref mut u) = self.uf_k3 {
                        u.deductions += 1;
                    } else if let Some(ref mut u) = self.uf_k4 {
                        u.deductions += 1;
                    }
                }
                return self.narrow(w, b, want);
            }
        }
        true
    }

    /// Propagate 3-input `Ch(x, y, z) = o` + k-bit Parity UF rules!
    fn prop_ch(&mut self, tab: &Tables, wx: usize, wy: usize, wz: usize, wo: usize) -> bool {
        for b in 0..32 {
            if !self.sync_uf_val(wx, b)
                || !self.sync_uf_val(wy, b)
                || !self.sync_uf_val(wz, b)
                || !self.sync_uf_val(wo, b)
            {
                return false;
            }
            let (mx, my, mz) = (
                self.m[wx][b] as usize,
                self.m[wy][b] as usize,
                self.m[wz][b] as usize,
            );
            if !self.narrow(wo, b, tab.ch_fwd[(mx << 8) | (my << 4) | mz]) {
                return false;
            }
            let mo = self.m[wo][b] as usize;
            if !self.narrow(wx, b, tab.ch_bwd_x[(my << 8) | (mz << 4) | mo]) {
                return false;
            }
            let mx = self.m[wx][b] as usize;
            if !self.narrow(wy, b, tab.ch_bwd_y[(mx << 8) | (mz << 4) | mo]) {
                return false;
            }
            let my = self.m[wy][b] as usize;
            if !self.narrow(wz, b, tab.ch_bwd_z[(mx << 8) | (my << 4) | mo]) {
                return false;
            }

            let (mx, my, mz, mo) = (self.m[wx][b], self.m[wy][b], self.m[wz][b], self.m[wo][b]);
            let ny = node_id(wy, b);
            let nz = node_id(wz, b);

            // Universal k>=2 exact projections: x==00 => o=z, x==11 => o=y, y==z => o=y.
            if self.uf_mode != UfMode::Bits1 {
                if mx == BIT_00 {
                    if !self.unite_pair_and_dirty(wz, b, wo, b, 0) {
                        return false;
                    }
                    if (mz & MASK_X) == 0 && (mo & MASK_X) == 0 {
                        if !self.unite_eq_and_dirty(wz, b, wo, b, 0) {
                            return false;
                        }
                    }
                } else if mx == BIT_11 {
                    if !self.unite_pair_and_dirty(wy, b, wo, b, 0) {
                        return false;
                    }
                    if (my & MASK_X) == 0 && (mo & MASK_X) == 0 {
                        if !self.unite_eq_and_dirty(wy, b, wo, b, 0) {
                            return false;
                        }
                    }
                } else if self.rel_pair(ny, nz) == Some(0) {
                    let want = my & mz;
                    if (mo & !want) != 0 {
                        self.uf.deductions_2bit += 1;
                    }
                    if !self.narrow(wo, b, want) {
                        return false;
                    }
                    if !self.unite_pair_and_dirty(wy, b, wo, b, 0) {
                        return false;
                    }
                }
            }

            // 2-bit Parity UF rule for Ch(x, y, z) when x in MASK_X and y,z in MASK_EQ!
            if (mx & MASK_EQ) == 0 && (my & MASK_X) == 0 && (mz & MASK_X) == 0 {
                if let Some(d) = self.uf.rel(ny, nz) {
                    let want = if d == 0 { MASK_EQ } else { MASK_X };
                    if (mo & !want) != 0 {
                        self.uf.deductions_2bit += 1;
                    }
                    if !self.narrow(wo, b, want) {
                        return false;
                    }
                } else if (mo & MASK_X) == 0 {
                    if !self.unite_eq_and_dirty(wy, b, wz, b, 0) {
                        return false;
                    }
                } else if (mo & MASK_EQ) == 0 {
                    if !self.unite_eq_and_dirty(wy, b, wz, b, 1) {
                        return false;
                    }
                }
            }
        }
        true
    }

    fn prop_maj(&mut self, tab: &Tables, wa: usize, wb: usize, wc: usize, wo: usize) -> bool {
        for b in 0..32 {
            if !self.sync_uf_val(wa, b)
                || !self.sync_uf_val(wb, b)
                || !self.sync_uf_val(wc, b)
                || !self.sync_uf_val(wo, b)
            {
                return false;
            }
            let (ma, mb, mc) = (
                self.m[wa][b] as usize,
                self.m[wb][b] as usize,
                self.m[wc][b] as usize,
            );
            if !self.narrow(wo, b, tab.maj_fwd[(ma << 8) | (mb << 4) | mc]) {
                return false;
            }
            let mo = self.m[wo][b] as usize;
            if !self.narrow(wa, b, tab.maj_bwd[(mb << 8) | (mc << 4) | mo]) {
                return false;
            }
            let ma = self.m[wa][b] as usize;
            if !self.narrow(wb, b, tab.maj_bwd[(ma << 8) | (mc << 4) | mo]) {
                return false;
            }
            let mb = self.m[wb][b] as usize;
            if !self.narrow(wc, b, tab.maj_bwd[(ma << 8) | (mb << 4) | mo]) {
                return false;
            }

            let pairs = [(wa, wb, wc), (wa, wc, wb), (wb, wc, wa)];
            for (p, q, act) in pairs {
                let (mp, mq, mact, mo) = (
                    self.m[p][b],
                    self.m[q][b],
                    self.m[act][b],
                    self.m[wo][b],
                );
                let np = node_id(p, b);
                let nq = node_id(q, b);

                if self.uf_mode != UfMode::Bits1 {
                    if let Some(d2) = self.rel_pair(np, nq) {
                        if d2 == 0 {
                            // p == q => Maj(p, p, act) = p!
                            let want = mp & mq;
                            if (mo & !want) != 0 {
                                self.uf.deductions_2bit += 1;
                            }
                            if !self.narrow(wo, b, want) {
                                return false;
                            }
                            if !self.unite_pair_and_dirty(p, b, wo, b, 0) {
                                return false;
                            }
                        } else if d2 == 3 {
                            // p == !q in both lanes => Maj(p, !p, act) = act!
                            if (mo & !mact) != 0 {
                                self.uf.deductions_2bit += 1;
                            }
                            if !self.narrow(wo, b, mact) {
                                return false;
                            }
                            if !self.narrow(act, b, mo) {
                                return false;
                            }
                            if !self.unite_pair_and_dirty(act, b, wo, b, 0) {
                                return false;
                            }
                        }
                    }
                }

                // 2-bit Parity UF rule for Maj(a, b, c): whenever 2 inputs are MASK_EQ and 1 is MASK_X!
                let (mp, mq, mact, mo) = (
                    self.m[p][b],
                    self.m[q][b],
                    self.m[act][b],
                    self.m[wo][b],
                );
                if (mp & MASK_X) == 0 && (mq & MASK_X) == 0 && (mact & MASK_EQ) == 0 {
                    if let Some(d) = self.uf.rel(np, nq) {
                        let want = if d == 0 { MASK_EQ } else { mact };
                        if (mo & !want) != 0 {
                            self.uf.deductions_2bit += 1;
                        }
                        if !self.narrow(wo, b, want) {
                            return false;
                        }
                    } else if (mo & MASK_X) == 0 {
                        if !self.unite_eq_and_dirty(p, b, q, b, 0) {
                            return false;
                        }
                    } else if (mo & MASK_EQ) == 0 {
                        if !self.unite_eq_and_dirty(p, b, q, b, 1) {
                            return false;
                        }
                        if !self.narrow(wo, b, mact) {
                            return false;
                        }
                        if self.uf_mode != UfMode::Bits1 {
                            if !self.unite_pair_and_dirty(act, b, wo, b, 0) {
                                return false;
                            }
                        }
                    }
                }
            }
        }
        true
    }

    fn prop_xor3_rot(
        &mut self,
        tab: &Tables,
        wx: usize,
        r1: usize,
        r2: usize,
        r3: usize,
        shift3: bool,
        wo: usize,
    ) -> bool {
        for b in 0..32 {
            let b1 = (b + r1) & 31;
            let b2 = (b + r2) & 31;
            let has3 = !shift3 || (b + r3 < 32);
            let b3 = (b + r3) & 31;
            if !self.sync_uf_val(wx, b1)
                || !self.sync_uf_val(wx, b2)
                || !self.sync_uf_val(wo, b)
            {
                return false;
            }
            if has3 && !self.sync_uf_val(wx, b3) {
                return false;
            }
            let m1 = self.m[wx][b1] as usize;
            let m2 = self.m[wx][b2] as usize;
            let m3 = if has3 {
                self.m[wx][b3] as usize
            } else {
                BIT_00 as usize
            };
            if !self.narrow(wo, b, tab.xor3_fwd[(m1 << 8) | (m2 << 4) | m3]) {
                return false;
            }
            let mo = self.m[wo][b] as usize;
            if !self.narrow(wx, b1, tab.xor3_bwd[(m2 << 8) | (m3 << 4) | mo]) {
                return false;
            }
            let m1 = self.m[wx][b1] as usize;
            if !self.narrow(wx, b2, tab.xor3_bwd[(m1 << 8) | (m3 << 4) | mo]) {
                return false;
            }
            if has3 {
                let m2 = self.m[wx][b2] as usize;
                if !self.narrow(wx, b3, tab.xor3_bwd[(m1 << 8) | (m2 << 4) | mo]) {
                    return false;
                }
            }

            let m1 = self.m[wx][b1];
            let m2 = self.m[wx][b2];
            let m3 = if has3 { self.m[wx][b3] } else { BIT_00 };
            let mo = self.m[wo][b];
            let n1 = node_id(wx, b1);
            let n2 = node_id(wx, b2);
            let n3 = if has3 { node_id(wx, b3) } else { 0 };
            let no = node_id(wo, b);

            // 1. Existing MASK_EQ 1-bit parity UF rule (active for ALL k = 1..4)
            if (m1 & MASK_X) == 0
                && (m2 & MASK_X) == 0
                && (m3 & MASK_X) == 0
                && (mo & MASK_X) == 0
            {
                let c_of = |m: u8| -> Option<u8> {
                    if m == BIT_00 {
                        Some(0)
                    } else if m == BIT_11 {
                        Some(1)
                    } else {
                        None
                    }
                };
                let cases: [(Option<u8>, usize, usize, usize, usize, bool); 3] = [
                    (c_of(m3), wx, b1, wx, b2, true),
                    (c_of(m1), wx, b2, wx, b3, has3),
                    (c_of(m2), wx, b1, wx, b3, has3),
                ];
                for (mc, wa, ba, wb, bb, ok) in cases {
                    if !ok {
                        continue;
                    }
                    if let Some(cc) = mc {
                        let na = node_id(wa, ba);
                        let nb = node_id(wb, bb);
                        if let Some(d) = self.uf.rel(na, nb) {
                            let want = if (d ^ cc) == 0 { BIT_00 } else { BIT_11 };
                            if mo != want {
                                self.uf.deductions_2bit += 1;
                            }
                            if !self.narrow(wo, b, want) {
                                return false;
                            }
                        } else if let Some(co) = c_of(mo) {
                            if !self.unite_eq_and_dirty(wa, ba, wb, bb, co ^ cc) {
                                return false;
                            }
                        }
                    }
                }
            }

            // 2. Full GF(2)^2 component-wise XOR3 rules for k >= 2 (works across BOTH MASK_EQ and MASK_X!)
            if self.uf_mode != UfMode::Bits1 {
                let s1 = singleton_pair_idx(self.m[wx][b1]);
                let s2 = singleton_pair_idx(self.m[wx][b2]);
                let s3 = if has3 {
                    singleton_pair_idx(self.m[wx][b3])
                } else {
                    Some(0)
                };
                let so = singleton_pair_idx(self.m[wo][b]);

                // If any one input is singleton c, relate the other two with output: a ^ b == o ^ c
                let k2_cases: [(Option<u8>, usize, usize, usize, usize, bool); 3] = [
                    (s3, wx, b1, wx, b2, true),
                    (s1, wx, b2, wx, b3, has3),
                    (s2, wx, b1, wx, b3, has3),
                ];
                for (sc, wa, ba, wb, bb, ok) in k2_cases {
                    if !ok {
                        continue;
                    }
                    if let Some(cc) = sc {
                        let na = node_id(wa, ba);
                        let nb = node_id(wb, bb);
                        if let Some(d) = self.rel_pair(na, nb) {
                            let want = 1u8 << (d ^ cc);
                            if self.m[wo][b] != want {
                                self.uf.deductions_2bit += 1;
                            }
                            if !self.narrow(wo, b, want) {
                                return false;
                            }
                        } else if let Some(co) = so {
                            if !self.unite_pair_and_dirty(wa, ba, wb, bb, co ^ cc) {
                                return false;
                            }
                        } else if let Some(d) = self.rel_pair(na, no) {
                            let want = 1u8 << (d ^ cc);
                            if !self.narrow(wb, bb, want) {
                                return false;
                            }
                        } else if let Some(d) = self.rel_pair(nb, no) {
                            let want = 1u8 << (d ^ cc);
                            if !self.narrow(wa, ba, want) {
                                return false;
                            }
                        }
                    }
                }
                // General 4-term parity: if has3 and rel(n1, n2) == d, then n3 ^ no == d (and permutations)
                if has3 {
                    if let Some(d) = self.rel_pair(n1, n2) {
                        if !self.unite_pair_and_dirty(wx, b3, wo, b, d) {
                            return false;
                        }
                    } else if let Some(d) = self.rel_pair(n1, n3) {
                        if !self.unite_pair_and_dirty(wx, b2, wo, b, d) {
                            return false;
                        }
                    } else if let Some(d) = self.rel_pair(n2, n3) {
                        if !self.unite_pair_and_dirty(wx, b1, wo, b, d) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Exact forward/backward modular carry-chain propagation (`out = sum(ops) + const_k`)!
    /// Includes runtime `2 <= n <= 4` check, fast `DIV6`/`MOD6` LUTs, lazy `excl[i]`,
    /// backward `allow_o_bwd` narrowing, and optional `k=2,3,4` 2-operand UF/carry coupling.
    pub fn prop_add(&mut self, ops: &[usize], const_k: u32, wo: usize) -> bool {
        self.prop_add_with_slot(ops, const_k, wo, None)
    }

    fn prop_add_with_slot(
        &mut self,
        ops: &[usize],
        const_k: u32,
        wo: usize,
        add2_slot: Option<usize>,
    ) -> bool {
        let n = ops.len();
        assert!(
            (2..=4).contains(&n),
            "prop_add supports 2..=4 operands (base-6 bitboard safety), got n={n}"
        );

        // Sync any newly deduced UF constants onto operands/output before sweeping.
        for b in 0..32 {
            if !self.sync_uf_val(wo, b) {
                return false;
            }
            for &op in ops {
                if !self.sync_uf_val(op, b) {
                    return false;
                }
            }
        }

        // For 2-operand zero-constant adders with k >= 2, bit 0 has zero carry-in => a[0] ^ b[0] == wo[0]!
        if n == 2 && const_k == 0 && self.uf_mode != UfMode::Bits1 {
            let (wa, wb) = (ops[0], ops[1]);
            let na = node_id(wa, 0);
            let nb = node_id(wb, 0);
            let no = node_id(wo, 0);
            if let Some(d) = self.rel_pair(na, nb) {
                if !self.narrow(wo, 0, 1u8 << d) {
                    return false;
                }
            } else if let Some(d) = self.rel_pair(na, no) {
                if !self.narrow(wb, 0, 1u8 << d) {
                    return false;
                }
            } else if let Some(d) = self.rel_pair(nb, no) {
                if !self.narrow(wa, 0, 1u8 << d) {
                    return false;
                }
            } else if let Some(co) = singleton_pair_idx(self.m[wo][0]) {
                if !self.unite_pair_and_dirty(wa, 0, wb, 0, co) {
                    return false;
                }
            } else if let Some(ca) = singleton_pair_idx(self.m[wa][0]) {
                if !self.unite_pair_and_dirty(wb, 0, wo, 0, ca) {
                    return false;
                }
            } else if let Some(cb) = singleton_pair_idx(self.m[wb][0]) {
                if !self.unite_pair_and_dirty(wa, 0, wo, 0, cb) {
                    return false;
                }
            }
        }

        // Fast skip: if output AND at least one operand are completely unconstrained (MASK_ALL on all 32 bits),
        // nothing can be narrowed by bitboard carry propagation.
        let mut wo_all = true;
        for b in 0..32 {
            if self.m[wo][b] != MASK_ALL {
                wo_all = false;
                break;
            }
        }
        if wo_all {
            for &op in ops {
                let mut op_all = true;
                for b in 0..32 {
                    if self.m[op][b] != MASK_ALL {
                        op_all = false;
                        break;
                    }
                }
                if op_all {
                    return true;
                }
            }
        }

        let max_c = n + if const_k != 0 { 1 } else { 0 };
        let mut fwd = [0u64; 33];
        fwd[0] = 1u64; // (cL=0, cR=0)

        let mut om = [[0u8; 4]; 32];
        for b in 0..32 {
            for i in 0..n {
                om[b][i] = self.m[ops[i]][b];
            }
        }

        let mut op_sums = [0u64; 32];
        for b in 0..32 {
            let kb = ((const_k >> b) & 1) as usize;
            let mut s = 1u64 << (kb * 6 + kb);
            for i in 0..n {
                let m = om[b][i];
                let mut ns = 0u64;
                if (m & BIT_00) != 0 { ns |= s; }
                if (m & BIT_01) != 0 { ns |= s << 1; }
                if (m & BIT_10) != 0 { ns |= s << 6; }
                if (m & BIT_11) != 0 { ns |= s << 7; }
                s = ns;
            }
            op_sums[b] = s;
        }

        // Forward carry sweep
        for b in 0..32 {
            let mo = self.m[wo][b];
            let mut c_in = fwd[b];
            let mut next_c = 0u64;
            let mut allow_o = 0u8;
            while c_in != 0 {
                let ci = c_in.trailing_zeros() as usize;
                c_in &= c_in - 1;
                let cl = DIV6[ci] as usize;
                let cr = MOD6[ci] as usize;
                let mut sm = op_sums[b];
                while sm != 0 {
                    let si = sm.trailing_zeros() as usize;
                    sm &= sm - 1;
                    let tl = cl + DIV6[si] as usize;
                    let tr = cr + MOD6[si] as usize;
                    let ob = pair_mask((tl & 1) as u8, (tr & 1) as u8);
                    if (mo & ob) != 0 {
                        allow_o |= ob;
                        let ncl = tl >> 1;
                        let ncr = tr >> 1;
                        if ncl <= max_c && ncr <= max_c {
                            next_c |= 1u64 << (ncl * 6 + ncr);
                        }
                    }
                }
            }
            if allow_o == 0 || next_c == 0 {
                return false;
            }
            if !self.narrow(wo, b, allow_o) {
                return false;
            }
            fwd[b + 1] = next_c;
        }

        // Backward carry sweep + BOTH output (`allow_o_bwd`) and operand narrowing!
        let mut bwd = fwd[32];
        let mut alive_cin = [0u64; 32];
        for b in (0..32).rev() {
            let mo = self.m[wo][b];
            let kb = ((const_k >> b) & 1) as usize;
            let mut prev_c = 0u64;
            let mut allow_o_bwd = 0u8;
            let mut allow_ops = [0u8; 4];
            let mut excl_ready = false;
            let mut excl = [0u64; 4];

            let mut c_in = fwd[b];
            while c_in != 0 {
                let ci = c_in.trailing_zeros() as usize;
                c_in &= c_in - 1;
                let cl = DIV6[ci] as usize;
                let cr = MOD6[ci] as usize;
                let mut sm = op_sums[b];
                let mut c_alive = false;
                while sm != 0 {
                    let si = sm.trailing_zeros() as usize;
                    sm &= sm - 1;
                    let tl = cl + DIV6[si] as usize;
                    let tr = cr + MOD6[si] as usize;
                    let ob = pair_mask((tl & 1) as u8, (tr & 1) as u8);
                    let ncl = tl >> 1;
                    let ncr = tr >> 1;
                    if (mo & ob) != 0 && (bwd & (1u64 << (ncl * 6 + ncr))) != 0 {
                        c_alive = true;
                        allow_o_bwd |= ob;
                        if allow_o_bwd == mo {
                            // All currently allowed output bits already confirmed alive for this c_in.
                            break;
                        }
                    }
                }
                if c_alive {
                    prev_c |= 1u64 << ci;
                    // Lazily build `excl[i]` only when needed by an un-saturated operand.
                    let mut need_ops = false;
                    for i in 0..n {
                        if allow_ops[i] != om[b][i] {
                            need_ops = true;
                            break;
                        }
                    }
                    if need_ops {
                        if !excl_ready {
                            for i in 0..n {
                                let mut s = 1u64 << (kb * 6 + kb);
                                for j in 0..n {
                                    if j == i {
                                        continue;
                                    }
                                    let m = om[b][j];
                                    let mut ns = 0u64;
                                    if (m & BIT_00) != 0 { ns |= s; }
                                    if (m & BIT_01) != 0 { ns |= s << 1; }
                                    if (m & BIT_10) != 0 { ns |= s << 6; }
                                    if (m & BIT_11) != 0 { ns |= s << 7; }
                                    s = ns;
                                }
                                excl[i] = s;
                            }
                            excl_ready = true;
                        }
                        for i in 0..n {
                            if allow_ops[i] == om[b][i] {
                                continue;
                            }
                            let mut rem = om[b][i] & !allow_ops[i];
                            while rem != 0 {
                                let p = rem.trailing_zeros() as u8;
                                rem &= rem - 1;
                                let dl = pair_bit_l(p) as usize;
                                let dr = pair_bit_r(p) as usize;
                                let mut ex = excl[i];
                                while ex != 0 {
                                    let ei = ex.trailing_zeros() as usize;
                                    ex &= ex - 1;
                                    let tl = cl + dl + DIV6[ei] as usize;
                                    let tr = cr + dr + MOD6[ei] as usize;
                                    let ob = pair_mask((tl & 1) as u8, (tr & 1) as u8);
                                    let ncl = tl >> 1;
                                    let ncr = tr >> 1;
                                    if (mo & ob) != 0 && (bwd & (1u64 << (ncl * 6 + ncr))) != 0 {
                                        allow_ops[i] |= 1u8 << p;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if prev_c == 0 || allow_o_bwd == 0 {
                return false;
            }
            if !self.narrow(wo, b, allow_o_bwd) {
                return false;
            }
            for i in 0..n {
                if !self.narrow(ops[i], b, allow_ops[i]) {
                    return false;
                }
            }
            alive_cin[b] = prev_c;
            bwd = prev_c;
        }

        // Extended carry-coupled UF propagation for k=3 (`GF(2)^3`) and k=4 (`u16`-backed `GF(2)^4`).
        if let Some(slot) = add2_slot {
            if n == 2 && const_k == 0 {
                if self.uf_mode == UfMode::Bits3 {
                    if !self.prop_add2_uf_k3(ops[0], ops[1], wo, slot, &alive_cin) {
                        return false;
                    }
                } else if self.uf_mode == UfMode::Bits4 {
                    if !self.prop_add2_uf_k4(ops[0], ops[1], wo, slot, &alive_cin) {
                        return false;
                    }
                }
            }
        }
        true
    }

    /// `k=3` (`GF(2)^3`) carry-coupled linear relation propagation on 2-op adder `wo = wa + wb`:
    /// Uses dedicated carry nodes `cin[slot, b]` with exact identity `a[b] ^ b[b] ^ cin[b] == wo[b]`.
    fn prop_add2_uf_k3(
        &mut self,
        wa: usize,
        wb: usize,
        wo: usize,
        slot: usize,
        alive_cin: &[u64; 32],
    ) -> bool {
        let carry_base = NUM_NODES + slot * 32;
        for b in 0..32 {
            let cn = carry_base + b;
            // If bitboard narrowed carry-in to a unique (cL, cR) in {0,1}^2, bind carry node!
            let cm = alive_cin[b];
            if cm.count_ones() == 1 {
                let ci = cm.trailing_zeros() as usize;
                let cl = DIV6[ci];
                let cr = MOD6[ci];
                if cl <= 1 && cr <= 1 {
                    let v3 = embed_v2_to_v3((cl << 1) | cr);
                    if let Some(ref mut u) = self.uf_k3 {
                        if !u.bind_val(cn, v3) {
                            return false;
                        }
                    }
                }
            }
            let na = node_id(wa, b);
            let nb = node_id(wb, b);
            let no = node_id(wo, b);
            // Exact linear identity in GF(2)^3: a ^ b ^ cin == o
            let (rel_ab, rel_oc, known_c) = {
                let u = self.uf_k3.as_ref().unwrap();
                (u.rel(na, nb), u.rel(no, cn), u.known_val(cn))
            };
            if let Some(d) = rel_ab {
                let merged = {
                    let u = self.uf_k3.as_mut().unwrap();
                    let before = u.mark();
                    if !u.unite(no, cn, d) {
                        return false;
                    }
                    u.mark() != before
                };
                if merged {
                    self.enqueue(wo);
                }
            } else if let Some(d) = rel_oc {
                let merged = {
                    let u = self.uf_k3.as_mut().unwrap();
                    let before = u.mark();
                    if !u.unite(na, nb, d) {
                        return false;
                    }
                    u.mark() != before
                };
                if merged {
                    self.enqueue(wa);
                    self.enqueue(wb);
                }
            }
            if let Some(cv) = known_c {
                // With known cin == cv, a ^ b == o ^ cv
                if let Some(d) = self.uf_k3.as_ref().unwrap().rel(na, nb) {
                    let want = 1u8 << ((d ^ cv) & 3);
                    if !self.narrow(wo, b, want) {
                        return false;
                    }
                } else if let Some(vo) = singleton_pair_idx(self.m[wo][b]) {
                    let diff3 = embed_v2_to_v3(vo) ^ cv;
                    let merged = {
                        let u = self.uf_k3.as_mut().unwrap();
                        let before = u.mark();
                        if !u.unite(na, nb, diff3) {
                            return false;
                        }
                        u.mark() != before
                    };
                    if merged {
                        self.enqueue(wa);
                        self.enqueue(wb);
                    }
                }
            }
        }
        true
    }

    /// `k=4` (`u16`-mask-backed `(out^L, out^R, cout^L, cout^R)` + `GF(2)^4` Parity UF) propagation
    /// on 2-op adder `wo = wa + wb` with zero combinatorial LUT blowup.
    fn prop_add2_uf_k4(
        &mut self,
        wa: usize,
        wb: usize,
        wo: usize,
        slot: usize,
        alive_cin: &[u64; 32],
    ) -> bool {
        let carry_base = NUM_NODES + slot * 32;
        let mut cin_mask: u8 = 0b0001; // (cL=0, cR=0) at bit 0
        for b in 0..32 {
            // Intersect carry-in with bitboard's exact alive_cin[b].
            let mut bb_cin = 0u8;
            let mut cm = alive_cin[b];
            while cm != 0 {
                let ci = cm.trailing_zeros() as usize;
                cm &= cm - 1;
                let cl = DIV6[ci];
                let cr = MOD6[ci];
                if cl <= 1 && cr <= 1 {
                    bb_cin |= 1u8 << ((cl << 1) | cr);
                }
            }
            cin_mask &= bb_cin;
            if cin_mask == 0 {
                return false;
            }

            let ma = self.m[wa][b];
            let mb = self.m[wb][b];
            let mo = self.m[wo][b];
            let mut allow_m4 = 0u16;
            let mut next_cin = 0u8;
            let mut allow_o = 0u8;

            let mut c_iter = cin_mask;
            while c_iter != 0 {
                let c2 = c_iter.trailing_zeros() as u8;
                c_iter &= c_iter - 1;
                let cl = (c2 >> 1) & 1;
                let cr = c2 & 1;
                let mut a_iter = ma;
                while a_iter != 0 {
                    let a2 = a_iter.trailing_zeros() as u8;
                    a_iter &= a_iter - 1;
                    let al = (a2 >> 1) & 1;
                    let ar = a2 & 1;
                    let mut b_iter = mb;
                    while b_iter != 0 {
                        let b2 = b_iter.trailing_zeros() as u8;
                        b_iter &= b_iter - 1;
                        let bl = (b2 >> 1) & 1;
                        let br = b2 & 1;
                        let sl = al + bl + cl;
                        let sr = ar + br + cr;
                        let o2 = ((sl & 1) << 1) | (sr & 1);
                        if (mo & (1u8 << o2)) == 0 {
                            continue;
                        }
                        let co2 = ((sl >> 1) << 1) | (sr >> 1);
                        let state4 = (co2 << 2) | o2;
                        allow_m4 |= 1u16 << (state4 as usize);
                        allow_o |= 1u8 << o2;
                        next_cin |= 1u8 << co2;
                    }
                }
            }

            let old_m4 = self.carry_u16[slot][b];
            let new_m4 = old_m4 & allow_m4;
            if new_m4 == 0 {
                return false;
            }
            if new_m4 != old_m4 {
                self.carry_trail.push((slot as u16, b as u8, old_m4));
                self.carry_u16[slot][b] = new_m4;
            }
            // Project surviving `new_m4` onto `wo[b]` and `next_cin`.
            let mut proj_o = 0u8;
            let mut proj_co = 0u8;
            let mut tmp = new_m4;
            while tmp != 0 {
                let st4 = tmp.trailing_zeros() as u8;
                tmp &= tmp - 1;
                proj_o |= 1u8 << (st4 & 3);
                proj_co |= 1u8 << ((st4 >> 2) & 3);
            }
            if !self.narrow(wo, b, allow_o & proj_o) {
                return false;
            }
            // Bind exact 4-bit singleton `(out^L, out^R, cout^L, cout^R)` into ParityUfK<4>!
            if let Some(v4) = UfMaskK::<4>(new_m4).is_singleton() {
                if let Some(ref mut u) = self.uf_k4 {
                    if !u.bind_val(carry_base + b, v4) {
                        return false;
                    }
                }
            }
            // If carry-in is a singleton `c2`, enforce `a ^ b == o ^ c2` in lower 2 bits of ParityUfK<4>.
            if cin_mask.count_ones() == 1 {
                let c2 = cin_mask.trailing_zeros() as u8;
                let na = node_id(wa, b);
                let nb = node_id(wb, b);
                let rel_ab = self.uf_k4.as_ref().unwrap().rel(na, nb);
                if let Some(d4) = rel_ab {
                    if !self.narrow(wo, b, 1u8 << ((d4 ^ c2) & 3)) {
                        return false;
                    }
                } else if let Some(vo) = singleton_pair_idx(self.m[wo][b]) {
                    let merged = {
                        let u = self.uf_k4.as_mut().unwrap();
                        let before = u.mark();
                        if !u.unite(na, nb, (vo ^ c2) & 3) {
                            return false;
                        }
                        u.mark() != before
                    };
                    if merged {
                        self.enqueue(wa);
                        self.enqueue(wb);
                    }
                }
            }
            cin_mask = next_cin & proj_co;
        }
        true
    }

    fn prop_round(&mut self, tab: &Tables, r: usize) -> bool {
        if !self.prop_xor3_rot(tab, w_e(r - 1), 6, 11, 25, false, w_s1(r)) { return false; }
        if !self.prop_ch(tab, w_e(r - 1), w_e(r - 2), w_e(r - 3), w_ch(r)) { return false; }
        if !self.prop_add(&[w_e(r - 4), w_s1(r), w_ch(r), w_w(r)], K[r], w_t1(r)) { return false; }
        if !self.prop_xor3_rot(tab, w_a(r - 1), 2, 13, 22, false, w_s0(r)) { return false; }
        if !self.prop_maj(tab, w_a(r - 1), w_a(r - 2), w_a(r - 3), w_maj(r)) { return false; }
        if !self.prop_add_with_slot(&[w_s0(r), w_maj(r)], 0, w_t2(r), Some(r * 4)) { return false; }
        if !self.prop_add_with_slot(&[w_a(r - 4), w_t1(r)], 0, w_e(r), Some(r * 4 + 1)) { return false; }
        if !self.prop_add_with_slot(&[w_t1(r), w_t2(r)], 0, w_a(r), Some(r * 4 + 2)) { return false; }
        // Exact T1-eliminated direct relation: A[r] + A[r-4] == E[r] + T2[r] (mod 2^32)!
        let tlen = self.trail.len();
        if !self.prop_add_with_slot(&[w_a(r), w_a(r - 4)], 0, w_ae(r), Some(r * 4 + 3)) { return false; }
        if !self.prop_add(&[w_e(r), w_t2(r)], 0, w_ae(r)) { return false; }
        if self.trail.len() > tlen {
            if !self.prop_add_with_slot(&[w_a(r), w_a(r - 4)], 0, w_ae(r), Some(r * 4 + 3)) { return false; }
        }
        true
    }

    fn prop_exp(&mut self, tab: &Tables, t: usize) -> bool {
        if !self.prop_xor3_rot(tab, w_w(t - 15), 7, 18, 3, true, w_ls0(t)) { return false; }
        if !self.prop_xor3_rot(tab, w_w(t - 2), 17, 19, 10, true, w_ls1(t)) { return false; }
        if !self.prop_add(&[w_w(t - 16), w_ls0(t), w_w(t - 7), w_ls1(t)], 0, w_w(t)) { return false; }
        true
    }

    /// Checks HW caps AND actively tightens open bits to `MASK_EQ` whenever a word or global cap is met!
    fn check_hw_caps(&mut self) -> bool {
        let mut tot_a = 0u32;
        for r in self.lo..=self.hi {
            let mut min_a = 0u32;
            let mut min_e = 0u32;
            for b in 0..32 {
                if (self.m[w_a(r)][b] & MASK_EQ) == 0 { min_a += 1; }
                if (self.m[w_e(r)][b] & MASK_EQ) == 0 { min_e += 1; }
            }
            let cap_a = self.max_word_hw_a.min(self.acap[r]);
            let cap_e = self.max_word_hw_e.min(self.ecap[r]);
            if min_a > cap_a || min_e > cap_e {
                return false;
            }
            if min_a == cap_a {
                for b in 0..32 {
                    if (self.m[w_a(r)][b] & MASK_EQ) != 0 && (self.m[w_a(r)][b] & MASK_X) != 0 {
                        if !self.narrow(w_a(r), b, MASK_EQ) {
                            return false;
                        }
                    }
                }
            }
            if min_e == cap_e {
                for b in 0..32 {
                    if (self.m[w_e(r)][b] & MASK_EQ) != 0 && (self.m[w_e(r)][b] & MASK_X) != 0 {
                        if !self.narrow(w_e(r), b, MASK_EQ) {
                            return false;
                        }
                    }
                }
            }
            tot_a += min_a;
        }
        if tot_a > self.max_hw_a {
            return false;
        }
        if tot_a == self.max_hw_a {
            for r in self.lo..=self.hi {
                for b in 0..32 {
                    if (self.m[w_a(r)][b] & MASK_EQ) != 0 && (self.m[w_a(r)][b] & MASK_X) != 0 {
                        if !self.narrow(w_a(r), b, MASK_EQ) {
                            return false;
                        }
                    }
                }
            }
        }
        true
    }

    /// Full fixpoint propagation across all dirty rounds and W-expansions!
    pub fn propagate(&mut self, tab: &Tables) -> bool {
        self.prop_calls += 1;
        let mut dirty_r = [false; MAX_ROUNDS];
        let mut dirty_exp = [false; MAX_ROUNDS];
        let mut q_idx = 0;

        while q_idx < self.dirty_q.len() {
            while q_idx < self.dirty_q.len() {
                let w = self.dirty_q[q_idx] as usize;
                q_idx += 1;
                self.dirty_word[w] = false;
                if w < BASE_E {
                    let r0 = w as isize - 4;
                    for d in 0..=4isize {
                        let rr = r0 + d;
                        if rr >= self.lo as isize && rr <= self.hi as isize {
                            dirty_r[rr as usize] = true;
                        }
                    }
                } else if w < BASE_W {
                    let r0 = (w - BASE_E) as isize - 4;
                    for d in 0..=4isize {
                        let rr = r0 + d;
                        if rr >= self.lo as isize && rr <= self.hi as isize {
                            dirty_r[rr as usize] = true;
                        }
                    }
                } else if w < BASE_T1 {
                    let r = w - BASE_W;
                    if r >= self.lo && r <= self.hi {
                        dirty_r[r] = true;
                    }
                    for d in [0usize, 2, 7, 15, 16] {
                        let t = r + d;
                        if t >= 16 && t <= self.exp_hi {
                            dirty_exp[t] = true;
                        }
                    }
                } else {
                    let r = (w - BASE_T1) % MAX_ROUNDS;
                    if w < BASE_LS0 || w >= BASE_AE {
                        if r >= self.lo && r <= self.hi {
                            dirty_r[r] = true;
                        }
                    } else if r >= 16 && r <= self.exp_hi {
                        dirty_exp[r] = true;
                    }
                }
            }
            for r in self.lo..=self.hi {
                if dirty_r[r] {
                    dirty_r[r] = false;
                    let uf0 = self.uf.mark();
                    let ufk0 = self.ufk_mark();
                    if !self.prop_round(tab, r) {
                        return false;
                    }
                    if self.uf.mark() != uf0 || self.ufk_mark() != ufk0 {
                        // Re-check this round in case a later gate added a parity link used by an earlier gate.
                        self.enqueue(w_t1(r));
                    }
                }
            }
            for t in 16..=self.exp_hi {
                if dirty_exp[t] {
                    dirty_exp[t] = false;
                    let uf0 = self.uf.mark();
                    let ufk0 = self.ufk_mark();
                    if !self.prop_exp(tab, t) {
                        return false;
                    }
                    if self.uf.mark() != uf0 || self.ufk_mark() != ufk0 {
                        self.enqueue(w_ls0(t));
                    }
                }
            }
            if !self.check_hw_caps() {
                return false;
            }
        }
        self.dirty_q.clear();
        true
    }
}
