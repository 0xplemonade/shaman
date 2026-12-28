//! Pure-Rust FIPS-180-4 SHA-256 reference implementation, SFS rewinding, and independent verifier.
//!
//! Generalized to full `MAX_ROUNDS = 64` (supporting R=40..64), strict 8/8-word exit collision
//! verification, open-tail (`hi+4`) windows, unequal-CV / Davies-Meyer verification, and dynamic
//! `dW[11]` schedule consistency verification.

pub const MAX_ROUNDS: usize = 64;

pub const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExitMode {
    /// Require all 8/8 exit registers `A[hi-3..=hi]` and `E[hi-3..=hi]` to match.
    FullState8,
    /// Open-tail window: exit registers after step `hi` are allowed to differ (e.g. FUSE-30 / mid-window).
    OpenTail,
    /// Explicitly require only `A[hi]` and `E[hi]` to match (partial exit; opt-in only).
    ExitAEOnly,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntryMode {
    /// Shared chaining value (`cv_l == cv_r`) and identical entry state `A[lo-4..lo-1], E[lo-4..lo-1]` + `W[0..lo]`.
    SharedCv,
    /// Independent chaining values (`cv_l`, `cv_r`) allowing entry-state / prefix-`W` differences.
    PairCv,
}

#[derive(Clone, Copy, Debug)]
pub struct VerifyOptions {
    pub exit_mode: ExitMode,
    pub entry_mode: EntryMode,
    pub exp_hi: usize,
    /// When `true` under `ExitMode::FullState8`, verify Davies-Meyer feed-forward `(cv + state)` equality
    /// (equivalent to raw state equality when `cv_l == cv_r`, required for unequal-CV collisions).
    pub check_davies_meyer: bool,
}

impl VerifyOptions {
    pub fn full_sfs(hi: usize) -> Self {
        Self {
            exit_mode: ExitMode::FullState8,
            entry_mode: EntryMode::SharedCv,
            exp_hi: hi.max(39).min(MAX_ROUNDS - 1),
            check_davies_meyer: false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct VerifiedPair {
    pub cv_l: [u32; 8],
    pub cv_r: [u32; 8],
    pub m_l: [u32; 16],
    pub m_r: [u32; 16],
    pub hwa: Vec<u32>,
    pub hwe: Vec<u32>,
    pub wl: Vec<u32>,
    pub wr: Vec<u32>,
    pub dw11: u32,
    pub dw18: u32,
}

#[inline]
pub fn s0(x: u32) -> u32 {
    x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3)
}
#[inline]
pub fn s1(x: u32) -> u32 {
    x.rotate_right(17) ^ x.rotate_right(19) ^ (x >> 10)
}
#[inline]
pub fn cap_s0(x: u32) -> u32 {
    x.rotate_right(2) ^ x.rotate_right(13) ^ x.rotate_right(22)
}
#[inline]
pub fn cap_s1(x: u32) -> u32 {
    x.rotate_right(6) ^ x.rotate_right(11) ^ x.rotate_right(25)
}
#[inline]
pub fn ch(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (!x & z)
}
#[inline]
pub fn maj(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (x & z) ^ (y & z)
}

/// Full 64-round FIPS-180-4 message schedule expansion.
pub fn expand64(m16: &[u32; 16]) -> [u32; 64] {
    let mut w = [0u32; 64];
    w[..16].copy_from_slice(m16);
    for t in 16..64 {
        w[t] = s1(w[t - 2])
            .wrapping_add(w[t - 7])
            .wrapping_add(s0(w[t - 15]))
            .wrapping_add(w[t - 16]);
    }
    w
}

/// Expands `m16` to `rounds` message words (`1 <= rounds <= 64`).
pub fn expand_rounds(m16: &[u32; 16], rounds: usize) -> Vec<u32> {
    assert!(
        (1..=MAX_ROUNDS).contains(&rounds),
        "expand_rounds requires 1 <= rounds <= {MAX_ROUNDS}, got {rounds}"
    );
    let full = expand64(m16);
    full[..rounds].to_vec()
}

/// Convenience 40-round schedule expansion wrapper.
pub fn expand40(m16: &[u32; 16]) -> [u32; 40] {
    let full = expand64(m16);
    let mut out = [0u32; 40];
    out.copy_from_slice(&full[..40]);
    out
}

/// Runs SHA-256 compression for `w.len()` steps (`<= 64`) from `cv` and `w[0..rounds]`.
/// Returns `(A, E)` indexed by `r + 4` so `A[0..4] = [d, c, b, a]` at entry (`r = -4..-1`)
/// and `A[r + 4]` is register `a` after step `r` (`0 <= r < rounds`).
pub fn sha256_trace(cv: &[u32; 8], w: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let rmax = w.len();
    assert!(
        rmax <= MAX_ROUNDS,
        "sha256_trace supports at most {MAX_ROUNDS} rounds, got {rmax}"
    );
    let mut a = vec![0u32; rmax + 4];
    let mut e = vec![0u32; rmax + 4];
    a[3] = cv[0];
    a[2] = cv[1];
    a[1] = cv[2];
    a[0] = cv[3];
    e[3] = cv[4];
    e[2] = cv[5];
    e[1] = cv[6];
    e[0] = cv[7];
    for r in 0..rmax {
        let t1 = e[r]
            .wrapping_add(cap_s1(e[r + 3]))
            .wrapping_add(ch(e[r + 3], e[r + 2], e[r + 1]))
            .wrapping_add(K[r])
            .wrapping_add(w[r]);
        let t2 = cap_s0(a[r + 3]).wrapping_add(maj(a[r + 3], a[r + 2], a[r + 1]));
        e[r + 4] = a[r].wrapping_add(t1);
        a[r + 4] = t1.wrapping_add(t2);
    }
    (a, e)
}

/// Rewinds exact state `(A[lo-4..lo], E[lo-4..lo])` back to `cv` (`r = -4..-1`) using `w[0..lo]`.
pub fn rewind_to_cv(a_entry: [u32; 4], e_entry: [u32; 4], w: &[u32], lo: usize) -> [u32; 8] {
    assert!(
        lo <= MAX_ROUNDS && w.len() >= lo,
        "rewind_to_cv bounds invalid: lo={lo}, w.len()={}",
        w.len()
    );
    let mut a = vec![0u32; lo + 4];
    let mut e = vec![0u32; lo + 4];
    for k in 0..4 {
        a[lo + k] = a_entry[k];
        e[lo + k] = e_entry[k];
    }
    for r in (0..lo).rev() {
        let t2 = cap_s0(a[r + 3]).wrapping_add(maj(a[r + 3], a[r + 2], a[r + 1]));
        let t1 = a[r + 4].wrapping_sub(t2);
        a[r] = e[r + 4].wrapping_sub(t1);
        e[r] = t1
            .wrapping_sub(cap_s1(e[r + 3]))
            .wrapping_sub(ch(e[r + 3], e[r + 2], e[r + 1]))
            .wrapping_sub(K[r])
            .wrapping_sub(w[r]);
    }
    [a[3], a[2], a[1], a[0], e[3], e[2], e[1], e[0]]
}

pub fn gc_row(l: u32, r: u32) -> String {
    let mut s = String::with_capacity(32);
    for b in (0..32).rev() {
        let lb = (l >> b) & 1;
        let rb = (r >> b) & 1;
        s.push(match (lb, rb) {
            (0, 0) | (1, 1) => '-',
            (1, 0) => 'u',
            (0, 1) => 'n',
            _ => unreachable!(),
        });
    }
    s
}

/// Verifies dynamic per-`W[16]` `dW[11]` consistency at expansion step `t = 18`:
///   `W_R[18] - W_L[18] == dw18_target (mod 2^32)`
///   `dW[11] == dw18_target - (dW[2] + ds0(W[3]) + ds1(W[16])) (mod 2^32)`.
/// Returns the recomputed concrete `dw11 = m_r[11] - m_l[11] (mod 2^32)`.
pub fn check_dynamic_dw11(
    m_l: &[u32; 16],
    m_r: &[u32; 16],
    dw18_target: u32,
) -> Result<u32, String> {
    let wl = expand64(m_l);
    let wr = expand64(m_r);
    let dw18 = wr[18].wrapping_sub(wl[18]);
    if dw18 != dw18_target {
        return Err(format!(
            "dynamic dW[11] check failed: dW[18]={dw18:#010x} != expected {dw18_target:#010x}"
        ));
    }
    let dw2 = wr[2].wrapping_sub(wl[2]);
    let ds0_3 = s0(wr[3]).wrapping_sub(s0(wl[3]));
    let ds1_16 = s1(wr[16]).wrapping_sub(s1(wl[16]));
    let dw11_actual = m_r[11].wrapping_sub(m_l[11]);
    let dw11_sched = dw18_target
        .wrapping_sub(dw2)
        .wrapping_sub(ds0_3)
        .wrapping_sub(ds1_16);
    if dw11_actual != dw11_sched {
        return Err(format!(
            "dynamic dW[11] mismatch: m_r[11]-m_l[11]={dw11_actual:#010x} != schedule-derived {dw11_sched:#010x}"
        ));
    }
    Ok(dw11_actual)
}

/// Generalized independent FIPS-180-4 pair verifier supporting:
///   - `4 <= lo <= hi < 64` and `hi <= exp_hi < 64`,
///   - full 8/8-word exit collision verification (`ExitMode::FullState8`),
///   - open-tail windows (`ExitMode::OpenTail`),
///   - unequal-CV & Davies-Meyer feed-forward verification (`EntryMode::PairCv`),
///   - active-window trivial-pair rejection (`wl[..=hi] == wr[..=hi]` when `cv_l == cv_r`,
///     catching `hi < 15` bogus pairs differing only in unused `W[hi+1..15]`).
pub fn verify_pair_ext(
    cv_l: &[u32; 8],
    cv_r: &[u32; 8],
    m_l: &[u32; 16],
    m_r: &[u32; 16],
    lo: usize,
    hi: usize,
    opts: &VerifyOptions,
) -> Result<VerifiedPair, String> {
    if lo < 4 {
        return Err(format!("invalid lo={lo}: must be >= 4"));
    }
    if hi < lo {
        return Err(format!("invalid window: hi={hi} < lo={lo}"));
    }
    if hi >= MAX_ROUNDS {
        return Err(format!("invalid hi={hi}: must be < {MAX_ROUNDS}"));
    }
    if opts.exp_hi < hi || opts.exp_hi >= MAX_ROUNDS {
        return Err(format!(
            "invalid exp_hi={}: must satisfy hi({hi}) <= exp_hi < {MAX_ROUNDS}",
            opts.exp_hi
        ));
    }

    let rounds_exp = (opts.exp_hi + 1).max(hi + 1).max(16);
    let wl = expand_rounds(m_l, rounds_exp);
    let wr = expand_rounds(m_r, rounds_exp);

    if cv_l == cv_r && wl[..=hi] == wr[..=hi] {
        return Err(format!(
            "trivial pair: cv_l == cv_r and W_L[0..={hi}] == W_R[0..={hi}]"
        ));
    }

    if opts.entry_mode == EntryMode::SharedCv {
        if cv_l != cv_r {
            return Err("SharedCv mode requires cv_l == cv_r".into());
        }
        for r in 0..lo {
            if wl[r] != wr[r] {
                return Err(format!("entry W[{r}] differs under SharedCv"));
            }
        }
    }

    let (al, el) = sha256_trace(cv_l, &wl[..=hi]);
    let (ar, er) = sha256_trace(cv_r, &wr[..=hi]);

    if opts.entry_mode == EntryMode::SharedCv {
        for k in 0..4 {
            let idx = lo + k; // r = lo - 4 + k
            if al[idx] != ar[idx] || el[idx] != er[idx] {
                let r = lo - 4 + k;
                return Err(format!("entry state mismatch at r={r}"));
            }
        }
    }

    match opts.exit_mode {
        ExitMode::FullState8 => {
            if opts.check_davies_meyer {
                // Output state after step `hi` is [A[hi], A[hi-1], A[hi-2], A[hi-3], E[hi], E[hi-1], E[hi-2], E[hi-3]].
                let st_l = [
                    al[hi + 4], al[hi + 3], al[hi + 2], al[hi + 1],
                    el[hi + 4], el[hi + 3], el[hi + 2], el[hi + 1],
                ];
                let st_r = [
                    ar[hi + 4], ar[hi + 3], ar[hi + 2], ar[hi + 1],
                    er[hi + 4], er[hi + 3], er[hi + 2], er[hi + 1],
                ];
                for j in 0..8 {
                    let dl = cv_l[j].wrapping_add(st_l[j]);
                    let dr = cv_r[j].wrapping_add(st_r[j]);
                    if dl != dr {
                        return Err(format!(
                            "Davies-Meyer exit collision mismatch at state word {j}: {dl:#010x} != {dr:#010x}"
                        ));
                    }
                }
            } else {
                // Check ALL 8/8 state registers A[hi-3..=hi] and E[hi-3..=hi].
                for k in 0..4 {
                    let idx = hi + 1 + k;
                    let r = hi + k - 3;
                    if al[idx] != ar[idx] || el[idx] != er[idx] {
                        return Err(format!(
                            "exit collision mismatch at r={r} (dA={:#010x}, dE={:#010x})",
                            al[idx] ^ ar[idx],
                            el[idx] ^ er[idx]
                        ));
                    }
                }
            }
        }
        ExitMode::ExitAEOnly => {
            if al[hi + 4] != ar[hi + 4] || el[hi + 4] != er[hi + 4] {
                return Err(format!("exit collision A[{hi}]/E[{hi}] nonzero"));
            }
        }
        ExitMode::OpenTail => {}
    }

    let hwa: Vec<u32> = (lo..=hi).map(|r| (al[r + 4] ^ ar[r + 4]).count_ones()).collect();
    let hwe: Vec<u32> = (lo..=hi).map(|r| (el[r + 4] ^ er[r + 4]).count_ones()).collect();
    let dw11 = wr[11].wrapping_sub(wl[11]);
    let dw18 = if rounds_exp > 18 {
        wr[18].wrapping_sub(wl[18])
    } else {
        0
    };

    Ok(VerifiedPair {
        cv_l: *cv_l,
        cv_r: *cv_r,
        m_l: *m_l,
        m_r: *m_r,
        hwa,
        hwe,
        wl,
        wr,
        dw11,
        dw18,
    })
}

/// Strictly verifies a concrete semi-free-start collision candidate `(cv, m_l, m_r)` on `[lo..=hi]`,
/// requiring all 8/8 exit state registers `A[hi-3..=hi]` and `E[hi-3..=hi]` to match!
pub fn verify_pair(
    cv: &[u32; 8],
    m_l: &[u32; 16],
    m_r: &[u32; 16],
    lo: usize,
    hi: usize,
) -> Result<(Vec<u32>, Vec<u32>, Vec<u32>, Vec<u32>), String> {
    let opts = VerifyOptions::full_sfs(hi);
    let vp = verify_pair_ext(cv, cv, m_l, m_r, lo, hi, &opts)?;
    Ok((vp.hwa, vp.hwe, vp.wl, vp.wr))
}
