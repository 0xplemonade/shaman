//! Pure-Rust FIPS-180-4 SHA-256 reference implementation, SFS rewinding, and independent verifier.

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

pub fn expand40(m16: &[u32; 16]) -> [u32; 40] {
    let mut w = [0u32; 40];
    w[..16].copy_from_slice(m16);
    for t in 16..40 {
        w[t] = s1(w[t - 2])
            .wrapping_add(w[t - 7])
            .wrapping_add(s0(w[t - 15]))
            .wrapping_add(w[t - 16]);
    }
    w
}

/// Runs SHA-256 compression for `rounds` steps from `cv` and `w[0..rounds]`.
/// Returns `(A, E)` indexed by `r + 4` so `A[0..4] = [d, c, b, a]` at entry (`r = -4..-1`)
/// and `A[r + 4]` is register `a` after step `r` (`0 <= r < rounds`).
pub fn sha256_trace(cv: &[u32; 8], w: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let rmax = w.len();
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

#[allow(dead_code)]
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

/// Strictly verifies a concrete semi-free-start candidate pair `(cv, m_l, m_r)` on `[lo..=hi]`.
pub fn verify_pair(
    cv: &[u32; 8],
    m_l: &[u32; 16],
    m_r: &[u32; 16],
    lo: usize,
    hi: usize,
) -> Result<(Vec<u32>, Vec<u32>, [u32; 40], [u32; 40]), String> {
    if m_l == m_r {
        return Err("trivial M_L == M_R".into());
    }
    let wl = expand40(m_l);
    let wr = expand40(m_r);
    for r in 0..lo {
        if wl[r] != wr[r] {
            return Err(format!("entry W[{r}] differs"));
        }
    }
    let (al, el) = sha256_trace(cv, &wl[..=hi]);
    let (ar, er) = sha256_trace(cv, &wr[..=hi]);
    for r in (lo - 4)..lo {
        if al[r + 4] != ar[r + 4] || el[r + 4] != er[r + 4] {
            return Err(format!("entry state mismatch at r={r}"));
        }
    }
    if al[hi + 4] != ar[hi + 4] || el[hi + 4] != er[hi + 4] {
        return Err(format!("exit collision A[{hi}]/E[{hi}] nonzero"));
    }
    let hwa: Vec<u32> = (lo..=hi).map(|r| (al[r + 4] ^ ar[r + 4]).count_ones()).collect();
    let hwe: Vec<u32> = (lo..=hi).map(|r| (el[r + 4] ^ er[r + 4]).count_ones()).collect();
    Ok((hwa, hwe, wl, wr))
}
