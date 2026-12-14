//! SIMD and hardware-accelerated primitives (AVX-512, AVX2/BMI2, SHA-NI) with
//! portable scalar fallbacks for baseline x86_64 and aarch64.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Fast non-cryptographic FxHash hasher for internal symbol tables.
#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const K: u64 = 0x517cc1b727220a95;

    #[inline]
    fn add_u64(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::K);
    }
}

impl Hasher for FxHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, mut bytes: &[u8]) {
        while bytes.len() >= 8 {
            let word = u64::from_ne_bytes(bytes[..8].try_into().unwrap());
            self.add_u64(word);
            bytes = &bytes[8..];
        }
        if bytes.len() >= 4 {
            let word = u32::from_ne_bytes(bytes[..4].try_into().unwrap()) as u64;
            self.add_u64(word);
            bytes = &bytes[4..];
        }
        if bytes.len() >= 2 {
            let word = u16::from_ne_bytes(bytes[..2].try_into().unwrap()) as u64;
            self.add_u64(word);
            bytes = &bytes[2..];
        }
        if let Some(&b) = bytes.first() {
            self.add_u64(b as u64);
        }
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.add_u64(i);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.add_u64(i as u64);
    }
}

pub type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FxHasher>>;

/// Index of first occurrence of `needle` in `haystack`, or `haystack.len()`.
#[inline]
pub fn find_byte(haystack: &[u8], needle: u8) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    {
        use std::arch::x86_64::*;
        let mut i = 0;
        let len = haystack.len();
        unsafe {
            let v_needle = _mm512_set1_epi8(needle as i8);
            while i + 64 <= len {
                let chunk = _mm512_loadu_si512(haystack.as_ptr().add(i) as *const __m512i);
                let mask = _mm512_cmpeq_epi8_mask(chunk, v_needle);
                if mask != 0 {
                    return i + mask.trailing_zeros() as usize;
                }
                i += 64;
            }
        }
        while i < len {
            if haystack[i] == needle {
                return i;
            }
            i += 1;
        }
        return len;
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx512f", target_feature = "avx512bw")),
        target_feature = "avx2"
    ))]
    {
        use std::arch::x86_64::*;
        let mut i = 0;
        let len = haystack.len();
        unsafe {
            let v_needle = _mm256_set1_epi8(needle as i8);
            while i + 32 <= len {
                let chunk = _mm256_loadu_si256(haystack.as_ptr().add(i) as *const __m256i);
                let eq = _mm256_cmpeq_epi8(chunk, v_needle);
                let mask = _mm256_movemask_epi8(eq) as u32;
                if mask != 0 {
                    return i + mask.trailing_zeros() as usize;
                }
                i += 32;
            }
        }
        while i < len {
            if haystack[i] == needle {
                return i;
            }
            i += 1;
        }
        return len;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        for (i, &b) in haystack.iter().enumerate() {
            if b == needle {
                return i;
            }
        }
        haystack.len()
    }
}

/// Parse up to 63 binary digits `[01]+` at the start of `s`, returning `(value, width)`
/// and `None` if width is 0 or > 63.
#[inline]
pub fn parse_bin_const(s: &[u8]) -> Option<(u64, u64)> {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    {
        use std::arch::x86_64::*;
        if s.len() >= 64 {
            let (m0, m1) = unsafe {
                let chunk = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
                let m0 = _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(b'0' as i8));
                let m1 = _mm512_cmpeq_epi8_mask(chunk, _mm512_set1_epi8(b'1' as i8));
                (m0, m1)
            };
            let len = (!(m0 | m1)).trailing_zeros() as u64;
            if len == 0 || len > 63 {
                return None;
            }
            let mask = (1u64 << len) - 1;
            let val = (m1 & mask).reverse_bits() >> (64 - len);
            return Some((val, len));
        }
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx512f", target_feature = "avx512bw")),
        target_feature = "avx2"
    ))]
    {
        use std::arch::x86_64::*;
        if s.len() >= 32 {
            let (m0, m1) = unsafe {
                let chunk = _mm256_loadu_si256(s.as_ptr() as *const __m256i);
                let m0 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(b'0' as i8))) as u32;
                let m1 = _mm256_movemask_epi8(_mm256_cmpeq_epi8(chunk, _mm256_set1_epi8(b'1' as i8))) as u32;
                (m0, m1)
            };
            let len = (!(m0 | m1)).trailing_zeros() as u64;
            if len == 0 {
                return None;
            }
            if len < 32 {
                let mask = (1u64 << len) - 1;
                let val = ((m1 as u64) & mask).reverse_bits() >> (64 - len);
                return Some((val, len));
            }
        }
    }

    let mut i = 0usize;
    let mut val = 0u64;
    while i < s.len() {
        let b = s[i];
        if b == b'0' || b == b'1' {
            if i >= 63 {
                return None;
            }
            val = (val << 1) | ((b - b'0') as u64);
            i += 1;
        } else {
            break;
        }
    }
    if i == 0 {
        None
    } else {
        Some((val, i as u64))
    }
}

/// Scan length of ASCII identifier characters `[A-Za-z0-9_]*` from start of `s`.
#[inline]
pub fn scan_ident_len(s: &[u8]) -> usize {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512bw"))]
    {
        use std::arch::x86_64::*;
        if s.len() >= 64 {
            // Fast check of first 16 bytes or 64 bytes: most CVC names are <= 14 bytes,
            // so checking 64 bytes at once handles them in one shot without loop overhead.
            let non_ident = unsafe {
                let v = _mm512_loadu_si512(s.as_ptr() as *const __m512i);
                let ge_0 = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8(b'0' as i8));
                let le_9 = _mm512_cmple_epu8_mask(v, _mm512_set1_epi8(b'9' as i8));
                let ge_uc_a = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8(b'A' as i8));
                let le_uc_z = _mm512_cmple_epu8_mask(v, _mm512_set1_epi8(b'Z' as i8));
                let ge_lc_a = _mm512_cmpge_epu8_mask(v, _mm512_set1_epi8(b'a' as i8));
                let le_lc_z = _mm512_cmple_epu8_mask(v, _mm512_set1_epi8(b'z' as i8));
                let eq_us = _mm512_cmpeq_epi8_mask(v, _mm512_set1_epi8(b'_' as i8));
                let ok = (ge_0 & le_9) | (ge_uc_a & le_uc_z) | (ge_lc_a & le_lc_z) | eq_us;
                !ok
            };
            if non_ident != 0 {
                return non_ident.trailing_zeros() as usize;
            }
        }
    }

    let mut i = 0;
    while i < s.len() && (s[i].is_ascii_alphanumeric() || s[i] == b'_') {
        i += 1;
    }
    i
}

/// Sum of `(a[i] ^ b[i]).count_ones()` over equal-length slices.
#[inline]
pub fn xor_popcnt_u32(a: &[u32], b: &[u32]) -> u32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len().min(b.len());

    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512vpopcntdq"))]
    {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let mut total = 0u32;
        unsafe {
            let mut acc = _mm512_setzero_si512();
            while i + 16 <= len {
                let va = _mm512_loadu_si512(a.as_ptr().add(i) as *const __m512i);
                let vb = _mm512_loadu_si512(b.as_ptr().add(i) as *const __m512i);
                let vx = _mm512_xor_si512(va, vb);
                let vp = _mm512_popcnt_epi32(vx);
                acc = _mm512_add_epi32(acc, vp);
                i += 16;
            }
            let mut lanes = [0u32; 16];
            _mm512_storeu_si512(lanes.as_mut_ptr() as *mut __m512i, acc);
            for &x in &lanes {
                total = total.wrapping_add(x);
            }
        }
        while i < len {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        return total;
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(all(target_feature = "avx512f", target_feature = "avx512vpopcntdq")),
        target_feature = "avx2"
    ))]
    {
        use std::arch::x86_64::*;
        let mut i = 0usize;
        let mut total = 0u32;
        unsafe {
            let lookup = _mm256_setr_epi8(
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
                0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
            );
            let low_mask = _mm256_set1_epi8(0x0f);
            let mut acc64 = _mm256_setzero_si256();
            while i + 8 <= len {
                let va = _mm256_loadu_si256(a.as_ptr().add(i) as *const __m256i);
                let vb = _mm256_loadu_si256(b.as_ptr().add(i) as *const __m256i);
                let vx = _mm256_xor_si256(va, vb);
                let lo = _mm256_and_si256(vx, low_mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(vx, 4), low_mask);
                let cnt = _mm256_add_epi8(_mm256_shuffle_epi8(lookup, lo), _mm256_shuffle_epi8(lookup, hi));
                acc64 = _mm256_add_epi64(acc64, _mm256_sad_epu8(cnt, _mm256_setzero_si256()));
                i += 8;
            }
            let mut lanes = [0u64; 4];
            _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, acc64);
            for &x in &lanes {
                total += x as u32;
            }
        }
        while i < len {
            total += (a[i] ^ b[i]).count_ones();
            i += 1;
        }
        return total;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f", target_feature = "avx512vpopcntdq"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        let mut total = 0u32;
        for i in 0..len {
            total += (a[i] ^ b[i]).count_ones();
        }
        total
    }
}

/// Batch check up to 16 32-bit `(left, right)` pairs against 4-bitplane generalized-condition
/// masks `(p0, p1, p2, p3)`, returning a 16-bit mask where bit `k` is 1 iff lane `k` FAILS.
#[inline]
pub fn check_bitplanes_16(
    left: &[u32; 16],
    right: &[u32; 16],
    p0: &[u32; 16],
    p1: &[u32; 16],
    p2: &[u32; 16],
    p3: &[u32; 16],
) -> u16 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let vl = _mm512_loadu_si512(left.as_ptr() as *const __m512i);
        let vr = _mm512_loadu_si512(right.as_ptr() as *const __m512i);
        let vp0 = _mm512_loadu_si512(p0.as_ptr() as *const __m512i);
        let vp1 = _mm512_loadu_si512(p1.as_ptr() as *const __m512i);
        let vp2 = _mm512_loadu_si512(p2.as_ptr() as *const __m512i);
        let vp3 = _mm512_loadu_si512(p3.as_ptr() as *const __m512i);
        // vpternlogd exact minterms of (vl, vr, pk):
        //   0x02 = ~A & ~B & C, 0x08 = ~A & B & C, 0x20 = A & ~B & C, 0x80 = A & B & C
        let m0 = _mm512_ternarylogic_epi32(vl, vr, vp0, 0x02);
        let m1 = _mm512_ternarylogic_epi32(vl, vr, vp1, 0x08);
        let m2 = _mm512_ternarylogic_epi32(vl, vr, vp2, 0x20);
        let m3 = _mm512_ternarylogic_epi32(vl, vr, vp3, 0x80);
        let ok = _mm512_or_si512(_mm512_ternarylogic_epi32(m0, m1, m2, 0xFE), m3);
        let fail_mask = _mm512_cmpneq_epi32_mask(ok, _mm512_set1_epi32(-1));
        return fail_mask;
    }

    #[cfg(all(
        target_arch = "x86_64",
        not(target_feature = "avx512f"),
        target_feature = "avx2"
    ))]
    unsafe {
        use std::arch::x86_64::*;
        let all1 = _mm256_set1_epi32(-1);
        let mut fail = 0u16;
        for half in 0..2 {
            let off = half * 8;
            let vl = _mm256_loadu_si256(left.as_ptr().add(off) as *const __m256i);
            let vr = _mm256_loadu_si256(right.as_ptr().add(off) as *const __m256i);
            let vp0 = _mm256_loadu_si256(p0.as_ptr().add(off) as *const __m256i);
            let vp1 = _mm256_loadu_si256(p1.as_ptr().add(off) as *const __m256i);
            let vp2 = _mm256_loadu_si256(p2.as_ptr().add(off) as *const __m256i);
            let vp3 = _mm256_loadu_si256(p3.as_ptr().add(off) as *const __m256i);
            let m0 = _mm256_andnot_si256(vl, _mm256_andnot_si256(vr, vp0));
            let m1 = _mm256_andnot_si256(vl, _mm256_and_si256(vr, vp1));
            let m2 = _mm256_and_si256(vl, _mm256_andnot_si256(vr, vp2));
            let m3 = _mm256_and_si256(vl, _mm256_and_si256(vr, vp3));
            let ok = _mm256_or_si256(_mm256_or_si256(m0, m1), _mm256_or_si256(m2, m3));
            let eq = _mm256_cmpeq_epi32(ok, all1);
            let f = (!_mm256_movemask_ps(_mm256_castsi256_ps(eq))) & 0xFF;
            fail |= (f as u16) << off;
        }
        return fail;
    }

    #[cfg(not(any(
        all(target_arch = "x86_64", target_feature = "avx512f"),
        all(target_arch = "x86_64", target_feature = "avx2")
    )))]
    {
        let mut fail = 0u16;
        for k in 0..16 {
            let l = left[k];
            let r = right[k];
            let ok = (!l & !r & p0[k]) | (!l & r & p1[k]) | (l & !r & p2[k]) | (l & r & p3[k]);
            if ok != u32::MAX {
                fail |= 1u16 << k;
            }
        }
        fail
    }
}

/// Count how many 1-based variable IDs in `terms` evaluate to `true` in `val`.
#[inline]
pub fn count_true_vars(terms: &[u32], val: &[bool]) -> u64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    {
        use std::arch::x86_64::*;
        let safe_max = val.len().saturating_sub(3) as u32;
        if safe_max > 0 && terms.len() >= 16 {
            let mut i = 0usize;
            let mut count: u64;
            let mut slow = 0u64;
            unsafe {
                let v_one = _mm512_set1_epi32(1);
                let v_max = _mm512_set1_epi32(safe_max as i32);
                let base = val.as_ptr() as *const i32;
                let mut acc = 0u32;
                while i + 16 <= terms.len() {
                    let vv = _mm512_loadu_si512(terms.as_ptr().add(i) as *const __m512i);
                    let idx = _mm512_sub_epi32(vv, v_one);
                    let in_bounds = _mm512_cmplt_epu32_mask(idx, v_max);
                    if in_bounds == 0xFFFF {
                        let g = _mm512_i32gather_epi32::<1>(idx, base);
                        let masked = _mm512_and_epi32(g, v_one);
                        let eq = _mm512_cmpneq_epi32_mask(masked, _mm512_setzero_si512());
                        acc += eq.count_ones();
                    } else {
                        for &v in &terms[i..i + 16] {
                            slow += val[(v - 1) as usize] as u64;
                        }
                    }
                    i += 16;
                }
                count = acc as u64 + slow;
            }
            while i < terms.len() {
                count += val[(terms[i] - 1) as usize] as u64;
                i += 1;
            }
            return count;
        }
    }

    terms.iter().filter(|&&v| val[(v - 1) as usize]).count() as u64
}

#[rustfmt::skip]
const K256: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// SHA-256 step-reduced compression `compress(cv, block, steps)` accelerated with SHA-NI
/// when available.
#[inline]
pub fn sha256_compress(cv: [u32; 8], block: &[u32; 16], steps: usize) -> [u32; 8] {
    #[cfg(all(target_arch = "x86_64", target_feature = "sha", target_feature = "sse4.1"))]
    {
        use std::arch::x86_64::*;
        let mut w = [0u32; 64];
        w[..16].copy_from_slice(block);
        unsafe {
            let mut m0 = _mm_loadu_si128(w.as_ptr() as *const __m128i);
            let mut m1 = _mm_loadu_si128(w.as_ptr().add(4) as *const __m128i);
            let mut m2 = _mm_loadu_si128(w.as_ptr().add(8) as *const __m128i);
            let mut m3 = _mm_loadu_si128(w.as_ptr().add(12) as *const __m128i);

            let mut abef = _mm_set_epi32(cv[0] as i32, cv[1] as i32, cv[4] as i32, cv[5] as i32);
            let mut cdgh = _mm_set_epi32(cv[2] as i32, cv[3] as i32, cv[6] as i32, cv[7] as i32);

            let chunks = (steps + 3) / 4;
            for c in 0..chunks {
                let i = c * 4;
                let msg = match c {
                    0 => m0,
                    1 => m1,
                    2 => m2,
                    3 => m3,
                    _ => {
                        let t = _mm_sha256msg1_epu32(m0, m1);
                        let t = _mm_add_epi32(t, _mm_alignr_epi8(m3, m2, 4));
                        let nw = _mm_sha256msg2_epu32(t, m3);
                        m0 = m1;
                        m1 = m2;
                        m2 = m3;
                        m3 = nw;
                        _mm_storeu_si128(w.as_mut_ptr().add(i) as *mut __m128i, nw);
                        nw
                    }
                };
                if i + 4 <= steps {
                    let kv = _mm_loadu_si128(K256.as_ptr().add(i) as *const __m128i);
                    let wk = _mm_add_epi32(msg, kv);
                    let next = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                    cdgh = abef;
                    abef = next;
                    let wk2 = _mm_shuffle_epi32(wk, 0x0E);
                    let next2 = _mm_sha256rnds2_epu32(cdgh, abef, wk2);
                    cdgh = abef;
                    abef = next2;
                } else {
                    // Tail: 1, 2, or 3 remaining rounds.
                    let mut rem_i = i;
                    let mut ab = [0i32; 4];
                    let mut cd = [0i32; 4];
                    _mm_storeu_si128(ab.as_mut_ptr() as *mut __m128i, abef);
                    _mm_storeu_si128(cd.as_mut_ptr() as *mut __m128i, cdgh);
                    let mut st = [
                        ab[3] as u32, ab[2] as u32, cd[3] as u32, cd[2] as u32,
                        ab[1] as u32, ab[0] as u32, cd[1] as u32, cd[0] as u32,
                    ];
                    while rem_i < steps {
                        let [a, b, c_s, d, e, f, g, h] = st;
                        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                        let ch = (e & f) ^ (!e & g);
                        let t1 = h
                            .wrapping_add(sum1)
                            .wrapping_add(ch)
                            .wrapping_add(K256[rem_i])
                            .wrapping_add(w[rem_i]);
                        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                        let maj = (a & b) ^ (a & c_s) ^ (b & c_s);
                        let t2 = sum0.wrapping_add(maj);
                        st = [t1.wrapping_add(t2), a, b, c_s, d.wrapping_add(t1), e, f, g];
                        rem_i += 1;
                    }
                    return std::array::from_fn(|k| cv[k].wrapping_add(st[k]));
                }
            }
            let mut ab = [0i32; 4];
            let mut cd = [0i32; 4];
            _mm_storeu_si128(ab.as_mut_ptr() as *mut __m128i, abef);
            _mm_storeu_si128(cd.as_mut_ptr() as *mut __m128i, cdgh);
            let st = [
                ab[3] as u32, ab[2] as u32, cd[3] as u32, cd[2] as u32,
                ab[1] as u32, ab[0] as u32, cd[1] as u32, cd[0] as u32,
            ];
            return std::array::from_fn(|k| cv[k].wrapping_add(st[k]));
        }
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "sha", target_feature = "sse4.1")))]
    {
        let mut w = [0u32; 64];
        w[..16].copy_from_slice(block);
        for i in 16..steps {
            let x = w[i - 15];
            let y = w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let mut state = cv;
        for i in 0..steps {
            let [a, b, c, d, e, f, g, h] = state;
            let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let choose = (e & f) ^ (!e & g);
            let t1 = h
                .wrapping_add(sum1)
                .wrapping_add(choose)
                .wrapping_add(K256[i])
                .wrapping_add(w[i]);
            let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let majority = (a & b) ^ (a & c) ^ (b & c);
            let t2 = sum0.wrapping_add(majority);
            state = [t1.wrapping_add(t2), a, b, c, d.wrapping_add(t1), e, f, g];
        }
        std::array::from_fn(|i| cv[i].wrapping_add(state[i]))
    }
}

/// 16-way parallel SHA-256 round compression over 16 independent states using
/// AVX-512 (`vpternlogd` / `vprord`), AVX2, or scalar fallback.
#[cfg(test)]
#[inline]
pub fn sha256_16way_compress(cvs: &[[u32; 8]; 16], blocks: &[[u32; 16]; 16], steps: usize) -> [[u32; 8]; 16] {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx512f"))]
    unsafe {
        use std::arch::x86_64::*;
        let mut w = [[0u32; 16]; 64];
        for r in 0..16 {
            for lane in 0..16 {
                w[r][lane] = blocks[lane][r];
            }
        }
        for i in 16..steps {
            let vx = _mm512_loadu_si512(w[i - 15].as_ptr() as *const __m512i);
            let s0 = _mm512_ternarylogic_epi32(
                _mm512_ror_epi32(vx, 7),
                _mm512_ror_epi32(vx, 18),
                _mm512_srli_epi32(vx, 3),
                0x96,
            );
            let vy = _mm512_loadu_si512(w[i - 2].as_ptr() as *const __m512i);
            let s1 = _mm512_ternarylogic_epi32(
                _mm512_ror_epi32(vy, 17),
                _mm512_ror_epi32(vy, 19),
                _mm512_srli_epi32(vy, 10),
                0x96,
            );
            let vw16 = _mm512_loadu_si512(w[i - 16].as_ptr() as *const __m512i);
            let vw7 = _mm512_loadu_si512(w[i - 7].as_ptr() as *const __m512i);
            let sum = _mm512_add_epi32(_mm512_add_epi32(vw16, s0), _mm512_add_epi32(vw7, s1));
            _mm512_storeu_si512(w[i].as_mut_ptr() as *mut __m512i, sum);
        }
        let mut st_arr = [[0u32; 16]; 8];
        for k in 0..8 {
            for lane in 0..16 {
                st_arr[k][lane] = cvs[lane][k];
            }
        }
        let mut a = _mm512_loadu_si512(st_arr[0].as_ptr() as *const __m512i);
        let mut b = _mm512_loadu_si512(st_arr[1].as_ptr() as *const __m512i);
        let mut c = _mm512_loadu_si512(st_arr[2].as_ptr() as *const __m512i);
        let mut d = _mm512_loadu_si512(st_arr[3].as_ptr() as *const __m512i);
        let mut e = _mm512_loadu_si512(st_arr[4].as_ptr() as *const __m512i);
        let mut f = _mm512_loadu_si512(st_arr[5].as_ptr() as *const __m512i);
        let mut g = _mm512_loadu_si512(st_arr[6].as_ptr() as *const __m512i);
        let mut h = _mm512_loadu_si512(st_arr[7].as_ptr() as *const __m512i);
        for i in 0..steps {
            let sum1 = _mm512_ternarylogic_epi32(
                _mm512_ror_epi32(e, 6),
                _mm512_ror_epi32(e, 11),
                _mm512_ror_epi32(e, 25),
                0x96,
            );
            let ch = _mm512_ternarylogic_epi32(e, f, g, 0xCA);
            let vw = _mm512_loadu_si512(w[i].as_ptr() as *const __m512i);
            let vk = _mm512_set1_epi32(K256[i] as i32);
            let t1 = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_add_epi32(h, sum1), ch),
                _mm512_add_epi32(vk, vw),
            );
            let sum0 = _mm512_ternarylogic_epi32(
                _mm512_ror_epi32(a, 2),
                _mm512_ror_epi32(a, 13),
                _mm512_ror_epi32(a, 22),
                0x96,
            );
            let maj = _mm512_ternarylogic_epi32(a, b, c, 0xE8);
            let t2 = _mm512_add_epi32(sum0, maj);
            h = g;
            g = f;
            f = e;
            e = _mm512_add_epi32(d, t1);
            d = c;
            c = b;
            b = a;
            a = _mm512_add_epi32(t1, t2);
        }
        let regs = [a, b, c, d, e, f, g, h];
        for k in 0..8 {
            let init = _mm512_loadu_si512(st_arr[k].as_ptr() as *const __m512i);
            _mm512_storeu_si512(st_arr[k].as_mut_ptr() as *mut __m512i, _mm512_add_epi32(init, regs[k]));
        }
        let mut out = [[0u32; 8]; 16];
        for k in 0..8 {
            for lane in 0..16 {
                out[lane][k] = st_arr[k][lane];
            }
        }
        return out;
    }

    #[cfg(not(all(target_arch = "x86_64", target_feature = "avx512f")))]
    {
        std::array::from_fn(|lane| sha256_compress(cvs[lane], &blocks[lane], steps))
    }
}

/// Recompute full SHA-256 step-reduced trace (`w`, `a`, `e`), accelerated with SHA-NI
/// when available.
#[inline]
pub fn sha256_recompute(w_init: &[u32], a_init: &[u32], e_init: &[u32], steps: usize) -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let mut out_w = Vec::with_capacity(steps);
    let init_len = w_init.len().min(steps).min(16);
    out_w.extend_from_slice(&w_init[..init_len]);
    let mut out_a = Vec::with_capacity(steps + 4);
    out_a.extend_from_slice(&a_init[..4]);
    let mut out_e = Vec::with_capacity(steps + 4);
    out_e.extend_from_slice(&e_init[..4]);

    #[cfg(all(target_arch = "x86_64", target_feature = "sha", target_feature = "sse4.1"))]
    if steps >= 16 {
        use std::arch::x86_64::*;
        unsafe {
            let mut m0 = _mm_loadu_si128(out_w.as_ptr() as *const __m128i);
            let mut m1 = _mm_loadu_si128(out_w.as_ptr().add(4) as *const __m128i);
            let mut m2 = _mm_loadu_si128(out_w.as_ptr().add(8) as *const __m128i);
            let mut m3 = _mm_loadu_si128(out_w.as_ptr().add(12) as *const __m128i);

            let mut abef = _mm_set_epi32(a_init[3] as i32, a_init[2] as i32, e_init[3] as i32, e_init[2] as i32);
            let mut cdgh = _mm_set_epi32(a_init[1] as i32, a_init[0] as i32, e_init[1] as i32, e_init[0] as i32);

            let chunks = (steps + 3) / 4;
            for c in 0..chunks {
                let i = c * 4;
                let msg = match c {
                    0 => m0,
                    1 => m1,
                    2 => m2,
                    3 => m3,
                    _ => {
                        let t = _mm_sha256msg1_epu32(m0, m1);
                        let t = _mm_add_epi32(t, _mm_alignr_epi8(m3, m2, 4));
                        let nw = _mm_sha256msg2_epu32(t, m3);
                        m0 = m1;
                        m1 = m2;
                        m2 = m3;
                        m3 = nw;
                        let mut tmp = [0u32; 4];
                        _mm_storeu_si128(tmp.as_mut_ptr() as *mut __m128i, nw);
                        let take = (steps - i).min(4);
                        out_w.extend_from_slice(&tmp[..take]);
                        nw
                    }
                };
                let kv = _mm_loadu_si128(K256.as_ptr().add(i) as *const __m128i);
                let wk = _mm_add_epi32(msg, kv);
                if i + 2 <= steps {
                    let next = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                    cdgh = abef;
                    abef = next;
                    let mut ab = [0u32; 4];
                    _mm_storeu_si128(ab.as_mut_ptr() as *mut __m128i, abef);
                    out_a.push(ab[2]);
                    out_a.push(ab[3]);
                    out_e.push(ab[0]);
                    out_e.push(ab[1]);
                }
                if i + 4 <= steps {
                    let wk2 = _mm_shuffle_epi32(wk, 0x0E);
                    let next2 = _mm_sha256rnds2_epu32(cdgh, abef, wk2);
                    cdgh = abef;
                    abef = next2;
                    let mut ab = [0u32; 4];
                    _mm_storeu_si128(ab.as_mut_ptr() as *mut __m128i, abef);
                    out_a.push(ab[2]);
                    out_a.push(ab[3]);
                    out_e.push(ab[0]);
                    out_e.push(ab[1]);
                }
            }
            let done = out_a.len() - 4;
            for r in done..steps {
                let k = out_a.len() - 4;
                let [a, b, c_s, d] = [out_a[k + 3], out_a[k + 2], out_a[k + 1], out_a[k]];
                let [e, f, g, h] = [out_e[k + 3], out_e[k + 2], out_e[k + 1], out_e[k]];
                let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
                let ch = g ^ (e & (f ^ g));
                let t1 = h
                    .wrapping_add(sum1)
                    .wrapping_add(ch)
                    .wrapping_add(K256[r])
                    .wrapping_add(out_w[r]);
                let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
                let maj = (a & b) | (c_s & (a | b));
                out_a.push(t1.wrapping_add(sum0).wrapping_add(maj));
                out_e.push(d.wrapping_add(t1));
            }
            return (out_w, out_a, out_e);
        }
    }

    for (i, &constant) in K256.iter().take(steps).enumerate() {
        if i >= 16 {
            let x = out_w[i - 15];
            let y = out_w[i - 2];
            let s0 = x.rotate_right(7) ^ x.rotate_right(18) ^ (x >> 3);
            let s1 = y.rotate_right(17) ^ y.rotate_right(19) ^ (y >> 10);
            out_w.push(out_w[i - 16].wrapping_add(s0).wrapping_add(out_w[i - 7]).wrapping_add(s1));
        }
        let [a, b, c_s, d] = [out_a[i + 3], out_a[i + 2], out_a[i + 1], out_a[i]];
        let [e, f, g, h] = [out_e[i + 3], out_e[i + 2], out_e[i + 1], out_e[i]];
        let sum1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = g ^ (e & (f ^ g));
        let t1 = h
            .wrapping_add(sum1)
            .wrapping_add(ch)
            .wrapping_add(constant)
            .wrapping_add(out_w[i]);
        let sum0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) | (c_s & (a | b));
        out_a.push(t1.wrapping_add(sum0).wrapping_add(maj));
        out_e.push(d.wrapping_add(t1));
    }
    (out_w, out_a, out_e)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_byte_matches_scalar() {
        let data = b"hello world\nsecond line with more than sixty four bytes of text inside it\nend";
        assert_eq!(find_byte(data, b'\n'), 11);
        assert_eq!(find_byte(&data[12..], b'\n'), 61);
        assert_eq!(find_byte(b"no newline here", b'\n'), 15);
    }

    #[test]
    fn parse_bin_const_matches() {
        assert_eq!(parse_bin_const(b"0101;"), Some((0b0101, 4)));
        let long = [b'1'; 63];
        let mut buf = Vec::from(&long[..]);
        buf.extend_from_slice(b",");
        assert_eq!(parse_bin_const(&buf), Some(((1u64 << 63) - 1, 63)));
        let too_long = [b'0'; 64];
        assert_eq!(parse_bin_const(&too_long), None);
    }

    #[test]
    fn xor_popcnt_and_bitplanes_match_scalar() {
        let a: Vec<u32> = (0..37).map(|i| i * 0x1234_5679).collect();
        let b: Vec<u32> = (0..37).map(|i| i * 0x9abc_def1).collect();
        let want: u32 = a.iter().zip(&b).map(|(x, y)| (x ^ y).count_ones()).sum();
        assert_eq!(xor_popcnt_u32(&a, &b), want);

        let left = [0xAAAA_5555u32; 16];
        let right = [0x5555_AAAAu32; 16];
        let mut p0 = [0u32; 16];
        let mut p1 = [u32::MAX; 16];
        let mut p2 = [u32::MAX; 16];
        let p3 = [0u32; 16];
        assert_eq!(check_bitplanes_16(&left, &right, &p0, &p1, &p2, &p3), 0);
        p1[5] = 0;
        p0[12] = 0;
        p2[12] = 0;
        assert_eq!(check_bitplanes_16(&left, &right, &p0, &p1, &p2, &p3), (1 << 5) | (1 << 12));
    }

    #[test]
    fn sha256_16way_matches_scalar() {
        let iv = [
            0x6a09e667u32, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
            0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
        ];
        let mut cvs = [iv; 16];
        let mut blocks = [[0u32; 16]; 16];
        for i in 0..16 {
            cvs[i][0] ^= i as u32;
            blocks[i][0] = 0x61626380 ^ (i as u32 * 0x1111);
            blocks[i][15] = 24;
        }
        let cvs = std::hint::black_box(cvs);
        let blocks = std::hint::black_box(blocks);
        for steps in [17usize, 39, 64] {
            let got = sha256_16way_compress(&cvs, &blocks, steps);
            for i in 0..16 {
                assert_eq!(got[i], sha256_compress(cvs[i], &blocks[i], steps));
            }
        }
    }
}
