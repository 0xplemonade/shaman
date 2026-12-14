pub(super) const IV: [u32; 8] = [
    0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
];

/// A and E include the four words preceding step zero, in chronological order.
#[derive(PartialEq, Eq)]
pub(super) struct Trace {
    pub w: Vec<u32>,
    pub a: Vec<u32>,
    pub e: Vec<u32>,
}

impl Trace {
    pub fn state(&self, k: usize) -> [u32; 8] {
        [
            self.a[k + 3],
            self.a[k + 2],
            self.a[k + 1],
            self.a[k],
            self.e[k + 3],
            self.e[k + 2],
            self.e[k + 1],
            self.e[k],
        ]
    }

    /// Recompute every recorded word using only the two inputs to compression.
    pub fn recompute(&self) -> Self {
        let steps = self.w.len().min(64);
        let (w, a, e) = crate::simd::sha256_recompute(&self.w, &self.a, &self.e, steps);
        Self { w, a, e }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_round_trace_matches_empty_digest() {
        let mut input = Trace {
            w: vec![0; 64],
            a: IV[..4].iter().rev().copied().collect(),
            e: IV[4..].iter().rev().copied().collect(),
        };
        input.w[0] = 0x80000000;
        let state = input.recompute().state(64);
        let digest: [u32; 8] = std::array::from_fn(|i| state[i].wrapping_add(IV[i]));
        assert_eq!(
            digest,
            [0xe3b0c442, 0x98fc1c14, 0x9afbf4c8, 0x996fb924, 0x27ae41e4, 0x649b934c, 0xa495991b, 0x7852b855,]
        );
    }
}
