"""Bit-exact BLAKE3 reference implementation (R=1..7 prefix rounds) + Round-0 exact inverter.

Matches the official BLAKE3 specification bit-for-bit.
"""

from __future__ import annotations

import struct
from typing import Sequence

IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
CHUNK_START, CHUNK_END, PARENT, ROOT = 1, 2, 4, 8
MASK = 0xFFFFFFFF

# Column and diagonal G-call index quadruples per round
G_SCHEDULE = (
    (0, 4, 8, 12),
    (1, 5, 9, 13),
    (2, 6, 10, 14),
    (3, 7, 11, 15),
    (0, 5, 10, 15),
    (1, 6, 11, 12),
    (2, 7, 8, 13),
    (3, 4, 9, 14),
)


def ror32(x: int, r: int) -> int:
    return ((x >> r) | (x << (32 - r))) & MASK


def rol32(x: int, r: int) -> int:
    return ((x << r) | (x >> (32 - r))) & MASK


def round_msg_indices(rounds: int) -> list[list[int]]:
    """Return message word index schedule for each round 0..rounds-1."""
    cur = list(range(16))
    sched = []
    for _ in range(rounds):
        sched.append(list(cur))
        cur = [cur[i] for i in PERMUTATION]
    return sched


def g_call(v: list[int], a: int, b: int, c: int, d: int, x: int, y: int) -> None:
    v[a] = (v[a] + v[b] + x) & MASK
    v[d] = ror32(v[d] ^ v[a], 16)
    v[c] = (v[c] + v[d]) & MASK
    v[b] = ror32(v[b] ^ v[c], 12)
    v[a] = (v[a] + v[b] + y) & MASK
    v[d] = ror32(v[d] ^ v[a], 8)
    v[c] = (v[c] + v[d]) & MASK
    v[b] = ror32(v[b] ^ v[c], 7)


def compress(
    cv: Sequence[int],
    words: Sequence[int],
    counter: int,
    block_len: int,
    flags: int,
    rounds: int,
) -> tuple[int, ...]:
    """Full 16-word BLAKE3 compression output for `rounds` prefix rounds."""
    v = list(cv) + list(IV[:4]) + [counter & MASK, (counter >> 32) & MASK, block_len & MASK, flags & MASK]
    m = [w & MASK for w in words]
    for _ in range(rounds):
        for g_idx, (a, b, c, d) in enumerate(G_SCHEDULE):
            g_call(v, a, b, c, d, m[2 * g_idx], m[2 * g_idx + 1])
        m = [m[i] for i in PERMUTATION]
    return tuple((v[i] ^ v[i + 8]) & MASK for i in range(8)) + tuple(
        (v[i + 8] ^ cv[i]) & MASK for i in range(8)
    )


def compress_trace(
    cv: Sequence[int],
    words: Sequence[int],
    counter: int,
    block_len: int,
    flags: int,
    rounds: int,
) -> dict:
    """Return full round-by-round trace (initial, after each half-round, final output)."""
    v = list(cv) + list(IV[:4]) + [counter & MASK, (counter >> 32) & MASK, block_len & MASK, flags & MASK]
    m = [w & MASK for w in words]
    states = {"init": tuple(v)}
    for r in range(rounds):
        for g_idx in range(4):
            a, b, c, d = G_SCHEDULE[g_idx]
            g_call(v, a, b, c, d, m[2 * g_idx], m[2 * g_idx + 1])
        states[f"r{r}_col"] = tuple(v)
        for g_idx in range(4, 8):
            a, b, c, d = G_SCHEDULE[g_idx]
            g_call(v, a, b, c, d, m[2 * g_idx], m[2 * g_idx + 1])
        states[f"r{r}_diag"] = tuple(v)
        m = [m[i] for i in PERMUTATION]
    out = tuple((v[i] ^ v[i + 8]) & MASK for i in range(8)) + tuple(
        (v[i + 8] ^ cv[i]) & MASK for i in range(8)
    )
    states["out"] = out
    return states


def invert_round0(
    X: Sequence[int],
    cv: Sequence[int] = IV,
    counter: int = 0,
    block_len: int = 64,
    flags: int = CHUNK_START | CHUNK_END | ROOT,
) -> tuple[int, ...]:
    """Exact closed-form bijection: given post-Round-0 state X[0..15], return unique words w[0..15].

    Proves Round 0 is 100% free (0 search cost) for message modification.
    """
    init_v = list(cv) + list(IV[:4]) + [counter & MASK, (counter >> 32) & MASK, block_len & MASK, flags & MASK]
    X = [x & MASK for x in X]
    S = [0] * 16
    w = [0] * 16

    # Step 1: Invert diagonal G-calls D0..D3 partially to recover S[4..11] and intermediates
    d_inter = []
    for k in range(4):
        a, b, c, d = G_SCHEDULE[4 + k]
        a2, b2, c2, d2 = X[a], X[b], X[c], X[d]
        b1 = rol32(b2, 7) ^ c2
        c1 = (c2 - d2) & MASK
        d1 = rol32(d2, 8) ^ a2
        B = rol32(b1, 12) ^ c1
        C = (c1 - d1) & MASK
        S[b] = B
        S[c] = C
        d_inter.append((a, b, c, d, a2, b1, d1, B))

    # Step 2: Invert column G-calls K0..K3 from init_v and (S[4..7], S[8..11]) -> w[0..7] and S[0..3], S[12..15]
    for k in range(4):
        a, b, c, d = G_SCHEDULE[k]
        A, B, C, D = init_v[a], init_v[b], init_v[c], init_v[d]
        b2, c2 = S[b], S[c]
        b1 = rol32(b2, 7) ^ c2
        c1 = rol32(b1, 12) ^ B
        d1 = (c1 - C) & MASK
        a1 = rol32(d1, 16) ^ D
        x = (a1 - A - B) & MASK
        d2 = (c2 - c1) & MASK
        a2 = rol32(d2, 8) ^ d1
        y = (a2 - a1 - b1) & MASK
        w[2 * k] = x
        w[2 * k + 1] = y
        S[a] = a2
        S[d] = d2

    # Step 3: Finish inverting D0..D3 now that S[0..3] and S[12..15] are known -> w[8..15]
    for k, (a, b, c, d, a2, b1, d1, B) in enumerate(d_inter):
        A, D = S[a], S[d]
        a1 = rol32(d1, 16) ^ D
        x = (a1 - A - B) & MASK
        y = (a2 - a1 - b1) & MASK
        w[8 + 2 * k] = x
        w[8 + 2 * k + 1] = y

    return tuple(w)


def _chunk_output(chunk: bytes, counter: int, rounds: int):
    cv = IV
    last_offset = max(0, (len(chunk) - 1) // 64 * 64)
    for offset in range(0, last_offset + 1, 64):
        block = chunk[offset:offset + 64]
        flags = CHUNK_START if offset == 0 else 0
        words = struct.unpack("<16I", block.ljust(64, b"\0"))
        if offset == last_offset:
            return cv, words, counter, len(block), flags | CHUNK_END
        cv = compress(cv, words, counter, 64, flags, rounds)[:8]


def _parent_output(left: Sequence[int], right: Sequence[int]):
    return IV, tuple(left) + tuple(right), 0, 64, PARENT


def blake3(data: bytes, rounds: int = 7) -> bytes:
    """Return the first 32 standard unkeyed root-output bytes for `rounds` prefix rounds."""
    if type(rounds) is not int or not 1 <= rounds <= 7:
        raise ValueError("unsupported BLAKE3 prefix round count")
    if not isinstance(data, bytes) or len(data) >= (1 << 61):
        raise ValueError("requires bytes with bit length less than 2^64")
    chunk_count = max(1, (len(data) + 1023) // 1024)
    stack = []
    for counter in range(chunk_count - 1):
        output = _chunk_output(data[counter * 1024:(counter + 1) * 1024], counter, rounds)
        cv = compress(*output, rounds)[:8]
        total = counter + 1
        while (total & 1) == 0:
            cv = compress(*_parent_output(stack.pop(), cv), rounds)[:8]
            total >>= 1
        stack.append(cv)
    output = _chunk_output(data[(chunk_count - 1) * 1024:], chunk_count - 1, rounds)
    while stack:
        output = _parent_output(stack.pop(), compress(*output, rounds)[:8])
    cv, words, _, block_len, flags = output
    root_words = compress(cv, words, 0, block_len, flags | ROOT, rounds)
    return struct.pack("<8I", *root_words[:8])


def lemma_l_partner_words(w4: int, w5: int, n1: int, n2: int, cv: Sequence[int] = IV) -> tuple[int, int]:
    """Exact Lemma L cancellation of block_len difference (n1 ^ n2) in Round-0 K2.

    Given (w4, w5) for block_len n1, return (w4', w5') for block_len n2 such that
    K2 (and therefore all of Round 0 when other words match) yields identical state X.
    """
    K = (cv[2] + cv[6]) & MASK
    a1 = (K + w4) & MASK
    a1p = a1 ^ (n1 ^ n2)
    w4p = (a1p - K) & MASK
    w5p = (w5 + a1 - a1p) & MASK
    return w4p, w5p


def self_test() -> None:
    import json
    import os
    import random

    # Official BLAKE3 7-round single-chunk test vectors (length 0, 1, 64; input[i] = i % 251)
    official_vectors = [
        (0, 7, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (1, 7, "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"),
        (64, 7, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
    ]
    for n, r, expected in official_vectors:
        data = bytes(i % 251 for i in range(n))
        got = blake3(data, rounds=r).hex()
        assert got == expected, f"Vector mismatch r={r} len={n}: {got} != {expected}"
    print(f"[PASS] Official BLAKE3 7-round test vectors ({len(official_vectors)}/{len(official_vectors)}) matched bit-for-bit!")

    # Test Round-0 exact inverter
    rng = random.Random(42)
    for _ in range(100):
        words = [rng.getrandbits(32) for _ in range(16)]
        tr = compress_trace(IV, words, 0, 64, CHUNK_START | CHUNK_END | ROOT, rounds=1)
        inv = invert_round0(tr["r0_diag"], IV, 0, 64, CHUNK_START | CHUNK_END | ROOT)
        assert list(inv) == words, "invert_round0 failed!"
    print("[PASS] Round-0 exact closed-form bijection verified on 100 random blocks!")

    # Test Lemma L
    for n1, n2 in [(55, 63), (62, 63), (61, 63), (59, 63), (47, 63), (31, 63)]:
        words = [rng.getrandbits(32) for _ in range(16)]
        words2 = list(words)
        words2[4], words2[5] = lemma_l_partner_words(words[4], words[5], n1, n2)
        tr1 = compress_trace(IV, words, 0, n1, CHUNK_START | CHUNK_END | ROOT, rounds=2)
        tr2 = compress_trace(IV, words2, 0, n2, CHUNK_START | CHUNK_END | ROOT, rounds=2)
        assert tr1["r0_col"] == tr2["r0_col"] and tr1["r0_diag"] == tr2["r0_diag"]
    print("[PASS] Lemma L Round-0 state cancellation verified for all (n1, n2) pairs!")


if __name__ == "__main__":
    self_test()
