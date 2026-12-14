#!/usr/bin/env python3
"""Independent check of a semi-free-start collision found through tools/pairspec.py.

Reads the lanes from a pairspec result.json (replay.lanes: common chaining value and W0..W15 of each lane) and
recomputes the step-reduced compression function with a textbook SHA-256 (a..h form, feed-forward), separate
from pairspec's and shaman's code. The implementation is first checked against hashlib on SHA-256("").

  check_collision.py RESULT.json STEPS [MORE_STEPS ...]
"""
import hashlib
import json
import sys

K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
     0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
     0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
     0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
     0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
     0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
     0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
     0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
MASK = 0xffffffff
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & MASK


def compress(cv, block, steps):
    w = list(block)
    for i in range(16, 64):
        s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
        s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
        w.append((w[i - 16] + s0 + w[i - 7] + s1) & MASK)
    a, b, c, d, e, f, g, h = cv
    for i in range(steps):
        t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) & MASK
        t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & MASK
        a, b, c, d, e, f, g, h = (t1 + t2) & MASK, a, b, c, (d + t1) & MASK, e, f, g
    return [(x + y) & MASK for x, y in zip(cv, (a, b, c, d, e, f, g, h))]


def main():
    assert ''.join('%08x' % x for x in compress(IV, [0x80000000] + [0] * 15, 64)) == hashlib.sha256(b'').hexdigest()
    lanes = json.load(open(sys.argv[1]))['replay']['lanes']
    if lanes['L']['cv'] != lanes['R']['cv']:
        sys.exit('the chaining values differ: not semi-free-start')
    cv = [int(x, 16) for x in lanes['L']['cv']]
    m1 = [int(x, 16) for x in lanes['L']['W'][:16]]
    m2 = [int(x, 16) for x in lanes['R']['W'][:16]]
    print('chaining value', ' '.join('%08x' % x for x in cv))
    print('M ', ' '.join('%08x' % x for x in m1))
    print("M'", ' '.join('%08x' % x for x in m2))
    print('message words that differ:', [i for i in range(16) if m1[i] != m2[i]])
    ok = True
    for n in (int(x) for x in sys.argv[2:]):
        h1, h2 = compress(cv, m1, n), compress(cv, m2, n)
        print('%2d steps: %s  %s' % (n, 'collision' if h1 == h2 else 'differ   ', ' '.join('%08x' % x for x in h1)))
        ok &= h1 == h2 if n == int(sys.argv[2]) else True
    sys.exit(0 if ok and m1 != m2 else 1)


if __name__ == '__main__':
    main()
