#!/usr/bin/env python3
"""Does a characteristic model accept a known pair's own characteristic?

Writes MODEL plus one assertion per model variable that a known semi-free-start pair determines: for every word of
A, E and W, the signed difference (rv/rd, as the Li-Liu-Wang model names them: d the difference, v the first lane's
bit where they differ, else 0) and the first lane's value bit (r_i_j), wherever the model declares them. This is
what standard witness-check harnesses do for a published pair. Solve the result with `trail solve`: satisfiable means
the model accepts the pair's characteristic.

  fix_witness.py MODEL.cvc COLLISIONS.md STEPS SEED OUT.cvc [--swap] [--only NAME_PREFIXES]

COLLISIONS.md is one of the published collision files of Alamgir, Nejati and Bright
(sha256-data/sfs/*/collisions.md: sections "# N steps with seed S" with h_0, M, M').
--swap takes M' as the first lane. --only wv,wd fixes only the variables whose name starts with one of those
prefixes followed by '_' (here: the signed differences of the message words).
"""
import re
import sys

K = [0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
     0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
     0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
     0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
     0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85]
MASK = 0xFFFFFFFF


def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & MASK


def trace(iv, msg, steps):
    """W_i, and A_i, E_i as the words produced by step i (rows -4..-1 are the chaining value)."""
    w = list(msg)
    for i in range(16, steps):
        s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
        s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
        w.append((s1 + w[i - 7] + s0 + w[i - 16]) & MASK)
    a = {-4: iv[3], -3: iv[2], -2: iv[1], -1: iv[0]}
    e = {-4: iv[7], -3: iv[6], -2: iv[5], -1: iv[4]}
    for i in range(steps):
        ch = (e[i - 1] & e[i - 2]) ^ (~e[i - 1] & e[i - 3] & MASK)
        mj = (a[i - 1] & a[i - 2]) ^ (a[i - 1] & a[i - 3]) ^ (a[i - 2] & a[i - 3])
        e[i] = (a[i - 4] + e[i - 4] + (rotr(e[i - 1], 6) ^ rotr(e[i - 1], 11) ^ rotr(e[i - 1], 25))
                + ch + K[i] + w[i]) & MASK
        a[i] = (e[i] - a[i - 4] + (rotr(a[i - 1], 2) ^ rotr(a[i - 1], 13) ^ rotr(a[i - 1], 22)) + mj) & MASK
    return w, a, e


def published(path, steps, seed):
    for block in re.split(r'\n# ', open(path).read()):
        m = re.match(r'#?\s*(\d+) steps with seed (\d+)', block)
        if m and int(m.group(1)) == steps and int(m.group(2)) == seed:
            get = lambda k: [int(x, 16) for x in re.search(r'\$' + k + r'\$\s*\| `([0-9a-f ]+)`', block).group(1).split()]
            return get('h_0'), get('M'), get("M'")
    sys.exit('no %d-step collision with seed %d in %s' % (steps, seed, path))


def main():
    model, coll, steps, seed, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
    iv, m1, m2 = published(coll, steps, seed)
    if '--swap' in sys.argv:
        m1, m2 = m2, m1
    only = None
    if '--only' in sys.argv:
        only = set(sys.argv[sys.argv.index('--only') + 1].split(','))
    text = open(model).read()
    declared = set(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*BITVECTOR\(1\)', text, re.M))
    w1, a1, e1 = trace(iv, m1, steps)
    w2, a2, e2 = trace(iv, m2, steps)
    lines = []
    for prefix, x1, x2, rows in (('w', w1, w2, range(steps)), ('x', a1, a2, sorted(a1)), ('y', e1, e2, sorted(e1))):
        for i in rows:
            for j in range(32):
                b1, b2 = (x1[i] >> j) & 1, (x2[i] >> j) & 1
                for name, value in (('%sv_%d_%d' % (prefix, i, j), b1 if b1 != b2 else 0),
                                    ('%sd_%d_%d' % (prefix, i, j), b1 ^ b2),
                                    ('%s_%d_%d' % (prefix, i, j), b1)):
                    if name in declared and (only is None or name.split('_')[0] in only):
                        lines.append('ASSERT %s = 0bin%d;\n' % (name, value))
    cut = text.rfind('QUERY')
    with open(out, 'w') as f:
        f.write(text[:cut])
        f.write(''.join(lines))
        f.write('QUERY FALSE;\nCOUNTEREXAMPLE;\n')
    print('wrote %s with %d fixing assertions (%d-step pair, seed %d%s)'
          % (out, len(lines), steps, seed, ', lanes swapped' if '--swap' in sys.argv else ''))


if __name__ == '__main__':
    main()
