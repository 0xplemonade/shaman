#!/usr/bin/env python3
"""pairspec: paired reduced-round SHA-256 problems for shaman.

A spec (JSON) describes two lanes, L and R, of the first ROUNDS steps of the
SHA-256 compression function:

  rounds        number of steps (16..64)
  entry         "iv"         both lanes start from the SHA-256 IV
                "free"       one free chaining value shared by both lanes
                "free-pair"  two independent free chaining values
                {"L": [a..h], "R": [a..h]}  fixed chaining values (hex words)
  words         {"i" or "lo-hi": constraint}, for message words W_i (i < rounds):
                "common", "free", {"xor": hex}, {"L": hex, "R": hex}, {"gc": 32 chars}
                (i >= 16 constrains the expanded word)
  state_equal   [k, ...]: S_k(L) = S_k(R), where S_k is the state after k steps
                (S_0 is the entry state, S_rounds the endpoint)
  rows          {"A"|"E"|"W": {"i": 32 chars}}: generalized conditions on A_i, E_i
                (i = -4..rounds-1, the words produced by step i) and W_i, MSB first
  autosha2      {"file": path, "offset": 0, "swap_signs": false, "as": "constraints"}:
                signed differences from an AutoSHA2Collision STP counterexample
                (res2_dc_solution_*.out); "as": "assume" makes them assumptions
  assume        like rows, but solved as assumptions: on UNSAT, run reports which
                of these conditions the refutation used (failed_conditions)
  weight_caps   [{"words": [lo, hi], "max": n}]: sum over lo <= i <= hi of the
                Hamming weight of W_i(L) xor W_i(R) is at most n
  active        [{"words": [lo, hi], "min": n}]: that sum is at least n (n = 1 rules
                out identical messages)
  mod_zero      [[[i, sign], ...], ...]: sum of sign * (W_i(R) - W_i(L)) is 0 modulo
                2^32 (e.g. [[7, 1], [15, 1]]: dW15 = -dW7, which every S16 reset
                with W0..W6 common needs)

Generalized conditions per bit (lane L, lane R): '-' equal, 'x' different,
'u' (1,0), 'n' (0,1), '0' (0,0), '1' (1,1), '?' anything.

Commands:
  build SPEC OUT.cnf      CNF in the Nejati encoder's format (shaman's propagator
                          applies), plus OUT.cnf.json with the variable map
  replay SPEC OUT.cnf LOG decode a model (v lines) and check every constraint of
                          SPEC with an independent SHA-256 computed from the
                          decoded message words and chaining values
  run SPEC DIR            build, solve with shaman (--expect=replay), replay
  factory SPEC DIR --seeds LO-HI --jobs N --cpu N [-- SHAMAN_FLAGS]
                          replay fully fixed inputs across an inclusive seed range
                          and write DIR/manifest.json; each solver runs in its seed directory
  from-autosha2 FILE      print the A/E/W rows read from an AutoSHA2 result

The CNF ends with "c p show <vars> 0", the input bits (W_0..W_15 of both lanes,
and the chaining values when they are free).  The auxiliary variables
(carries, differences, counters) are not shown to be functions of these bits,
so counting models of the CNF does not count input pairs; use a projected
counter on the shown variables.
"""
import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
M32 = 0xffffffff
K = [0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
     0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
     0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
     0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
     0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
     0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
     0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
     0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2]
IV = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
GC = set('-xun01?')


class SpecError(Exception):
    pass


# ---------------------------------------------------------------- SHA-256 --

def rotr(x, n):
    return ((x >> n) | (x << (32 - n))) & M32


def lane(cv, w16, rounds):
    """Both computations are run by this function, one lane at a time.
    Returns (W[0..rounds-1], A rows, E rows) with rows indexed from -4: A[k+4]
    is the word produced by step k, A[0..3] = d, c, b, a of the chaining value."""
    w = list(w16[:16])
    for i in range(16, rounds):
        s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
        s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
        w.append((w[i - 16] + s0 + w[i - 7] + s1) & M32)
    a, b, c, d, e, f, g, h = cv
    A = [d, c, b, a]
    E = [h, g, f, e]
    for i in range(rounds):
        t1 = (h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + K[i] + w[i]) & M32
        t2 = ((rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c))) & M32
        h, g, f, e, d, c, b, a = g, f, e, (d + t1) & M32, c, b, a, (t1 + t2) & M32
        A.append(a)
        E.append(e)
    return w[:rounds], A, E


def state(A, E, k):
    """S_k = (a..h) after k steps, from rows indexed from -4."""
    return [A[k + 3], A[k + 2], A[k + 1], A[k], E[k + 3], E[k + 2], E[k + 1], E[k]]


# ------------------------------------------------- generalized conditions --

def gc_of_values(x, y):
    return ''.join('1' if (x >> j) & 1 and (y >> j) & 1 else
                   '0' if not (x >> j) & 1 and not (y >> j) & 1 else
                   'u' if (x >> j) & 1 else 'n' for j in range(31, -1, -1))


def gc_holds(s, x, y):
    for j in range(32):
        c = s[31 - j]
        bx, by = (x >> j) & 1, (y >> j) & 1
        ok = {'?': True, '-': bx == by, 'x': bx != by, 'u': (bx, by) == (1, 0),
              'n': (bx, by) == (0, 1), '0': (bx, by) == (0, 0), '1': (bx, by) == (1, 1)}[c]
        if not ok:
            return False
    return True


def merge_char(a, b):
    if a == b or b == '?':
        return a
    if a == '?':
        return b
    pair = {frozenset('-0'): '0', frozenset('-1'): '1', frozenset('xu'): 'u', frozenset('xn'): 'n'}
    m = pair.get(frozenset((a, b)))
    if m is None:
        raise SpecError(f"conflicting conditions '{a}' and '{b}'")
    return m


def merge_row(old, new, where):
    if len(new) != 32 or set(new) - GC:
        raise SpecError(f"{where}: a row is 32 characters from '-xun01?', got {new!r}")
    try:
        return ''.join(merge_char(a, b) for a, b in zip(old, new))
    except SpecError as e:
        raise SpecError(f"{where}: {e}")


def word_index_list(key, rounds):
    m = re.fullmatch(r'(\d+)(?:-(\d+))?', str(key))
    if not m:
        raise SpecError(f"word key {key!r}: use 'i' or 'lo-hi'")
    lo = int(m.group(1))
    hi = int(m.group(2)) if m.group(2) else lo
    if not 0 <= lo <= hi < rounds:
        raise SpecError(f"word key {key!r} outside 0..{rounds - 1}")
    return range(lo, hi + 1)


def parse_word(v):
    return int(v, 16) if isinstance(v, str) else int(v)


def word_gc(c, where):
    if c == 'common':
        return '-' * 32
    if c == 'free':
        return '?' * 32
    if isinstance(c, dict) and set(c) == {'xor'}:
        d = parse_word(c['xor'])
        return ''.join('x' if (d >> j) & 1 else '-' for j in range(31, -1, -1))
    if isinstance(c, dict) and set(c) == {'L', 'R'}:
        return gc_of_values(parse_word(c['L']), parse_word(c['R']))
    if isinstance(c, dict) and set(c) == {'gc'}:
        return c['gc']
    raise SpecError(f"{where}: unknown word constraint {c!r}")


def read_autosha2(path, swap=False):
    """Rows from an STP counterexample of AutoSHA2Collision's trail search:
    lines 'ASSERT( xv_<step>_<bit> = 0b1 );' with x = A, y = E, w = W, v the sign
    and d the difference bit.  (v, d) = (1, 1) is 'u', (0, 1) 'n', (*, 0) '-'.
    The sign convention is that of AutoSHA2; swapping it for every row only
    exchanges the two lanes."""
    bits = {}
    pat = re.compile(r'ASSERT\(\s*([xyw])([vd])_(-?\d+)_(\d+)\s*=\s*0[bx]([01])\s*\);')
    for line in Path(path).read_text().splitlines():
        m = pat.search(line)
        if m:
            var, kind, step, bit, val = m.groups()
            bits[(var, int(step), int(bit), kind)] = int(val)
    rows = {'A': {}, 'E': {}, 'W': {}}
    for (var, step, bit, kind) in list(bits):
        if kind != 'd':
            continue
        name = {'x': 'A', 'y': 'E', 'w': 'W'}[var]
        row = rows[name].setdefault(step, ['?'] * 32)
        d = bits[(var, step, bit, 'd')]
        v = bits.get((var, step, bit, 'v'), 0)
        c = '-' if not d else ('u' if v else 'n')
        if swap and c in 'un':
            c = 'n' if c == 'u' else 'u'
        row[31 - bit] = c
    return {k: {i: ''.join(r) for i, r in sorted(v.items())} for k, v in rows.items()}


# ------------------------------------------------------------------ spec --

KNOWN_SPEC_KEYS = frozenset({
    'rounds', 'entry', 'words', 'state_equal', 'rows', 'assume', 'autosha2',
    'mod_zero', 'weight_caps', 'active', 'comment', 'description', 'name', 'notes',
})


class Spec:
    def __init__(self, data, base_dir=Path('.')):
        self.data = data
        unknown = sorted(set(data) - KNOWN_SPEC_KEYS)
        if unknown:
            hint = ''
            if any(k in ('A', 'E', 'W') for k in unknown):
                hint = ' (put A/E/W constraints under "rows": {"A": ..., "E": ...})'
            raise SpecError(f'unknown spec key(s): {", ".join(unknown)}{hint}')
        self.rounds = R = int(data['rounds'])
        if not 16 <= R <= 64:
            raise SpecError('rounds must be 16..64')
        self.A = {i: '?' * 32 for i in range(-4, R)}
        self.E = {i: '?' * 32 for i in range(-4, R)}
        self.W = {i: '?' * 32 for i in range(R)}
        entry = data.get('entry', 'iv')
        self.entry = entry
        self.free_start = entry != 'iv'
        if entry in ('iv', 'free'):
            self.state_rows_equal(0, 'entry')
        elif entry == 'free-pair':
            pass
        elif isinstance(entry, dict) and set(entry) == {'L', 'R'}:
            cl = [parse_word(x) for x in entry['L']]
            cr = [parse_word(x) for x in entry['R']]
            if len(cl) != 8 or len(cr) != 8:
                raise SpecError('entry: 8 words a..h per lane')
            for j, (x, y) in enumerate(zip(cl, cr)):
                rows, k = (self.A, -1 - j) if j < 4 else (self.E, -1 - (j - 4))
                rows[k] = merge_row(rows[k], gc_of_values(x, y), 'entry')
        else:
            raise SpecError(f'entry {entry!r}')
        for key, c in data.get('words', {}).items():
            for i in word_index_list(key, R):
                self.W[i] = merge_row(self.W[i], word_gc(c, f'word {i}'), f'word {i}')
        for k in data.get('state_equal', []):
            if not 0 <= int(k) <= R:
                raise SpecError(f'state_equal {k} outside 0..{R}')
            self.state_rows_equal(int(k), f'state_equal {k}')
        for name, rows in data.get('rows', {}).items():
            self.merge_rows(name, {int(i): s for i, s in rows.items()}, 'rows')
        # Conditions given as assumptions instead of clauses: on UNSAT, shaman
        # reports which of them the refutation used.
        self.assume = {'A': {}, 'E': {}, 'W': {}}
        for name, rows in data.get('assume', {}).items():
            self.add_assumed(name, {int(i): s for i, s in rows.items()}, 'assume')
        if 'autosha2' in data:
            a = data['autosha2']
            imported = read_autosha2(base_dir / a['file'], a.get('swap_signs', False))
            off = int(a.get('offset', 0))
            for name, rows in imported.items():
                shifted = {i + off: s for i, s in rows.items()}
                if a.get('as', 'constraints') == 'assume':
                    self.add_assumed(name, shifted, 'autosha2')
                else:
                    self.merge_rows(name, shifted, 'autosha2')
        self.mod_zero = []
        for terms in data.get('mod_zero', []):
            t = [(int(i), 1 if int(s) > 0 else -1) for i, s in terms]
            if not t or any(not 0 <= i < R for i, _ in t):
                raise SpecError(f'mod_zero {terms!r}: words must be in 0..{R - 1}')
            self.mod_zero.append(t)
        self.caps, self.active = [], []
        for key, out in (('weight_caps', self.caps), ('active', self.active)):
            for c in data.get(key, []):
                lo, hi = map(int, c['words'])
                if not 0 <= lo <= hi < R:
                    raise SpecError(f'{key} words {lo}..{hi} outside 0..{R - 1}')
                out.append((lo, hi, int(c['max' if key == 'weight_caps' else 'min'])))

    def add_assumed(self, name, rows, where):
        table = {'A': self.A, 'E': self.E, 'W': self.W}.get(name)
        if table is None:
            raise SpecError(f'{where}: rows are A, E or W')
        for i, s in rows.items():
            if i not in table:
                raise SpecError(f'{where}: {name}_{i} is not a word of this spec')
            old = self.assume[name].get(i, '?' * 32)
            self.assume[name][i] = merge_row(old, s, f'{where} {name}_{i}')

    def state_rows_equal(self, k, where):
        for i in range(k - 4, k):
            self.A[i] = merge_row(self.A[i], '-' * 32, where)
            self.E[i] = merge_row(self.E[i], '-' * 32, where)

    def merge_rows(self, name, rows, where):
        target = {'A': self.A, 'E': self.E, 'W': self.W}.get(name)
        if target is None:
            raise SpecError(f'{where}: rows are A, E or W')
        for i, s in rows.items():
            if i not in target:
                raise SpecError(f'{where}: {name}_{i} is not a word of this spec')
            target[i] = merge_row(target[i], s, f'{where} {name}_{i}')

    def diff_path(self):
        out = [f'{i} A: {self.A[i]} E: {self.E[i]}' for i in range(-4, 0)]
        out += [f'{i} A: {self.A[i]} E: {self.E[i]} W: {self.W[i]}' for i in range(self.rounds)]
        return '\n'.join(out) + '\n'


# ------------------------------------------------------------------- CNF --

def at_most(xs, k, next_var):
    """Sinz's sequential counter: at most k of the literals xs are true."""
    n = len(xs)
    clauses = []
    if k >= n:
        return clauses, next_var
    if k == 0:
        return [[-x] for x in xs], next_var
    s = [[0] * (k + 1) for _ in range(n)]
    for i in range(n - 1):
        for j in range(1, k + 1):
            s[i][j] = next_var
            next_var += 1
    clauses.append([-xs[0], s[0][1]])
    for j in range(2, k + 1):
        clauses.append([-s[0][j]])
    for i in range(1, n - 1):
        clauses.append([-xs[i], s[i][1]])
        clauses.append([-s[i - 1][1], s[i][1]])
        for j in range(2, k + 1):
            clauses.append([-xs[i], -s[i - 1][j - 1], s[i][j]])
            clauses.append([-s[i - 1][j], s[i][j]])
        clauses.append([-xs[i], -s[i - 1][k]])
    clauses.append([-xs[n - 1], -s[n - 2][k]])
    return clauses, next_var


def add_words(x, y, next_var):
    """32-bit ripple-carry sum of two words of literals (LSB first), modulo 2^32."""
    def xor(o, ins):
        # one clause per assignment of the inputs: it forces o to their parity
        out = []
        for bits in range(1 << len(ins)):
            vals = [(bits >> k) & 1 for k in range(len(ins))]
            out.append([-l if v else l for l, v in zip(ins, vals)] + [o if sum(vals) & 1 else -o])
        return out

    clauses, s = [], []
    carry = None
    for j in range(32):
        a, b = x[j], y[j]
        o = next_var
        next_var += 1
        if carry is None:  # half adder
            clauses += xor(o, [a, b])
            if j < 31:
                c = next_var
                next_var += 1
                clauses += [[-c, a], [-c, b], [c, -a, -b]]
                carry = c
        else:
            c0 = carry
            clauses += xor(o, [a, b, c0])
            if j < 31:
                c = next_var
                next_var += 1
                clauses += [[-c, a, b], [-c, a, c0], [-c, b, c0], [c, -a, -b], [c, -a, -c0], [c, -b, -c0]]
                carry = c
        s.append(o)
    return s, clauses, next_var


def mod_zero(terms, lane_vars, next_var):
    """Sum over (word, sign) of sign * (W_i(R) - W_i(L)) = 0 (mod 2^32), encoded as
    sum of R words (sign +) and L words (sign -) = sum of L words (+) and R words (-)."""
    left, right = [], []
    for i, sign in terms:
        lw, rw = lane_vars(i)
        (left if sign > 0 else right).append(rw)
        (right if sign > 0 else left).append(lw)
    clauses = []

    def total(words):
        nonlocal next_var, clauses
        acc = words[0]
        for w in words[1:]:
            acc, cl, next_var = add_words(acc, w, next_var)
            clauses += cl
        return acc

    a, b = total(left), total(right)
    for p, q in zip(a, b):
        clauses += [[-p, q], [p, -q]]
    return clauses, next_var


def default_encoder():
    return Path(os.environ.get('PAIRSPEC_ENCODER', HERE.parent / 'third_party/nejati-collision/encoder'))


def build(spec, out, encoder=None, adder='espresso'):
    encoder = Path(encoder or default_encoder()).resolve()
    if not encoder.exists():
        raise SpecError(f'encoder {encoder} not found (scripts/fetch-deps.sh with WITH_ENCODER=1)')
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    path_file = out.with_suffix('.diffpath.txt')
    path_file.write_text(spec.diff_path())
    args = [str(encoder), '-r', str(spec.rounds), '--diff_desc', '-A', adder, '-d', str(path_file.resolve())]
    if spec.free_start:
        args.insert(3, '--free_start')
    env = dict(os.environ)
    tools_bin = HERE.parent / 'third_party/bin'  # espresso, which the encoder runs
    if tools_bin.is_dir():
        env['PATH'] = f"{tools_bin}{os.pathsep}{env.get('PATH', '')}"
    base = subprocess.run(args, cwd=encoder.parent, capture_output=True, text=True, check=True, env=env).stdout
    lines = base.splitlines()
    m = re.fullmatch(r'p cnf (\d+) (\d+)', lines[0])
    if not m:
        raise SpecError('encoder output does not start with a DIMACS header')
    nv, nc = int(m.group(1)), int(m.group(2))
    clause_lines = [l for l in lines[1:] if l and not l.startswith('c')]
    comments = [l for l in lines[1:] if l.startswith('c')]
    if len(clause_lines) != nc:
        raise SpecError(f'encoder declared {nc} clauses and wrote {len(clause_lines)}')
    names = {}
    for l in comments:
        p = l.split()
        if len(p) == 3 and p[2].lstrip('-').isdigit():
            names[p[1]] = int(p[2])
    extra, next_var = [], nv + 1
    for lo, hi, k in spec.caps:
        xs = [names[f'DW_{i}_g'] + j for i in range(lo, hi + 1) for j in range(32)]
        cl, next_var = at_most(xs, k, next_var)
        extra += cl
    for terms in spec.mod_zero:
        lanes_of = lambda i: ([names[f'W_{i}_f'] + j for j in range(32)], [names[f'W_{i}_g'] + j for j in range(32)])
        cl, next_var = mod_zero(terms, lanes_of, next_var)
        extra += cl
    for lo, hi, k in spec.active:
        xs = [names[f'DW_{i}_g'] + j for i in range(lo, hi + 1) for j in range(32)]
        if k == 1:
            extra.append(xs)
        elif k > 1:  # at least k of xs = at most len(xs) - k of their negations
            cl, next_var = at_most([-x for x in xs], len(xs) - k, next_var)
            extra += cl
    assumed = []  # [literal, row name, row index, bit, condition]
    for name, rows in spec.assume.items():
        for i, s in sorted(rows.items()):
            k = i if name == 'W' else i + 4
            f, g, d = names[f'{name}_{k}_f'], names[f'{name}_{k}_g'], names[f'D{name}_{k}_g']
            for j in range(32):
                c = s[31 - j]
                lits = {'-': [-(d + j)], 'x': [d + j], 'u': [f + j, -(g + j)], 'n': [-(f + j), g + j],
                        '0': [-(f + j), -(g + j)], '1': [f + j, g + j]}.get(c, [])
                assumed += [[l, name, i, j, c] for l in lits]
    if assumed:
        Path(str(out) + '.assume').write_text(' '.join(str(a[0]) for a in assumed) + ' 0\n')
    show = []
    for i in range(min(16, spec.rounds)):
        for lane_tag in 'fg':
            show += range(names[f'W_{i}_{lane_tag}'], names[f'W_{i}_{lane_tag}'] + 32)
    if spec.free_start:
        for k in range(4):
            for stem in 'AE':
                for lane_tag in 'fg':
                    b = names[f'{stem}_{k}_{lane_tag}']
                    show += range(b, b + 32)
    spec_hash = hashlib.sha256(json.dumps(spec.data, sort_keys=True).encode()).hexdigest()
    with open(out, 'w') as f:
        f.write(f'p cnf {next_var - 1} {nc + len(extra)}\n')
        f.write('\n'.join(clause_lines) + '\n')
        for cl in extra:
            f.write(' '.join(map(str, cl)) + ' 0\n')
        f.write('\n'.join(comments) + '\n')
        f.write(f'c pairspec: spec sha256 {spec_hash}\n')
        f.write('c p show ' + ' '.join(map(str, show)) + ' 0\n')
    keep = {k: v for k, v in names.items() if re.fullmatch(r'(D?[AEW])_\d+_[fg]|order|full_collision', k)}
    side: dict[str, Any] = dict(spec=spec.data, spec_sha256=spec_hash, rounds=spec.rounds, free_start=spec.free_start,
                encoder=dict(path=str(encoder), sha256=hashlib.sha256(encoder.read_bytes()).hexdigest(),
                             args=args[1:]),
                base=dict(vars=nv, clauses=nc), extra=dict(vars=next_var - 1 - nv, clauses=len(extra)),
                projection=dict(size=len(show), note='input bits: W_0..W_15 of both lanes and free chaining '
                                'values; auxiliary variables are not proven unique extensions'),
                assume=assumed, names=keep)
    Path(str(out) + '.json').write_text(json.dumps(side, indent=1) + '\n')
    return side


# ---------------------------------------------------------------- replay --

def read_model(path):
    lits = set()
    for line in Path(path).read_text().splitlines():
        if line.startswith('v '):
            lits.update(int(t) for t in line.split()[1:] if t != '0')
    return lits


def replay(spec, side, lits):
    names = side['names']
    R = spec.rounds
    S0 = int(side.get('first_step', 0))

    def word(stem, idx, lane_tag):
        b = names[f'{stem}_{idx}_{lane_tag}']
        x = 0
        for j in range(32):
            v = b + j
            if v in lits:
                x |= 1 << j
            elif -v not in lits:
                raise SpecError(f'model has no value for variable {v} ({stem}_{idx}_{lane_tag})')
        return x

    got = {}
    for t in 'fg':
        w_got = [word('W', i, t) for i in range(R)]
        a_got = [0] * (R + 4)
        e_got = [0] * (R + 4)
        for k in range(S0, R + 4):
            a_got[k] = word('A', k, t)
            e_got[k] = word('E', k, t)
        # Rewind pruned prefix steps S0-1..0 bijectively to recover CV (matches src/main.cpp)
        for i in range(S0 - 1, -1, -1):
            a, b, cc = a_got[i + 3], a_got[i + 2], a_got[i + 1]
            e, f, g = e_got[i + 3], e_got[i + 2], e_got[i + 1]
            s0_a = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)
            maj_a = (a & b) ^ (a & cc) ^ (b & cc)
            t2 = (s0_a + maj_a) & M32
            t1 = (a_got[i + 4] - t2) & M32
            a_got[i] = (e_got[i + 4] - t1) & M32
            s1_e = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)
            ch_e = (e & f) ^ ((~e & M32) & g)
            e_got[i] = (t1 - s1_e - ch_e - K[i] - w_got[i]) & M32
        got[t] = dict(W=w_got, A=a_got, E=e_got)
    checks = {}
    lanes = {}
    for t, name in (('f', 'L'), ('g', 'R')):
        A0, E0 = got[t]['A'], got[t]['E']
        cv = [A0[3], A0[2], A0[1], A0[0], E0[3], E0[2], E0[1], E0[0]]
        w, A, E = lane(cv, got[t]['W'][:16], R)
        lanes[name] = dict(cv=cv, W=w, A=A, E=E)
        checks[f'model_matches_sha256_{name}'] = (w == got[t]['W'] and A[S0:] == got[t]['A'][S0:] and E[S0:] == got[t]['E'][S0:])
    L, Rr = lanes['L'], lanes['R']
    entry = spec.entry
    if entry == 'iv':
        checks['entry'] = L['cv'] == IV and Rr['cv'] == IV
    elif entry == 'free':
        checks['entry'] = L['cv'] == Rr['cv']
    elif isinstance(entry, dict):
        checks['entry'] = (L['cv'] == [parse_word(x) for x in entry['L']] and
                           Rr['cv'] == [parse_word(x) for x in entry['R']])
    for i in range(R):
        if spec.W[i] != '?' * 32 and not gc_holds(spec.W[i], L['W'][i], Rr['W'][i]):
            checks[f'W_{i}'] = False
    for name, rows in (('A', 'A'), ('E', 'E')):
        table = getattr(spec, name)
        for i in range(-4, R):
            if table[i] != '?' * 32 and not gc_holds(table[i], L[rows][i + 4], Rr[rows][i + 4]):
                checks[f'{name}_{i}'] = False
    checks['word_and_row_conditions'] = not any(k[:2] in ('W_', 'A_', 'E_') for k in checks)
    lane_rows = {'W': (L['W'], Rr['W'], 0), 'A': (L['A'], Rr['A'], 4), 'E': (L['E'], Rr['E'], 4)}
    if any(spec.assume.values()):
        checks['assumed_conditions'] = all(
            gc_holds(s, lane_rows[name][0][i + lane_rows[name][2]], lane_rows[name][1][i + lane_rows[name][2]])
            for name, rows in spec.assume.items() for i, s in rows.items())
    for k in spec.data.get('state_equal', []):
        checks[f'S{k}_equal'] = state(L['A'], L['E'], int(k)) == state(Rr['A'], Rr['E'], int(k))
    for terms in spec.mod_zero:
        total = sum(s * (Rr['W'][i] - L['W'][i]) for i, s in terms) & M32
        checks['mod_zero_' + '_'.join(f"{'+' if s > 0 else '-'}W{i}" for i, s in terms)] = total == 0
    weights = {}
    for lo, hi, cap in spec.caps:
        wsum = sum(bin(L['W'][i] ^ Rr['W'][i]).count('1') for i in range(lo, hi + 1))
        weights[f'W{lo}..W{hi}'] = wsum
        checks[f'weight_W{lo}..W{hi}<={cap}'] = wsum <= cap
    for lo, hi, least in spec.active:
        wsum = sum(bin(L['W'][i] ^ Rr['W'][i]).count('1') for i in range(lo, hi + 1))
        weights[f'W{lo}..W{hi}'] = wsum
        checks[f'weight_W{lo}..W{hi}>={least}'] = wsum >= least
    equal_states = [k for k in range(R + 1) if state(L['A'], L['E'], k) == state(Rr['A'], Rr['E'], k)]
    hx = lambda xs: [f'{x:08x}' for x in xs]
    return dict(verdict=all(checks.values()), checks=checks, schedule_weights=weights,
                equal_states=equal_states,
                active_words=[i for i in range(R) if L['W'][i] != Rr['W'][i]],
                lanes={n: dict(cv=hx(v['cv']), W=hx(v['W'])) for n, v in lanes.items()},
                xor_differences=hx([a ^ b for a, b in zip(L['W'], Rr['W'])]))


# ---------------------------------------------------------------- driver --

def load_spec(path):
    path = Path(path)
    return Spec(json.loads(path.read_text()), path.parent)


def parse_seed_range(value):
    m = re.fullmatch(r'([0-9]+)-([0-9]+)', value)
    if not m:
        raise SpecError('seeds must be LO-HI, two nonnegative decimal integers')
    try:
        lo, hi = (int(s.lstrip('0') or '0') for s in m.groups())
    except ValueError:
        raise SpecError('seeds exceed the solver range') from None
    if not lo <= hi <= 2_000_000_000:  # CaDiCaL's seed option upper bound
        raise SpecError('seeds must satisfy 0 <= LO <= HI <= 2000000000')
    return range(lo, hi + 1)


def canonical_pair_id(rep):
    """SHA-256 of the sorted 96-byte lanes (CV then W0..W15, big-endian)."""
    lanes = []
    for name in ('L', 'R'):
        lane = rep['lanes'][name]
        lanes.append(bytes.fromhex(''.join(lane['cv'] + lane['W'][:16])))
    return hashlib.sha256(b''.join(sorted(lanes))).hexdigest()


def require_fixed_inputs(spec):
    if spec.entry != 'iv' and not isinstance(spec.entry, dict):
        raise SpecError('factory requires fixed chaining values (iv or explicit L/R entry)')
    for i in range(16):
        if set(spec.W[i]) - set('01un'):
            raise SpecError(f'factory requires fixed L/R values for W{i} (every bit of W0..W15 must be fixed)')


def solve_seed(a, spec, cnf, side, d, seed, *, cwd=None):
    # shaman stops itself at --cpu-time and still reports; prlimit is a backstop
    cmd = ['prlimit', f'--cpu={a.cpu + 120}', str(Path(a.shaman).resolve()), '--expect=replay', '--model',
           f'--seed={seed}', f'--cpu-time={a.cpu}'] + a.extra + [str(cnf)]
    if side.get('assume'):
        assume_path = Path(f'{cnf}.assume')
        if not assume_path.is_file():
            raise SpecError(f'missing assumption file {assume_path} for spec with {len(side["assume"])} assumptions')
        cmd.insert(-1, f'--assume={assume_path}')
    if a.core is not None:
        cmd = ['taskset', '-c', str(a.core)] + cmd
    t0 = time.monotonic()
    log_path = d / 'shaman.log'
    with log_path.open('w+') as log, tempfile.TemporaryFile(mode='w+') as err:
        with subprocess.Popen(cmd, cwd=cwd, stdout=log, stderr=err) as p:
            _, wait_status, usage = os.wait4(p.pid, 0)
            p.returncode = os.waitstatus_to_exitcode(wait_status)
        wall = time.monotonic() - t0
        log.seek(0)
        stdout = log.read()
        err.seek(0)
        log.write(err.read())
    status = (re.search(r'^s (\S+)', stdout, re.M) or [None, None])[1]
    conflicts = re.search(r'conflicts:\s+(\d+)', stdout)
    base, extra = side['base'], side['extra']
    res: dict[str, Any] = dict(
        spec=str(a.spec), status=status, exit=p.returncode, cpu=round(usage.ru_utime, 2),
        wall=round(wall, 1), conflicts=int(conflicts.group(1)) if conflicts else None,
        cnf=dict(vars=base['vars'] + extra['vars'], clauses=base['clauses'] + extra['clauses']))
    if status == 'SATISFIABLE':
        try:
            res['replay'] = replay(spec, side, read_model(log_path))
        except (SpecError, ValueError) as e:
            res['error'] = str(e)
    if side['assume']:
        res['assumptions'] = len(side['assume'])
        m = re.search(r'^f((?: -?\d+)*) 0$', stdout, re.M)
        if status == 'UNSATISFIABLE' and m:
            failed = set(int(t) for t in m.group(1).split())
            groups: dict[str, dict[str, Any]] = {}
            for lit, name, i, j, c in side['assume']:
                if lit in failed:
                    g = groups.setdefault(f'{name}_{i}', dict(bits=[], conditions=''))
                    if j not in g['bits']:
                        g['bits'].append(j)
                        g['conditions'] += c
            res['failed_conditions'] = groups
            res['failed_literals'] = len(failed)
    return res


def cmd_run(a):
    spec = load_spec(a.spec)
    d = Path(a.dir)
    d.mkdir(parents=True, exist_ok=True)
    cnf = d / 'instance.cnf'
    side = build(spec, cnf, a.encoder)
    res = solve_seed(a, spec, cnf, side, d, a.seed)
    if 'error' in res:
        raise SpecError(res['error'])
    res['status'] = res['status'] or 'UNKNOWN'
    (d / 'result.json').write_text(json.dumps(res, indent=1) + '\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'replay'} |
                     ({'replay_verdict': res['replay']['verdict']} if 'replay' in res else {})))
    return 0 if res['status'] != 'SATISFIABLE' or res['replay']['verdict'] else 1


def cmd_factory(a):
    seeds = parse_seed_range(a.seeds)
    if a.jobs < 1 or a.cpu < 1:
        raise SpecError('factory --jobs and --cpu must be positive')
    if any(flag.startswith(('--seed=', '--cpu-time=')) for flag in a.extra) or any(
            opt == '--set' and val.startswith('seed=') for opt, val in zip(a.extra, a.extra[1:])):
        raise SpecError('factory controls the solver seed and CPU limit via --seeds and --cpu')
    a.spec = str(Path(a.spec).resolve())
    spec = load_spec(a.spec)
    if not getattr(a, 'allow_open', False):
        require_fixed_inputs(spec)
    d = Path(a.dir).resolve()
    cnf = d / 'instance.cnf'
    side = build(spec, cnf, a.encoder)

    def worker(seed):
        run_dir = d / 'runs' / f'seed-{seed}'
        path = run_dir / 'result.json'
        row = dict(seed=seed, status='ERROR', exit=None, cpu=None, wall=None, conflicts=None,
                   replay_verdict=None, result_path=None, pair_id=None, duplicate_of=None)
        try:
            run_dir.mkdir(parents=True, exist_ok=True)
            res = solve_seed(a, spec, cnf, side, run_dir, seed, cwd=run_dir)
            row.update({key: res[key] for key in ('exit', 'cpu', 'wall', 'conflicts')})
            status = res['status']
            expected_exit = {'SATISFIABLE': 10, 'UNSATISFIABLE': 20, 'UNKNOWN': 0}
            if status == 'SATISFIABLE':
                row['replay_verdict'] = res.get('replay', {}).get('verdict', False)
            if status not in expected_exit or res['exit'] != expected_exit[status]:
                row['error'] = f"solver status {status!r}, exit {res['exit']}"
            elif status == 'SATISFIABLE' and not row['replay_verdict']:
                row['error'] = res.get('error', 'replay failed')
            else:
                row['status'] = status
                if status == 'SATISFIABLE':
                    row['pair_id'] = canonical_pair_id(res['replay'])
        except Exception as e:
            row.update(status='ERROR', pair_id=None, error=f'{type(e).__name__}: {e}')
            res = dict(row)
        try:
            path.write_text(json.dumps(res, indent=1) + '\n')
            row['result_path'] = str(path.relative_to(d))
        except OSError as e:
            row.update(status='ERROR', pair_id=None, error=str(e))
        return row

    runs = []
    with ThreadPoolExecutor(max_workers=a.jobs) as pool:
        # Bound both live solvers and queued futures, including for large ranges.
        for start in range(0, len(seeds), a.jobs):
            runs.extend(pool.map(worker, seeds[start:start + a.jobs]))
    owners = {}
    summary = dict(total=len(runs), sat=0, unsat=0, unknown=0, errors=0)
    counts = dict(SATISFIABLE='sat', UNSATISFIABLE='unsat', UNKNOWN='unknown', ERROR='errors')
    for row in runs:
        summary[counts[row['status']]] += 1
        key = row['pair_id']
        if key is not None:
            row['duplicate_of'] = owners.get(key)
            owners.setdefault(key, row['seed'])
    summary.update(unique_pairs=len(owners), duplicates=summary['sat'] - len(owners))
    manifest = dict(schema_version=1, spec=a.spec, spec_sha256=side['spec_sha256'],
                    cnf=str(cnf), side_map=str(cnf) + '.json', encoder=side['encoder'],
                    shaman=str(Path(a.shaman).resolve()), seeds=a.seeds, jobs=a.jobs, cpu=a.cpu,
                    solver_flags=a.extra, runs=runs, summary=summary)
    (d / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
    print(json.dumps(summary))
    return int(summary['errors'] != 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('spec'); b.add_argument('out'); b.add_argument('--encoder')
    r = sub.add_parser('replay')
    r.add_argument('spec'); r.add_argument('cnf'); r.add_argument('log')
    x = sub.add_parser('run')
    x.add_argument('spec'); x.add_argument('dir'); x.add_argument('--encoder')
    x.add_argument('--shaman', default=str(HERE.parent / 'build/shaman'))
    x.add_argument('--cpu', type=int, default=600); x.add_argument('--core', type=int)
    x.add_argument('--seed', type=int, default=0)
    batch = sub.add_parser('factory', allow_abbrev=False)
    batch.add_argument('spec')
    batch.add_argument('dir')
    batch.add_argument('--seeds', required=True, metavar='LO-HI')
    batch.add_argument('--jobs', type=int, required=True)
    batch.add_argument('--cpu', type=int, required=True)
    batch.add_argument('--encoder')
    batch.add_argument('--shaman', default=str(HERE.parent / 'build/shaman'))
    batch.add_argument('--allow-open', action='store_true',
                       help='allow open semi-free-start / partially free specs (default requires fixed CV and W0..W15)')
    batch.set_defaults(core=None)
    # extra shaman options follow '--', e.g.  run SPEC DIR --cpu 600 -- --threads=4 --cores=2,3,4,5
    f = sub.add_parser('from-autosha2')
    f.add_argument('file'); f.add_argument('--swap-signs', action='store_true')
    argv = sys.argv[1:]
    factory_flags = []
    if argv[:1] == ['factory'] and '--' in argv:
        split = argv.index('--')
        argv, factory_flags = argv[:split], argv[split + 1:]
    a, rest = ap.parse_known_args(argv)
    if rest and rest[0] == '--':
        rest = rest[1:]
    if a.cmd == 'run':
        a.extra = rest
    elif rest:
        ap.error(f'unrecognized arguments: {" ".join(rest)}')
    try:
        if a.cmd == 'build':
            side = build(load_spec(a.spec), a.out, a.encoder)
            print(json.dumps(dict(base=side['base'], extra=side['extra'], projection=side['projection']['size'])))
        elif a.cmd == 'replay':
            side = json.loads(Path(a.cnf + '.json').read_text())
            res = replay(load_spec(a.spec), side, read_model(a.log))
            print(json.dumps(res, indent=1))
            return 0 if res['verdict'] else 1
        elif a.cmd == 'run':
            return cmd_run(a)
        elif a.cmd == 'factory':
            a.extra = factory_flags
            return cmd_factory(a)
        elif a.cmd == 'from-autosha2':
            print(json.dumps(read_autosha2(a.file, a.swap_signs), indent=1))
    except SpecError as e:
        print(f'pairspec: {e}', file=sys.stderr)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
