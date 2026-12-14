#!/usr/bin/env python3
"""fix_characteristic.py <cnf> <solver-log-with-v-lines> <out-prefix>

Writes two derived CNFs that fix part of a known solution as unit clauses:
  <prefix>_charAEW.cnf : the XOR differences of the state and message words
                         (DA_*, DE_*, DW_*), i.e. the characteristic
  <prefix>_charALL.cnf : every XOR-difference variable of the encoding
The remaining search is the value (conforming pair) part only."""
import re, sys
cnf, logf, prefix = sys.argv[1:4]
vals = {}
for line in open(logf, errors='ignore'):
    if line.startswith('v '):
        for t in line.split()[1:]:
            x = int(t)
            if x: vals[abs(x)] = x > 0
names = {}
header = None
body = []
comments = []
for line in open(cnf):
    if line.startswith('p '):
        header = line.split(); continue
    if line.startswith('c '):
        comments.append(line.rstrip('\n'))
        p = line.split()
        if len(p) == 3: names[p[1]] = int(p[2])
        continue
    if line.strip(): body.append(line.rstrip('\n'))
nv = int(header[2])
def units(sel):
    out = []
    for n, b in names.items():
        if sel(n):
            for j in range(32):
                v = b + j
                if v not in vals: raise SystemExit(f'model lacks variable {v} ({n})')
                out.append(f'{v if vals[v] else -v} 0')
    return out
for tag, sel in (('charAEW', lambda n: re.match(r'D[AEW]_\d+_g$', n) is not None),
                 ('charALL', lambda n: n.startswith('D') and n.endswith('_g'))):
    u = units(sel)
    with open(f'{prefix}_{tag}.cnf', 'w') as f:
        f.write(f'p cnf {nv} {len(body) + len(u)}\n')
        f.write('\n'.join(body)); f.write('\n')
        f.write('\n'.join(u)); f.write('\n')
        f.write('\n'.join(comments)); f.write('\n')
    print(f'{prefix}_{tag}.cnf: {len(u)} unit clauses')
