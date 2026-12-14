#!/usr/bin/env python3
"""Give a characteristic model the same starting point a published pair encoding has.

The semi-free-start encodings of Alamgir, Nejati and Bright (sha256-data/sfs/encodings/NN-sfs.cnf, Nejati's
encoder) fix part of the characteristic with unit clauses. This reads those units for the difference variables
(DA_k_g, DE_k_g, DW_k_g) and, where both lane values are fixed, the sign; then writes MODEL plus the matching
assertions on the Li-Liu-Wang model's variables (xd/xv for A, yd/yv for E, wd/wv for W), so that `trail` searches
with exactly the information shaman gets from that encoding.

Mapping as in tools/pairspec.py (build): encoding row k is A_i, E_i with k = i + 4 and W_i with k = i; bit j is
variable base + j; the first lane f is the model's sign lane (v = 1 where f = 1, g = 0).

  encoding_fixes.py ENCODING.cnf MODEL.cvc OUT.cvc
"""
import re
import sys


def main():
    enc, model, out = sys.argv[1:4]
    names, units = {}, {}
    with open(enc) as f:
        for line in f:
            if line.startswith('c '):
                p = line.split()
                if len(p) == 3 and p[2].lstrip('-').isdigit():
                    names[p[1]] = int(p[2])
            elif line[:1] in '-0123456789':
                lits = line.split()
                if len(lits) == 2 and lits[1] == '0':
                    v = int(lits[0])
                    units[abs(v)] = v > 0
    text = open(model).read()
    declared = set(re.findall(r'^([A-Za-z_][A-Za-z0-9_]*)\s*:\s*BITVECTOR\(1\)', text, re.M))
    lines, counts = [], {}
    for reg, pre in (('A', 'x'), ('E', 'y'), ('W', 'w')):
        for key in names:
            m = re.fullmatch(r'D%s_(\d+)_g' % reg, key)
            if not m:
                continue
            k = int(m.group(1))
            i = k if reg == 'W' else k - 4
            d, f, g = names[key], names.get('%s_%d_f' % (reg, k)), names.get('%s_%d_g' % (reg, k))
            for j in range(32):
                if d + j not in units:
                    continue
                dn, vn = '%sd_%d_%d' % (pre, i, j), '%sv_%d_%d' % (pre, i, j)
                if dn not in declared:
                    continue
                diff = units[d + j]
                lines.append('ASSERT %s = 0bin%d;\n' % (dn, diff))
                counts[reg] = counts.get(reg, 0) + 1
                if not diff:
                    if vn in declared:
                        lines.append('ASSERT %s = 0bin0;\n' % vn)
                elif f is not None and g is not None and f + j in units and g + j in units and vn in declared:
                    lines.append('ASSERT %s = 0bin%d;\n' % (vn, 1 if units[f + j] and not units[g + j] else 0))
    cut = text.rfind('QUERY')
    with open(out, 'w') as fo:
        fo.write(text[:cut])
        fo.write(''.join(lines))
        fo.write('QUERY FALSE;\nCOUNTEREXAMPLE;\n')
    print('wrote %s: fixed difference bits from %s: %s' % (out, enc.split('/')[-1], counts))


if __name__ == '__main__':
    main()
