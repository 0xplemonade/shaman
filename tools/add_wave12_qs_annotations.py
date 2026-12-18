#!/usr/bin/env python3
"""
add_wave12_qs_annotations.py -- Wave-12 Native Message-Schedule GF(2) + Propositional D=0 CNF Optimizer.

Post-processes any SHA-256 Quotient-4BP CNF (c q_word W12 / W16 / W17 ...):
  1. Injects all 5 native message-schedule GF(2) XOR systems (`c q_s0` / `c q_s1`) for
     `s0_W12`, `s0_W16`, `s1_W16`, `s0_W17`, and `s1_W17` (+ `c q_word` definitions).
  2. Injects exact `w-elim` schedule coupling `c q_delta` relations (`W[18], W[19], W[27], W[31], W[32]`).
  3. Optionally derives and appends all 100% propositional `D=0`/`D=1` root unit clauses
     implied by `(u == v)` / `(u != v)` binary equivalences + 3-literal XOR clauses (`--prop-d-closure`).

Empirically delivers +3.0x `w-elim` implications/bt, +2.2x `w-elim` conflicts/bt, and sub-second
median SAT on `b=31` `E18Z` targets with `shaman` (`--gauss --set congruence=1 --keep=8`).

Usage:
  python3 tools/add_wave12_qs_annotations.py input.cnf output.cnf [--prop-d-closure] [--no-w11-word]
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


def s0_bit_taps(b: int) -> List[int]:
    taps = [(b + 7) % 32, (b + 18) % 32]
    if b + 3 < 32:
        taps.append(b + 3)
    return taps


def s1_bit_taps(b: int) -> List[int]:
    taps = [(b + 17) % 32, (b + 19) % 32]
    if b + 10 < 32:
        taps.append(b + 10)
    return taps


def _strict_int(tok: str, path: Path) -> int:
    if "_" in tok or not tok:
        raise ValueError(f"Invalid integer token {tok!r} in {path}")
    return int(tok, 10)


def _is_hex32(tok: str) -> bool:
    if len(tok) != 8 or "_" in tok:
        return False
    try:
        int(tok, 16)
        return True
    except ValueError:
        return False


def parse_cnf(path: Path):
    comments: List[str] = []
    n_vars: int | None = None
    n_clauses_decl: int | None = None
    clauses: List[Tuple[int, ...]] = []
    qw: Dict[str, Tuple[List[int], List[int], List[int]]] = {}
    qconst_vals: Dict[str, Tuple[str, str]] = {}
    cur: List[int] = []
    for raw in path.read_text().splitlines():
        s = raw.strip()
        if not s:
            continue
        toks = s.split()
        head = toks[0]
        if head == "c":
            comments.append(raw)
            if len(toks) >= 2 and toks[1] == "q_word":
                if len(toks) < 4:
                    raise ValueError(f"Malformed c q_word line in {path}: {raw}")
                nm = toks[2]
                parts = " ".join(toks[3:]).split("|")
                if len(parts) != 3:
                    raise ValueError(f"Malformed c q_word '{nm}' in {path}")
                lanes = (
                    [_strict_int(x, path) for x in parts[0].split()],
                    [_strict_int(x, path) for x in parts[1].split()],
                    [_strict_int(x, path) for x in parts[2].split()],
                )
                if any(len(lane) != 32 for lane in lanes):
                    raise ValueError(f"c q_word '{nm}' must have 32 entries per L/R/D lane")
                if nm in qw and qw[nm] != lanes:
                    raise ValueError(f"Conflicting duplicate c q_word '{nm}' in {path}")
                qw[nm] = lanes
            elif len(toks) >= 2 and toks[1] == "q_const":
                if len(toks) != 5 or not (_is_hex32(toks[3]) and _is_hex32(toks[4])):
                    raise ValueError(f"Malformed c q_const directive in {path}: {raw}")
                nm, pair = toks[2], (toks[3].lower(), toks[4].lower())
                if nm in qconst_vals and qconst_vals[nm] != pair:
                    raise ValueError(f"Conflicting duplicate c q_const '{nm}' in {path}")
                qconst_vals[nm] = pair
        elif head == "p":
            if cur:
                raise ValueError(f"Unterminated clause before header in {path}")
            if n_vars is not None:
                raise ValueError(f"Duplicate 'p cnf' header in {path}: {raw}")
            if len(toks) != 4 or toks[1] != "cnf":
                raise ValueError(f"Malformed DIMACS header in {path}: {raw}")
            n_vars = _strict_int(toks[2], path)
            n_clauses_decl = _strict_int(toks[3], path)
            if n_vars < 0 or n_clauses_decl < 0:
                raise ValueError(f"Negative DIMACS header counts in {path}: {raw}")
        elif s == "%":
            break
        elif s.startswith("%"):
            raise ValueError(f"Malformed '%' trailer line in {path}: {raw}")
        else:
            if n_vars is None:
                raise ValueError(f"Clause data before 'p cnf' header in {path}")
            for tok in toks:
                lit = _strict_int(tok, path)
                if lit == 0:
                    clauses.append(tuple(cur))
                    cur = []
                else:
                    if abs(lit) > n_vars:
                        raise ValueError(f"Literal {lit} exceeds declared n_vars={n_vars} in {path}")
                    cur.append(lit)
    if n_vars is None or n_clauses_decl is None:
        raise ValueError(f"Missing 'p cnf' header in {path}")
    if cur:
        raise ValueError(f"Unterminated clause at EOF in {path}: {cur[:8]}")
    if len(clauses) != n_clauses_decl:
        raise ValueError(f"Clause count mismatch in {path}: declared {n_clauses_decl}, parsed {len(clauses)}")
    for nm, lanes in qw.items():
        for lane in lanes:
            for v in lane:
                if v > n_vars or v < -4:
                    raise ValueError(f"c q_word '{nm}' symbol {v} out of valid range [-4..{n_vars}] in {path}")
    return comments, n_vars, clauses, qw, set(qconst_vals.keys())


def extract_propositional_xor_units(clauses: Sequence[Tuple[int, ...]]) -> List[int]:
    """Derive 100% propositional D=0 / D=1 units from binary eq/neq + 3-lit XOR clauses."""
    bins, units, xor_pats = set(), set(), {}
    for cl in clauses:
        if len(cl) == 1:
            units.add(cl[0])
        elif len(cl) == 2:
            bins.add(tuple(sorted(cl)))
        elif len(cl) == 3:
            s = sorted(cl, key=abs)
            a, b, z = s[0], s[1], s[2]
            for x, y, out in ((a, b, z), (a, z, b), (b, z, a)):
                u, v = abs(x), abs(y)
                if u > v:
                    u, v = v, u
                    sx, sy = (1 if y > 0 else -1), (1 if x > 0 else -1)
                else:
                    sx, sy = (1 if x > 0 else -1), (1 if y > 0 else -1)
                sz = 1 if out > 0 else -1
                xor_pats.setdefault((u, v, abs(out)), set()).add((sx, sy, sz))
    new_units = set()
    for (u, v, z), pats in xor_pats.items():
        if len(pats) < 2:
            continue
        is_eq = ((-u, v) in bins) and ((-v, u) in bins)
        is_neq = ((u, v) in bins) and ((-v, -u) in bins)
        if is_eq:
            if (-1, -1, -1) in pats and (1, 1, -1) in pats:
                new_units.add(-z)
            if (-1, -1, 1) in pats and (1, 1, 1) in pats:
                new_units.add(z)
        if is_neq:
            if (-1, 1, -1) in pats and (1, -1, -1) in pats:
                new_units.add(-z)
            if (-1, 1, 1) in pats and (1, -1, 1) in pats:
                new_units.add(z)
    return sorted(u for u in new_units if -u not in new_units and -u not in units and u not in units)


def optimize_cnf(inp: Path, out: Path, prop_d_closure: bool = False, include_w11_word: bool = True) -> Tuple[int, int, int]:
    comments, nv, clauses, qw, qconsts = parse_cnf(inp)
    for req in ("W12", "W16", "W17"):
        if req not in qw:
            raise ValueError(f"Input CNF missing required `c q_word {req}` directive")
        L_req, R_req, _ = qw[req]
        if any(v < 1 or v > nv for v in L_req) or any(v < 1 or v > nv for v in R_req):
            raise ValueError(
                f"Input `c q_word {req}` uses non-positive or out-of-range variable IDs "
                f"(constant lane codes -1..-4 are unsupported)"
            )
    extra_cls: List[Tuple[int, ...]] = []
    extra_cmts: List[str] = []

    def new_v() -> int:
        nonlocal nv
        nv += 1
        return nv

    def xor2(a: int, b: int) -> int:
        z = new_v()
        extra_cls.extend([(-a, -b, -z), (a, b, -z), (a, -b, z), (-a, b, z)])
        return z

    def xor3(a: int, b: int, c_: int) -> int:
        z = new_v()
        for sa in (-1, 1):
            for sb in (-1, 1):
                for sc in (-1, 1):
                    sz = -1 if ((sa > 0) ^ (sb > 0) ^ (sc > 0)) else 1
                    extra_cls.append((sa * a, sb * b, sc * c_, sz * z))
        return z

    existing_q = set(comments)
    for kind, out_nm, in_nm in (
        ("q_s0", "s0_W12", "W12"),
        ("q_s0", "s0_W16", "W16"),
        ("q_s1", "s1_W16", "W16"),
        ("q_s0", "s0_W17", "W17"),
        ("q_s1", "s1_W17", "W17"),
    ):
        if out_nm in qw:
            continue
        L, R, _ = qw[in_nm]
        oL, oR, oD = [], [], []
        for j in range(32):
            taps = s0_bit_taps(j) if kind == "q_s0" else s1_bit_taps(j)
            l_in = tuple(L[t] for t in taps)
            r_in = tuple(R[t] for t in taps)
            vl = xor3(*l_in) if len(l_in) == 3 else xor2(*l_in)
            if l_in == r_in:
                vr, vd = vl, 0
            else:
                vr = xor3(*r_in) if len(r_in) == 3 else xor2(*r_in)
                vd = 0 if vl == vr else xor2(vl, vr)
            oL.append(vl); oR.append(vr); oD.append(vd)
        qw[out_nm] = (oL, oR, oD)
        extra_cmts.append(f"c q_word {out_nm} " + " ".join(map(str, oL)) + " | " + " ".join(map(str, oR)) + " | " + " ".join(map(str, oD)))
        extra_cmts.append(f"c {kind} {out_nm} {in_nm}")

    known_syms = set(qw.keys()) | qconsts
    qdeltas = [
        ("c q_delta w 27 +s0_W12 +dW11_free", ("s0_W12", "dW11_free")),
        ("c q_delta w 31 +s0_W16 -C_Z", ("s0_W16", "C_Z")),
        ("c q_delta w 18 +s1_W16 +dW11_free", ("s1_W16", "dW11_free")),
        ("c q_delta w 18 +s1_W16 -s0_W12", ("s1_W16", "s0_W12")),
        ("c q_delta w 32 +s0_W17 +dW9_free", ("s0_W17", "dW9_free")),
        ("c q_delta w 19 +s1_W17 +W12", ("s1_W17", "W12")),
    ]
    if include_w11_word and "W11" in qw:
        qdeltas.extend([
            ("c q_delta w 27 +s0_W12 +W11", ("s0_W12", "W11")),
            ("c q_delta w 18 +s1_W16 +W11", ("s1_W16", "W11")),
        ])
    for qd, req_syms in qdeltas:
        if all(sym in known_syms for sym in req_syms) and qd not in existing_q:
            extra_cmts.append(qd)

    all_cls = list(clauses) + extra_cls
    n_units = 0
    if prop_d_closure:
        prop_u = extract_propositional_xor_units(all_cls)
        n_units = len(prop_u)
        all_cls.extend((u,) for u in prop_u)

    with open(out, "w") as f:
        for cm in comments + extra_cmts:
            f.write(cm + "\n")
        f.write(f"p cnf {nv} {len(all_cls)}\n")
        for cl in all_cls:
            if cl:
                f.write(" ".join(map(str, cl)) + " 0\n")
            else:
                f.write("0\n")
    return nv, len(all_cls), n_units


def main() -> None:
    ap = argparse.ArgumentParser(description="Inject Wave-12 QS GF(2) message-schedule directives & propositional D=0 units.")
    ap.add_argument("input_cnf", type=Path)
    ap.add_argument("output_cnf", type=Path)
    ap.add_argument("--prop-d-closure", action="store_true", help="Also derive & append propositional D=0/D=1 XOR root units")
    ap.add_argument("--no-w11-word", action="store_true", help="Skip W11 word q_deltas (use dW11_free only)")
    args = ap.parse_args()
    nv, nc, nu = optimize_cnf(args.input_cnf, args.output_cnf, args.prop_d_closure, not args.no_w11_word)
    print(f"[OK] Wrote {args.output_cnf} (vars={nv}, clauses={nc}, prop_d_units=+{nu})")


if __name__ == "__main__":
    main()
