#!/usr/bin/env python3
"""attach_fiber_r40_trunks.py -- Annotate any R=40/41/42 (v, x) Q-CNF with c fiber_meta,
c fiber_trunk, and c fiber_trigger directives for build/libfiber_r40_r3max.so.

Supports R=40..42 (sh=0,1,2) (v, x) Q-CNFs, and reads
both `c q_meta` and legacy `c q_r40_meta` headers (plus `c order <R>` fallback).

Does NOT modify `p cnf`, variables, clauses, or any `c q_*` lines (comments only).
Handles mixed variable/constant `c q_word` entries (`-1..-4`, `x=0`, `x=1`, `(0,x)`,
`(1,x)`, and full `(v,x)`), passing constant bitmasks cleanly via `const_k_<name>` and
`const_v_<name>` `c fiber_meta` entries so `fiber_r40_r3max.so` fires:
  - Trigger 0: DUAL_R_{17+sh}  (R=40: 17, R=41: 18, R=42: 19)
  - Trigger 1: F_{25+sh}       (R=40: 25, R=41: 26, R=42: 27)
  - Trigger 2: F_{16+sh}       (R=40: 16, R=41: 17, R=42: 18)
  - Trigger 3: b=31 cone/G1..3 (only when b == 31)

Self-test:
  python3 tools/attach_fiber_r40_trunks.py --self-test
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

M32 = 0xFFFFFFFF
HERE = Path(__file__).resolve().parent
DEV_DIR = HERE.parent
DEFAULT_SHAMAN = DEV_DIR / "build" / "shaman"
DEFAULT_PLUGIN = DEV_DIR / "build" / "libfiber_r40_r3max.so"


def _norm_hex32(val: str) -> str:
    s = val.strip().lower()
    if s.startswith("0x"):
        s = s[2:]
    iv = int(s, 16) & M32
    return f"{iv:08x}"


def _infer_b_from_delta(delta: int) -> int:
    delta &= M32
    if delta == 0:
        return -1
    if delta == 0x80000000:
        return 31
    if (delta & (delta - 1)) == 0:
        return delta.bit_length() - 1
    nd = (-delta) & M32
    if (nd & (nd - 1)) == 0:
        return nd.bit_length() - 1
    return -1


def parse_q_word_line(line: str) -> tuple[str, list[int], list[int], int, int, int, int] | None:
    """Parse `c q_word <name> f0..31 | g0..31 | d0..31`.

    Returns (name, v_vars[32], x_vars[32], v_ck, v_cv, x_ck, x_cv) where:
      - v_vars[j] / x_vars[j] is a positive CNF var ID or 0 (constant/absent)
      - v_ck / x_ck bit j is 1 iff bit j is a compile-time constant
      - v_cv / x_cv bit j is the constant value (0 or 1) where ck bit j is 1
    """
    toks = line.split()
    if len(toks) < 3 + 32 + 1 + 32 + 1 + 32 or toks[0] != "c" or toks[1] != "q_word":
        return None
    name = toks[2]
    if toks[35] != "|" or toks[68] != "|":
        return None
    fv = [int(t) for t in toks[3:35]]
    gv = [int(t) for t in toks[36:68]]
    dv = [int(t) for t in toks[69:101]]

    v_vars = [0] * 32
    x_vars = [0] * 32
    v_ck = v_cv = x_ck = x_cv = 0
    for j in range(32):
        f, g, d = fv[j], gv[j], dv[j]
        if f == -5:
            continue
        if f < 0:
            # pairtab.hpp: mode = -f - 1 -> 0:(0,0), 1:(0,1)=n, 2:(1,0)=u, 3:(1,1)
            mode = -f - 1
            vb = (mode >> 1) & 1
            rb = mode & 1
            xb = vb ^ rb
            v_ck |= 1 << j
            x_ck |= 1 << j
            if vb:
                v_cv |= 1 << j
            if xb:
                x_cv |= 1 << j
        elif f > 0 and g == f:
            # (v, v, 0): x = 0 constant
            v_vars[j] = f
            x_ck |= 1 << j
        elif f > 0 and g == -1 and d == 0:
            # (v, -1, 0): x = 1 constant
            v_vars[j] = f
            x_ck |= 1 << j
            x_cv |= 1 << j
        elif f > 0 and g == 0 and d > 0:
            # native (v, x)
            v_vars[j] = f
            x_vars[j] = d
        elif f == 0 and g == 0 and d > 0:
            # (const v=0, var x)
            v_ck |= 1 << j
            x_vars[j] = d
        elif f == 0 and g == -4 and d > 0:
            # (const v=1, var x)
            v_ck |= 1 << j
            v_cv |= 1 << j
            x_vars[j] = d
        elif f > 0 and g > 0 and d > 0:
            v_vars[j] = f
            x_vars[j] = d
        else:
            # Unsupported triple for (v, x) export; leave bits open (safe fail-open)
            continue
    return name, v_vars, x_vars, v_ck, v_cv, x_ck, x_cv


def parse_meta(lines: list[str]) -> dict[str, str]:
    """Parse `c q_r40_meta ...`, `c q_meta ...`, and `c order <R>` (later lines override)."""
    meta: dict[str, str] = {}
    order_r: str | None = None
    for ln in lines:
        if ln.startswith("c order "):
            toks = ln.split()
            if len(toks) >= 3 and re.fullmatch(r"\d+", toks[2]):
                order_r = toks[2]
        elif ln.startswith("c q_r40_meta ") or ln.startswith("c q_meta "):
            for tok in ln.split()[2:]:
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    meta[k] = v
    if "R" not in meta and "sh" not in meta and order_r is not None:
        meta["R"] = order_r
    return meta


def resolve_r_sh_b_deltas(q_meta: dict[str, str]) -> tuple[int, int, int, str, str, str]:
    if "sh" in q_meta:
        sh = int(q_meta["sh"])
        R = int(q_meta.get("R", str(40 + sh)))
    elif "R" in q_meta:
        R = int(q_meta["R"])
        sh = R - 40
    else:
        R, sh = 40, 0
    if not (40 <= R <= 42) or sh != R - 40:
        raise ValueError(f"Unsupported fiber_r40_r3max round params: R={R}, sh={sh} (need R in 40..42, sh=R-40)")

    dk_hex = _norm_hex32(q_meta["dk"]) if "dk" in q_meta else None
    ndk_hex = _norm_hex32(q_meta["ndk"]) if "ndk" in q_meta else None
    if dk_hex is None and ndk_hex is None:
        dk_hex, ndk_hex = "10000000", "f0000000"
    elif dk_hex is None and ndk_hex is not None:
        dk_hex = f"{(-int(ndk_hex, 16)) & M32:08x}"
    elif ndk_hex is None and dk_hex is not None:
        ndk_hex = f"{(-int(dk_hex, 16)) & M32:08x}"
    assert dk_hex is not None and ndk_hex is not None
    if ((int(dk_hex, 16) + int(ndk_hex, 16)) & M32) != 0:
        raise ValueError(f"Inconsistent dk/ndk in Q-CNF meta: dk=0x{dk_hex}, ndk=0x{ndk_hex}")

    b = int(q_meta.get("b", "-1"))
    if b < 0:
        ib = _infer_b_from_delta(int(dk_hex, 16))
        if ib < 0:
            ib = _infer_b_from_delta(int(ndk_hex, 16))
        b = ib
    if not (-1 <= b <= 31):
        raise ValueError(f"Invalid kick bit b={b}")

    r1_s17 = q_meta.get("r1_s17", "0")
    return R, sh, b, dk_hex, ndk_hex, r1_s17


def describe_triggers(sh: int, b: int, trigs: list[tuple[int, list[str]]]) -> str:
    labels = {
        0: f"DUAL_R_{17+sh}",
        1: f"F_{25+sh}",
        2: f"F_{16+sh}",
        3: f"b{b}_cone_G123",
    }
    return ",".join(f"{tid}:{labels.get(tid, 'custom')}" for tid, _ in trigs)


def annotate_cnf(in_cnf: Path, out_cnf: Path, max_cut_lits: int = 256,
                 include_t1_words: bool = False) -> tuple[int, int, int, str]:
    raw_lines = in_cnf.read_text(encoding="utf-8").splitlines()
    p_idx = next((i for i, ln in enumerate(raw_lines) if ln.startswith("p cnf ")), None)
    if p_idx is None:
        raise ValueError(f"No 'p cnf' header found in {in_cnf}")

    # Strip any prior c fiber_* lines so repeated calls are idempotent.
    kept_lines = [ln for ln in raw_lines if not ln.startswith("c fiber_")]
    p_idx = next(i for i, ln in enumerate(kept_lines) if ln.startswith("p cnf "))

    q_meta = parse_meta(kept_lines[:p_idx])
    R, sh, b, dk, ndk, r1_s17 = resolve_r_sh_b_deltas(q_meta)

    q_words: dict[str, tuple[list[int], list[int], int, int, int, int]] = {}
    for ln in kept_lines[:p_idx]:
        if ln.startswith("c q_word "):
            parsed = parse_q_word_line(ln)
            if parsed is not None:
                nm, vv, xv, vck, vcv, xck, xcv = parsed
                q_words[nm] = (vv, xv, vck, vcv, xck, xcv)
    if not q_words:
        raise ValueError(f"No 'c q_word' lines found in {in_cnf} (emit with --emit-q 1)")

    fiber_lines: list[str] = [
        "c fiber_meta schema fiber_r40_r3max_v1",
        f"c fiber_meta R {R}",
        f"c fiber_meta sh {sh}",
        f"c fiber_meta b {b}",
        f"c fiber_meta dk {dk}",
        f"c fiber_meta ndk {ndk}",
        f"c fiber_meta r1_s17 {r1_s17}",
        "c fiber_meta require_da16_zero 1",
        f"c fiber_meta max_cut_lits {max_cut_lits}",
    ]

    emitted_trunks: set[str] = set()
    trunk_count = 0

    def emit_vx(qname: str, role: str) -> None:
        nonlocal trunk_count
        if qname not in q_words:
            return
        vv, xv, vck, vcv, xck, xcv = q_words[qname]
        for prefix, arr, ck, cv in (("v", vv, vck, vcv), ("x", xv, xck, xcv)):
            tname = f"{prefix}{qname}"
            if ck:
                fiber_lines.append(f"c fiber_meta const_k_{tname} {ck:08x}")
                fiber_lines.append(f"c fiber_meta const_v_{tname} {cv:08x}")
            if any(v > 0 for v in arr):
                assert trunk_count < 64, "Exceeded SHAMAN_FIBER_MAX_TRUNK_WORDS (64)"
                fiber_lines.append(
                    f"c fiber_trunk {tname} " + " ".join(str(v) for v in arr) + f" role={role}"
                )
                emitted_trunks.add(tname)
                trunk_count += 1

    # Core DUAL_R_{17+sh} + cone boundary words (role=cut).
    for t in range(13 + sh, 16 + sh + 1):
        emit_vx(f"A{t}", "cut")
        emit_vx(f"E{t}", "cut")
    if b == 31:
        for t in (11 + sh, 12 + sh):
            emit_vx(f"A{t}", "cut")
            emit_vx(f"E{t}", "cut")
        emit_vx(f"Maj_{14 + sh}", "cut")

    # Schedule words for exact F_{16+sh} (W[11+sh], W[15+sh]) and F_{25+sh} (W[11+sh], W[12+sh]).
    for t in (11 + sh, 12 + sh, 15 + sh):
        emit_vx(f"W{t}", "cut")

    if include_t1_words:
        for t in (8 + sh, 9 + sh, 10 + sh, 13 + sh, 14 + sh, 16 + sh):
            qnm = f"W{t}"
            if qnm in q_words and f"v{qnm}" not in emitted_trunks:
                emit_vx(qnm, "free")

    # Build clean, non-empty triggers using only emitted trunk word names.
    triggers: list[tuple[int, list[str]]] = []

    def add_trig(tid: int, names: list[str]) -> None:
        present = [n for n in names if n in emitted_trunks]
        if present:
            triggers.append((tid, present))

    # Trigger 0: DUAL_R_{17+sh} boundary (A/E[13+sh..15+sh] + optional A/E[16+sh])
    add_trig(
        0,
        [
            f"vA{13+sh}", f"xA{13+sh}", f"vA{14+sh}", f"xA{14+sh}",
            f"vA{15+sh}", f"xA{15+sh}", f"vA{16+sh}",
            f"vE{13+sh}", f"xE{13+sh}", f"vE{14+sh}", f"xE{14+sh}",
            f"vE{15+sh}", f"xE{15+sh}", f"vE{16+sh}",
        ],
    )
    # Trigger 1: F_{25+sh} exact s1 check (W[11+sh], W[12+sh])
    add_trig(1, [f"vW{11+sh}", f"xW{11+sh}", f"vW{12+sh}", f"xW{12+sh}"])
    # Trigger 2: F_{16+sh} exact s0+s1 check (W[11+sh], W[15+sh])
    add_trig(2, [f"vW{11+sh}", f"xW{11+sh}", f"vW{15+sh}", f"xW{15+sh}"])
    # Trigger 3: b=31 thinning-cone + Gates 1-3 (only when b==31 and words exist)
    if b == 31:
        add_trig(
            3,
            [
                f"vA{11+sh}", f"xA{11+sh}", f"xA{12+sh}", f"vA{12+sh}",
                f"vA{13+sh}", f"xA{13+sh}", f"xA{14+sh}", f"xA{15+sh}",
                f"xE{11+sh}", f"xE{12+sh}", f"xE{13+sh}", f"vE{14+sh}",
                f"xE{14+sh}", f"xE{15+sh}", f"xW{15+sh}", f"xMaj_{14+sh}",
            ],
        )

    for tid, wnames in triggers:
        fiber_lines.append(f"c fiber_trigger {tid} " + " ".join(wnames))

    out_lines = kept_lines[:p_idx] + fiber_lines + kept_lines[p_idx:]
    out_cnf.parent.mkdir(parents=True, exist_ok=True)
    out_cnf.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return trunk_count, len(triggers), len(fiber_lines), describe_triggers(sh, b, triggers)


def _validate_annotated_cnf(out_cnf: Path, in_cnf: Path, exp_R: int, exp_sh: int,
                            exp_b: int, exp_trigs: set[int]) -> tuple[dict[str, str], dict[str, str], dict[int, list[str]]]:
    in_lines = in_cnf.read_text(encoding="utf-8").splitlines()
    out_lines = out_cnf.read_text(encoding="utf-8").splitlines()
    non_fiber_in = [ln for ln in in_lines if not ln.startswith("c fiber_")]
    non_fiber_out = [ln for ln in out_lines if not ln.startswith("c fiber_")]
    assert non_fiber_out == non_fiber_in, "Non-fiber CNF lines mutated!"

    meta: dict[str, str] = {}
    trunks: dict[str, str] = {}
    trigs: dict[int, list[str]] = {}
    for ln in out_lines:
        if ln.startswith("c fiber_meta "):
            toks = ln.split(maxsplit=3)
            assert len(toks) == 4, f"Bad fiber_meta: {ln}"
            meta[toks[2]] = toks[3]
        elif ln.startswith("c fiber_trunk "):
            toks = ln.split()
            assert len(toks) == 36 and toks[35] in ("role=cut", "role=free"), f"Bad fiber_trunk: {ln}"
            assert all(re.fullmatch(r"\d+", t) for t in toks[3:35]), f"Non-uint var in fiber_trunk: {ln}"
            assert any(int(t) > 0 for t in toks[3:35]), f"All-zero fiber_trunk: {toks[2]}"
            assert toks[2] not in trunks, f"Duplicate fiber_trunk: {toks[2]}"
            trunks[toks[2]] = toks[35]
        elif ln.startswith("c fiber_trigger "):
            toks = ln.split()
            tid = int(toks[2])
            assert tid not in trigs and len(toks) >= 4, f"Bad fiber_trigger: {ln}"
            trigs[tid] = toks[3:]
    assert 0 < len(trunks) <= 64, f"Trunk count {len(trunks)} out of range"
    assert int(meta["R"]) == exp_R and int(meta["sh"]) == exp_sh and int(meta["b"]) == exp_b, meta
    for tid, wnames in trigs.items():
        for wn in wnames:
            assert wn in trunks, f"Trigger {tid} references missing trunk {wn}"
    assert set(trigs.keys()) == exp_trigs, f"Trigger mismatch: got {sorted(trigs)}, expected {sorted(exp_trigs)}"
    return meta, trunks, trigs


def _parse_model_stdout(stdout: str, max_var: int = 1506) -> dict[int, int]:
    mdl: dict[int, int] = {}
    for ln in stdout.splitlines():
        if ln.startswith(("v ", "v\t")):
            for tok in ln.split()[1:]:
                lit = int(tok)
                if lit != 0 and abs(lit) <= max_var:
                    mdl[abs(lit)] = 1 if lit > 0 else 0
    return mdl


def run_self_test() -> int:
    def synth_word(nm: str, base: int, const_x: bool = False) -> str:
        fv = [base + j for j in range(32)]
        if const_x:
            gv = list(fv)
            dv = [0] * 32
        else:
            gv = [0] * 32
            dv = [base + 32 + j for j in range(32)]
        return f"c q_word {nm} " + " ".join(map(str, fv)) + " | " + " ".join(map(str, gv)) + " | " + " ".join(map(str, dv))

    def build_synth_cnf(path: Path, R: int, sh: int, p: int, b: int, hdr_key: str) -> None:
        dk = "80000000" if b == 31 else "10000000"
        ndk = "80000000" if b == 31 else "f0000000"
        lines = [
            f"c synthetic R={R} sh={sh} b={b} Q-CNF",
            "c quotient_model 1",
            f"c order {R}",
            f"{hdr_key} R={R} sh={sh} p={p} b={b} dk={dk} ndk={ndk} r1_s17=0 k_front=10",
        ]
        nv = 1
        lo = 11 + sh if b == 31 else 13 + sh
        for t in range(lo, 17 + sh):
            lines.append(synth_word(f"A{t}", nv, const_x=(t == 16 + sh))); nv += 64
            lines.append(synth_word(f"E{t}", nv, const_x=(t == 16 + sh))); nv += 64
        if b == 31:
            lines.append(synth_word(f"Maj_{14 + sh}", nv, const_x=False)); nv += 64
        for t in (11 + sh, 12 + sh, 15 + sh):
            lines.append(synth_word(f"W{t}", nv, const_x=True)); nv += 32
        lines.append(f"p cnf {nv - 1} 1")
        lines.append("1 -1 0")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="attach_fiber_r4042_") as td_s:
        td = Path(td_s)

        # 1. Unconditional synthetic R=40/41/42 self-tests (zero external path deps!)
        synth_cases = [
            (40, 0, 4, 28, "c q_r40_meta", {0, 1, 2}),
            (40, 0, 4, 31, "c q_meta", {0, 1, 2, 3}),
            (41, 1, 5, 31, "c q_meta", {0, 1, 2, 3}),
            (42, 2, 6, 31, "c q_meta", {0, 1, 2, 3}),
            (42, 2, 6, 31, "c q_r40_meta", {0, 1, 2, 3}),
        ]
        for R, sh, p, b, hdr_key, exp_trigs in synth_cases:
            cnf_p = td / f"r{R}_b{b}_{hdr_key.replace(' ', '_')}.cnf"
            out_p = td / f"r{R}_b{b}_{hdr_key.replace(' ', '_')}_fiber.cnf"
            build_synth_cnf(cnf_p, R, sh, p, b, hdr_key)
            nt, ntr, _, desc = annotate_cnf(cnf_p, out_p, max_cut_lits=256)
            meta, trunks, _ = _validate_annotated_cnf(out_p, cnf_p, R, sh, b, exp_trigs)
            assert meta[f"const_k_xW{11 + sh}"] == "ffffffff"
            assert meta[f"const_k_xW{15 + sh}"] == "ffffffff"
            assert meta[f"const_k_xA{16 + sh}"] == "ffffffff"
            assert meta[f"const_k_xE{16 + sh}"] == "ffffffff"
            if b == 31:
                assert f"xMaj_{14 + sh}" in trunks
            # Idempotency check
            out_p2 = td / f"r{R}_b{b}_{hdr_key.replace(' ', '_')}_fiber2.cnf"
            annotate_cnf(out_p, out_p2, max_cut_lits=256)
            assert out_p2.read_text(encoding="utf-8") == out_p.read_text(encoding="utf-8"), "Non-idempotent!"
            print(f"[PASS] synth R={R} sh={sh} b={b} ({hdr_key}): trunks={nt} triggers={ntr} [{desc}] idempotent=1")

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--in", dest="in_cnf", type=Path)
    ap.add_argument("--out", dest="out_cnf", type=Path)
    ap.add_argument("--max-cut-lits", type=int, default=256)
    ap.add_argument("--include-t1-words", action="store_true",
                    help="Also attach W[8+sh..10+sh,13+sh,14+sh,16+sh] as role=free for Tier-2 schedule scan")
    ap.add_argument("--self-test", action="store_true",
                    help="Run built-in self-contained synthetic R=40/41/42 self-tests")
    ap.add_argument("--no-solver", action="store_true", help="Accepted for backward compatibility")
    args = ap.parse_args()

    if args.self_test:
        return run_self_test()

    if args.in_cnf is None or args.out_cnf is None:
        ap.error("--in and --out are required unless --self-test is given")
    if not args.in_cnf.is_file():
        raise FileNotFoundError(args.in_cnf)
    nt, ntr, nln, desc = annotate_cnf(args.in_cnf, args.out_cnf, args.max_cut_lits, args.include_t1_words)
    # Quick sanity check: verify no negative var IDs slipped into c fiber_trunk.
    for ln in args.out_cnf.read_text(encoding="utf-8").splitlines():
        if ln.startswith("c fiber_trunk "):
            toks = ln.split()
            assert len(toks) == 36 and toks[35] in ("role=cut", "role=free")
            assert all(re.fullmatch(r"\d+", t) for t in toks[3:35])
    print(f"Wrote {args.out_cnf} (trunks={nt}, triggers={ntr}, fiber_lines={nln}, checks={desc})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
