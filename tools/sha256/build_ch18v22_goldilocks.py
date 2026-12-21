#!/usr/bin/env python3
"""
build_ch18v22_goldilocks.py -- Wave-83 CH18V22 Goldilocks Stage-A CNF Builder.

Derives cleanly from repo-local `tools/sha256/build_ch18v21.py` and
`tools/compact_q4bp_cnf.py` (zero external dependencies) adding two surgical
0-FN-motivated options:
  1. `--hw-a10-open` (`hw_a10_open=True`): removes the legacy `hw_a10_set=(1,2,3,4)`
     filter that silently excluded valid `R14=OK` trunks (such as `x2k_w047`'s
     exact 13-word trunk).
  2. `--hw-e11-max K` / `--hw-e11-min L` (`hw_e11_max`, `hw_e11_min`): explicit
     Goldilocks cardinality bounds on `hw(xE11)` targeting the verified 585/585
     (100% <= 18) winning band so |E9(r12)| stays in the high-fertility range.
     Uses an exact complement sequential counter `hw(~xE11) >= 32 - K`
     (only +389 vars / +1,511 clauses for K=18 in `r14_elim` mode).

Quick copy-paste usage:
  python3 tools/sha256/build_ch18v22_goldilocks.py --selftest
  python3 tools/sha256/build_ch18v22_goldilocks.py --selftest --shaman build/shaman
  python3 tools/sha256/build_ch18v22_goldilocks.py --arm d2202_v22_gold18 --out-dir ./ch18v22_out
  python3 tools/sha256/build_ch18v22_goldilocks.py --arm e202_v22_gold18 --out-dir ./ch18v22_out

Explicit Attribution:
  - Lamb (@lamb356): Waves 64-81 E202, CH18V15-V20, R14 Carry-DP, ctz freeze.
  - CyberAxe (@Jbenisek): start_step=13 closer and xA14[31]==1 zero-carry MSB law.
  - Dariia Porechna (@dariolina, valid Yukon ef0e26f8-c821-488c-9326-8eaf0b223028):
    foundational SHA-256 Double-Claw / < 2^80 collision track.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

_HERE = Path(__file__).resolve().parent
_TOOLS_DIR = _HERE.parent
for _p in (str(_TOOLS_DIR), str(_HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_ch18v21 as B21  # noqa: E402
import compact_q4bp_cnf as COMP  # noqa: E402

M = 0xFFFFFFFF


def _add_hw_ge_to_cnf(c: COMP.CompactQuotient4BPCnf, bits: Sequence[int], min_hw: int) -> None:
    B21.add_hw_ge(c, bits, min_hw)


def _append_hw_ge_clauses(
    nvars: int,
    clauses: List[Tuple[int, ...]],
    bits: Sequence[int],
    min_hw: int,
) -> Tuple[int, List[Tuple[int, ...]], int]:
    """Append exact sequential-counter hw(bits) >= min_hw directly to parsed CNF."""
    if min_hw <= 0:
        return nvars, clauses, 0
    n = len(bits)
    k = min(min_hw, n)
    cur_v = nvars
    added: List[Tuple[int, ...]] = []

    def new_var() -> int:
        nonlocal cur_v
        cur_v += 1
        return cur_v

    dp: List[List[int]] = [[0] * (k + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        b = bits[i - 1]
        for j in range(1, min(i, k) + 1):
            v = new_var()
            dp[i][j] = v
            if j == 1:
                if i == 1:
                    added.append((-v, b))
                    added.append((v, -b))
                else:
                    p = dp[i - 1][1]
                    added.append((-p, v))
                    added.append((-b, v))
                    added.append((p, b, -v))
            elif i == j:
                p = dp[i - 1][j - 1]
                added.append((-v, p))
                added.append((-v, b))
                added.append((v, -p, -b))
            else:
                p0 = dp[i - 1][j]
                p1 = dp[i - 1][j - 1]
                added.append((-p0, v))
                added.append((-p1, -b, v))
                added.append((p0, p1, -v))
                added.append((p0, b, -v))
    added.append((dp[n][k],))
    return cur_v, clauses + added, len(added)


def _append_xor_diff_hw_bounds(
    nvars: int,
    clauses: List[Tuple[int, ...]],
    eL: Sequence[int],
    eR: Sequence[int],
    hw_min: Optional[int],
    hw_max: Optional[int],
) -> Tuple[int, List[Tuple[int, ...]], int]:
    """Create 32 xE11 = eL ^ eR vars (if bounded) and enforce hw_min <= hw(xE11) <= hw_max."""
    if hw_min is None and hw_max is None:
        return nvars, clauses, 0
    if hw_min is not None and not (0 <= hw_min <= 32):
        raise ValueError(f"invalid hw_e11_min: {hw_min}")
    if hw_max is not None and not (0 <= hw_max <= 32):
        raise ValueError(f"invalid hw_e11_max: {hw_max}")
    if hw_min is not None and hw_max is not None and hw_min > hw_max:
        raise ValueError(f"hw_e11_min={hw_min} > hw_e11_max={hw_max}")
    if (hw_min is None or hw_min == 0) and (hw_max is None or hw_max == 32):
        return nvars, clauses, 0

    cur_v = nvars
    extra: List[Tuple[int, ...]] = []
    xe: List[int] = []
    for b in range(32):
        cur_v += 1
        xv = cur_v
        ll, lr = eL[b], eR[b]
        # xv <-> (ll xor lr)
        extra.append((-ll, -lr, -xv))
        extra.append((-ll, lr, xv))
        extra.append((ll, -lr, xv))
        extra.append((ll, lr, -xv))
        xe.append(xv)

    out_cls = clauses + extra
    added_cnt = len(extra)
    if hw_max is not None and hw_max < 32:
        # hw(xe) <= hw_max  <=>  hw(~xe) >= 32 - hw_max
        cur_v, out_cls, n_add = _append_hw_ge_clauses(cur_v, out_cls, [-x for x in xe], 32 - hw_max)
        added_cnt += n_add
    if hw_min is not None and hw_min > 0:
        cur_v, out_cls, n_add = _append_hw_ge_clauses(cur_v, out_cls, xe, hw_min)
        added_cnt += n_add
    return cur_v, out_cls, added_cnt


def build_v22_variant(
    name: str,
    out_dir: Path,
    cohort: str,
    mode: str = "r14_elim",
    hw_a10_open: bool = False,
    hw_e11_max: Optional[int] = None,
    hw_e11_min: Optional[int] = None,
    **kwargs,
) -> Tuple[Path, Path, Dict]:
    kw = dict(kwargs)
    if hw_a10_open:
        kw["hw_a10_set"] = None
    cnf_p, meta_p, meta = B21.build_variant(name, out_dir, cohort, mode=mode, **kw)

    e11_added_cls = 0
    e11_added_vars = 0
    if hw_e11_max is not None or hw_e11_min is not None:
        if "11" not in meta["vars"]["EL"] or "11" not in meta["vars"]["ER"]:
            raise RuntimeError(f"mode={mode} does not expose EL/ER[11] needed for hw(xE11) bounds")
        comments, nvars, clauses, _ = COMP.parse_cnf(cnf_p)
        e11L = meta["vars"]["EL"]["11"]
        e11R = meta["vars"]["ER"]["11"]
        nv2, cls2, e11_added_cls = _append_xor_diff_hw_bounds(nvars, clauses, e11L, e11R, hw_e11_min, hw_e11_max)
        e11_added_vars = nv2 - nvars
        if e11_added_cls > 0:
            comments = list(comments) + [
                f"c ch18v22 hw_e11_min={hw_e11_min} hw_e11_max={hw_e11_max} added_vars={e11_added_vars} added_cls={e11_added_cls}"
            ]
            COMP.write_cnf(cnf_p, comments, nv2, cls2)
            meta["nvars"] = nv2
            meta["nclauses"] = len(cls2)

    meta["hw_a10_open"] = bool(hw_a10_open or meta.get("hw_a10_set") is None)
    meta["hw_e11_min"] = hw_e11_min
    meta["hw_e11_max"] = hw_e11_max
    meta["e11_added_vars"] = e11_added_vars
    meta["e11_added_cls"] = e11_added_cls
    meta["builder"] = "CH18V22_GOLDILOCKS"
    meta_p.write_text(json.dumps(meta, indent=2) + "\n")
    return cnf_p, meta_p, meta


V22_ARM_PRESETS: Dict[str, Tuple[str, Dict]] = {
    "e202_v21_lite": (
        "V21_E202_CTZ0_LITE",
        dict(B21.ARM_PRESETS["e202_v21_lite"][1]),
    ),
    "e202_v22_open_a10": (
        "V22_E202_OPEN_A10",
        dict(B21.ARM_PRESETS["e202_v21_lite"][1], hw_a10_open=True),
    ),
    "e202_v22_gold18": (
        "V22_E202_OPEN_A10_GOLD18",
        dict(B21.ARM_PRESETS["e202_v21_lite"][1], hw_a10_open=True, hw_e11_max=18),
    ),
    "e202_v22_gold16": (
        "V22_E202_OPEN_A10_GOLD16",
        dict(B21.ARM_PRESETS["e202_v21_lite"][1], hw_a10_open=True, hw_e11_max=16),
    ),
    "d2202_v21": (
        "V21_D2202_CTZ0_HW20",
        dict(B21.ARM_PRESETS["d2202_v21"][1]),
    ),
    "d2202_v22_gold18": (
        "V22_D2202_OPEN_A10_GOLD18",
        dict(B21.ARM_PRESETS["d2202_v21"][1], hw_a10_open=True, hw_e11_max=18),
    ),
    "d2202_v22_gold16": (
        "V22_D2202_OPEN_A10_GOLD16",
        dict(B21.ARM_PRESETS["d2202_v21"][1], hw_a10_open=True, hw_e11_max=16),
    ),
}


def selftest(shaman_bin: Optional[Path]) -> int:
    """Self-contained verification of CH18V22 Goldilocks CNF builder & counters."""
    rng = random.Random(20261221)
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        p_gold18, _, m_gold18 = build_v22_variant(
            "st_e202_gold18", td_p, "ST", hw_a10_open=True, hw_e11_max=18,
            **B21.ARM_PRESETS["e202_v21_lite"][1],
        )
        p_d22_gold18, _, m_d22_gold18 = build_v22_variant(
            "st_d2202_gold18", td_p, "ST", hw_a10_open=True, hw_e11_max=18,
            **B21.ARM_PRESETS["d2202_v21"][1],
        )
        _, _, m_gold16 = build_v22_variant(
            "st_e202_gold16", td_p, "ST", hw_a10_open=True, hw_e11_max=16, hw_e11_min=8,
            **B21.ARM_PRESETS["e202_v21_lite"][1],
        )
        assert m_gold18["hw_a10_set"] is None and m_gold18["hw_a10_open"] is True
        assert m_gold18["hw_e11_max"] == 18 and m_gold18["e11_added_cls"] > 0
        assert m_d22_gold18["hw_a10_open"] is True and m_d22_gold18["hw_e11_max"] == 18
        assert m_gold16["hw_e11_min"] == 8 and m_gold16["hw_e11_max"] == 16

        # 2. Verify sequential counter hw_min <= hw(eL ^ eR) <= hw_max via exact BCP on 500 cases.
        eL = list(range(1, 33))
        eR = list(range(33, 65))
        for hw_min, hw_max in ((None, 18), (8, 16), (0, 0), (16, 16)):
            nv, cls, _ = _append_xor_diff_hw_bounds(64, [], eL, eR, hw_min, hw_max)
            for _ in range(125):
                a = rng.getrandbits(32)
                b = rng.getrandbits(32)
                hw = (a ^ b).bit_count()
                want = (hw_min is None or hw >= hw_min) and (hw_max is None or hw <= hw_max)
                assign = [0] * (nv + 1)
                for i in range(32):
                    assign[eL[i]] = 1 if ((a >> i) & 1) else -1
                    assign[eR[i]] = 1 if ((b >> i) & 1) else -1
                changed = True
                conflict = False
                while changed and not conflict:
                    changed = False
                    for cl in cls:
                        sat = False
                        un = 0
                        un_lit = 0
                        for lit in cl:
                            v = assign[abs(lit)]
                            if v == 0:
                                un += 1
                                un_lit = lit
                            elif (v > 0 and lit > 0) or (v < 0 and lit < 0):
                                sat = True
                                break
                        if sat:
                            continue
                        if un == 0:
                            conflict = True
                            break
                        if un == 1:
                            assign[abs(un_lit)] = 1 if un_lit > 0 else -1
                            changed = True
                got = not conflict
                if got != want:
                    raise AssertionError(
                        f"counter mismatch bounds=({hw_min},{hw_max}) hw={hw} got={got} want={want}"
                    )

        # 3. Optional self-contained shaman smoke test (0 not implied + hw(xE11)<=18 SAT/UNSAT boundary).
        if shaman_bin is not None and shaman_bin.is_file():
            # (a) Exact boundary check on standalone hw(eL ^ eR) <= 18 CNF.
            nv_b, cls_b, _ = _append_xor_diff_hw_bounds(64, [], eL, eR, None, 18)
            for label, diff, expect_sat in (("hw18_sat", (1 << 18) - 1, True), ("hw19_unsat", (1 << 19) - 1, False)):
                pin = []
                for i in range(32):
                    pin.append((-eL[i],))
                    pin.append((eR[i],) if ((diff >> i) & 1) else (-eR[i],))
                bp = td_p / f"{label}.cnf"
                COMP.write_cnf(bp, [f"c ch18v22 selftest {label}"], nv_b, cls_b + pin)
                pr = subprocess.run(
                    [str(shaman_bin), "--auto-plain", "--time=5", "--seed=1", str(bp)],
                    capture_output=True, text=True, timeout=12,
                )
                is_sat = (pr.returncode == 10 or "s SATISFIABLE" in pr.stdout)
                is_unsat = (pr.returncode == 20 or "s UNSATISFIABLE" in pr.stdout)
                assert is_sat == expect_sat and is_unsat == (not expect_sat), (
                    f"shaman boundary {label} failed rc={pr.returncode} sat={is_sat} unsat={is_unsat}"
                )
            # (b) Full CH18V22 q_-annotated CNF smoke test (must report 0 not implied).
            for cpath in (p_gold18, p_d22_gold18):
                p = subprocess.run(
                    [str(shaman_bin), "--w-elim", "--elim-e2", "--dual-e2", "--comp7",
                     "--ew-adder", "--carry-knife=5", "--gauss-stride2", "--joint-delta",
                     "--threads=1", "--time=8", "--seed=1", str(cpath)],
                    capture_output=True, text=True, timeout=15,
                )
                assert p.returncode in (0, 10) or "s UNKNOWN" in p.stdout or "s SATISFIABLE" in p.stdout, (
                    f"shaman smoke failed on {cpath.name} rc={p.returncode}\n{p.stdout[-600:]}"
                )
                assert "not implied" not in p.stdout or "0 not implied" in p.stdout, (
                    f"q_ relation violation on {cpath.name}:\n{p.stdout[-600:]}"
                )
            print(f"SHAMAN_SMOKE_CH18V22 PASS ({p_gold18.name}, {p_d22_gold18.name}: 0 not implied; hw18=SAT hw19=UNSAT)")

    print(
        f"SELFTEST_CH18V22_GOLDILOCKS PASS counter_bcp=500/500 "
        f"gold18(nv={m_gold18['nvars']},nc={m_gold18['nclauses']},+v={m_gold18['e11_added_vars']},+c={m_gold18['e11_added_cls']}) "
        f"gold16(nv={m_gold16['nvars']},nc={m_gold16['nclauses']},+v={m_gold16['e11_added_vars']},+c={m_gold16['e11_added_cls']})"
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Build standalone q_-annotated CH18V22 Goldilocks Stage-A CNFs.")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--shaman", type=Path, default=None, help="Optional shaman binary for selftest 0-not-implied & boundary checks.")
    ap.add_argument("--arm", choices=sorted(V22_ARM_PRESETS.keys()), default="e202_v22_gold18")
    ap.add_argument("--out-dir", type=Path, default=Path("ch18v22_out"))
    ap.add_argument("--name", default=None)
    ap.add_argument("--hw-a10-open", action="store_true")
    ap.add_argument("--hw-e11-max", type=int, default=None)
    ap.add_argument("--hw-e11-min", type=int, default=None)
    args = ap.parse_args()

    if args.selftest:
        return selftest(args.shaman)

    cohort, kw = V22_ARM_PRESETS[args.arm]
    kw = dict(kw)
    if args.hw_a10_open:
        kw["hw_a10_open"] = True
    if args.hw_e11_max is not None:
        kw["hw_e11_max"] = args.hw_e11_max
    if args.hw_e11_min is not None:
        kw["hw_e11_min"] = args.hw_e11_min
    name = args.name or f"ch18v22_{args.arm}"
    cp, mp, meta = build_v22_variant(name, args.out_dir, cohort, **kw)
    print(
        f"BUILT {cp} nv={meta['nvars']} nc={meta['nclauses']} "
        f"a10_open={meta['hw_a10_open']} hw_e11=({meta['hw_e11_min']},{meta['hw_e11_max']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
