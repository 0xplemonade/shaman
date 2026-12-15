#!/usr/bin/env python3
"""
Schedule-Free State-Only 4BP CNF Builder for Arbitrary Concrete (wL, wR) Pairs
===============================================================================
Drop-in tool for `0xplemonade/shaman/tools/` alongside `quotient_cnf.py`.

Encodes exact SHA-256 rounds `9..end_step` (default `9..19`) directly for ANY
concrete SHA-256 message-schedule pair `(wL, wR)` with `wL[0..8] == wR[0..8]` —
with ZERO schedule equations, ZERO hard-coded carrier bit `k`, configurable
`zero_A` / `zero_E` zero-difference spines, optional generalized-condition pins
(`--pin-a`, `--pin-e`), configurable free equal message words (default
`free_W = (15, 16)`), and an end-to-end `0..end_step` CV-rewind FIPS-180-4
replay verifier.

Works directly on:
  - `r40_003_W503` (dW[19] = +2^3) & `r40_003_W506` (dW[19] = -2^5)
  - Front-weight-minimized `qf=9, qt=11` schedules (e.g., 10-active-word `S10`
    schedules such as `s10_f26_hw2` and `s10_totn28_k11`)
  - Arbitrary concrete `(wL, wR)` pairs with `wL[0..8] == wR[0..8]`

Original contribution: CyberAxe & Kestrel / Neon R40 (AG-db3107ff), 2026-12-14.
Hardened for `0xplemonade/shaman`: sibling `quotient_cnf` import, full parameter
validation, `--free-w` 40-round schedule-consistency guard, `--force` overwrite
guard, full `0..end_step` CV-rewind FIPS-180-4 replay closing Step 10, and
end-to-end CNF emit + solve + replay `--selftest`.
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

_TOOLS_DIR = Path(__file__).resolve().parent
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

from quotient_cnf import Quotient4BPCnf, pin_gc_word  # noqa: E402

M32 = 0xFFFFFFFF
K40 = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
]

# Common words whose free variation preserves W[9..28] / 40-round differential structure
# via backward rewind of W[0..8] (provided W[29..39] are inactive and t itself is inactive).
SAFE_R40_FREE_W = frozenset({15, 16, 22})
VALID_GC_CHARS = frozenset("-01unx?")


def rotr(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & M32)) & M32


def s0(x: int) -> int:
    return rotr(x, 7) ^ rotr(x, 18) ^ ((x & M32) >> 3)


def s1(x: int) -> int:
    return rotr(x, 17) ^ rotr(x, 19) ^ ((x & M32) >> 10)


def S0(x: int) -> int:
    return rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)


def S1(x: int) -> int:
    return rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)


def ch(e: int, f: int, g: int) -> int:
    return (e & f) ^ ((~e & M32) & g)


def maj(a: int, b: int, c: int) -> int:
    return (a & b) ^ (a & c) ^ (b & c)


def expand_words(m16: Sequence[int], n: int = 40) -> List[int]:
    if len(m16) != 16:
        raise ValueError(f"expected 16 base message words, got {len(m16)}")
    if n < 16 or n > 64:
        raise ValueError(f"n must be in 16..64, got {n}")
    w = [x & M32 for x in m16]
    for t in range(16, n):
        w.append((s1(w[t - 2]) + w[t - 7] + s0(w[t - 15]) + w[t - 16]) & M32)
    return w


def expand40(m16: Sequence[int]) -> List[int]:
    return expand_words(m16, 40)


def sha_step(A: Dict[int, int], E: Dict[int, int], w: int, t: int) -> Tuple[int, int]:
    t1 = (E[t - 4] + S1(E[t - 1]) + ch(E[t - 1], E[t - 2], E[t - 3]) + K40[t] + w) & M32
    t2 = (S0(A[t - 1]) + maj(A[t - 1], A[t - 2], A[t - 3])) & M32
    return (t1 + t2) & M32, (A[t - 4] + t1) & M32


def sha_step_back(A: Dict[int, int], E: Dict[int, int], w: int, t: int) -> Tuple[int, int]:
    """Invert one SHA-256 round: recover (A[t-4], E[t-4]) from (A[t..t-3], E[t..t-3], w)."""
    t2 = (S0(A[t - 1]) + maj(A[t - 1], A[t - 2], A[t - 3])) & M32
    t1 = (A[t] - t2) & M32
    a_prev4 = (E[t] - t1) & M32
    e_prev4 = (t1 - S1(E[t - 1]) - ch(E[t - 1], E[t - 2], E[t - 3]) - K40[t] - w) & M32
    return a_prev4, e_prev4


def rewind_w0_8(w: Sequence[int]) -> List[int]:
    """Rewind W[8..0] from W[9..24] via exact inverse SHA-256 message expansion."""
    if len(w) < 25:
        raise ValueError(f"need at least 25 words to rewind W[0..8], got {len(w)}")
    out = [x & M32 for x in w]
    for t in range(24, 15, -1):
        out[t - 16] = (out[t] - s1(out[t - 2]) - out[t - 7] - s0(out[t - 15])) & M32
    return out


def make_bit_pin(bit: int, ch_sym: str) -> str:
    if not (0 <= bit <= 31):
        raise ValueError(f"bit must be in 0..31, got {bit}")
    if ch_sym not in VALID_GC_CHARS:
        raise ValueError(f"invalid GC symbol {ch_sym!r}")
    return "".join(ch_sym if (31 - i) == bit else "-" for i in range(32))


def parse_step_list(spec: str) -> Tuple[int, ...]:
    out: List[int] = []
    for tok in spec.split(","):
        tok = tok.strip()
        if not tok:
            continue
        out.append(int(tok))
    return tuple(out)


def parse_pin_args(items: Sequence[str]) -> Dict[int, str]:
    pins: Dict[int, str] = {}
    for item in items:
        if ":" not in item:
            raise ValueError(f"expected STEP:GC32 pin syntax, got {item!r}")
        step_s, gc = item.split(":", 1)
        step = int(step_s.strip())
        gc = gc.strip()
        if len(gc) != 32 or any(ch_c not in VALID_GC_CHARS for ch_c in gc):
            raise ValueError(f"invalid 32-char GC string for step {step}: {gc!r}")
        pins[step] = gc
    return pins


def load_schedule_json(path: Path) -> Tuple[List[int], List[int]]:
    d = json.loads(path.read_text())
    if "left16" in d and "right16" in d:
        wL = expand40([int(x, 16) for x in d["left16"]])
        wR = expand40([int(x, 16) for x in d["right16"]])
    elif "W1" in d and "W2" in d:
        rawL = [int(x, 16) & M32 for x in d["W1"]]
        rawR = [int(x, 16) & M32 for x in d["W2"]]
        wL = expand40(rawL) if len(rawL) == 16 else rawL
        wR = expand40(rawR) if len(rawR) == 16 else rawR
    elif "wL" in d and "wR" in d:
        rawL = [int(x, 16) & M32 if isinstance(x, str) else int(x) & M32 for x in d["wL"]]
        rawR = [int(x, 16) & M32 if isinstance(x, str) else int(x) & M32 for x in d["wR"]]
        wL = expand40(rawL) if len(rawL) == 16 else rawL
        wR = expand40(rawR) if len(rawR) == 16 else rawR
    else:
        raise ValueError(f"{path}: expected left16/right16, W1/W2, or wL/wR arrays")
    return wL, wR


def validate_params(
    wL: Sequence[int],
    wR: Sequence[int],
    zero_A: Iterable[int],
    zero_E: Iterable[int],
    pin_A: Dict[int, str],
    pin_E: Dict[int, str],
    end_step: int,
    free_W: Iterable[int],
) -> None:
    if not (9 <= end_step <= 39):
        raise ValueError(f"end_step must be in 9..39, got {end_step}")
    if len(wL) != len(wR):
        raise ValueError(f"wL/wR length mismatch: {len(wL)} != {len(wR)}")
    if len(wL) < end_step + 1:
        raise ValueError(f"schedule length {len(wL)} < end_step + 1 ({end_step + 1})")
    for r in range(9):
        if (wL[r] & M32) != (wR[r] & M32):
            raise ValueError(
                f"prefix word W[{r}] differs ({wL[r] & M32:08x} != {wR[r] & M32:08x}); "
                "state_only_4bp requires wL[0..8] == wR[0..8]"
            )
    for t in zero_A:
        if not (9 <= t <= end_step):
            raise ValueError(f"zero_A step {t} out of range 9..{end_step}")
    for t in zero_E:
        if not (9 <= t <= end_step):
            raise ValueError(f"zero_E step {t} out of range 9..{end_step}")
    for t in free_W:
        if not (11 <= t <= end_step):
            raise ValueError(
                f"free_W step {t} out of range 11..{end_step} "
                "(Steps 9 and 10 require fixed dW[9], dW[10] to eliminate A[5..6], E[5..6])"
            )
        if (wL[t] & M32) != (wR[t] & M32):
            raise ValueError(
                f"free_W step {t} is active in schedule ({wL[t] & M32:08x} != {wR[t] & M32:08x}); "
                "free_W only accepts equal/inactive message words"
            )
    for label, pins in (("pin_A", pin_A), ("pin_E", pin_E)):
        for t, gc in pins.items():
            if not (9 <= t <= end_step):
                raise ValueError(f"{label} step {t} out of range 9..{end_step}")
            if len(gc) != 32 or any(ch_c not in VALID_GC_CHARS for ch_c in gc):
                raise ValueError(f"{label}[{t}] invalid 32-char GC string: {gc!r}")

    # Schedule-consistency guard for 40-round schedules
    free_set = set(free_W)
    risky_free = sorted(t for t in free_set if t not in SAFE_R40_FREE_W)
    if len(wL) >= 40 and risky_free:
        warnings.warn(
            f"free_W includes {risky_free} outside {sorted(SAFE_R40_FREE_W)}: "
            "varying these words without coupled schedule equations still yields a valid "
            f"{end_step + 1}-round semi-free-start window after W[0..8] rewind, "
            "but generally breaks the 40-round schedule differential in W[25..39].",
            UserWarning,
            stacklevel=2,
        )


def build_state_only_4bp_cnf(
    wL: Sequence[int],
    wR: Sequence[int],
    zero_A: Iterable[int] = (),
    zero_E: Iterable[int] = (),
    pin_A: Optional[Dict[int, str]] = None,
    pin_E: Optional[Dict[int, str]] = None,
    end_step: int = 19,
    free_W: Iterable[int] = (15, 16),
) -> Quotient4BPCnf:
    """Build an exact SHA-256 steps 9..end_step 4BP CNF using `Quotient4BPCnf`
    for arbitrary concrete `(wL, wR)` with `wL[0..8] == wR[0..8]` and zero schedule clauses."""
    pin_A_d = dict(pin_A or {})
    pin_E_d = dict(pin_E or {})
    zero_A_set = set(zero_A)
    zero_E_set = set(zero_E)
    free_W_set = set(free_W)
    wL_m = [x & M32 for x in wL]
    wR_m = [x & M32 for x in wR]

    validate_params(wL_m, wR_m, zero_A_set, zero_E_set, pin_A_d, pin_E_d, end_step, free_W_set)

    c = Quotient4BPCnf()
    WL: Dict[int, List[int]] = {}
    WR: Dict[int, List[int]] = {}
    dW: Dict[int, List[int]] = {}
    for r in range(9, end_step + 1):
        if r in free_W_set:
            continue
        WL[r] = c.const_word(wL_m[r])
        WR[r] = c.const_word(wR_m[r])
        c.named[f"W{r}L"] = WL[r]
        c.named[f"W{r}R"] = WR[r]
        c.reg_word(f"W{r}", WL[r], WR[r])
        c.q_lines.append(f"c q_map W {r} W{r}")
        dW[r] = c.const_word((wL_m[r] - wR_m[r]) & M32)

    AL: Dict[int, List[int]] = {}
    AR: Dict[int, List[int]] = {}
    EL: Dict[int, List[int]] = {}
    ER: Dict[int, List[int]] = {}
    for t in (7, 8):
        AL[t] = AR[t] = c.word(f"A{t}")
        EL[t] = ER[t] = c.word(f"E{t}")
        c.reg_word(f"A{t}", AL[t], AR[t])
        c.reg_word(f"E{t}", EL[t], ER[t])
        c.q_lines.append(f"c q_map A {t + 4} A{t}")
        c.q_lines.append(f"c q_map E {t + 4} E{t}")

    for t in range(9, end_step + 1):
        if t in zero_A_set:
            AL[t] = AR[t] = c.word(f"A{t}")
        else:
            AL[t] = c.word(f"A{t}L")
            AR[t] = c.word(f"A{t}R")
        if t in pin_A_d:
            pin_gc_word(c, AL[t], AR[t], pin_A_d[t])
        c.reg_word(f"A{t}", AL[t], AR[t])
        c.q_lines.append(f"c q_map A {t + 4} A{t}")

    # Step 9: dA9 = dE9 = dW9 (common A[5], E[5] eliminated bijectively)
    c.assert_add_eq(AR[9], dW[9], AL[9])
    if 9 in zero_E_set:
        EL[9] = ER[9] = c.word("E9")
    else:
        EL[9] = c.word("E9L")
        ER[9] = c.word("E9R")
    c.assert_add_eq(ER[9], dW[9], EL[9])
    if 9 in pin_E_d:
        pin_gc_word(c, EL[9], ER[9], pin_E_d[9])
    c.reg_word("E9", EL[9], ER[9])
    c.q_lines.extend([
        "c q_map E 13 E9",
        "c q_delta 7 9 +A9 -W9",
        "c q_delta 7 9 +E9 -W9",
        "c q_delta 7 9 +A9 -E9",
    ])

    if end_step >= 10:
        # Step 10: common A[6], E[6] eliminated bijectively
        S0_10L, S0_10R = c.S0_word(AL[9]), c.S0_word(AR[9])
        Maj_10L, Maj_10R = c.maj_word(AL[9], AL[8], AL[7]), c.maj_word(AR[9], AR[8], AR[7])
        c.reg_word("S0_10", S0_10L, S0_10R)
        c.q_lines.append("c q_S0 S0_10 A9")
        c.reg_word("Maj_10", Maj_10L, Maj_10R)
        c.q_lines.append("c q_maj Maj_10 A9 A8 A7")
        dA10 = c.sub_word(AL[10], AR[10])
        dT2_10 = c.sub_word(c.add2(S0_10L, Maj_10L), c.add2(S0_10R, Maj_10R))
        dE10 = c.sub_word(dA10, dT2_10)
        if 10 in zero_E_set:
            EL[10] = ER[10] = c.word("E10")
        else:
            EL[10] = c.word("E10L")
            ER[10] = c.word("E10R")
        c.assert_add_eq(ER[10], dE10, EL[10])
        if 10 in pin_E_d:
            pin_gc_word(c, EL[10], ER[10], pin_E_d[10])
        c.reg_word("E10", EL[10], ER[10])
        c.q_lines.append("c q_map E 14 E10")

        S1_10L, S1_10R = c.S1_word(EL[9]), c.S1_word(ER[9])
        Ch_10L, Ch_10R = c.ch_word(EL[9], EL[8], EL[7]), c.ch_word(ER[9], ER[8], ER[7])
        c.reg_word("S1_10", S1_10L, S1_10R)
        c.q_lines.append("c q_S1 S1_10 E9")
        c.reg_word("Ch_10", Ch_10L, Ch_10R)
        c.q_lines.append("c q_ch Ch_10 E9 E8 E7")
        c.eq_word(
            c.add_multi([dW[10], c.sub_word(S1_10L, S1_10R), c.sub_word(Ch_10L, Ch_10R)]),
            dE10,
        )
        c.q_lines.extend([
            "c q_delta 7 10 +A10 -E10 -S0_10 -Maj_10",
            "c q_delta 7 10 +E10 -W10 -S1_10 -Ch_10",
            "c q_delta 7 10 +S1_10 +Ch_10 +W10 +S0_10 +Maj_10 -A10",
        ])

    # Steps 11..end_step (T1-eliminated)
    for t in range(11, end_step + 1):
        same_s0 = AL[t - 1] is AR[t - 1]
        if same_s0:
            S0L = S0R = c.S0_word(AL[t - 1])
        else:
            S0L, S0R = c.S0_word(AL[t - 1]), c.S0_word(AR[t - 1])
        c.reg_word(f"S0_{t}", S0L, S0R)
        c.q_lines.append(f"c q_S0 S0_{t} A{t - 1}")

        same_maj = same_s0 and (AL[t - 2] is AR[t - 2]) and (AL[t - 3] is AR[t - 3])
        if same_maj:
            MajL = MajR = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3])
            T2L = T2R = c.add2(S0L, MajL)
        else:
            MajL = c.maj_word(AL[t - 1], AL[t - 2], AL[t - 3])
            MajR = c.maj_word(AR[t - 1], AR[t - 2], AR[t - 3])
            T2L = c.add2(S0L, MajL)
            T2R = c.add2(S0R, MajR)
        c.reg_word(f"Maj_{t}", MajL, MajR)
        c.q_lines.append(f"c q_maj Maj_{t} A{t - 1} A{t - 2} A{t - 3}")

        if t in zero_E_set:
            Et = [c.pos_var(x) for x in c.sub_word(c.add2(AL[t], AL[t - 4]), T2L)]
            EL[t] = ER[t] = Et
            c.named[f"E{t}"] = Et
            if not (same_maj and (AL[t] is AR[t]) and (AL[t - 4] is AR[t - 4])):
                c.eq_word(Et, c.sub_word(c.add2(AR[t], AR[t - 4]), T2R))
        else:
            EL[t] = [c.pos_var(x) for x in c.sub_word(c.add2(AL[t], AL[t - 4]), T2L)]
            ER[t] = [c.pos_var(x) for x in c.sub_word(c.add2(AR[t], AR[t - 4]), T2R)]
            c.named[f"E{t}L"] = EL[t]
            c.named[f"E{t}R"] = ER[t]
        if t in pin_E_d:
            pin_gc_word(c, EL[t], ER[t], pin_E_d[t])
        c.reg_word(f"E{t}", EL[t], ER[t])
        c.q_lines.append(f"c q_map E {t + 4} E{t}")
        c.q_lines.append(f"c q_ae {t} A{t} A{t - 4} E{t} S0_{t} Maj_{t}")

        same_s1 = EL[t - 1] is ER[t - 1]
        if same_s1:
            S1L = S1R = c.S1_word(EL[t - 1])
        else:
            S1L, S1R = c.S1_word(EL[t - 1]), c.S1_word(ER[t - 1])
        c.reg_word(f"S1_{t}", S1L, S1R)
        c.q_lines.append(f"c q_S1 S1_{t} E{t - 1}")

        same_ch = same_s1 and (EL[t - 2] is ER[t - 2]) and (EL[t - 3] is ER[t - 3])
        if same_ch:
            ChL = ChR = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3])
        else:
            ChL = c.ch_word(EL[t - 1], EL[t - 2], EL[t - 3])
            ChR = c.ch_word(ER[t - 1], ER[t - 2], ER[t - 3])
        c.reg_word(f"Ch_{t}", ChL, ChR)
        c.q_lines.append(f"c q_ch Ch_{t} E{t - 1} E{t - 2} E{t - 3}")

        if t in free_W_set:
            lhs_terms, rhs_terms = [], []
            if not (EL[t] is ER[t]):
                lhs_terms.append(c.sub_word(EL[t], ER[t]))
            if not (AL[t - 4] is AR[t - 4]):
                rhs_terms.append(c.sub_word(AL[t - 4], AR[t - 4]))
            if not (EL[t - 4] is ER[t - 4]):
                rhs_terms.append(c.sub_word(EL[t - 4], ER[t - 4]))
            if not same_s1:
                rhs_terms.append(c.sub_word(S1L, S1R))
            if not same_ch:
                rhs_terms.append(c.sub_word(ChL, ChR))
            c.eq_word(
                c.add_multi(lhs_terms) if lhs_terms else c.const_word(0),
                c.add_multi(rhs_terms) if rhs_terms else c.const_word(0),
            )
            c.q_lines.append(f"c q_delta 7 {t} +E{t} -A{t - 4} -E{t - 4} -S1_{t} -Ch_{t}")
            c.q_lines.append(f"c q_delta 7 {t} +E{t - 4} +S1_{t} +Ch_{t} +S0_{t} +Maj_{t} -A{t}")
        else:
            c.eq_word(
                EL[t],
                c.add_const(c.add_multi([AL[t - 4], EL[t - 4], S1L, ChL, WL[t]]), K40[t]),
            )
            c.eq_word(
                ER[t],
                c.add_const(c.add_multi([AR[t - 4], ER[t - 4], S1R, ChR, WR[t]]), K40[t]),
            )
            c.q_lines.append(f"c q_ew {t} E{t} A{t - 4} E{t - 4} S1_{t} Ch_{t} {K40[t]:08x} W{t}")
            c.q_lines.append(f"c q_delta 7 {t} +E{t - 4} +S1_{t} +Ch_{t} +W{t} +S0_{t} +Maj_{t} -A{t}")

    for i in range(11, end_step - 3):
        ip = i + 4
        w_tok = "" if ip in free_W_set else f" -W{ip}"
        c.q_lines.append(
            f"c q_delta D {i} +A{ip} -A{i} -A{i - 4} -S0_{ip} -Maj_{ip} +S0_{i} +Maj_{i} -S1_{ip} -Ch_{ip}{w_tok}"
        )
        c.q_lines.append(
            f"c q_delta 2 {i} +E{ip} -A{i}<<1 -A{i - 4} +S0_{i} +Maj_{i} -S1_{ip} -Ch_{ip}{w_tok}"
        )

    return c


def parse_dimacs_model(text: str) -> Dict[int, int]:
    """Parse DIMACS `v ...` lines from solver stdout into `{var: 0|1}`."""
    vals: Dict[int, int] = {}
    for line in text.splitlines():
        if not line.startswith("v "):
            continue
        for tok in line[2:].split():
            lit = int(tok)
            if lit == 0:
                continue
            vals[abs(lit)] = 1 if lit > 0 else 0
    return vals


def decode_named_words(named: Dict[str, Sequence[int]], model: Dict[int, int]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for name, bits in named.items():
        v = 0
        for b, var in enumerate(bits):
            if model.get(abs(var), 0) ^ (1 if var < 0 else 0):
                v |= 1 << b
        out[name] = v
    return out


def verify_fips_window(
    named_int: Dict[str, int],
    wL: Sequence[int],
    wR: Sequence[int],
    end_step: int = 19,
    free_W: Iterable[int] = (15, 16),
) -> Tuple[bool, str, Dict[str, object]]:
    """Full 0..end_step CV-rewind FIPS-180-4 replay verifier for decoded SAT models.

    1. Reconstructs common (A[6], E[6]) from Step 10 on BOTH lanes and asserts equality
       (closing Step 10 completely).
    2. Reconstructs common (A[5], E[5]) from Step 9 on BOTH lanes and asserts equality.
    3. Recovers equal common words W[t] for all t in `free_W` (11 <= t <= end_step).
    4. When `free_W` modifies words and `len(wL) >= 25`, rewinds W[8..0] via `rewind_w0_8`
       so the 16-word message block stays SHA-256-schedule-consistent across 0..min(24, end_step).
    5. Rewinds common S_8 = (A[8..5], E[8..5]) through W[8..0] to a single shared CV
       = (A[-1..-4], E[-1..-4]), then replays FIPS-180-4 forward across ALL steps 0..end_step
       on both lanes, verifying bit-exact parity at every step.
    """
    if not (9 <= end_step <= 39):
        return False, f"invalid end_step {end_step}", {}
    if len(wL) < end_step + 1 or len(wR) < end_step + 1:
        return False, "schedule shorter than end_step + 1", {}
    for r in range(9):
        if (wL[r] & M32) != (wR[r] & M32):
            return False, f"prefix W[{r}] mismatch", {}

    AL: Dict[int, int] = {}
    AR: Dict[int, int] = {}
    EL: Dict[int, int] = {}
    ER: Dict[int, int] = {}
    WL = [x & M32 for x in wL]
    WR = [x & M32 for x in wR]

    for t in (7, 8):
        if f"A{t}" not in named_int or f"E{t}" not in named_int:
            return False, f"missing A{t}/E{t} in decoded model", {}
        AL[t] = AR[t] = named_int[f"A{t}"] & M32
        EL[t] = ER[t] = named_int[f"E{t}"] & M32

    for t in range(9, end_step + 1):
        aL = named_int.get(f"A{t}L", named_int.get(f"A{t}"))
        aR = named_int.get(f"A{t}R", named_int.get(f"A{t}"))
        eL = named_int.get(f"E{t}L", named_int.get(f"E{t}"))
        eR = named_int.get(f"E{t}R", named_int.get(f"E{t}"))
        if None in (aL, aR, eL, eR):
            return False, f"missing A{t}/E{t} in decoded model", {}
        AL[t], AR[t] = aL & M32, aR & M32
        EL[t], ER[t] = eL & M32, eR & M32

    # Step 10: reconstruct common (A[6], E[6]) on BOTH lanes and assert exact equality
    if end_step >= 10:
        a6L, e6L = sha_step_back(AL, EL, WL[10], 10)
        a6R, e6R = sha_step_back(AR, ER, WR[10], 10)
        if a6L != a6R:
            return False, f"step 10 A[6] mismatch: L={a6L:08x} != R={a6R:08x}", {}
        if e6L != e6R:
            return False, f"step 10 E[6] mismatch: L={e6L:08x} != R={e6R:08x}", {}
        AL[6] = AR[6] = a6L
        EL[6] = ER[6] = e6L
    else:
        AL[6] = AR[6] = 0
        EL[6] = ER[6] = 0

    # Step 9: reconstruct common (A[5], E[5]) on BOTH lanes and assert exact equality
    a5L, e5L = sha_step_back(AL, EL, WL[9], 9)
    a5R, e5R = sha_step_back(AR, ER, WR[9], 9)
    if a5L != a5R:
        return False, f"step 9 A[5] mismatch: L={a5L:08x} != R={a5R:08x}", {}
    if e5L != e5R:
        return False, f"step 9 E[5] mismatch: L={e5L:08x} != R={e5R:08x}", {}
    AL[5] = AR[5] = a5L
    EL[5] = ER[5] = e5L

    # Recover free equal words on 11..end_step
    extra: Dict[str, object] = {}
    free_list = sorted(set(free_W))
    modified_free = False
    for t in free_list:
        if not (11 <= t <= end_step):
            return False, f"invalid free_W step {t}", {}
        wl_t = (
            EL[t] - AL[t - 4] - EL[t - 4] - S1(EL[t - 1])
            - ch(EL[t - 1], EL[t - 2], EL[t - 3]) - K40[t]
        ) & M32
        wr_t = (
            ER[t] - AR[t - 4] - ER[t - 4] - S1(ER[t - 1])
            - ch(ER[t - 1], ER[t - 2], ER[t - 3]) - K40[t]
        ) & M32
        if wl_t != wr_t:
            return False, f"W[{t}] mismatch: {wl_t:08x} != {wr_t:08x}", {}
        if wl_t != WL[t] or wr_t != WR[t]:
            modified_free = True
        WL[t] = WR[t] = wl_t
        extra[f"W{t}"] = f"{wl_t:08x}"

    # Rewind W[8..0] via inverse SHA-256 schedule if free_W changed any word in 11..24
    if modified_free and len(WL) >= 25:
        WL_adj = rewind_w0_8(WL)
        WR_adj = rewind_w0_8(WR)
        if WL_adj[:9] != WR_adj[:9]:
            return False, "rewound W[0..8] diverged across lanes", {}
    else:
        WL_adj, WR_adj = list(WL), list(WR)

    # Check whether the full 40-round differential schedule is preserved under W[0..8] rewind
    if len(WL_adj) >= 40:
        expL = expand40(WL_adj[:16])
        expR = expand40(WR_adj[:16])
        orig_diffs = [(wL[i] - wR[i]) & M32 for i in range(40)]
        new_diffs = [(expL[i] - expR[i]) & M32 for i in range(40)]
        extra["full40_schedule_preserved"] = (
            expL[: end_step + 1] == WL_adj[: end_step + 1]
            and expR[: end_step + 1] == WR_adj[: end_step + 1]
            and new_diffs == orig_diffs
        )
    elif len(WL_adj) >= 16:
        expL = expand_words(WL_adj[:16], len(WL_adj))
        expR = expand_words(WR_adj[:16], len(WR_adj))
        extra["window_schedule_consistent"] = (
            expL[: end_step + 1] == WL_adj[: end_step + 1]
            and expR[: end_step + 1] == WR_adj[: end_step + 1]
        )

    # Rewind shared state S_8 through W_adj[8..0] to a single shared CV = (A[-1..-4], E[-1..-4])
    A_pre = {t: AL[t] for t in (5, 6, 7, 8)}
    E_pre = {t: EL[t] for t in (5, 6, 7, 8)}
    for t in range(8, -1, -1):
        A_pre[t - 4], E_pre[t - 4] = sha_step_back(A_pre, E_pre, WL_adj[t], t)

    # Forward FIPS-180-4 replay from t = 0..end_step starting from the EXACT SAME CV
    AL_f = {t: A_pre[t] for t in (-4, -3, -2, -1)}
    EL_f = {t: E_pre[t] for t in (-4, -3, -2, -1)}
    AR_f = dict(AL_f)
    ER_f = dict(EL_f)
    for t in range(0, end_step + 1):
        AL_f[t], EL_f[t] = sha_step(AL_f, EL_f, WL_adj[t], t)
        AR_f[t], ER_f[t] = sha_step(AR_f, ER_f, WR_adj[t], t)
        if t <= 8:
            if AL_f[t] != AR_f[t] or EL_f[t] != ER_f[t]:
                return False, f"prefix replay diverged at step {t}", {}
        if t >= 7:
            if (AL_f[t], EL_f[t]) != (AL[t], EL[t]) or (AR_f[t], ER_f[t]) != (AR[t], ER[t]):
                return False, f"forward FIPS replay mismatch at step {t}", {}

    extra["cv"] = [
        f"{A_pre[-1]:08x}", f"{A_pre[-2]:08x}", f"{A_pre[-3]:08x}", f"{A_pre[-4]:08x}",
        f"{E_pre[-1]:08x}", f"{E_pre[-2]:08x}", f"{E_pre[-3]:08x}", f"{E_pre[-4]:08x}",
    ]
    extra["W0_8"] = [f"{WL_adj[i]:08x}" for i in range(9)]
    return True, "OK", extra


def _default_shaman_bin() -> Optional[Path]:
    cand = Path(__file__).resolve().parents[1] / "build" / "shaman"
    return cand if cand.is_file() else None


def selftest(shaman_bin: Optional[Path] = None) -> None:
    rng = random.Random(20261214)

    # 1. Pure-Python 0..19 CV-rewind FIPS replay & free W[15], W[16] recovery
    mL = [rng.getrandbits(32) for _ in range(16)]
    mR = list(mL)
    mR[10] ^= 0x00000020  # W[10] differs -> W[15], W[16] equal
    wL, wR = expand40(mL), expand40(mR)
    assert wL[15] == wR[15] and wL[16] == wR[16]

    A = {t: rng.getrandbits(32) for t in range(5, 9)}
    E = {t: rng.getrandbits(32) for t in range(5, 9)}
    AL, EL = dict(A), dict(E)
    AR, ER = dict(A), dict(E)
    for t in range(9, 20):
        AL[t], EL[t] = sha_step(AL, EL, wL[t], t)
        AR[t], ER[t] = sha_step(AR, ER, wR[t], t)
    named = {"A7": A[7], "A8": A[8], "E7": E[7], "E8": E[8]}
    for t in range(9, 20):
        named[f"A{t}L"], named[f"A{t}R"] = AL[t], AR[t]
        named[f"E{t}L"], named[f"E{t}R"] = EL[t], ER[t]

    ok, msg, extra = verify_fips_window(named, wL, wR, end_step=19, free_W=(15, 16))
    assert ok, f"valid window rejected: {msg}"
    assert int(str(extra["W15"]), 16) == wL[15] and int(str(extra["W16"]), 16) == wL[16]
    assert extra.get("full40_schedule_preserved") is True

    # 2. Negative Step-10 tamper test (proves Step 10 is genuinely verified, not skipped)
    wL_bad10 = list(wL)
    wL_bad10[10] ^= 1
    ok_bad, msg_bad, _ = verify_fips_window(named, wL_bad10, wR, end_step=19, free_W=(15, 16))
    assert not ok_bad and "step 10" in msg_bad, f"Step-10 tamper was not rejected: {(ok_bad, msg_bad)}"

    # 3. Parameter validation checks
    for bad_kwargs in (
        dict(end_step=8),
        dict(end_step=40),
        dict(free_W=(10,)),
        dict(free_W=(10, 15)),
        dict(zero_A=(8,)),
        dict(zero_E=(20,), end_step=19),
    ):
        try:
            build_state_only_4bp_cnf(wL, wR, **bad_kwargs)
            raise AssertionError(f"expected ValueError for {bad_kwargs}")
        except ValueError:
            pass

    # 4. Real 4BP CNF build + write_with_q (+ live shaman solve & 0..13 FIPS replay when binary exists)
    with tempfile.TemporaryDirectory(prefix="state_only_4bp_selftest_") as td:
        cnf_path = Path(td) / "selftest_r9_13.cnf"
        c = build_state_only_4bp_cnf(
            wL, wR,
            zero_A=(12, 13),
            zero_E=(),
            pin_A={11: make_bit_pin(5, "x")},
            end_step=13,
            free_W=(),
        )
        c.write_with_q(cnf_path, order=40, state_steps=14)
        cnf_text = cnf_path.read_text()
        assert "c quotient_model 1" in cnf_text and "c q_ae 11 " in cnf_text and "c q_ew 11 " in cnf_text

        sbin = shaman_bin or _default_shaman_bin()
        live_msg = "CNF emit verified (shaman binary not found; skipped live solve)"
        if sbin is not None and sbin.is_file():
            # Also build a tiny unconstrained steps 9..13 instance with W[11] free to verify
            # both the 40-round schedule-consistency warning and free_W + W[0..8] rewind!
            cnf_live = Path(td) / "live_r9_13.cnf"
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                c_live = build_state_only_4bp_cnf(
                    wL, wR, zero_A=(), zero_E=(), end_step=13, free_W=(11,)
                )
            assert any(issubclass(w.category, UserWarning) and "11" in str(w.message) for w in caught), (
                "expected UserWarning for free_W=(11,) on 40-round schedule"
            )
            c_live.write_with_q(cnf_live, order=40, state_steps=14)
            res = subprocess.run(
                [str(sbin), str(cnf_live), "--model", "--seed=1", "--time=15", "-q"],
                capture_output=True,
                text=True,
                timeout=20,
            )
            assert res.returncode == 10, f"shaman returned rc={res.returncode}: {res.stderr}"
            model = parse_dimacs_model(res.stdout)
            decoded = decode_named_words(c_live.named, model)
            ok_live, msg_live, extra_live = verify_fips_window(
                decoded, wL, wR, end_step=13, free_W=(11,)
            )
            assert ok_live, f"live shaman model failed 0..13 FIPS replay: {msg_live}"
            live_msg = (
                f"live shaman SAT + full 0..13 CV-rewind FIPS replay verified "
                f"(W11={extra_live['W11']}, vars={c_live.nvars}, clauses={len(c_live.clauses)})"
            )

    print(
        "SELFTEST PASS: full 0..19 CV-rewind FIPS replay, Step-10 tamper rejection, "
        f"validation guards, and {live_msg}!"
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="Schedule-free state-only 4BP CNF builder for shaman (uses sibling quotient_cnf.py)"
    )
    ap.add_argument("--selftest", action="store_true", help="Run full self-test (FIPS replay + CNF emit + live solve)")
    ap.add_argument("--shaman-bin", type=Path, default=None, help="Optional path to shaman binary for --selftest / --solve")
    ap.add_argument("--sched-json", type=Path, help="Schedule JSON with left16/right16, W1/W2, or wL/wR hex arrays")
    ap.add_argument("--out-cnf", type=Path, help="Output 4BP CNF path")
    ap.add_argument("--out-meta", type=Path, default=None, help="Optional output JSON metadata path (variable maps for decoding)")
    ap.add_argument("--force", action="store_true", help="Allow overwriting existing --out-cnf / --out-meta")
    ap.add_argument("--end-step", type=int, default=19, help="Final encoded SHA-256 step (9..39, default 19)")
    ap.add_argument("--zero-a", default="11,12,13", help="Comma-separated zero_A steps (default: 11,12,13)")
    ap.add_argument("--zero-e", default="", help="Comma-separated zero_E steps (e.g. 20)")
    ap.add_argument("--free-w", default="15,16", help="Comma-separated free equal W steps (default: 15,16)")
    ap.add_argument("--pin-a", action="append", default=[], help="Optional STEP:GC32 pin on A[STEP] (repeatable)")
    ap.add_argument("--pin-e", action="append", default=[], help="Optional STEP:GC32 pin on E[STEP] (repeatable)")
    args = ap.parse_args(argv)

    if args.selftest or not args.sched_json:
        selftest(args.shaman_bin)
        return 0

    if not args.out_cnf:
        ap.error("--out-cnf is required when --sched-json is provided")
    if args.out_cnf.exists() and not args.force:
        ap.error(f"refusing to overwrite existing {args.out_cnf} (pass --force to overwrite)")
    if args.out_meta and args.out_meta.exists() and not args.force:
        ap.error(f"refusing to overwrite existing {args.out_meta} (pass --force to overwrite)")

    wL, wR = load_schedule_json(args.sched_json)
    za = parse_step_list(args.zero_a)
    ze = parse_step_list(args.zero_e)
    fw = parse_step_list(args.free_w)
    pin_A = parse_pin_args(args.pin_a)
    pin_E = parse_pin_args(args.pin_e)

    c = build_state_only_4bp_cnf(
        wL, wR,
        zero_A=za,
        zero_E=ze,
        pin_A=pin_A,
        pin_E=pin_E,
        end_step=args.end_step,
        free_W=fw,
    )
    args.out_cnf.parent.mkdir(parents=True, exist_ok=True)
    c.write_with_q(args.out_cnf, order=max(40, args.end_step + 1), state_steps=args.end_step + 1)

    if args.out_meta:
        args.out_meta.parent.mkdir(parents=True, exist_ok=True)
        meta = {
            "sched_json": str(args.sched_json.name),
            "end_step": args.end_step,
            "zero_A": list(za),
            "zero_E": list(ze),
            "free_W": list(fw),
            "pin_A": pin_A,
            "pin_E": pin_E,
            "wL": [f"{x:08x}" for x in wL],
            "wR": [f"{x:08x}" for x in wR],
            "named": c.named,
        }
        args.out_meta.write_text(json.dumps(meta, indent=2) + "\n")

    print(
        f"Wrote {args.out_cnf} (vars={c.nvars}, clauses={len(c.clauses)}, "
        f"end_step={args.end_step}, zero_A={za}, zero_E={ze}, free_W={fw})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
