#!/usr/bin/env python3
"""Regression tests for c quotient_model 1 const_pb u/n masks, --gauss-stride2, and CLI notice."""
from pathlib import Path
import subprocess
import pytest

ROOT = Path(__file__).resolve().parent.parent
SHAMAN = ROOT / "build" / "shaman"


def _ror(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & 0xFFFFFFFF)) & 0xFFFFFFFF


def _S0(x: int) -> int:
    return _ror(x, 2) ^ _ror(x, 13) ^ _ror(x, 22)


def _make_cnf(outL: int, outR: int, xL: int, xR: int, *, use_qword_codes: bool, add_delta: bool = True) -> str:
    L_val = 0x00000001  # bit 0 = 'u' (1,0) -> k=1 (0x2), bit 1 = 'n' (0,1) -> k=2 (0x4)
    R_val = 0x00000002
    cls = []
    for base in (1, 97):
        for j in range(32):
            f, g, d = base + j, base + 32 + j, base + 64 + j
            cls += [(-f, -g, -d), (f, g, -d), (f, -g, d), (-f, g, d)]
    for j in range(32):
        cls.append((1 + j,) if ((outL >> j) & 1) else (-(1 + j),))
        cls.append((33 + j,) if ((outR >> j) & 1) else (-(33 + j),))
        cls.append((97 + j,) if ((xL >> j) & 1) else (-(97 + j),))
        cls.append((129 + j,) if ((xR >> j) & 1) else (-(129 + j),))
    lines = [
        f"p cnf 192 {len(cls)}",
        "c quotient_model 1",
        "c order 20",
        "c state_steps 20",
        "c full_collision 0",
        "c q_word OUT " + " ".join(str(1 + j) for j in range(32)) + " | "
        + " ".join(str(33 + j) for j in range(32)) + " | "
        + " ".join(str(65 + j) for j in range(32)),
        "c q_word X " + " ".join(str(97 + j) for j in range(32)) + " | "
        + " ".join(str(129 + j) for j in range(32)) + " | "
        + " ".join(str(161 + j) for j in range(32)),
    ]
    if not use_qword_codes:
        lines.append(f"c q_const C_MIX {L_val:08x} {R_val:08x}")
    else:
        codes = ["-3", "-2"] + ["-1"] * 30
        lines.append("c q_word C_MIX " + " ".join(codes) + " | " + " ".join(codes) + " | " + " ".join(["0"] * 32))
    lines.append("c q_S0 OUT C_MIX")
    if add_delta:
        lines.append("c q_delta w 0 +X -C_MIX")
    for c in cls:
        lines.append(" ".join(map(str, c)) + " 0")
    return "\n".join(lines) + "\n"


@pytest.mark.parametrize("use_qword_codes", [False, True])
def test_quotient_const_pb_un_and_stride2(tmp_path: Path, use_qword_codes: bool) -> None:
    if not SHAMAN.exists():
        pytest.skip("build/shaman not built")
    s0L, s0R = _S0(0x00000001), _S0(0x00000002)

    p_sat = tmp_path / "sat.cnf"
    p_sat.write_text(_make_cnf(s0L, s0R, 0x100, 0x101, use_qword_codes=use_qword_codes))
    r1 = subprocess.run([str(SHAMAN), "--gauss-stride2", "--threads=1", str(p_sat)], capture_output=True, text=True)
    assert r1.returncode == 10 and "s SATISFIABLE" in r1.stdout and "0 not implied" in r1.stdout

    p_bad_s0 = tmp_path / "bad_s0.cnf"
    p_bad_s0.write_text(_make_cnf(s0R, s0L, 0x100, 0x101, use_qword_codes=use_qword_codes))
    r2v = subprocess.run([str(SHAMAN), "--threads=1", str(p_bad_s0)], capture_output=True, text=True)
    assert r2v.returncode != 10
    r2 = subprocess.run([str(SHAMAN), "--no-verify-model", "--threads=1", str(p_bad_s0)], capture_output=True, text=True)
    assert r2.returncode == 20 and "s UNSATISFIABLE" in r2.stdout

    p_bad_d = tmp_path / "bad_delta.cnf"
    p_bad_d.write_text(_make_cnf(s0L, s0R, 0x101, 0x100, use_qword_codes=use_qword_codes))
    r3 = subprocess.run([str(SHAMAN), "--no-verify-model", "--threads=1", str(p_bad_d)], capture_output=True, text=True)
    assert r3.returncode == 20 and "s UNSATISFIABLE" in r3.stdout

    p_note = tmp_path / "note.cnf"
    p_note.write_text(_make_cnf(s0L, s0R, 0x100, 0x101, use_qword_codes=use_qword_codes, add_delta=False))
    r4 = subprocess.run([str(SHAMAN), "--elim-e2", "--threads=1", str(p_note)], capture_output=True, text=True)
    assert r4.returncode == 10 and "c note: c quotient_model 1 uses explicit" in r4.stdout
