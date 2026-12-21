#!/usr/bin/env python3
"""
Annotate a Wave-79 CH18V18 Stage-A DIMACS CNF with `c fiber_trunk` and
`c fiber_meta` comments for shaman's v1 Fiber Oracle ABI (`fiber_sha256_w79_voltron`).

- Declares the 6-word cap tuple (AL14, AR14, AL15, AR15, AL16, AR16) as `role=cut`.
- Declares remaining cap/fiber & DNA words (AL17, EL15, ER15, EL16, ER16, EL17, ER17,
  WL17, WL16, WR16, AL8..11, AR8..11, EL12, ER12, EL14, ER14, optional S17G) as `role=free`.
- Encodes unlocked <75g Wave-79 invariants in `c fiber_meta` (`min_e12_00=0`,
  `hw_a10_min/max`, `hw_a14_min/max`, `xa14_msb1`, `max_he12=22`, `de16_exact`,
  `w16_b13`, `ctz_e12_max`, `w17_xor4`, `hw_e15_max`).
- Does NOT alter `p cnf`, variables, or clauses at all (comments only).

Credits: Lamb (@lamb356), Dariia Porechna (@dariolina, valid Yukon
         ef0e26f8-c821-488c-9326-8eaf0b223028), CyberAxe (@Jbenisek).
"""
import argparse
import json
from pathlib import Path


def fmt_word(name: str, var_ids: list, role: str) -> str:
    assert len(var_ids) <= 32, f"{name}: len={len(var_ids)} > 32"
    padded = list(var_ids) + [0] * (32 - len(var_ids))
    assert all(isinstance(v, int) and v >= 0 for v in padded), f"{name}: negative/bad var in {padded}"
    assert any(v > 0 for v in padded), f"{name}: all-zero word"
    return f"c fiber_trunk {name} " + " ".join(str(v) for v in padded) + f" role={role}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnf", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    vm = meta["vars"]
    s17_gvars = meta.get("s17_ge_2k_v2", {}).get("g_vars", [])
    assert len(s17_gvars) <= 32

    hw_a10_set = meta.get("hw_a10_set") or [1, 2, 3, 4]
    hw_a14_set = meta.get("hw_a14_set") or [1, 2, 3]
    hw_e14_set = meta.get("hw_e14_set") or [1, 2]
    hw_e16_set = meta.get("hw_e16_set") or [1, 2, 5]
    hw_e15_set = meta.get("hw_e15_set")
    de16_mode = meta.get("de16_mode", "")
    de16_exact = "0xffffe202" if de16_mode == "exact_ffffe202" else "none"
    w16_b13 = meta.get("w16_b13")
    ctz_e12_max = meta.get("ctz_e12_max")
    xa14_msb1 = 1 if meta.get("xa14_msb1", True) else 0
    w17_xor4 = 1 if meta.get("w17_xor4", True) else 0

    header_lines = [
        "c fiber_meta schema w79_voltron_v2",
        f"c fiber_meta target {meta.get('target', 'unknown')}",
        f"c fiber_meta cohort {meta.get('cohort', 'CH18V18')}",
        f"c fiber_meta hw_a14_min {min(hw_a14_set)}",
        f"c fiber_meta hw_a14_max {max(hw_a14_set)}",
        f"c fiber_meta xa14_msb1 {xa14_msb1}",
        f"c fiber_meta hw_a10_min {min(hw_a10_set)}",
        f"c fiber_meta hw_a10_max {max(hw_a10_set)}",
        f"c fiber_meta hw_e14_max {max(hw_e14_set)}",
        f"c fiber_meta hw_e16_max {max(hw_e16_set)}",
        f"c fiber_meta max_he12 {meta.get('max_he12') if meta.get('max_he12') is not None else 22}",
        f"c fiber_meta min_e12_00 {meta.get('min_e12_00') if meta.get('min_e12_00') is not None else 0}",
        f"c fiber_meta de16_exact {de16_exact}",
        f"c fiber_meta w16_b13 {w16_b13 if w16_b13 is not None else -1}",
        f"c fiber_meta ctz_e12_max {ctz_e12_max if ctz_e12_max is not None else -1}",
        f"c fiber_meta hw_e15_max {max(hw_e15_set) if hw_e15_set else -1}",
        f"c fiber_meta w17_xor4 {w17_xor4}",
        # Core 6-word cap tuple (role=cut)
        fmt_word("AL14", vm["AL"]["14"], "cut"),
        fmt_word("AR14", vm["AR"]["14"], "cut"),
        fmt_word("AL15", vm["AL"]["15"], "cut"),
        fmt_word("AR15", vm["AR"]["15"], "cut"),
        fmt_word("AL16", vm["AL"]["16"], "cut"),
        fmt_word("AR16", vm["AR"]["16"], "cut"),
        # Remaining w14 & E15 fiber words (role=free)
        fmt_word("AL17", vm["AL"]["17"], "free"),
        fmt_word("EL15", vm["EL"]["15"], "free"),
        fmt_word("ER15", vm["ER"]["15"], "free"),
        fmt_word("EL16", vm["EL"]["16"], "free"),
        fmt_word("ER16", vm["ER"]["16"], "free"),
        fmt_word("EL17", vm["EL"]["17"], "free"),
        fmt_word("ER17", vm["ER"]["17"], "free"),
        fmt_word("WL17", vm["WL"]["17"], "free"),
        # W16 & DNA words (role=free)
        fmt_word("WL16", vm["WL"]["16"], "free"),
        fmt_word("WR16", vm["WR"]["16"], "free"),
        fmt_word("AL8", vm["AL"]["8"], "free"),
        fmt_word("AR8", vm["AR"]["8"], "free"),
        fmt_word("AL9", vm["AL"]["9"], "free"),
        fmt_word("AR9", vm["AR"]["9"], "free"),
        fmt_word("AL10", vm["AL"]["10"], "free"),
        fmt_word("AR10", vm["AR"]["10"], "free"),
        fmt_word("AL11", vm["AL"]["11"], "free"),
        fmt_word("AR11", vm["AR"]["11"], "free"),
        fmt_word("EL12", vm["EL"]["12"], "free"),
        fmt_word("ER12", vm["ER"]["12"], "free"),
        fmt_word("EL14", vm["EL"]["14"], "free"),
        fmt_word("ER14", vm["ER"]["14"], "free"),
    ]
    if s17_gvars:
        header_lines.append(fmt_word("S17G", s17_gvars, "free"))

    n_words = sum(1 for ln in header_lines if ln.startswith("c fiber_trunk "))
    raw = args.cnf.read_text()
    out_lines = raw.splitlines()
    p_idx = next(i for i, ln in enumerate(out_lines) if ln.startswith("p cnf "))
    annotated = out_lines[:p_idx] + header_lines + out_lines[p_idx:]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(annotated) + "\n")
    print(f"Wrote {args.out} ({n_words} c fiber_trunk words, {len(header_lines)} fiber lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
