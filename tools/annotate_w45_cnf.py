#!/usr/bin/env python3
"""
Annotate a Wave-45 Stage-A DIMACS CNF with `c fiber_trunk` and `c fiber_meta`
comments for shaman's v1 Fiber Oracle ABI.

- Declares 7 core trunk words (AL17, AL16, AR16, EL17, ER17, EL16, ER16) as `role=cut`.
- Declares cap/fiber & DNA words (EL15, ER15, AL14, AR14, AL15, AR15, WL17,
  AL8..11, AR8..11, AL12, AR12, EL12, ER12, EL14, ER14, S17G) as `role=free`.
- Does NOT alter `p cnf`, variables, or clauses at all (comments only).
  Without `--fiber-plugin`, shaman ignores `c fiber_*` comments completely.

Credits: Dariia Porechna (@dariolina, Yukon ef0e26f8-c821-488c-9326-8eaf0b223028),
         Lamb (@lamb356), CyberAxe (@Jbenisek).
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cnf", type=Path, required=True)
    ap.add_argument("--meta", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    meta = json.loads(args.meta.read_text())
    vm = meta["vars"]
    s17_gvars = meta.get("s17_ge_2k_v2", {}).get("g_vars", [])
    assert len(s17_gvars) <= 32

    header_lines = [
        f"c fiber_meta schema w45_v65_v1",
        f"c fiber_meta target {meta.get('target', 'unknown')}",
        f"c fiber_meta cohort {meta.get('cohort', 'W45')}",
        f"c fiber_meta hw_a14_min {meta.get('hw_a14_min', 2)}",
        f"c fiber_meta hw_a14_max {meta.get('hw_a14_max', 3)}",
        f"c fiber_meta hw_e14_max {meta.get('hw_e14_max', 1)}",
        f"c fiber_meta max_he12 {meta.get('max_he12', 10)}",
        f"c fiber_meta min_e12_00 {meta.get('min_e12_00', 14)}",
        f"c fiber_meta hw_e16_max {meta.get('hw_e16_max', 5)}",
        # Core 7-word trunk (role=cut)
        fmt_word("AL17", vm["AL"]["17"], "cut"),
        fmt_word("AL16", vm["AL"]["16"], "cut"),
        fmt_word("AR16", vm["AR"]["16"], "cut"),
        fmt_word("EL17", vm["EL"]["17"], "cut"),
        fmt_word("ER17", vm["ER"]["17"], "cut"),
        fmt_word("EL16", vm["EL"]["16"], "cut"),
        fmt_word("ER16", vm["ER"]["16"], "cut"),
        # E15 fiber words (role=free) — targeted by E15-only diversity kick
        fmt_word("EL15", vm["EL"]["15"], "free"),
        fmt_word("ER15", vm["ER"]["15"], "free"),
        # Remaining w14 cap words (role=free)
        fmt_word("AL14", vm["AL"]["14"], "free"),
        fmt_word("AR14", vm["AR"]["14"], "free"),
        fmt_word("AL15", vm["AL"]["15"], "free"),
        fmt_word("AR15", vm["AR"]["15"], "free"),
        fmt_word("WL17", vm["WL"]["17"], "free"),
        # DNA check words (role=free)
        fmt_word("AL8", vm["AL"]["8"], "free"),
        fmt_word("AR8", vm["AR"]["8"], "free"),
        fmt_word("AL9", vm["AL"]["9"], "free"),
        fmt_word("AR9", vm["AR"]["9"], "free"),
        fmt_word("AL10", vm["AL"]["10"], "free"),
        fmt_word("AR10", vm["AR"]["10"], "free"),
        fmt_word("AL11", vm["AL"]["11"], "free"),
        fmt_word("AR11", vm["AR"]["11"], "free"),
        fmt_word("AL12", vm["AL"]["12"], "free"),
        fmt_word("AR12", vm["AR"]["12"], "free"),
        fmt_word("EL12", vm["EL"]["12"], "free"),
        fmt_word("ER12", vm["ER"]["12"], "free"),
        fmt_word("EL14", vm["EL"]["14"], "free"),
        fmt_word("ER14", vm["ER"]["14"], "free"),
    ]
    if s17_gvars:
        header_lines.append(fmt_word("S17G", s17_gvars, "free"))

    # Trigger 0 fires when core 7-word trunk is complete (optional; plugin can ignore).
    # Keep zero triggers by default so Tier-0 adds zero overhead unless needed.
    n_words = sum(1 for ln in header_lines if ln.startswith("c fiber_trunk "))
    raw = args.cnf.read_text()
    out_lines = raw.splitlines()
    # Place fiber comments immediately before `p cnf`.
    p_idx = next(i for i, ln in enumerate(out_lines) if ln.startswith("p cnf "))
    annotated = out_lines[:p_idx] + header_lines + out_lines[p_idx:]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(annotated) + "\n")
    print(f"Wrote {args.out} ({n_words} c fiber_trunk words, {len(header_lines)} fiber lines)")


if __name__ == "__main__":
    main()
