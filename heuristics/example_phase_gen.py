#!/usr/bin/env python3
"""Example zero-C++ heuristic generator for shaman (`--phases=FILE` / `--decide-phases=FILE`).

Reads the `c <name> <base_var>` symbol table of any Nejati/shamagic CNF and emits a phase-bias
file biasing open XOR-difference variables (`DW_*`, `DA_*`, `DE_*`) toward zero difference
(sparse differential trail bias), optionally restricting to a step window `[step_lo, step_hi]`.

Usage:
    python3 heuristics/example_phase_gen.py instance.cnf phases.txt --regs W,A,E --step-lo 5 --step-hi 20
    build/shaman --phases=phases.txt --ww-decide=2 instance.cnf
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def parse_names(cnf_path: Path) -> dict[str, int]:
    names: dict[str, int] = {}
    with cnf_path.open() as f:
        for line in f:
            if line.startswith("c "):
                parts = line.split()
                if len(parts) == 3 and parts[2].isdigit():
                    names[parts[1]] = int(parts[2])
    return names


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cnf", type=Path, help="Input DIMACS CNF with Nejati comment names")
    ap.add_argument("out_phases", type=Path, help="Output literal list for shaman --phases / --decide-phases")
    ap.add_argument("--regs", default="W,A,E", help="Comma-separated registers to bias (subset of W,A,E)")
    ap.add_argument("--step-lo", type=int, default=-4, help="Minimum SHA-256 step index (inclusive)")
    ap.add_argument("--step-hi", type=int, default=63, help="Maximum SHA-256 step index (inclusive)")
    ap.add_argument("--polarity", choices=("zero", "one"), default="zero",
                    help="Preferred XOR-difference polarity: 'zero' (sparse '-') or 'one' (active 'x')")
    args = ap.parse_args()

    regs = {r.strip().upper() for r in args.regs.split(",") if r.strip()}
    names = parse_names(args.cnf)
    sign = -1 if args.polarity == "zero" else 1

    lits: list[int] = []
    pat = re.compile(r"^D([AEW])_(\d+)_g$")
    for key, base in sorted(names.items()):
        m = pat.match(key)
        if not m:
            continue
        reg, idx = m.group(1), int(m.group(2))
        if reg not in regs:
            continue
        step = idx if reg == "W" else idx - 4
        if args.step_lo <= step <= args.step_hi:
            for bit in range(32):
                lits.append(sign * (base + bit))

    args.out_phases.write_text(" ".join(str(x) for x in lits) + "\n")
    print(f"wrote {len(lits)} phase hints ({args.polarity} diff bias) to {args.out_phases}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
