#!/usr/bin/env python3
"""Bijective dead-prefix pruner (`c first_step <S0>`) for semi-free-start SHA-256 CNFs.

For a semi-free-start collision instance (`entry: "free"`, `full_collision == 0`) whose
message words W[0..S0-1] are identical across both lanes and whose internal state S_{S0}
(registers A[S0..S0+3], E[S0..S0+3]) is equal across both lanes, compression steps 0..S0-1
are invertible given W[0..S0-1] and uniquely recover the shared chaining value CV.

This tool strips all variables and clauses strictly belonging to compression steps 0..S0-1,
compactly renumbers the remaining variables 1..N while keeping every 32-bit named block
contiguous, and writes `c first_step <S0>` so `shaman` builds the pruned model and rewinds
steps S0-1..0 during SHA-256 replay verification.
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

DEAD_STEP_STEMS = {
    "sigma0", "sigma1", "if", "maj", "T", "K",
    "add.T.r0", "add.T.r1", "add.E.r0", "add.A.r0", "add.A.r1",
    "Dsigma0", "Dsigma1", "Dif", "Dmaj", "DT", "DK",
    "Dadd.T.r0", "Dadd.T.r1", "Dadd.E.r0", "Dadd.A.r0", "Dadd.A.r1",
}
DEAD_STATE_STEMS = {"A", "E", "DA", "DE"}
DEAD_SPECIAL_BLOCKS = {
    "cv_f", "cv_g",
    "hash0_f", "hash0_g", "hash1_f", "hash1_g", "hash2_f", "hash2_g", "hash3_f", "hash3_g",
    "hash4_f", "hash4_g", "hash5_f", "hash5_g", "hash6_f", "hash6_g", "hash7_f", "hash7_g",
}


def prune_cnf(
    in_cnf: Path,
    out_cnf: Path,
    first_step: int,
    in_side: Path | None = None,
    out_side: Path | None = None,
) -> dict:
    if first_step < 1:
        raise ValueError(f"first_step must be >= 1, got {first_step}")
    t0 = time.monotonic()
    lines = in_cnf.read_text().splitlines()

    names: dict[str, int] = {}
    orig_nvars = 0
    raw_clauses: list[list[int]] = []
    other_comments: list[str] = []

    for ln in lines:
        if not ln:
            continue
        if ln.startswith("p cnf "):
            orig_nvars = int(ln.split()[2])
        elif ln.startswith("c "):
            tok = ln.split()
            if len(tok) == 3 and tok[2].isdigit():
                names[tok[1]] = int(tok[2])
            elif not ln.startswith("c p show "):
                other_comments.append(ln)
        else:
            lits = [int(x) for x in ln.split() if x != "0"]
            if lits:
                raw_clauses.append(lits)

    if names.get("full_collision", 1) != 0:
        raise ValueError("Input CNF is not a semi-free-start instance (expected 'c full_collision 0')")

    dead_vars: set[int] = set()
    kept_names: dict[str, int] = {}

    for nm, base in names.items():
        if nm in ("order", "state_steps", "full_collision", "first_step"):
            kept_names[nm] = base
            continue
        if nm == "zero_g":
            kept_names[nm] = base
            continue
        if nm in DEAD_SPECIAL_BLOCKS:
            width = 256 if nm.startswith("cv_") else 32
            for j in range(width):
                dead_vars.add(base + j)
            continue
        m = re.match(r"^(.+)_(\d+)_([fg])$", nm)
        if not m:
            kept_names[nm] = base
            continue
        stem, idx_s = m.group(1), int(m.group(2))
        is_dead = (
            (stem in DEAD_STEP_STEMS and idx_s < first_step)
            or (stem in DEAD_STATE_STEMS and idx_s < first_step)
        )
        if is_dead:
            for j in range(32):
                dead_vars.add(base + j)
        else:
            kept_names[nm] = base

    kept_clauses = [cl for cl in raw_clauses if not any(abs(lit) in dead_vars for lit in cl)]

    used_vars: set[int] = set()
    for cl in kept_clauses:
        for lit in cl:
            used_vars.add(abs(lit))

    vmap: dict[int, int] = {}
    next_v = 1
    new_names: dict[str, int] = {}

    for nm, base in sorted(kept_names.items(), key=lambda kv: (kv[1], kv[0])):
        if nm in ("order", "state_steps", "full_collision", "first_step"):
            new_names[nm] = base
            continue
        if nm == "zero_g":
            if base in vmap:
                new_names[nm] = vmap[base]
            else:
                vmap[base] = next_v
                new_names[nm] = next_v
                next_v += 1
            continue
        if re.match(r"^.+_\d+_[fg]$", nm):
            if base in vmap:
                new_names[nm] = vmap[base]
                continue
            new_base = next_v
            for j in range(32):
                vmap[base + j] = next_v
                next_v += 1
            new_names[nm] = new_base
        else:
            new_names[nm] = base

    for v in sorted(used_vars):
        if v not in vmap:
            vmap[v] = next_v
            next_v += 1

    new_nvars = next_v - 1
    new_names["first_step"] = first_step

    out_lines = [f"p cnf {new_nvars} {len(kept_clauses)}"]
    for cl in kept_clauses:
        out_lines.append(" ".join(str(vmap[lit] if lit > 0 else -vmap[-lit]) for lit in cl) + " 0")
    for nm, val in sorted(new_names.items()):
        out_lines.append(f"c {nm} {val}")
    out_lines.extend(other_comments)
    out_cnf.write_text("\n".join(out_lines) + "\n")

    if in_side is not None and out_side is not None:
        side = json.loads(in_side.read_text())
        side["first_step"] = first_step
        side["names"] = {k: new_names[k] for k in side.get("names", {}) if k in new_names}
        out_side.write_text(json.dumps(side, indent=2) + "\n")

    return {
        "orig_vars": orig_nvars,
        "new_vars": new_nvars,
        "orig_clauses": len(raw_clauses),
        "new_clauses": len(kept_clauses),
        "first_step": first_step,
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_cnf", type=Path)
    ap.add_argument("output_cnf", type=Path)
    ap.add_argument("--first-step", type=int, required=True, help="First active compression step S0 (>= 1)")
    ap.add_argument("--in-side", type=Path, default=None, help="Optional input pairspec .cnf.json sidecar")
    ap.add_argument("--out-side", type=Path, default=None, help="Optional output pairspec .cnf.json sidecar")
    args = ap.parse_args()
    st = prune_cnf(args.input_cnf, args.output_cnf, args.first_step, args.in_side, args.out_side)
    print(
        f"pruned first_step={st['first_step']}: "
        f"vars {st['orig_vars']} -> {st['new_vars']} ({st['new_vars'] - st['orig_vars']}), "
        f"clauses {st['orig_clauses']} -> {st['new_clauses']} ({st['new_clauses'] - st['orig_clauses']}) "
        f"in {st['elapsed_s']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
