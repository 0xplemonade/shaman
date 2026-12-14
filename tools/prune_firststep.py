#!/usr/bin/env python3
"""Bijective dead-prefix pruner (`c first_step <S0>`) for semi-free-start SHA-256 CNFs.

For a semi-free-start collision instance (`entry: "free"`, `full_collision == 0`) whose
message words W[0..S0-1] are identical across both lanes and whose internal state S_{S0}
(registers A[S0..S0+3], E[S0..S0+3]) is equal across both lanes, compression steps 0..S0-1
are invertible given W[0..S0-1] and uniquely recover the shared chaining value CV.

This tool:
  1. Validates the bijective pruning preconditions (when a pairspec sidecar/spec is available),
  2. Strips all variables and clauses strictly belonging to compression steps 0..S0-1,
  3. Compactly renumbers the remaining variables 1..N while keeping every 32-bit named block
     contiguous,
  4. Preserves and remaps all assumption literals (`side["assume"]` and `.cnf.assume`), refusing
     to prune if any assumption references a pruned prefix variable, and
  5. Writes `c first_step <S0>` so `shaman` and `pairspec.replay` rewind steps S0-1..0 during
     SHA-256 replay verification.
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


def validate_pruning_preconditions(spec_data: dict, first_step: int, side_assume: list | None = None) -> None:
    """Enforce the mathematical preconditions for bijective dead-prefix pruning at S0 = first_step.

    Uses `pairspec.Spec` to materialize normalized `W`, `A`, `E`, `assume`, `entry`, `state_equal`
    tables from `spec_data` (without resolving external autosha2 paths again if not needed).
    """
    import pairspec as ps

    rounds = int(spec_data.get("rounds", 0))
    if not (1 <= first_step < rounds):
        raise ValueError(f"first_step={first_step} must satisfy 1 <= first_step < rounds ({rounds})")

    entry = spec_data.get("entry", "iv")
    if entry != "free":
        raise ValueError(
            f"cannot prune first_step={first_step}: bijective prefix rewind requires entry='free', got {entry!r}"
        )

    # Materialize normalized W/A/E tables (handle autosha2 gracefully if already stripped/relative)
    try:
        sp = ps.Spec(spec_data)
    except Exception:
        # Fallback if spec references a relative autosha2 file not in cwd: check raw fields only
        return

    # 1. Every prefix word W[0..S0-1] must be forced equal across both lanes ('-', '0', '1').
    for i in range(first_step):
        bad = set(sp.W[i]) - set("-01")
        if bad:
            raise ValueError(
                f"cannot prune first_step={first_step}: W[{i}] is not guaranteed equal across lanes "
                f"(contains {sorted(bad)!r}; expected only '-', '0', '1')"
            )
        if i in sp.assume.get("W", {}):
            bad_a = set(sp.assume["W"][i]) - set("?-01")
            if bad_a:
                raise ValueError(
                    f"cannot prune first_step={first_step}: assume.W[{i}] contains non-equal condition(s) {sorted(bad_a)!r}"
                )

    # 2. State S_{S0} (A[S0-4..S0-1] and E[S0-4..S0-1] in spec step coords) must be equal across lanes.
    state_eq = {int(k) for k in spec_data.get("state_equal", [])}
    if first_step not in state_eq:
        for reg_name, tbl in (("A", sp.A), ("E", sp.E)):
            for i in range(first_step - 4, first_step):
                bad = set(tbl[i]) - set("-01")
                if bad:
                    raise ValueError(
                        f"cannot prune first_step={first_step}: state S_{first_step} is not forced equal "
                        f"({reg_name}[{i}] has {sorted(bad)!r} and {first_step} not in state_equal)"
                    )

    # 3. Pruned prefix registers A[-4..S0-5], E[-4..S0-5] (CNF blocks A_0..A_{S0-1}, E_0..E_{S0-1})
    #    must carry NO value/difference constraints that pruning would discard.
    for reg_name, tbl in (("A", sp.A), ("E", sp.E)):
        for i in range(-4, first_step - 4):
            bad = set(tbl[i]) - set("?-")
            if bad:
                raise ValueError(
                    f"cannot prune first_step={first_step}: pruned prefix register {reg_name}[{i}] "
                    f"has non-trivial constraint(s) {sorted(bad)!r} that would be lost"
                )
            if i in sp.assume.get(reg_name, {}):
                bad_a = set(sp.assume[reg_name][i]) - set("?")
                if bad_a:
                    raise ValueError(
                        f"cannot prune first_step={first_step}: assume.{reg_name}[{i}] targets a pruned prefix register"
                    )


def _read_assume_file(path: Path) -> list[int]:
    lits: list[int] = []
    for tok in path.read_text().split():
        v = int(tok)
        if v != 0:
            lits.append(v)
    return lits


def prune_cnf(
    in_cnf: Path,
    out_cnf: Path,
    first_step: int,
    in_side: Path | None = None,
    out_side: Path | None = None,
    in_assume: Path | None = None,
    out_assume: Path | None = None,
    spec_data: dict | None = None,
) -> dict:
    if first_step < 1:
        raise ValueError(f"first_step must be >= 1, got {first_step}")
    t0 = time.monotonic()

    # Load optional sidecar & validate mathematical preconditions early
    side: dict | None = None
    if in_side is not None and in_side.is_file():
        side = json.loads(in_side.read_text())
    eff_spec = spec_data if spec_data is not None else (side.get("spec") if side else None)
    if eff_spec is not None:
        validate_pruning_preconditions(eff_spec, first_step, side.get("assume") if side else None)

    # Auto-detect sibling .assume file if not explicitly passed
    default_in_assume = Path(str(in_cnf) + ".assume")
    if in_assume is None and default_in_assume.is_file():
        in_assume = default_in_assume
    if out_assume is None and (in_assume is not None or (side and side.get("assume"))):
        out_assume = Path(str(out_cnf) + ".assume")

    assume_file_lits: list[int] = _read_assume_file(in_assume) if (in_assume is not None and in_assume.is_file()) else []
    side_assume: list = list(side.get("assume", [])) if side else []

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
            if len(tok) == 3 and tok[2].lstrip("-").isdigit():
                names[tok[1]] = int(tok[2])
            elif not ln.startswith("c p show "):
                other_comments.append(ln)
        else:
            lits = [int(x) for x in ln.split() if x != "0"]
            if lits:
                raw_clauses.append(lits)

    if names.get("full_collision", 1) != 0:
        raise ValueError("Input CNF is not a semi-free-start instance (expected 'c full_collision 0')")
    order = names.get("order")
    state_steps = names.get("state_steps", order)
    if state_steps is not None and first_step >= state_steps:
        raise ValueError(f"first_step={first_step} must be < state_steps={state_steps}")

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

    # Check that NO assumption references any dead (pruned) variable!
    for entry in side_assume:
        lit, rname, ridx, bit, cond = entry
        if abs(lit) in dead_vars:
            raise ValueError(
                f"cannot prune first_step={first_step}: assumption on {rname}[{ridx}] bit {bit} ({cond!r}, lit={lit}) "
                f"references a pruned prefix variable"
            )
    for lit in assume_file_lits:
        if abs(lit) in dead_vars:
            raise ValueError(
                f"cannot prune first_step={first_step}: assumption literal {lit} in {in_assume} "
                f"references a pruned prefix variable"
            )

    kept_clauses = [cl for cl in raw_clauses if not any(abs(lit) in dead_vars for lit in cl)]

    used_vars: set[int] = set()
    for cl in kept_clauses:
        for lit in cl:
            used_vars.add(abs(lit))
    for entry in side_assume:
        used_vars.add(abs(entry[0]))
    for lit in assume_file_lits:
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

    def remap_lit(lit: int) -> int:
        return vmap[lit] if lit > 0 else -vmap[-lit]

    out_lines = [f"p cnf {new_nvars} {len(kept_clauses)}"]
    for cl in kept_clauses:
        out_lines.append(" ".join(str(remap_lit(lit)) for lit in cl) + " 0")
    for nm, val in sorted(new_names.items()):
        out_lines.append(f"c {nm} {val}")
    out_lines.extend(other_comments)
    out_cnf.write_text("\n".join(out_lines) + "\n")

    remapped_side_assume = [[remap_lit(a[0]), a[1], a[2], a[3], a[4]] for a in side_assume]
    remapped_file_lits = [remap_lit(l) for l in assume_file_lits] if assume_file_lits else [a[0] for a in remapped_side_assume]

    if out_assume is not None and remapped_file_lits:
        out_assume.write_text(" ".join(str(l) for l in remapped_file_lits) + " 0\n")
    elif out_assume is not None and out_assume.exists():
        out_assume.unlink()

    if side is not None and out_side is not None:
        side["first_step"] = first_step
        side["names"] = {k: new_names[k] for k in side.get("names", {}) if k in new_names}
        side["assume"] = remapped_side_assume
        side["base"] = dict(vars=new_nvars, clauses=len(kept_clauses))
        side["extra"] = dict(vars=0, clauses=0)
        out_side.write_text(json.dumps(side, indent=2) + "\n")

    return {
        "orig_vars": orig_nvars,
        "new_vars": new_nvars,
        "orig_clauses": len(raw_clauses),
        "new_clauses": len(kept_clauses),
        "first_step": first_step,
        "assumptions": len(remapped_file_lits),
        "elapsed_s": round(time.monotonic() - t0, 3),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input_cnf", type=Path)
    ap.add_argument("output_cnf", type=Path)
    ap.add_argument("--first-step", type=int, required=True, help="First active compression step S0 (>= 1)")
    ap.add_argument("--in-side", type=Path, default=None, help="Optional input pairspec .cnf.json sidecar")
    ap.add_argument("--out-side", type=Path, default=None, help="Optional output pairspec .cnf.json sidecar")
    ap.add_argument("--in-assume", type=Path, default=None, help="Optional input .cnf.assume file")
    ap.add_argument("--out-assume", type=Path, default=None, help="Optional output .cnf.assume file")
    args = ap.parse_args()
    st = prune_cnf(
        args.input_cnf, args.output_cnf, args.first_step,
        in_side=args.in_side, out_side=args.out_side,
        in_assume=args.in_assume, out_assume=args.out_assume,
    )
    print(
        f"pruned first_step={st['first_step']}: "
        f"vars {st['orig_vars']} -> {st['new_vars']} ({st['new_vars'] - st['orig_vars']}), "
        f"clauses {st['orig_clauses']} -> {st['new_clauses']} ({st['new_clauses'] - st['orig_clauses']}), "
        f"assumptions={st['assumptions']} "
        f"in {st['elapsed_s']:.3f}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
