#!/usr/bin/env python3
"""Multi-solver SAT/UNSAT & witness cross-checker for shaman CNFs.

Cross-checks any DIMACS CNF against multiple independent solvers:
  - shaman        (CaDiCaL + 4-bit pair-domain propagator, optional --audit + build/audit)
  - shaman-plain  (CaDiCaL inside shaman with --plain, zero custom propagator)
  - cadical       (unmodified stock CaDiCaL binary, optional DRAT proof + drat-trim)
  - kissat        (unmodified Kissat binary, optional DRAT proof + drat-trim)
  - z3            (Z3 DIMACS solver, if installed)

Exit codes:
  0: PASS — at least `--min-decided` solvers agreed on SAT/UNSAT, every SAT model satisfied
     every CNF clause (and replay check when requested), and all requested audits/DRAT proofs
     completed cleanly with 0 failures and 0 undecided checks.
  1: FAIL — solver disagreement, invalid SAT model, failed replay, unsound reason clause
     (`NOT implied > 0`), or invalid DRAT proof.
  2: CLI / input file error.
  3: INCONCLUSIVE — no hard error found, but verification was incomplete (fewer than
     `--min-decided` solvers reached a SAT/UNSAT verdict, `audit` had undecided clauses, or a
     requested verifier binary such as `audit` / `drat-trim` was missing).

Usage:
    python3 tools/crosscheck.py instance.cnf --timeout 60 --audit --drat
    python3 tools/crosscheck.py instance.cnf --solvers shaman,shaman-plain,kissat,z3 --timeout 30
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def read_cnf_clauses(cnf: Path) -> tuple[int, list[list[int]]]:
    nvars = 0
    clauses: list[list[int]] = []
    cur: list[int] = []
    with cnf.open() as f:
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("c"):
                continue
            if s.startswith("p "):
                tok = s.split()
                nvars = int(tok[2])
                continue
            for tok in s.split():
                v = int(tok)
                if v == 0:
                    if cur:
                        clauses.append(cur)
                        cur = []
                else:
                    cur.append(v)
    if cur:
        clauses.append(cur)
    return nvars, clauses


def parse_dimacs_model(stdout: str) -> set[int]:
    lits: set[int] = set()
    for ln in stdout.splitlines():
        if ln.startswith("v ") or ln.startswith("V "):
            for tok in ln.split()[1:]:
                try:
                    v = int(tok)
                except ValueError:
                    continue
                if v != 0:
                    lits.add(v)
    return lits


def verify_cnf_model(clauses: list[list[int]], lits: set[int]) -> tuple[bool, int]:
    for idx, cl in enumerate(clauses):
        if not any(lit in lits for lit in cl):
            return False, idx
    return True, -1


def parse_status(stdout: str, rc: int) -> str:
    m = re.search(r"^s\s+(SATISFIABLE|UNSATISFIABLE|UNKNOWN)", stdout, re.M)
    if m:
        return m.group(1)
    if "s SATISFIABLE" in stdout or rc == 10:
        return "SATISFIABLE"
    if "s UNSATISFIABLE" in stdout or rc == 20:
        return "UNSATISFIABLE"
    if re.search(r"^sat\b", stdout, re.M):
        return "SATISFIABLE"
    if re.search(r"^unsat\b", stdout, re.M):
        return "UNSATISFIABLE"
    return "UNKNOWN"


def find_bin(candidates: list[str]) -> str | None:
    for c in candidates:
        p = Path(c)
        if p.is_file() and p.stat().st_mode & 0o111:
            return str(p)
        w = shutil.which(c)
        if w:
            return w
    return None


def run_one(name: str, cmd: list[str], timeout: float) -> tuple[str, int, str, str, float]:
    t0 = time.monotonic()
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        elapsed = round(time.monotonic() - t0, 3)
        st = parse_status(p.stdout, p.returncode)
        return st, p.returncode, p.stdout, p.stderr, elapsed
    except subprocess.TimeoutExpired:
        return "TIMEOUT", -1, "", "timeout", round(time.monotonic() - t0, 3)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cnf", type=Path, help="Input DIMACS CNF file")
    ap.add_argument("--solvers", default="shaman,shaman-plain,cadical,kissat,z3",
                    help="Comma-separated solver list (default: shaman,shaman-plain,cadical,kissat,z3)")
    ap.add_argument("--timeout", type=float, default=60.0, help="Per-solver wall timeout in seconds")
    ap.add_argument("--min-decided", type=int, default=1,
                    help="Minimum number of completing solvers required for PASS (default: 1; fewer -> exit 3 INCONCLUSIVE)")
    ap.add_argument("--audit", action="store_true", help="Dump shaman propagator reasons and audit with build/audit")
    ap.add_argument("--audit-conflicts", type=int, default=100000,
                    help="Per-clause conflict limit passed to build/audit (default: 100000)")
    ap.add_argument("--allow-undecided", action="store_true",
                    help="Do not treat audit undecided clauses as INCONCLUSIVE (still fails on any NOT implied)")
    ap.add_argument("--drat", action="store_true", help="Emit DRAT proof from cadical/kissat and verify via drat-trim")
    ap.add_argument("--shaman-args", default="--expect=replay",
                    help="Extra flags passed to shaman (default: '--expect=replay')")
    ap.add_argument("--json", dest="json_out", type=Path, default=None, help="Optional JSON report output path")
    args = ap.parse_args()

    if not args.cnf.is_file():
        print(f"error: CNF not found: {args.cnf}", file=sys.stderr)
        return 2
    if args.min_decided < 1:
        print("error: --min-decided must be >= 1", file=sys.stderr)
        return 2

    nvars, clauses = read_cnf_clauses(args.cnf)
    print(f"Cross-checking {args.cnf} ({nvars} vars, {len(clauses)} clauses, timeout={args.timeout}s)")

    shaman_bin = find_bin([str(ROOT / "build/shaman"), "shaman"])
    audit_bin = find_bin([str(ROOT / "build/audit"), "audit"])
    cadical_bin = find_bin([str(ROOT / "third_party/cadical/build/cadical"), "cadical"])
    kissat_bin = find_bin(["kissat"])
    z3_bin = find_bin(["z3"])
    drat_trim = find_bin(["drat-trim"])

    requested = [s.strip() for s in args.solvers.split(",") if s.strip()]
    results: dict[str, dict] = {}
    hard_errors: list[str] = []
    inconclusive_reasons: list[str] = []

    if args.audit and "shaman" not in requested:
        inconclusive_reasons.append("--audit requested but 'shaman' is not in --solvers")

    with tempfile.TemporaryDirectory(prefix="shaman_xcheck_") as td:
        tdir = Path(td)
        for solver in requested:
            if solver == "shaman":
                if not shaman_bin:
                    results[solver] = {"status": "SKIPPED", "reason": "build/shaman not found"}
                    if args.audit:
                        inconclusive_reasons.append("--audit requested but build/shaman not found")
                    continue
                extra = args.shaman_args.split() if args.shaman_args.strip() else []
                cmd = [shaman_bin, "--model", f"--time={int(args.timeout)}", *extra]
                reasons_f = tdir / "shaman_reasons.txt"
                if args.audit:
                    cmd.append(f"--audit={reasons_f}")
                cmd.append(str(args.cnf))
                st, rc, out, err, dt = run_one(solver, cmd, args.timeout + 10)
                rec: dict = {"status": st, "exit": rc, "wall_s": dt}
                if st == "SATISFIABLE":
                    lits = parse_dimacs_model(out)
                    ok, bad_idx = verify_cnf_model(clauses, lits)
                    rec["cnf_model_valid"] = ok
                    rec["replay_verified"] = "c replay check: VERIFIED" in out
                    if not ok:
                        hard_errors.append(f"shaman SAT model failed clause #{bad_idx}")
                    if any(a.startswith("--expect=replay") or a == "--expect=collision" for a in extra) and not rec["replay_verified"]:
                        if "c replay check:" in out:
                            hard_errors.append("shaman SAT model failed built-in SHA-256 replay check")
                if args.audit:
                    if not audit_bin:
                        rec["audit"] = "SKIPPED (build/audit not found)"
                        inconclusive_reasons.append("--audit requested but build/audit not found")
                    elif not reasons_f.is_file():
                        rec["audit"] = "SKIPPED (no reason file emitted)"
                        inconclusive_reasons.append("--audit requested but shaman did not write reason file")
                    else:
                        ap_res = subprocess.run(
                            [audit_bin, str(args.cnf), str(reasons_f), "1000000000", str(args.audit_conflicts)],
                            capture_output=True, text=True, timeout=max(30.0, args.timeout),
                        )
                        rec["audit"] = (ap_res.stdout.strip() or ap_res.stderr.strip())
                        rec["audit_exit"] = ap_res.returncode
                        m_aud = re.search(r"(\d+) NOT implied,\s*(\d+) undecided", ap_res.stdout)
                        n_bad = int(m_aud.group(1)) if m_aud else -1
                        n_unk = int(m_aud.group(2)) if m_aud else -1
                        if ap_res.returncode == 1 or n_bad > 0 or (m_aud is None and ap_res.returncode != 0):
                            hard_errors.append(f"shaman reason audit failed: {rec['audit']}")
                        elif ap_res.returncode == 3 or n_unk > 0:
                            if not args.allow_undecided:
                                inconclusive_reasons.append(f"shaman reason audit incomplete ({n_unk} undecided): {rec['audit']}")
                results[solver] = rec

            elif solver == "shaman-plain":
                if not shaman_bin:
                    results[solver] = {"status": "SKIPPED", "reason": "build/shaman not found"}
                    continue
                cmd = [shaman_bin, "--plain", "--expect=replay", "--model", f"--time={int(args.timeout)}", str(args.cnf)]
                st, rc, out, err, dt = run_one(solver, cmd, args.timeout + 10)
                rec = {"status": st, "exit": rc, "wall_s": dt}
                if st == "SATISFIABLE":
                    ok, bad_idx = verify_cnf_model(clauses, parse_dimacs_model(out))
                    rec["cnf_model_valid"] = ok
                    if not ok:
                        hard_errors.append(f"shaman-plain SAT model failed clause #{bad_idx}")
                results[solver] = rec

            elif solver == "cadical":
                if not cadical_bin:
                    results[solver] = {"status": "SKIPPED", "reason": "cadical not in PATH or third_party/cadical/build"}
                    continue
                proof_f = tdir / "cadical.drat"
                cmd = [cadical_bin, "-t", str(int(args.timeout)), str(args.cnf)]
                if args.drat:
                    cmd.append(str(proof_f))
                st, rc, out, err, dt = run_one(solver, cmd, args.timeout + 10)
                rec = {"status": st, "exit": rc, "wall_s": dt}
                if st == "SATISFIABLE":
                    ok, bad_idx = verify_cnf_model(clauses, parse_dimacs_model(out))
                    rec["cnf_model_valid"] = ok
                    if not ok:
                        hard_errors.append(f"cadical SAT model failed clause #{bad_idx}")
                elif st == "UNSATISFIABLE" and args.drat:
                    if not proof_f.is_file():
                        rec["drat_verified"] = False
                        hard_errors.append("cadical UNSAT did not emit requested DRAT proof file")
                    elif drat_trim:
                        dt_p = subprocess.run([drat_trim, str(args.cnf), str(proof_f)],
                                              capture_output=True, text=True, timeout=max(60.0, args.timeout))
                        rec["drat_verified"] = ("s VERIFIED" in dt_p.stdout) and (dt_p.returncode == 0)
                        if not rec["drat_verified"]:
                            hard_errors.append("cadical DRAT proof failed drat-trim verification")
                    else:
                        rec["drat_verified"] = "SKIPPED (drat-trim not installed)"
                        inconclusive_reasons.append("--drat requested for cadical UNSAT but drat-trim not installed")
                results[solver] = rec

            elif solver == "kissat":
                if not kissat_bin:
                    results[solver] = {"status": "SKIPPED", "reason": "kissat not found in PATH"}
                    continue
                proof_f = tdir / "kissat.drat"
                cmd = [kissat_bin, f"--time={int(args.timeout)}", str(args.cnf)]
                if args.drat:
                    cmd.append(str(proof_f))
                st, rc, out, err, dt = run_one(solver, cmd, args.timeout + 10)
                rec = {"status": st, "exit": rc, "wall_s": dt}
                if st == "SATISFIABLE":
                    ok, bad_idx = verify_cnf_model(clauses, parse_dimacs_model(out))
                    rec["cnf_model_valid"] = ok
                    if not ok:
                        hard_errors.append(f"kissat SAT model failed clause #{bad_idx}")
                elif st == "UNSATISFIABLE" and args.drat:
                    if not proof_f.is_file():
                        rec["drat_verified"] = False
                        hard_errors.append("kissat UNSAT did not emit requested DRAT proof file")
                    elif drat_trim:
                        dt_p = subprocess.run([drat_trim, str(args.cnf), str(proof_f)],
                                              capture_output=True, text=True, timeout=max(60.0, args.timeout))
                        rec["drat_verified"] = ("s VERIFIED" in dt_p.stdout) and (dt_p.returncode == 0)
                        if not rec["drat_verified"]:
                            hard_errors.append("kissat DRAT proof failed drat-trim verification")
                    else:
                        rec["drat_verified"] = "SKIPPED (drat-trim not installed)"
                        inconclusive_reasons.append("--drat requested for kissat UNSAT but drat-trim not installed")
                results[solver] = rec

            elif solver == "z3":
                if not z3_bin:
                    results[solver] = {"status": "SKIPPED", "reason": "z3 not found in PATH"}
                    continue
                cmd = [z3_bin, f"-T:{int(args.timeout)}", "-dimacs", str(args.cnf)]
                st, rc, out, err, dt = run_one(solver, cmd, args.timeout + 10)
                rec = {"status": st, "exit": rc, "wall_s": dt}
                if st == "SATISFIABLE":
                    lits = set()
                    for ln in out.splitlines():
                        s = ln.strip()
                        if not s or s.startswith(("sat", "unsat", "unknown", "c")):
                            continue
                        for tok in s.split():
                            if re.fullmatch(r"-?\d+", tok) and tok != "0":
                                lits.add(int(tok))
                    if lits:
                        ok, bad_idx = verify_cnf_model(clauses, lits)
                        rec["cnf_model_valid"] = ok
                        if not ok:
                            hard_errors.append(f"z3 SAT model failed clause #{bad_idx}")
                    else:
                        rec["cnf_model_valid"] = False
                        hard_errors.append("z3 reported SATISFIABLE without a DIMACS model")
                results[solver] = rec
            else:
                results[solver] = {"status": "SKIPPED", "reason": f"unknown solver {solver!r}"}

    decided = {k: v["status"] for k, v in results.items() if v["status"] in ("SATISFIABLE", "UNSATISFIABLE")}
    unique_verdicts = set(decided.values())
    if len(unique_verdicts) > 1:
        hard_errors.append(f"SOLVER DISAGREEMENT DETECTED: {decided}")
    elif len(decided) < args.min_decided:
        inconclusive_reasons.append(
            f"only {len(decided)} solver(s) reached a SAT/UNSAT verdict (required --min-decided={args.min_decided})"
        )

    for k, v in results.items():
        print(f"  {k:14s}: {json.dumps(v)}")

    verdict = "FAIL" if hard_errors else ("INCONCLUSIVE" if inconclusive_reasons else "PASS")
    consensus = (
        next(iter(unique_verdicts))
        if len(unique_verdicts) == 1
        else ("DISAGREEMENT" if len(unique_verdicts) > 1 else "UNDECIDED")
    )
    report = {
        "cnf": str(args.cnf),
        "nvars": nvars,
        "nclauses": len(clauses),
        "verdict": verdict,
        "consensus": consensus,
        "decided_count": len(decided),
        "results": results,
        "errors": hard_errors,
        "inconclusive": inconclusive_reasons,
    }
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2) + "\n")

    if hard_errors:
        print("\n[FAIL] CROSS-CHECK FAILED:", file=sys.stderr)
        for e in hard_errors:
            print(f"  - {e}", file=sys.stderr)
        return 1

    if inconclusive_reasons:
        print(f"\n[INCONCLUSIVE] Cross-check incomplete (consensus={consensus}, {len(decided)} decided):", file=sys.stderr)
        for r in inconclusive_reasons:
            print(f"  - {r}", file=sys.stderr)
        return 3

    print(f"\n[PASS] Cross-check consensus: {consensus} ({len(decided)} solver(s) agreed, 0 errors, 0 incomplete checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
