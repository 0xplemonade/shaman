#!/usr/bin/env python3
"""Head-to-head SAT solver benchmark harness (shaman / shaman-plain / cadical / kissat / cms).

Runs one or more DIMACS CNF instances across selected solver configurations and
seeds, reports per-solver SAT/UNSAT/UNKNOWN counts, median solve time, and PAR-2
score, and optionally checks that no two decided solvers disagree on SAT vs UNSAT.

Example:
  python3 tools/bench_solvers.py instances/*.cnf \\
      --configs default,ww-fixed,ww-pruned,plain \\
      --seeds 1-3 --timeout 30 --json bench.json
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO_ROOT = Path(__file__).resolve().parent.parent


def default_shaman() -> str:
    cand = REPO_ROOT / "build" / "shaman"
    return str(cand) if cand.exists() else (shutil.which("shaman") or str(cand))


def default_cadical() -> Optional[str]:
    for cand in (
        REPO_ROOT / "third_party" / "cadical" / "build" / "cadical",
        shutil.which("cadical"),
    ):
        if cand and Path(str(cand)).exists():
            return str(cand)
    return None


def parse_seeds(spec: str) -> List[int]:
    out: List[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out


def build_command(
    config: str,
    cnf: Path,
    seed: int,
    timeout_s: int,
    shaman_bin: str,
    cadical_bin: Optional[str],
    kissat_bin: Optional[str],
    cms_bin: Optional[str],
    presets: Dict[str, dict],
) -> List[str]:
    if config == "plain":
        return [shaman_bin, "--plain", f"--seed={seed}", f"--time={timeout_s}", "-q", str(cnf)]
    if config == "default":
        return [shaman_bin, f"--seed={seed}", f"--time={timeout_s}", "-q", str(cnf)]
    if config == "cadical":
        if not cadical_bin:
            raise FileNotFoundError("cadical binary not found (pass --cadical)")
        return [cadical_bin, "-q", f"--seed={seed}", "-t", str(timeout_s), str(cnf)]
    if config == "kissat":
        if not kissat_bin:
            raise FileNotFoundError("kissat binary not found (pass --kissat)")
        return [kissat_bin, "-q", f"--seed={seed}", f"--time={timeout_s}", str(cnf)]
    if config == "cms":
        if not cms_bin:
            raise FileNotFoundError("cryptominisat5 binary not found (pass --cms)")
        return [cms_bin, "--verb=0", f"--random={seed}", f"--maxtime={timeout_s}", str(cnf)]
    if config in presets:
        flags = list(presets[config].get("flags", []))
        return [shaman_bin, *flags, f"--seed={seed}", f"--time={timeout_s}", "-q", str(cnf)]
    raise ValueError(
        f"unknown config '{config}'; use default, plain, cadical, kissat, cms, "
        f"or a preset from heuristics/presets.json ({', '.join(sorted(presets))})"
    )


def run_one(cmd: List[str], timeout_s: int) -> Tuple[str, float, int]:
    t0 = time.monotonic()
    try:
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s + 5,
        )
        wall = time.monotonic() - t0
        rc = proc.returncode
        out = proc.stdout
    except subprocess.TimeoutExpired:
        return "UNKNOWN", float(timeout_s), 124

    if rc == 10 or "s SATISFIABLE" in out:
        return "SAT", wall, rc
    if rc == 20 or "s UNSATISFIABLE" in out:
        return "UNSAT", wall, rc
    return "UNKNOWN", wall, rc


def main() -> int:
    ap = argparse.ArgumentParser(description="Head-to-head SAT solver benchmark harness")
    ap.add_argument("cnfs", nargs="+", type=Path, help="One or more DIMACS CNF files")
    ap.add_argument(
        "--configs",
        default="default,ww-fixed,ww-pruned,plain",
        help="Comma-separated configs: default, plain, cadical, kissat, cms, or preset names",
    )
    ap.add_argument("--seeds", default="1-3", help="Seed list/ranges, e.g. 1-3 or 1,2,5")
    ap.add_argument("--timeout", type=int, default=30, help="Per-run timeout in seconds")
    ap.add_argument("--shaman", default=default_shaman(), help="Path to shaman binary")
    ap.add_argument("--cadical", default=default_cadical(), help="Path to stock cadical binary")
    ap.add_argument("--kissat", default=shutil.which("kissat"), help="Path to kissat binary")
    ap.add_argument("--cms", default=shutil.which("cryptominisat5"), help="Path to cryptominisat5 binary")
    ap.add_argument("--json", type=Path, default=None, help="Optional JSON output report path")
    args = ap.parse_args()

    presets_path = REPO_ROOT / "heuristics" / "presets.json"
    presets: Dict[str, dict] = {}
    if presets_path.exists():
        raw = json.loads(presets_path.read_text())
        presets = raw.get("presets", raw) if isinstance(raw, dict) else {}

    configs = [c.strip() for c in args.configs.split(",") if c.strip()]
    seeds = parse_seeds(args.seeds)
    results: List[dict] = []
    disagreements: List[str] = []

    for cnf in args.cnfs:
        if not cnf.exists():
            print(f"error: CNF not found: {cnf}", file=sys.stderr)
            return 2
        seen_statuses = set()
        for cfg in configs:
            for seed in seeds:
                cmd = build_command(
                    cfg, cnf, seed, args.timeout,
                    args.shaman, args.cadical, args.kissat, args.cms, presets,
                )
                status, wall, rc = run_one(cmd, args.timeout)
                par2 = wall if status in ("SAT", "UNSAT") else 2.0 * args.timeout
                if status in ("SAT", "UNSAT"):
                    seen_statuses.add(status)
                results.append({
                    "cnf": str(cnf),
                    "config": cfg,
                    "seed": seed,
                    "status": status,
                    "wall_s": round(wall, 4),
                    "par2_s": round(par2, 4),
                    "rc": rc,
                })
                print(f"{cnf.name:28s}  {cfg:16s}  seed={seed:<3d}  {status:7s}  {wall:7.3f}s")
        if "SAT" in seen_statuses and "UNSAT" in seen_statuses:
            disagreements.append(str(cnf))

    print("\n=== SUMMARY (PAR-2, timeout=%ds) ===" % args.timeout)
    print(f"{'config':18s} {'solved':>8s} {'sat':>5s} {'unsat':>5s} {'median_s':>10s} {'par2_s':>10s}")
    summary: Dict[str, dict] = {}
    for cfg in configs:
        rows = [r for r in results if r["config"] == cfg]
        solved = [r for r in rows if r["status"] in ("SAT", "UNSAT")]
        sat = sum(1 for r in rows if r["status"] == "SAT")
        unsat = sum(1 for r in rows if r["status"] == "UNSAT")
        med = statistics.median([r["wall_s"] for r in solved]) if solved else float("nan")
        par2 = statistics.mean([r["par2_s"] for r in rows]) if rows else float("nan")
        summary[cfg] = {
            "total": len(rows),
            "solved": len(solved),
            "sat": sat,
            "unsat": unsat,
            "median_s": None if not solved else round(med, 4),
            "par2_s": round(par2, 4),
        }
        med_str = f"{med:10.3f}" if solved else f"{'n/a':>10s}"
        print(f"{cfg:18s} {len(solved):>4d}/{len(rows):<3d} {sat:>5d} {unsat:>5d} {med_str} {par2:10.3f}")

    if args.json:
        args.json.write_text(json.dumps({"timeout_s": args.timeout, "summary": summary, "runs": results}, indent=2) + "\n")
        print(f"\nWrote benchmark report to {args.json}")

    if disagreements:
        print(f"\nERROR: SAT/UNSAT disagreement detected on: {disagreements}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
