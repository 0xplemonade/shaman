#!/usr/bin/env python3
"""shamagic -- auto-CNF compiler, dead-prefix pruner, runner, and verifier for shaman.

Wraps tools/pairspec.py and tools/prune_firststep.py into a single command-line workflow:
  shamagic.py presets
  shamagic.py build   SPEC.json OUT.cnf [--first-step S0]
  shamagic.py prune   IN.cnf OUT.cnf --first-step S0 [--in-side ...] [--out-side ...]
  shamagic.py run     SPEC.json OUT_DIR [--preset NAME] [--first-step S0] [--cpu S] [--core C] [-- SHAMAN_ARGS...]
  shamagic.py replay  SPEC.json INSTANCE.cnf MODEL.log
  shamagic.py factory SPEC.json OUT_DIR --seeds LO-HI --jobs N --cpu S [-- SHAMAN_ARGS...]
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import pairspec as ps  # noqa: E402
import prune_firststep as pf  # noqa: E402


PRESETS_PATH = ROOT / "heuristics/presets.json"


def load_presets() -> dict[str, dict]:
    if not PRESETS_PATH.exists():
        return {}
    return json.loads(PRESETS_PATH.read_text())


def cmd_presets() -> int:
    presets = load_presets()
    for name, info in presets.items():
        flags = " ".join(info.get("flags", [])) or "(default)"
        print(f"  {name:14s}  {flags}\n{'':18s}{info.get('description', '')}")
    return 0


def cmd_build(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="shamagic build", description="Compile a JSON spec into a shaman-ready CNF")
    ap.add_argument("spec", type=Path)
    ap.add_argument("out_cnf", type=Path)
    ap.add_argument("--first-step", type=int, default=0,
                    help="Optional S0 >= 1: bijectively prune dead prefix compression steps 0..S0-1")
    args = ap.parse_args(argv)

    spec = ps.load_spec(args.spec)
    if args.first_step <= 0:
        side = ps.build(spec, args.out_cnf)
        print(json.dumps({"cnf": str(args.out_cnf), "base": side["base"], "extra": side["extra"]}))
        return 0

    raw_cnf = args.out_cnf.with_suffix(".raw.cnf")
    raw_side = raw_cnf.with_suffix(".cnf.json")
    out_side = args.out_cnf.with_suffix(".cnf.json")
    ps.build(spec, raw_cnf)
    st = pf.prune_cnf(raw_cnf, args.out_cnf, args.first_step, in_side=raw_side, out_side=out_side)
    raw_cnf.unlink(missing_ok=True)
    raw_side.unlink(missing_ok=True)
    print(json.dumps({"cnf": str(args.out_cnf), "pruned": st}))
    return 0


def cmd_prune(argv: list[str]) -> int:
    sys.argv = ["prune_firststep.py"] + argv
    return pf.main()


def cmd_run(argv: list[str]) -> int:
    # Split optional `-- SHAMAN_ARGS...`
    if "--" in argv:
        idx = argv.index("--")
        head, extra = argv[:idx], argv[idx + 1:]
    else:
        head, extra = argv, []

    ap = argparse.ArgumentParser(prog="shamagic run", description="Build (and optionally prune) a spec and solve with shaman")
    ap.add_argument("spec", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--preset", default=None, help="Named heuristic preset from heuristics/presets.json")
    ap.add_argument("--first-step", type=int, default=0,
                    help="Optional S0 >= 1: bijectively prune dead prefix steps 0..S0-1 before solving")
    ap.add_argument("--cpu", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shaman", type=Path, default=ROOT / "build/shaman")
    args, unknown = ap.parse_known_args(head)

    preset_flags: list[str] = []
    if args.preset:
        presets = load_presets()
        if args.preset not in presets:
            print(f"shamagic: unknown preset {args.preset!r} (available: {', '.join(presets)})", file=sys.stderr)
            return 2
        preset_flags = list(presets[args.preset].get("flags", []))

    if args.first_step <= 0:
        # Delegate directly to pairspec.py run for full standard reporting & replay
        ps_args = [str(args.spec), str(args.out_dir), "--cpu", str(args.cpu), *unknown]
        all_extra = [*preset_flags, *extra]
        if all_extra:
            ps_args += ["--", *all_extra]
        sys.argv = [str(TOOLS / "pairspec.py"), "run"] + ps_args
        return ps.main()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_cnf = args.out_dir / "instance_raw.cnf"
    cnf = args.out_dir / "instance.cnf"
    raw_side = args.out_dir / "instance_raw.cnf.json"
    side = args.out_dir / "instance.cnf.json"
    log = args.out_dir / "shaman.log"

    spec = ps.load_spec(args.spec)
    ps.build(spec, raw_cnf)
    st = pf.prune_cnf(raw_cnf, cnf, args.first_step, in_side=raw_side, out_side=side)
    raw_cnf.unlink(missing_ok=True)
    raw_side.unlink(missing_ok=True)

    cmd = [
        str(args.shaman),
        "--expect=replay",
        "--model",
        f"--seed={args.seed}",
        f"--cpu-time={args.cpu}",
        *preset_flags,
        *unknown,
        *extra,
        str(cnf),
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 3)
    log.write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""))
    status = (re.search(r"^s (\S+)", proc.stdout, re.M) or [None, "UNKNOWN"])[1]
    verified = "c replay check: VERIFIED" in proc.stdout
    summary = {
        "status": status,
        "exit": proc.returncode,
        "verified": verified,
        "wall_s": wall,
        "pruned": st,
        "log": str(log),
    }
    (args.out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return 0 if (proc.returncode in (10, 20) and (proc.returncode != 10 or verified)) else proc.returncode


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__.strip())
        return 0
    sub, rest = argv[0], argv[1:]
    if sub == "presets":
        return cmd_presets()
    if sub == "build":
        return cmd_build(rest)
    if sub == "prune":
        return cmd_prune(rest)
    if sub == "run":
        return cmd_run(rest)
    if sub in ("replay", "factory", "show"):
        sys.argv = [str(TOOLS / "pairspec.py"), sub] + rest
        return ps.main()
    print(f"shamagic: unknown command {sub!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
