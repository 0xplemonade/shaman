#!/usr/bin/env python3
"""shamagic -- auto-CNF compiler, dead-prefix pruner, runner, and verifier for shaman.

Wraps tools/pairspec.py and tools/prune_firststep.py into a single command-line workflow:
  shamagic.py presets
  shamagic.py build   SPEC.json OUT.cnf [--first-step S0] [--encoder PATH]
  shamagic.py prune   IN.cnf OUT.cnf --first-step S0 [--in-side ...] [--out-side ...] [--in-assume ...] [--out-assume ...]
  shamagic.py run     SPEC.json OUT_DIR [--preset NAME] [--first-step S0] [--cpu S] [--seed N] [--core C] [--shaman PATH] [-- SHAMAN_ARGS...]
  shamagic.py replay  SPEC.json INSTANCE.cnf MODEL.log
  shamagic.py factory SPEC.json OUT_DIR --seeds LO-HI --jobs N --cpu S [--preset NAME] [--allow-open] [--shaman PATH] [-- SHAMAN_ARGS...]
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


def resolve_preset_flags(preset_name: str | None) -> list[str] | None:
    if not preset_name:
        return []
    presets = load_presets()
    if preset_name not in presets:
        print(f"shamagic: unknown preset {preset_name!r} (available: {', '.join(presets)})", file=sys.stderr)
        return None
    return list(presets[preset_name].get("flags", []))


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
    ap.add_argument("--encoder", type=Path, default=None, help="Optional custom Nejati encoder binary path")
    args = ap.parse_args(argv)

    spec = ps.load_spec(args.spec)
    enc = str(args.encoder) if args.encoder else None
    if args.first_step <= 0:
        side = ps.build(spec, args.out_cnf, encoder=enc)
        print(json.dumps({"cnf": str(args.out_cnf), "base": side["base"], "extra": side["extra"],
                          "assumptions": len(side.get("assume", []))}))
        return 0

    raw_cnf = args.out_cnf.with_suffix(".raw.cnf")
    raw_side = Path(str(raw_cnf) + ".json")
    raw_assume = Path(str(raw_cnf) + ".assume")
    out_side = Path(str(args.out_cnf) + ".json")
    out_assume = Path(str(args.out_cnf) + ".assume")
    ps.build(spec, raw_cnf, encoder=enc)
    try:
        st = pf.prune_cnf(
            raw_cnf, args.out_cnf, args.first_step,
            in_side=raw_side, out_side=out_side,
            in_assume=raw_assume if raw_assume.is_file() else None,
            out_assume=out_assume,
            spec_data=spec.data,
        )
    except ValueError as e:
        print(f"shamagic: {e}", file=sys.stderr)
        return 2
    finally:
        raw_cnf.unlink(missing_ok=True)
        raw_side.unlink(missing_ok=True)
        raw_assume.unlink(missing_ok=True)
        raw_cnf.with_suffix(".diffpath.txt").unlink(missing_ok=True)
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
    ap.add_argument("--core", type=int, default=None)
    ap.add_argument("--encoder", type=Path, default=None)
    ap.add_argument("--shaman", type=Path, default=ROOT / "build/shaman")
    args, unknown = ap.parse_known_args(head)

    preset_flags = resolve_preset_flags(args.preset)
    if preset_flags is None:
        return 2

    all_extra = [*preset_flags, *extra]

    if args.first_step <= 0:
        # Delegate directly to pairspec.py run, forwarding ALL parsed flags (--seed, --shaman, --core, --encoder, --cpu)!
        ps_args = [
            str(args.spec),
            str(args.out_dir),
            "--cpu", str(args.cpu),
            "--seed", str(args.seed),
            "--shaman", str(args.shaman),
        ]
        if args.core is not None:
            ps_args += ["--core", str(args.core)]
        if args.encoder is not None:
            ps_args += ["--encoder", str(args.encoder)]
        ps_args += unknown
        if all_extra:
            ps_args += ["--", *all_extra]
        sys.argv = [str(TOOLS / "pairspec.py"), "run"] + ps_args
        return ps.main()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    raw_cnf = args.out_dir / "instance_raw.cnf"
    cnf = args.out_dir / "instance.cnf"
    raw_side = Path(str(raw_cnf) + ".json")
    raw_assume = Path(str(raw_cnf) + ".assume")
    side_path = Path(str(cnf) + ".json")
    assume_path = Path(str(cnf) + ".assume")
    log = args.out_dir / "shaman.log"

    spec = ps.load_spec(args.spec)
    enc = str(args.encoder) if args.encoder else None
    ps.build(spec, raw_cnf, encoder=enc)
    try:
        st = pf.prune_cnf(
            raw_cnf, cnf, args.first_step,
            in_side=raw_side, out_side=side_path,
            in_assume=raw_assume if raw_assume.is_file() else None,
            out_assume=assume_path,
            spec_data=spec.data,
        )
    except ValueError as e:
        print(f"shamagic: {e}", file=sys.stderr)
        return 2
    finally:
        raw_cnf.unlink(missing_ok=True)
        raw_side.unlink(missing_ok=True)
        raw_assume.unlink(missing_ok=True)
        raw_cnf.with_suffix(".diffpath.txt").unlink(missing_ok=True)

    pruned_side = json.loads(side_path.read_text())

    cmd = [
        str(args.shaman),
        "--expect=replay",
        "--model",
        f"--seed={args.seed}",
        f"--cpu-time={args.cpu}",
        *all_extra,
        *unknown,
    ]
    if pruned_side.get("assume"):
        if not assume_path.is_file():
            print(f"shamagic: internal error: missing remapped assumption file {assume_path}", file=sys.stderr)
            return 2
        cmd.append(f"--assume={assume_path}")
    cmd.append(str(cnf))
    if args.core is not None:
        cmd = ["taskset", "-c", str(args.core)] + cmd

    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.monotonic() - t0, 3)
    log.write_text(proc.stdout + ("\n" + proc.stderr if proc.stderr else ""))
    status = (re.search(r"^s (\S+)", proc.stdout, re.M) or [None, "UNKNOWN"])[1]
    shaman_replay_ok = "c replay check: VERIFIED" in proc.stdout

    summary: dict = {
        "spec": str(args.spec),
        "status": status,
        "exit": proc.returncode,
        "seed": args.seed,
        "verified": False,
        "shaman_replay_verified": shaman_replay_ok,
        "wall_s": wall,
        "pruned": st,
        "log": str(log),
    }

    if status == "SATISFIABLE":
        try:
            rep = ps.replay(spec, pruned_side, ps.read_model(log))
            summary["replay"] = rep
            summary["replay_verdict"] = bool(rep["verdict"])
            summary["verified"] = bool(shaman_replay_ok and rep["verdict"])
        except (ps.SpecError, ValueError) as e:
            summary["replay_verdict"] = False
            summary["error"] = str(e)
            summary["verified"] = False

    if pruned_side.get("assume"):
        summary["assumptions"] = len(pruned_side["assume"])
        m = re.search(r"^f((?: -?\d+)*) 0$", proc.stdout, re.M)
        if status == "UNSATISFIABLE" and m:
            failed = {int(t) for t in m.group(1).split()}
            groups: dict[str, dict] = {}
            for lit, name, i, j, c in pruned_side["assume"]:
                if lit in failed:
                    g = groups.setdefault(f"{name}_{i}", dict(bits=[], conditions=""))
                    if j not in g["bits"]:
                        g["bits"].append(j)
                        g["conditions"] += c
            summary["failed_conditions"] = groups
            summary["failed_literals"] = len(failed)

    (args.out_dir / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    brief = {k: v for k, v in summary.items() if k != "replay"}
    print(json.dumps(brief, indent=2))
    if status == "SATISFIABLE":
        return 0 if (proc.returncode == 10 and summary["verified"]) else 1
    if status == "UNSATISFIABLE":
        return 0 if proc.returncode == 20 else (proc.returncode or 1)
    return proc.returncode


def cmd_factory(argv: list[str]) -> int:
    # Support optional `--preset NAME` alongside pairspec factory args and `-- SHAMAN_ARGS...`
    if "--" in argv:
        idx = argv.index("--")
        head, extra = argv[:idx], argv[idx + 1:]
    else:
        head, extra = argv, []

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--preset", default=None)
    known, rest = ap.parse_known_args(head)
    preset_flags = resolve_preset_flags(known.preset)
    if preset_flags is None:
        return 2
    all_extra = [*preset_flags, *extra]
    ps_args = rest + (["--", *all_extra] if all_extra else [])
    sys.argv = [str(TOOLS / "pairspec.py"), "factory"] + ps_args
    return ps.main()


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
    if sub == "factory":
        return cmd_factory(rest)
    if sub in ("replay", "show"):
        sys.argv = [str(TOOLS / "pairspec.py"), sub] + rest
        return ps.main()
    print(f"shamagic: unknown command {sub!r}\n\n{__doc__.strip()}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
