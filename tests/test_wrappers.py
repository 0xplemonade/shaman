#!/usr/bin/env python3
"""Regression tests for shamagic.py, prune_firststep.py, pairspec.py, crosscheck.py, and build/audit.

Runs cleanly without the Nejati encoder (suitable for CI), and also exercises build/audit and
build/shaman when built.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import pairspec as ps  # noqa: E402
import prune_firststep as pf  # noqa: E402
import shamagic as sm  # noqa: E402

RESULTS: list[tuple[str, bool]] = []


def check(name: str, cond: bool, detail: object = "") -> None:
    RESULTS.append((name, bool(cond)))
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""), flush=True)


def _make_synthetic_nejati_cnf(
    tmp: Path,
    rounds: int = 16,
    first_step: int = 8,
    assume_w8_bit0_equal: bool = True,
    assume_dead_a0: bool = False,
) -> tuple[Path, Path, Path, dict]:
    """Create a minimal synthetic Nejati-layout CNF + sidecar + .assume file for pruner/wrapper testing."""
    nv = 0
    names: dict[str, int] = {"order": rounds, "state_steps": rounds, "full_collision": 0}

    def alloc_word(nm: str) -> int:
        nonlocal nv
        base = nv + 1
        nv += 32
        names[nm] = base
        return base

    # Allocate prefix + active W, A, E, DW, DA, DE + one dead step stem (T_0_f)
    for i in range(rounds):
        alloc_word(f"W_{i}_f")
        alloc_word(f"W_{i}_g")
        alloc_word(f"DW_{i}_g")
    for k in range(rounds + 4):
        alloc_word(f"A_{k}_f")
        alloc_word(f"A_{k}_g")
        alloc_word(f"DA_{k}_g")
        alloc_word(f"E_{k}_f")
        alloc_word(f"E_{k}_g")
        alloc_word(f"DE_{k}_g")
    alloc_word("T_0_f")

    # Add a clause asserting DW_8_g[0] = True (W8 bit 0 must differ) and a dead-prefix clause on T_0_f[0]
    dw8_b0 = names["DW_8_g"]
    t0_b0 = names["T_0_f"]
    clauses = [[dw8_b0], [t0_b0]]

    spec_data = {
        "rounds": rounds,
        "entry": "free",
        "state_equal": [first_step],
        "words": {
            f"0-{first_step - 1}": "common",
            str(first_step): {"gc": "?" * 31 + "x"},
            f"{first_step + 1}-{rounds - 1}": "free",
        },
    }
    assumed = []
    if assume_w8_bit0_equal:
        spec_data["assume"] = {"W": {str(first_step): "-" * 32}}
        # Add -DW_8_g[0] as assumption (directly contradicting unit clause [DW_8_g[0]])
        assumed.append([-dw8_b0, "W", first_step, 0, "-"])
    if assume_dead_a0:
        a0_b0 = names["A_0_f"]
        spec_data.setdefault("assume", {})["A"] = {"-4": "0" + "?" * 31}
        assumed.append([-a0_b0, "A", -4, 0, "0"])

    cnf = tmp / "syn.cnf"
    side_p = Path(str(cnf) + ".json")
    assume_p = Path(str(cnf) + ".assume")

    lines = [f"p cnf {nv} {len(clauses)}"]
    for cl in clauses:
        lines.append(" ".join(map(str, cl)) + " 0")
    for k, v in sorted(names.items()):
        lines.append(f"c {k} {v}")
    cnf.write_text("\n".join(lines) + "\n")

    side = {
        "spec": spec_data,
        "spec_sha256": "synthetic",
        "rounds": rounds,
        "free_start": True,
        "base": {"vars": nv, "clauses": len(clauses)},
        "extra": {"vars": 0, "clauses": 0},
        "assume": assumed,
        "names": names,
    }
    side_p.write_text(json.dumps(side, indent=2) + "\n")
    if assumed:
        assume_p.write_text(" ".join(str(a[0]) for a in assumed) + " 0\n")
    return cnf, side_p, assume_p, spec_data


def test_pruner_preserves_and_remaps_assumptions(tmp: Path) -> None:
    cnf, side_p, assume_p, spec_data = _make_synthetic_nejati_cnf(tmp, assume_w8_bit0_equal=True)
    out_cnf = tmp / "pruned.cnf"
    out_side = Path(str(out_cnf) + ".json")
    out_assume = Path(str(out_cnf) + ".assume")

    st = pf.prune_cnf(cnf, out_cnf, first_step=8, in_side=side_p, out_side=out_side,
                      in_assume=assume_p, out_assume=out_assume)
    new_side = json.loads(out_side.read_text())
    new_assume_lits = [int(x) for x in out_assume.read_text().split() if x != "0"]
    new_dw8_b0 = new_side["names"]["DW_8_g"]

    # Check the remapped assumption literal is -new_dw8_b0 and contradicts the kept clause [new_dw8_b0]!
    kept_clauses = [
        [int(x) for x in ln.split() if x != "0"]
        for ln in out_cnf.read_text().splitlines()
        if ln and not ln.startswith(("p ", "c "))
    ]
    check(
        "pruner: remaps .cnf.assume and side['assume'] onto new variable numbering",
        st["assumptions"] == 1
        and new_assume_lits == [-new_dw8_b0]
        and new_side["assume"] == [[-new_dw8_b0, "W", 8, 0, "-"]]
        and kept_clauses == [[new_dw8_b0]],
        f"new_dw8={new_dw8_b0}, assume={new_assume_lits}, clauses={kept_clauses}",
    )

    # If build/shaman is present, verify shaman actually returns UNSATISFIABLE on pruned CNF + remapped .assume!
    shaman_bin = ROOT / "build/shaman"
    if shaman_bin.is_file():
        p = subprocess.run(
            [str(shaman_bin), "--plain", f"--assume={out_assume}", str(out_cnf)],
            capture_output=True, text=True,
        )
        check(
            "pruner + shaman: contradictory W8 assumption stays UNSAT after --first-step 8",
            p.returncode == 20 and "s UNSATISFIABLE" in p.stdout,
            f"rc={p.returncode}",
        )


def test_pruner_precondition_guards(tmp: Path) -> None:
    # 1. Assumption on pruned prefix variable must be rejected
    cnf, side_p, assume_p, _ = _make_synthetic_nejati_cnf(
        tmp / "dead_assume", assume_w8_bit0_equal=False, assume_dead_a0=True
    ) if (tmp / "dead_assume").mkdir(exist_ok=True) or True else (None, None, None, None)
    rejected_dead = False
    try:
        pf.prune_cnf(cnf, tmp / "dead_assume/out.cnf", first_step=8, in_side=side_p, out_side=tmp / "dead_assume/out.cnf.json")
    except ValueError as e:
        rejected_dead = "pruned prefix" in str(e)
    check("pruner guard: rejects assumption targeting pruned prefix variable", rejected_dead)

    # 2. entry != "free" must be rejected
    bad_specs = [
        ("entry=iv", {"rounds": 16, "entry": "iv", "state_equal": [8], "words": {"0-7": "common", "8-15": "free"}}),
        ("non-common W0", {"rounds": 16, "entry": "free", "state_equal": [8], "words": {"0": "free", "1-7": "common", "8-15": "free"}}),
        ("missing S8 equality", {"rounds": 16, "entry": "free", "words": {"0-7": "common", "8-15": "free"}}),
        ("value pin on pruned A[-4]", {
            "rounds": 16, "entry": "free", "state_equal": [8],
            "words": {"0-7": "common", "8-15": "free"},
            "rows": {"A": {"-4": "0" + "?" * 31}},
        }),
    ]
    for label, sp in bad_specs:
        ok = False
        try:
            pf.validate_pruning_preconditions(sp, 8)
        except ValueError:
            ok = True
        check(f"pruner guard: rejects invalid precondition ({label})", ok)


def test_shamagic_forwards_seed_and_shaman(tmp: Path) -> None:
    captured: list[list[str]] = []

    def fake_ps_main() -> int:
        captured.append(list(sys.argv))
        return 0

    spec = ROOT / "examples/sfs16_firststep_demo.json"
    out_dir = tmp / "fwd_out"
    custom_bin = Path("/tmp/custom_shaman_bin")
    with patch.object(ps, "main", side_effect=fake_ps_main):
        rc = sm.main([
            "run", str(spec), str(out_dir),
            "--seed", "7",
            "--shaman", str(custom_bin),
            "--cpu", "42",
            "--core", "3",
            "--preset", "ww-fixed",
        ])
    argv = captured[0] if captured else []
    ok = (
        rc == 0
        and "--seed" in argv and argv[argv.index("--seed") + 1] == "7"
        and "--shaman" in argv and argv[argv.index("--shaman") + 1] == str(custom_bin)
        and "--cpu" in argv and argv[argv.index("--cpu") + 1] == "42"
        and "--core" in argv and argv[argv.index("--core") + 1] == "3"
        and "--ww-decide=2" in argv
    )
    check("shamagic run (unpruned): forwards --seed, --shaman, --cpu, --core, and --preset", ok, argv)


def test_pairspec_replay_first_step_rewind() -> None:
    """Verify pairspec.replay() bijectively rewinds S_{S0} -> CV and checks ALL spec + assume conditions."""
    kat = json.loads((ROOT / "tests/data/sfs20_seed1.json").read_text())
    cv = [int(x, 16) for x in kat["cv"]]
    wL = [int(x, 16) for x in kat["L"]]
    wR = [int(x, 16) for x in kat["R"]]
    # Build a synthetic 16-step SFS pair with W[0..7] common and S_8 equal!
    w_common = wL[:8]
    wL16 = w_common + [0x11111111, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0x66666666, 0x77777777, 0x88888888]
    wR16 = w_common + [0x11111110, 0x22222222, 0x33333333, 0x44444444, 0x55555555, 0x66666666, 0x77777777, 0x88888888]
    WL, AL, EL = ps.lane(cv, wL16, 16)
    WR, AR, ER = ps.lane(cv, wR16, 16)

    # Construct pruned sidecar (first_step = 8, NO A_0..A_7 or E_0..E_7 in side["names"]!) + model lits
    nv = 1
    names = {}
    lits: set[int] = set()

    def put_word(nm: str, val: int) -> None:
        nonlocal nv
        names[nm] = nv
        for j in range(32):
            lits.add((nv + j) if ((val >> j) & 1) else -(nv + j))
        nv += 32

    for i in range(16):
        put_word(f"W_{i}_f", WL[i])
        put_word(f"W_{i}_g", WR[i])
    for k in range(8, 20):
        put_word(f"A_{k}_f", AL[k])
        put_word(f"A_{k}_g", AR[k])
        put_word(f"E_{k}_f", EL[k])
        put_word(f"E_{k}_g", ER[k])

    side = {"first_step": 8, "names": names}
    spec_ok = ps.Spec({
        "rounds": 16, "entry": "free", "state_equal": [8],
        "words": {"0-7": "common", "8": {"gc": "?" * 31 + "x"}, "9-15": "free"},
    })
    rep_ok = ps.replay(spec_ok, side, lits)
    check(
        "pairspec.replay(first_step=8): bijectively rewinds CV and verifies valid witness",
        rep_ok["verdict"] is True and rep_ok["lanes"]["L"]["cv"] == [f"{x:08x}" for x in cv],
        rep_ok["checks"],
    )

    # Now add the contradictory W8 assume: replay MUST reject this witness (verdict == False)!
    spec_bad = ps.Spec({
        "rounds": 16, "entry": "free", "state_equal": [8],
        "words": {"0-7": "common", "8": {"gc": "?" * 31 + "x"}, "9-15": "free"},
        "assume": {"W": {"8": "-" * 32}},
    })
    rep_bad = ps.replay(spec_bad, side, lits)
    check(
        "pairspec.replay(first_step=8): rejects witness violating assume condition on W8",
        rep_bad["verdict"] is False and rep_bad["checks"].get("assumed_conditions") is False,
        rep_bad["checks"],
    )


def test_factory_allow_open(tmp: Path) -> None:
    spec_p = ROOT / "examples/sfs16_firststep_demo.json"
    out_dir = tmp / "open_factory"
    # Without --allow-open: must still be rejected (rc == 2)
    p1 = subprocess.run(
        [sys.executable, str(ROOT / "tools/pairspec.py"), "factory", str(spec_p), str(out_dir),
         "--seeds", "0-0", "--jobs", "1", "--cpu", "1"],
        capture_output=True, text=True,
    )
    check("factory default: still rejects open SFS spec without --allow-open", p1.returncode == 2)

    # With --allow-open: passes guard and invokes solve_seed (mocked)
    args = [str(ROOT / "tools/pairspec.py"), "factory", str(spec_p), str(out_dir),
            "--allow-open", "--seeds", "1-1", "--jobs", "1", "--cpu", "1"]

    def fake_solve(a, spec, cnf, side, d, seed, *, cwd):
        return dict(status="UNKNOWN", exit=0, cpu=0.0, wall=0.0, conflicts=0)

    with patch.object(sys, "argv", args), patch.object(ps, "solve_seed", fake_solve), \
            patch.object(ps, "build", return_value=dict(spec_sha256="x", encoder={}, assume=[])):
        rc2 = ps.main()
    check("factory --allow-open: accepts open SFS spec for multi-seed sweeps", rc2 == 0)


def test_crosscheck_and_audit_inconclusive(tmp: Path) -> None:
    # 1. crosscheck with NO available/decided solvers must return 3 (INCONCLUSIVE), NEVER 0 / [PASS]!
    cnf = tmp / "sat.cnf"
    cnf.write_text("p cnf 2 1\n1 2 0\n")
    p = subprocess.run(
        [sys.executable, str(ROOT / "tools/crosscheck.py"), str(cnf),
         "--solvers", "nonexistent_solver_xyz", "--timeout", "5"],
        capture_output=True, text=True,
    )
    check(
        "crosscheck: 0 decided solvers returns exit 3 (INCONCLUSIVE), not PASS",
        p.returncode == 3 and "[INCONCLUSIVE]" in p.stderr and "[PASS]" not in p.stdout,
        f"rc={p.returncode}",
    )

    # 2. build/audit: test implied (0), NOT implied (1), and undecided (3)!
    audit_bin = ROOT / "build/audit"
    if audit_bin.is_file():
        # Formula: (1 v 2) & (-1 v 2) => 2 is implied, -2 is NOT implied!
        f_cnf = tmp / "aud.cnf"
        f_cnf.write_text("p cnf 2 2\n1 2 0\n-1 2 0\n")
        ok_cl = tmp / "ok.cl"; ok_cl.write_text("2 0\n")
        bad_cl = tmp / "bad.cl"; bad_cl.write_text("-2 0\n")
        r_ok = subprocess.run([str(audit_bin), str(f_cnf), str(ok_cl)], capture_output=True, text=True)
        r_bad = subprocess.run([str(audit_bin), str(f_cnf), str(bad_cl)], capture_output=True, text=True)
        check("audit: implied clause returns 0", r_ok.returncode == 0 and "1 implied, 0 NOT implied, 0 undecided" in r_ok.stdout, r_ok.stdout.strip())
        check("audit: non-implied clause returns 1", r_bad.returncode == 1 and "1 NOT implied" in r_bad.stdout, r_bad.stdout.strip())

        # Force undecided with conflict_limit = 0 on a non-trivial pigeonhole / PHP(4,3) UNSAT formula!
        # PHP(4,3): 4 pigeons, 3 holes (12 vars: p_{i,j} = 3*i + j + 1) -> requires conflicts to prove UNSAT!
        php_clauses = []
        for i in range(4):
            php_clauses.append([3 * i + j + 1 for j in range(3)])
        for j in range(3):
            for i1 in range(4):
                for i2 in range(i1 + 1, 4):
                    php_clauses.append([-(3 * i1 + j + 1), -(3 * i2 + j + 1)])
        php_cnf = tmp / "php43.cnf"
        php_cnf.write_text(f"p cnf 12 {len(php_clauses)}\n" + "\n".join(" ".join(map(str, c)) + " 0" for c in php_clauses) + "\n")
        # Check empty-ish clause (13) with conflict_limit=1: PHP(4,3) needs >1 conflict to prove UNSAT!
        unk_cl = tmp / "unk.cl"; unk_cl.write_text("1 0\n")
        r_unk = subprocess.run([str(audit_bin), str(php_cnf), str(unk_cl), "10", "1"], capture_output=True, text=True)
        check(
            "audit: undecided clause returns exit 3 (inconclusive), not 0",
            r_unk.returncode == 3 and "0 NOT implied, 1 undecided" in r_unk.stdout,
            f"rc={r_unk.returncode} out={r_unk.stdout.strip()}",
        )


def test_exact_energy_and_new_cli_flags():
    try:
        import numpy as np
        import sha256_exact_energy as en
    except ImportError:
        return
    cv = [0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
          0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]
    m1 = [(0x12345678 + i * 0x9e3779b9) & 0xFFFFFFFF for i in range(16)]
    m2 = list(m1)
    m2[4] ^= 0x80000000
    A1, E1, W1, _ = en.sha256_compress_rounds_py(cv, m1, 16)
    A2, E2, W2, _ = en.sha256_compress_rounds_py(cv, m2, 16)
    state = np.zeros((3, 16, 32), dtype=np.uint8)
    for s in range(16):
        for b in range(32):
            state[0, s, b] = (((A1[s + 4] >> b) & 1) << 1) | ((A2[s + 4] >> b) & 1)
            state[1, s, b] = (((E1[s + 4] >> b) & 1) << 1) | ((E2[s + 4] >> b) & 1)
            state[2, s, b] = (((W1[s] >> b) & 1) << 1) | ((W2[s] >> b) & 1)
    mask4bp = np.full((3, 16, 32), 0x0F, dtype=np.uint8)
    r0 = en.exact_sha256_energy_python(state, mask4bp, r0=0)
    check("exact_energy: valid 16R SHA-256 cavity has E_exact == 0", r0["E_exact"] == 0, str(r0))
    bad = state.copy()
    bad[0, 10, 7] ^= 1
    r1 = en.exact_sha256_energy_python(bad, mask4bp, r0=0)
    check("exact_energy: 1-bit flip yields E_exact > 0", r1["E_exact"] > 0, str(r1))


def test_quotient_4bp_selftest():
    shaman_bin = ROOT / "build" / "shaman"
    if not shaman_bin.exists():
        return
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "quotient_cnf.py"), "selftest"],
        capture_output=True, text=True,
    )
    check("quotient_cnf: native Quotient-4BP SAT + FIPS-180-4 replay + audit",
          r.returncode == 0 and "[PASS]" in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()}")


def test_state_only_4bp_selftest():
    r = subprocess.run(
        [sys.executable, str(ROOT / "tools" / "state_only_4bp.py"), "--selftest"],
        capture_output=True, text=True,
    )
    check("state_only_4bp: CV-rewind FIPS replay + Step-10 guard + CNF/live solve",
          r.returncode == 0 and "SELFTEST PASS" in r.stdout,
          f"rc={r.returncode} out={r.stdout.strip()} err={r.stderr.strip()}")


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="shaman_wrap_test_") as td:
        tmp = Path(td)
        test_pruner_preserves_and_remaps_assumptions(tmp)
        test_pruner_precondition_guards(tmp)
        test_shamagic_forwards_seed_and_shaman(tmp)
        test_pairspec_replay_first_step_rewind()
        test_factory_allow_open(tmp)
        test_crosscheck_and_audit_inconclusive(tmp)
        test_exact_energy_and_new_cli_flags()
        test_quotient_4bp_selftest()
        test_state_only_4bp_selftest()
    failed = [n for n, ok in RESULTS if not ok]
    print(f"{len(RESULTS) - len(failed)}/{len(RESULTS)} wrapper regression checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
