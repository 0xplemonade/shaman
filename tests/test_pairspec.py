#!/usr/bin/env python3
"""Tests of tools/pairspec.py and tools/prune_firststep.py with build/shaman and the pinned encoder.

Run from repo root after `WITH_ENCODER=1 scripts/fetch-deps.sh` and `make`:
    python3 tests/test_pairspec.py
The cardinality and mod_zero unit tests also use python-sat (pysat) if installed.
"""
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import pairspec as ps  # noqa: E402
import prune_firststep as pf  # noqa: E402

DATA = ROOT / 'tests/data'
SHAMAN = ROOT / 'build/shaman'
results = []


def check(name, cond, detail: object = ''):
    results.append((name, bool(cond)))
    print(('PASS ' if cond else 'FAIL ') + name + (f'  ({detail})' if detail else ''), flush=True)


def solve(data, tmp, name):
    spec_path = tmp / f'{name}.json'
    spec_path.write_text(json.dumps(data))
    spec = ps.load_spec(spec_path)
    cnf = tmp / f'{name}.cnf'
    side = ps.build(spec, cnf)
    p = subprocess.run([str(SHAMAN), '--expect=replay', '--model', '-q', '--cpu-time=300', str(cnf)],
                       capture_output=True, text=True)
    log = tmp / f'{name}.log'
    log.write_text(p.stdout)
    status = (re.search(r'^s (\S+)', p.stdout, re.M) or [None, 'UNKNOWN'])[1]
    rep = ps.replay(spec, side, ps.read_model(log)) if status == 'SATISFIABLE' else None
    return status, p.returncode, rep, p.stdout


def fixed_words(L, R) -> dict:
    return {str(i): {'L': L[i], 'R': R[i]} for i in range(16)}


def test_seed_range():
    check('factory: inclusive seed ranges', list(ps.parse_seed_range('3-5')) == [3, 4, 5]
          and list(ps.parse_seed_range('0-0')) == [0])
    for bad in ('3', '4-3', '-1-1', '1-2-3', '1-x', '0-2000000001'):
        try:
            ps.parse_seed_range(bad)
        except ps.SpecError as e:
            check(f'factory: rejects seed range {bad}', 'seed' in str(e))
        else:
            check(f'factory: rejects seed range {bad}', False)


def test_pair_id():
    w = json.loads((DATA / 'sfs20_seed1.json').read_text())
    left = dict(cv=w['cv'], W=w['L'] + ['aaaaaaaa'])
    right = dict(cv=list(reversed(w['cv'])), W=w['R'] + ['bbbbbbbb'])

    def pair_id(lane1, lane2):
        return ps.canonical_pair_id(dict(lanes=dict(L=lane1, R=lane2)))

    key = pair_id(left, right)
    check('factory: pair ID is lane-swap invariant', re.fullmatch('[0-9a-f]{64}', key)
          and key == pair_id(right, left))
    check('factory: pair ID includes CVs and input words only',
          key == pair_id(dict(left, W=left['W'][:16]), right)
          and key != pair_id(dict(left, cv=right['cv']), right)
          and key != pair_id(left, dict(right, W=left['W'])))


def test_factory_guard(tmp):
    fixed = {'0-15': {'L': 0, 'R': 0}}
    for entry, words, expected in [('free', fixed, 'chaining'), ('free-pair', fixed, 'chaining'),
                                   ('iv', {'0-15': 'common'}, 'W0'),
                                   ('iv', {'0-14': fixed['0-15']}, 'W15')]:
        path, out = tmp / 'guard.json', tmp / 'guard'
        path.write_text(json.dumps(dict(rounds=16, entry=entry, words=words)))
        p = subprocess.run([sys.executable, ps.__file__, 'factory', str(path), str(out),
                            '--seeds', '0-0', '--jobs', '1', '--cpu', '1'],
                           capture_output=True, text=True)
        check(f'factory: rejects {entry} spec with {expected} unfixed before build',
              p.returncode == 2 and expected in p.stderr and not out.exists(), p.stderr.strip())


def test_factory_failures(tmp):
    spec, out = tmp / 'fixed.json', tmp / 'failed'
    spec.write_text(json.dumps(dict(rounds=16, words={'0-15': {'L': 0, 'R': 0}})))
    args = [ps.__file__, 'factory', str(spec), str(out), '--seeds', '0-3', '--jobs', '2', '--cpu', '1']

    def fake_solver(a, spec, cnf, side, d, seed, *, cwd):
        if seed == 0:
            raise OSError('worker failed to start')
        status, code = [('SATISFIABLE', 10), ('UNSATISFIABLE', 20), ('UNKNOWN', 0)][seed - 1]
        res = dict(status=status, exit=code, cpu=0, wall=0, conflicts=0)
        if seed == 1:
            res['replay'] = dict(verdict=False)
        return res

    with patch.object(sys, 'argv', args), patch.object(ps, 'solve_seed', fake_solver), \
            patch.object(ps, 'build', return_value=dict(spec_sha256='test', encoder={})) as build:
        rc = ps.main()
    manifest = json.loads((out / 'manifest.json').read_text())
    runs = manifest['runs']
    check('factory: worker and replay failures retain evidence, UNSAT and UNKNOWN finish',
          rc == 1 and build.call_count == 1 and all((out / r['result_path']).is_file() for r in runs)
          and [r['status'] for r in runs] == ['ERROR', 'ERROR', 'UNSATISFIABLE', 'UNKNOWN']
          and runs[1]['replay_verdict'] is False
          and manifest['summary'] == dict(total=4, sat=0, unsat=1, unknown=1, errors=2,
                                          unique_pairs=0, duplicates=0))


def test_factory(tmp):
    w = json.loads((DATA / 'sfs20_seed1.json').read_text())
    spec, out = tmp / 'factory.json', tmp / 'factory'
    spec.write_text(json.dumps(dict(rounds=20, entry={'L': w['cv'], 'R': w['cv']},
                                    words=fixed_words(w['L'], w['R']), state_equal=[20])))
    p = subprocess.run([sys.executable, ps.__file__, 'factory', str(spec), str(out),
                        '--seeds', '2-3', '--jobs', '2', '--cpu', '30', '--', '-q'],
                       capture_output=True, text=True)
    check('factory: two-seed fixed-witness run exits successfully', p.returncode == 0, p.stderr.strip())
    manifest = json.loads((out / 'manifest.json').read_text())
    runs = manifest['runs']
    check('factory: two verified runs of one CNF', [r['seed'] for r in runs] == [2, 3]
          and list(out.rglob('*.cnf')) == [out / 'instance.cnf']
          and all(r['exit'] == 10 and r['status'] == 'SATISFIABLE' and r['replay_verdict']
                  and json.loads((out / r['result_path']).read_text())['replay']['verdict'] for r in runs))
    check('factory: lowest seed owns the only unique pair',
          runs[0]['pair_id'] == runs[1]['pair_id'] and [r['duplicate_of'] for r in runs] == [None, 2]
          and all(manifest['summary'][k] == v for k, v in [('sat', 2), ('unique_pairs', 1), ('duplicates', 1)]))


def test_projection_and_weights(tmp):
    kat = json.loads((DATA / 'sfs20_seed1.json').read_text())
    cv = [int(x, 16) for x in kat['cv']]
    wl, _, _ = ps.lane(cv, [int(x, 16) for x in kat['L']], 20)
    wr, _, _ = ps.lane(cv, [int(x, 16) for x in kat['R']], 20)
    w_5_15 = sum((wl[i] ^ wr[i]).bit_count() for i in range(5, 16))

    spec_p = tmp / 'proj.json'
    spec_p.write_text(json.dumps(dict(rounds=20, entry='free', state_equal=[20])))
    ps.build(ps.load_spec(spec_p), tmp / 'proj.cnf')
    show = next(l for l in (tmp / 'proj.cnf').read_text().splitlines() if l.startswith('c p show')).split()[3:-1]
    check('projection: free start shows 16 words and the chaining value of both lanes', len(show) == 1536)

    base = dict(rounds=20, entry={'L': kat['cv'], 'R': kat['cv']}, words=fixed_words(kat['L'], kat['R']),
                state_equal=[20])
    st, _, rep, _ = solve(dict(base, weight_caps=[{'words': [5, 15], 'max': w_5_15}]), tmp, 'wcap_ok')
    check('weight_caps: exact cap accepts 20-step witness',
          st == 'SATISFIABLE' and rep and rep['verdict'] and rep['schedule_weights'].get('W5..W15') == w_5_15, st)
    st, _, _, _ = solve(dict(base, weight_caps=[{'words': [5, 15], 'max': w_5_15 - 1}]), tmp, 'wcap_tight')
    check('weight_caps: cap-1 rejects 20-step witness', st == 'UNSATISFIABLE', st)
    st, _, rep, _ = solve(dict(base, mod_zero=[[[5, 1], [5, -1]]]), tmp, 'modzero_ok')
    check('mod_zero: dW5 - dW5 = 0 is SAT', st == 'SATISFIABLE' and rep and rep['verdict'], st)
    st, _, _, _ = solve(dict(base, mod_zero=[[[5, 1], [5, 1]]]), tmp, 'modzero_bad')
    check('mod_zero: 2*dW5 = 0 is UNSAT on odd-diff witness', st == 'UNSATISFIABLE', st)


def test_cardinality():
    try:
        from pysat.solvers import Minisat22
    except ImportError:
        check('cardinality: skipped (python-sat not installed)', True)
        return
    n = 7
    xs = list(range(1, n + 1))
    ok_most = ok_least = True
    for k in range(n + 1):
        most, _ = ps.at_most(xs, k, n + 1)
        least, _ = ps.at_most([-x for x in xs], n - k, n + 1)
        for clauses, want, flag in ((most, lambda c: c <= k, 'most'), (least, lambda c: c >= k, 'least')):
            with Minisat22(bootstrap_with=clauses) as s:
                for a in range(1 << n):
                    assum = [x if (a >> (x - 1)) & 1 else -x for x in xs]
                    if s.solve(assumptions=assum) != want(bin(a).count('1')):
                        if flag == 'most':
                            ok_most = False
                        else:
                            ok_least = False
    check('cardinality: at most k of 7 is exact for every k and assignment', ok_most)
    check('cardinality: at least k of 7 is exact for every k and assignment', ok_least)


def test_mod_zero_encoding():
    try:
        from pysat.solvers import Minisat22
    except ImportError:
        check('mod_zero: skipped (python-sat not installed)', True)
        return
    import random
    rng = random.Random(7)
    words = {0: (list(range(1, 33)), list(range(33, 65))), 1: (list(range(65, 97)), list(range(97, 129)))}
    ok = True
    for signs in ((1, 1), (1, -1)):
        clauses, _ = ps.mod_zero([(0, signs[0]), (1, signs[1])], lambda i: words[i], 129)
        with Minisat22(bootstrap_with=clauses) as s:
            for t in range(200):
                l0, r0, l1 = (rng.getrandbits(32) for _ in range(3))
                want = t % 2 == 0
                r1 = (l1 - signs[0] * signs[1] * (r0 - l0)) & ps.M32 if want else rng.getrandbits(32)
                want = (signs[0] * (r0 - l0) + signs[1] * (r1 - l1)) & ps.M32 == 0
                assum = []
                for (lw, rw), (lv, rv) in zip((words[0], words[1]), ((l0, r0), (l1, r1))):
                    assum += [v if (lv >> j) & 1 else -v for j, v in enumerate(lw)]
                    assum += [v if (rv >> j) & 1 else -v for j, v in enumerate(rw)]
                if s.solve(assumptions=assum) != want:
                    ok = False
    check('mod_zero: the adder encoding agrees with modular arithmetic on 400 random cases', ok)


def test_active(tmp):
    data = dict(rounds=20, entry='iv', words={'0-15': 'common'}, active=[{'words': [0, 15], 'min': 1}])
    st, _, _, _ = solve(data, tmp, 'identical')
    check('active: identical messages are ruled out', st == 'UNSATISFIABLE', st)


def test_sfs20(tmp):
    kat = json.loads((DATA / 'sfs20_seed1.json').read_text())
    data = dict(rounds=20, entry={'L': kat['cv'], 'R': kat['cv']}, words=fixed_words(kat['L'], kat['R']),
                state_equal=[20])
    st, rc, rep, out = solve(data, tmp, 'sfs20')
    check('known pair: published 20-step collision is SAT and replays', st == 'SATISFIABLE' and rc == 10 and
          rep and rep['verdict'] and 20 in rep['equal_states'] and 'c replay check: VERIFIED' in out, st)
    bad = list(kat['R'])
    bad[15] = f"{int(bad[15], 16) ^ 1:08x}"
    data['words'] = fixed_words(kat['L'], bad)
    st, rc, rep, _ = solve(data, tmp, 'sfs20_bad')
    check('known pair: one flipped bit of W15 makes S20 equality UNSAT', st == 'UNSATISFIABLE' and rc == 20, st)


def test_first_step_pruning(tmp):
    sp_data = dict(
        rounds=16,
        entry='free',
        state_equal=[8],
        words={'0-7': 'common', '8': {'gc': '?' * 31 + 'x'}, '9-15': 'free'},
    )
    sp_p = tmp / 'fs16.json'
    sp_p.write_text(json.dumps(sp_data))
    ps.build(ps.load_spec(sp_p), tmp / 'fs16_orig.cnf')
    st = pf.prune_cnf(tmp / 'fs16_orig.cnf', tmp / 'fs16_pruned.cnf', first_step=8,
                      in_side=tmp / 'fs16_orig.cnf.json', out_side=tmp / 'fs16_pruned.cnf.json')
    p = subprocess.run([str(SHAMAN), '--expect=replay', '--ww-decide=2', '--model', '--seed=1', '--cpu-time=30',
                        str(tmp / 'fs16_pruned.cnf')], capture_output=True, text=True)
    log_p = tmp / 'fs16_pruned.log'
    log_p.write_text(p.stdout)
    rep = ps.replay(ps.load_spec(sp_p), json.loads((tmp / 'fs16_pruned.cnf.json').read_text()), ps.read_model(log_p))
    ok = (p.returncode == 10 and '0 not implied' in p.stdout and 'matches the model' in p.stdout
          and rep['verdict'] is True
          and st['new_vars'] < st['orig_vars'] and st['new_clauses'] < st['orig_clauses'])
    check('first_step pruning: bijective rewind replay passes with smaller CNF',
          ok, f"vars {st['orig_vars']}->{st['new_vars']}, rc={p.returncode}")

    # Regression test: contradictory W8 assumption MUST stay UNSAT under shamagic run --first-step 8!
    contra = dict(sp_data, assume={'W': {'8': '-' * 32}})
    contra_p = tmp / 'fs16_contra.json'
    contra_p.write_text(json.dumps(contra))
    out_contra = tmp / 'fs16_contra_out'
    p_c = subprocess.run(
        [sys.executable, str(ROOT / 'tools/shamagic.py'), 'run', str(contra_p), str(out_contra),
         '--first-step', '8', '--cpu', '30', '--seed', '1', '--shaman', str(SHAMAN)],
        capture_output=True, text=True,
    )
    res_c = json.loads((out_contra / 'result.json').read_text())
    check('first_step pruning + assume: contradictory W8 assumption stays UNSAT and names W_8',
          p_c.returncode == 0 and res_c['status'] == 'UNSATISFIABLE'
          and res_c.get('verified') is False and 'W_8' in res_c.get('failed_conditions', {}),
          f"rc={p_c.returncode} res={res_c.get('status')} failed={res_c.get('failed_conditions')}")


def test_autosha2(tmp):
    kat = json.loads((DATA / 'sfs20_seed1.json').read_text())
    cv = [int(x, 16) for x in kat['cv']]
    wl, Al, El = ps.lane(cv, [int(x, 16) for x in kat['L']], 20)
    wr, Ar, Er = ps.lane(cv, [int(x, 16) for x in kat['R']], 20)
    lines, want = [], {'A': {}, 'E': {}, 'W': {}}
    for var, tag, L, R, first in (('x', 'A', Al, Ar, -4), ('y', 'E', El, Er, -4), ('w', 'W', wl, wr, 0)):
        for idx in range(len(L)):
            step = idx + first
            row = ''
            for j in range(31, -1, -1):
                bl, br = (L[idx] >> j) & 1, (R[idx] >> j) & 1
                d, v = bl ^ br, bl & (bl ^ br)
                lines.append(f'ASSERT( {var}v_{step}_{j} = 0b{v} );')
                lines.append(f'ASSERT( {var}d_{step}_{j} = 0b{d} );')
                row += '-' if not d else ('u' if v else 'n')
            want[tag][step] = row
    (tmp / 'trail.out').write_text('\n'.join(lines) + '\nInvalid.\n')
    got = ps.read_autosha2(tmp / 'trail.out')
    check('AutoSHA2: STP counterexample rows are read back exactly', got == want)
    for swap in (False, True):
        data = dict(rounds=20, entry='free', autosha2={'file': str(tmp / 'trail.out'), 'swap_signs': swap})
        st, rc, rep, _ = solve(data, tmp, f'trail_{swap}')
        check(f'AutoSHA2: shaman finds a pair on the imported trail (swap_signs={swap})',
              st == 'SATISFIABLE' and rep and rep['verdict'] and 20 in rep['equal_states'], st)


def test_assume(tmp):
    kat = json.loads((DATA / 'sfs20_seed1.json').read_text())
    words = fixed_words(kat['L'], kat['R'])
    del words['15']
    l15, r15 = int(kat['L'][15], 16), int(kat['R'][15], 16)
    for tag, r in (('right', r15), ('wrong', r15 ^ 0x100)):
        data = dict(rounds=20, entry={'L': kat['cv'], 'R': kat['cv']}, words=words, state_equal=[20],
                    assume={'W': {'15': ps.gc_of_values(l15, r)}})
        (tmp / f'assume_{tag}.json').write_text(json.dumps(data))
        subprocess.run([sys.executable, str(ROOT / 'tools/pairspec.py'), 'run', str(tmp / f'assume_{tag}.json'),
                        str(tmp / f'assume_{tag}'), '--cpu', '120'], capture_output=True, text=True)
        res = json.loads((tmp / f'assume_{tag}' / 'result.json').read_text())
        if tag == 'right':
            check('assume: the true W15 as assumptions is SAT and the assumed conditions hold',
                  res['status'] == 'SATISFIABLE' and res['replay']['checks'].get('assumed_conditions') is True,
                  res['status'])
        else:
            failed = res.get('failed_conditions', {})
            check('assume: a wrong W15 bit is UNSAT and the failure names W_15',
                  res['status'] == 'UNSATISFIABLE' and set(failed) == {'W_15'}, f"{res['status']} {failed}")


def test_spec_errors():
    try:
        ps.Spec(dict(rounds=20, words={'7': 'common', '7-8': {'xor': '1'}}))
        ok = False
    except ps.SpecError:
        ok = True
    check('spec: conflicting word constraints are rejected', ok)
    try:
        ps.Spec(dict(rounds=20, A={'11': '-' * 32}))
        ok2 = False
    except ps.SpecError as e:
        ok2 = 'rows' in str(e)
    check('spec: top-level A/E/W keys rejected with rows hint', ok2)


def main():
    test_seed_range()
    test_pair_id()
    test_spec_errors()
    with tempfile.TemporaryDirectory() as d:
        test_factory_guard(Path(d))
        test_factory_failures(Path(d))
    if not SHAMAN.exists() or not ps.default_encoder().exists():
        print('needs build/shaman and WITH_ENCODER=1 scripts/fetch-deps.sh')
        return 2
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        test_factory(tmp)
        test_projection_and_weights(tmp)
        test_cardinality()
        test_mod_zero_encoding()
        test_sfs20(tmp)
        test_first_step_pruning(tmp)
        test_active(tmp)
        test_autosha2(tmp)
        test_assume(tmp)
    failed = [n for n, ok in results if not ok]
    print(f'{len(results) - len(failed)}/{len(results)} passed')
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
