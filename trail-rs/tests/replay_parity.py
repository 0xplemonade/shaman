"""Compare read-only replay with tools/pairspec.py. Pass the built trail binary as argv[1]."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import pairspec as reference


def load(path):
    return json.loads(path.read_text())


def recording(directory, left, right, rounds):
    """Write a mock saved assignment for two concrete input blocks."""
    directory.mkdir()
    names, literals = {}, []
    for tag, (cv, message) in zip('fg', (left, right)):
        w, a, e = reference.lane(cv, message, rounds)
        for reg, words in (('W', w), ('A', a), ('E', e)):
            for i, word in enumerate(words):
                base = len(literals) + 1
                names[f'{reg}_{i}_{tag}'] = base
                literals.extend(base + j if word >> j & 1 else -(base + j) for j in range(32))
    (directory / 'instance.cnf.json').write_text(json.dumps({'names': names}))
    write_log(directory, literals)
    return names, literals


def write_log(directory, literals):
    lines = ['v ' + ' '.join(map(str, literals[i:i+32])) + ' 0' for i in range(0, len(literals), 32)]
    (directory / 'model.log').write_text('\n'.join(lines) + '\n')


def compare(binary, spec, directory, expected=None):
    cnf = directory / 'instance.cnf'
    log = directory / 'model.log'
    try:
        want = reference.replay(reference.load_spec(spec), load(cnf.with_suffix('.cnf.json')), reference.read_model(log))
        code = 0 if want['verdict'] else 1
    except reference.SpecError:
        want, code = None, 2
    p = subprocess.run([binary, 'pairspec', 'replay', spec, cnf, log], capture_output=True, timeout=15)
    assert p.returncode == code, (spec, code, p.returncode, p.stderr)
    if expected is not None:
        assert code == expected, (spec, expected, code)
    if want is not None:
        got = json.loads(p.stdout)
        assert got == want, (spec, [k for k in want if want[k] != got.get(k)])
    return code


def concrete_cases(binary, tmp):
    fixture = load(ROOT / 'tests/data/sfs20_seed1.json')
    cv = [int(x, 16) for x in fixture['cv']]
    left, right = ([int(x, 16) for x in fixture[tag]] for tag in 'LR')
    directory = tmp / 'sfs20'
    names, literals = recording(directory, (cv, left), (cv, right), 20)
    spec = directory / 'spec.json'
    count = 0

    def check(code, **fields):
        nonlocal count
        spec.write_text(json.dumps(dict(rounds=20, entry='free') | fields))
        compare(binary, spec, directory, code)
        count += 1

    entry = {'L': fixture['cv'], 'R': cv}
    fixed = {i: {'L': l, 'R': r} for i, (l, r) in enumerate(zip(fixture['L'], right))}
    check(0, entry=entry, words=fixed, state_equal=[20])
    check(0, entry='free-pair', words={'0-4': 'common', '5': {'xor': hex(left[5] ^ right[5])}, '6': 'free'})
    check(1, entry='iv')
    check(1, state_equal=[6])
    check(2, words={'5': 'common', '5-6': {'xor': '1'}})
    check(2, rows={'E': {'-5': '?' * 32}})
    check(2, active=[{'words': [0, 20], 'min': 1}])
    check(2, mod_zero=[[]])
    row = reference.gc_of_values(left[15], right[15])
    check(0, assume={'W': {'15': row}}, words={'15': {'gc': row}})
    check(1, assume={'W': {'15': reference.gc_of_values(left[15], right[15] ^ 1)}})
    weight = (left[5] ^ right[5]).bit_count()
    check(0, weight_caps=[{'words': [5, 5], 'max': weight}], active=[{'words': [5, 5], 'min': weight}])
    check(1, weight_caps=[{'words': [5, 5], 'max': weight - 1}], active=[{'words': [5, 5], 'min': weight + 1}])
    check(0, mod_zero=[[[5, 1], [5, -1]]])
    check(1, mod_zero=[[[5, 1], [5, 1]]])
    bit = next(j for j in range(32) if (left[5] ^ right[5]) >> j & 1)
    (directory / 'stp.out').write_text(
        f'ASSERT( wd_4_{bit} = 0x1 );\nASSERT( wv_4_{bit} = 0b{(left[5] >> bit) & 1} );\n')
    for mode in ('constraints', 'assume'):
        for swap in (False, True):
            check(int(swap), autosha2={'file': 'stp.out', 'as': mode, 'offset': '1', 'swap_signs': swap})
    for name in ('W_16_f', 'A_20_f', 'E_4_g'):
        damaged = literals.copy()
        damaged[names[name] - 1] *= -1
        write_log(directory, damaged)
        check(1)
    write_log(directory, literals[:-1])
    check(2)
    return count


def example_specs(binary, tmp):
    fixture = load(ROOT / 'tests/data/sfs20_seed1.json')
    cv = [int(x, 16) for x in fixture['cv']]
    left, right = ((cv, [int(x, 16) for x in fixture[tag]]) for tag in 'LR')
    examples = ROOT / 'examples'
    paths = sorted(examples.glob('*.json'))
    counts = [0, 0, 0]
    for path in paths:
        data = load(path)
        if not isinstance(data, dict) or 'rounds' not in data:
            continue
        rounds = int(data['rounds'])
        directory = tmp / f'example-{rounds}'
        if not directory.exists():
            recording(directory, left, right, rounds)
        counts[compare(binary, path, directory)] += 1
    return counts


if __name__ == '__main__':
    binary = Path(sys.argv[1]).resolve()
    with tempfile.TemporaryDirectory() as work:
        cases = concrete_cases(binary, Path(work))
        passed, failed, invalid = example_specs(binary, Path(work))
    print(f'{cases} replay cases matched Python. {passed + failed + invalid} example specs matched '
          f'({passed} true, {failed} false, {invalid} invalid).')
