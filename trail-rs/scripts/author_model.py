#!/usr/bin/env python3
"""Write Li, Liu and Wang's SHA-256 signed-difference model for another step count, without running STP.

This only drives the authors' model class (find_dc/find_dc_model_39.py of github Peace9911/sha_2_attack,
commit 6a9f35f) with other top-level parameters, and writes the STP file that `trail` reads. The authors'
scripts stay the reference for the model; nothing here changes a constraint except the two weight sums their
R39 script hard-codes (message weight 25, A weight 10), which --weights replaces.

Parameters, as in the authors' script:
  --steps N     message_bound: words W0..W(N-1) are modelled, all outside --support with zero difference
  --start S     first step of the local collision: A and E differences are zero at steps S-4..S-1
  --end T       one past its last step: A differences are zero at steps T-8..T-1, E at T-4..T-1
  --support     the words W_i with a difference, including expanded words (i >= 16)
The per-step model switches follow the authors' R39 settings, moved with the local collision: the zero-difference
expansion models (op2 for E, op5 for A) start where the model forces E (step T-4) and A (step T-8) to zero.

  --weights any        drop the two weight sums
  --weights le:W,A     message weight at most W, A weight at most A
  --weights exact:W,A  exactly W and A, as the authors' R39 script (25, 10)

With --start below 4, the rows the model forces to zero before the local collision include the chaining value
(steps -4..-1): a semi-free-start model, both messages from one chaining value. `trail` cannot parse '-' in a
name, so those rows are written as `xv_m4_0` and so on. trail's decoder and pairspec's reader skip them, which is
harmless because the model fixes them to zero.

Example (the published structure of the 29..38-step semi-free-start collisions of Alamgir, Nejati and Bright):
  author_model.py --steps 29 --start 7 --end 25 --support 7,8,10,15,23,24 --weights any --out r29.cvc
"""
import argparse
import os
import re
import sys
from pathlib import Path

DEFAULT_AUTHOR_DIR = os.environ.get("SHA2_ATTACK_DIR", "")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--author-dir", default=DEFAULT_AUTHOR_DIR,
                   help="Path to Peace9911/sha_2_attack/find_dc (or set SHA2_ATTACK_DIR)")
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--start", type=int, required=True)
    p.add_argument("--end", type=int, required=True)
    p.add_argument("--support", required=True)
    p.add_argument("--weights", default="any")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    support = [int(x) for x in a.support.split(",") if x]
    if not (0 <= a.start < a.end <= a.steps) or not support or min(support) < a.start or max(support) >= a.steps:
        sys.exit("inconsistent --start/--end/--steps/--support")
    if not a.author_dir:
        sys.exit("specify --author-dir PATH/TO/sha_2_attack/find_dc (or set SHA2_ATTACK_DIR)")
    author = Path(a.author_dir)
    sys.path.insert(0, str(author))
    sys.path.insert(0, str(author / "configuration"))
    from find_dc_model_39 import FunctionModel  # noqa: E402

    n = a.steps
    ones, zeros = [1] * n, [0] * n
    e_cut, a_cut = a.end - 4, a.end - 8  # 23 and 19 for the authors' R39 (end 27)
    ops = (ones[:], ones[:], [0] * e_cut + [1] * (n - e_cut), ones[:], ones[:],
           [0] * a_cut + [1] * (n - a_cut), ones[:], zeros[:])
    model = FunctionModel(0, a.start, a.end, n, support, *ops)
    model.main()
    model.assign_value()

    constraints = model._FunctionModel__constraints
    sums = {}
    for k, c in enumerate(constraints):
        if c.startswith("ASSERT BVPLUS(10,"):
            sums["a" if "@xd_" in c else "w"] = k
    if set(sums) != {"w", "a"}:
        sys.exit("did not find the two weight sums of the authors' script")
    if a.weights == "any":
        for k in sorted(sums.values(), reverse=True):
            del constraints[k]
    else:
        mode, values = a.weights.split(":")
        bounds = dict(zip("wa", (int(x) for x in values.split(","))))
        for key, k in sums.items():
            left = constraints[k].strip().rsplit(" = ", 1)[0]
            if mode == "le":
                constraints[k] = "ASSERT BVLE(" + left.removeprefix("ASSERT ") + ", 0bin%s);\n" % format(bounds[key], "010b")
            elif mode == "exact":
                constraints[k] = left + " = 0bin%s;\n" % format(bounds[key], "010b")
            else:
                sys.exit("--weights must be any, le:W,A or exact:W,A")

    text = "".join(model._FunctionModel__declare) + "".join(constraints) + "\nQUERY FALSE;\nCOUNTEREXAMPLE;\n"
    if a.start < 4:
        text = re.sub(r"_-(\d+)_", r"_m\1_", text)  # rows -4..-1 (the chaining value): no '-' in names
    with open(a.out, "w") as f:
        f.write(text)
    print("wrote %s: steps %d, local collision %d..%d, support %s, weights %s"
          % (a.out, n, a.start, a.end - 1, support, a.weights))


if __name__ == "__main__":
    main()
