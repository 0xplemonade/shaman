#!/bin/bash
# pair_all.sh STEPS SOLS_DIR OUT_DIR CORE CPU_LIMIT [FIRST]: run pairspec+shaman on every stp-k.out in SOLS_DIR,
# in order, one at a time, and append one line per characteristic to OUT_DIR/summary.txt.
set -u
N=$1; SOLS=$2; OUT=$3; CORE=$4; CPU=$5; FIRST=${6:-1}
SAT="${SHAMAN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
mkdir -p "$OUT"
k=$FIRST
while [ -f "$SOLS/stp-$k.out" ]; do
  obj=$(grep -m1 '^# objective' "$SOLS/solution-$k.txt" | awk '{print $3}')
  w=$(grep -m1 '^# differing bits' "$SOLS/solution-$k.txt" | cut -d: -f2)
  printf '{"rounds": %d, "entry": "free", "autosha2": {"file": "%s/stp-%d.out"}, "state_equal": [%d]}\n' "$N" "$SOLS" "$k" "$N" > "$OUT/spec-$k.json"
  ( cd "$SAT" && python3 -I tools/pairspec.py run "$OUT/spec-$k.json" "$OUT/run-$k" --cpu "$CPU" --core "$CORE" > "$OUT/run-$k.log" 2>&1 )
  python3 -I -c "
import json,sys
r=json.load(open('$OUT/run-$k/result.json'))
print('char %d objective %s (%s): %s cpu %.1f s conflicts %s verdict %s' % ($k, '$obj', '$w'.strip(), r['status'], r['cpu'], r.get('conflicts'), r.get('replay', {}).get('verdict')))
" >> "$OUT/summary.txt"
  k=$((k+1))
done
echo done >> "$OUT/summary.txt"
