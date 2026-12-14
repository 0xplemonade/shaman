#!/bin/bash
# pair_follow.sh STEPS SOLS_DIR OUT_DIR CORE CPU_LIMIT UNIT: like pair_all.sh, but keeps checking new solutions
# while the systemd unit UNIT (the trail run writing SOLS_DIR) is active, then once more at the end.
# With PRECHECK set (a command taking a solution file, e.g. value_model/vcheck_one.py PREFIX), a characteristic
# whose check prints UNSAT first is recorded as refuted and not given to shaman.
set -u
N=$1; SOLS=$2; OUT=$3; CORE=$4; CPU=$5; UNIT=$6
SAT="${SHAMAN_ROOT:-$(cd "$(dirname "$0")/../.." && pwd)}"
mkdir -p "$OUT"; k=1
while :; do
  if [ -f "$SOLS/stp-$k.out" ] && [ -f "$SOLS/solution-$k.txt" ]; then
    sleep 1
    obj=$(grep -m1 '^# objective' "$SOLS/solution-$k.txt" | awk '{print $3}')
    w=$(grep -m1 '^# differing bits' "$SOLS/solution-$k.txt" | cut -d: -f2)
    if [ -n "${PRECHECK:-}" ]; then
      pre=$($PRECHECK "$SOLS/solution-$k.txt" 2>&1 | tail -1)
      if [ "${pre%% *}" = UNSAT ]; then
        echo "char $k objective $obj ($(echo $w)): refuted by the value check, $pre" >> "$OUT/summary.txt"
        k=$((k+1)); continue
      fi
    fi
    printf '{"rounds": %d, "entry": "free", "autosha2": {"file": "%s/stp-%d.out"}, "state_equal": [%d]}\n' "$N" "$SOLS" "$k" "$N" > "$OUT/spec-$k.json"
    t0=$(date +%s.%N)
    ( cd "$SAT" && python3 -I tools/pairspec.py run "$OUT/spec-$k.json" "$OUT/run-$k" --cpu "$CPU" --core "$CORE" > "$OUT/run-$k.log" 2>&1 )
    t1=$(date +%s.%N)
    python3 -I -c "
import json
r=json.load(open('$OUT/run-$k/result.json'))
print('char %d objective %s (%s): %s shaman cpu %.1f s, conflicts %s, verdict %s, check wall %.1f s' % ($k, '$obj', '$w'.strip(), r['status'], r['cpu'], r.get('conflicts'), r.get('replay', {}).get('verdict'), $t1 - $t0))
" >> "$OUT/summary.txt"
    k=$((k+1))
  elif systemctl --user is-active -q "$UNIT"; then
    sleep 2
  else
    break
  fi
done
echo done >> "$OUT/summary.txt"
