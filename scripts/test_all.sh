#!/usr/bin/env bash
# Every smoke test, in six parts side by side, each with its own temporary database. About a minute.
#   scripts/test_all.sh            needs PostgreSQL running (docker compose up -d)
set -u
cd "$(dirname "$0")/.."
PY=${PYTHON:-python}; PARTS=${PARTS:-6}; OUT=$(mktemp -d)
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-3}
"$PY" - "$OUT" "$PARTS" <<'PY'
import glob, os, sys
out, n = sys.argv[1], int(sys.argv[2])
parts, sizes = [[] for _ in range(n)], [0] * n
for f in sorted(glob.glob("tests/smoke/test_*.py"), key=os.path.getsize, reverse=True):
    i = sizes.index(min(sizes)); parts[i].append(f); sizes[i] += os.path.getsize(f)
for i, p in enumerate(parts):
    open(f"{out}/{i}.txt", "w").write("\n".join(p))
PY
pids=()
for ((i = 0; i < PARTS; i++)); do
  "$PY" tests/support/disposable_database.py -m pytest $(cat "$OUT/$i.txt") -q -p no:cacheprovider >"$OUT/$i.log" 2>&1 &
  pids+=($!)
done
failed=0
for ((i = 0; i < PARTS; i++)); do
  wait "${pids[$i]}" || { failed=1; echo "part $i failed: $OUT/$i.log"; }
  grep -E '^(FAILED|ERROR)|[0-9]+ (passed|failed)' "$OUT/$i.log" || tail -5 "$OUT/$i.log"
done
exit $failed
