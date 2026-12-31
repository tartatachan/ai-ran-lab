#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/../.."
unset PYTHONPATH
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
test -e build/reproduction/report/manifest.json
m=studies/mac_timing
d=build/mac-timing
a="$d/control-01"
b="$d/control-02"
n="$d/test-01"
choice="$a/review/choice.json"
sh "$m/local.sh" test
for driver in "$m/local.sh" "$m/bounded/local.sh"; do
    sh "$driver" build
    sh "$driver" smoke
done
if [ "${1:-full}" = smoke ]; then exit 0; fi
test "${1:-full}" = full
sh "$m/local.sh" aa "$a"
sh "$m/local.sh" select "$a" "$a/review"
sh "$m/local.sh" new "$n" --choice "$choice" --workers "${JOBS:-3}"
sh "$m/local.sh" score "$n" "$n/review" --choice "$choice"
sh "$m/bounded/local.sh" aa "$b"
sh "$m/bounded/local.sh" select "$b" "$b/review"
.venv/bin/python "$m/analyze.py" "$d/tables"
