#!/bin/sh
# Run each phase in a fresh tree. Stop at the first error and preserve partial results.
set -eu
umask 077
cd "$(dirname "$0")/.."
unset PYTHONPATH PYTHON BUDGET_BANK
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
jobs=${JOBS:-3}
py=.venv/bin/python
base=build/reproduction
reserve=build/reserve-study
online=build/online-study
phase=${1:-all}
case "$phase" in
    all|base|reserve|online) ;;
    *) echo "Use all, base, reserve or online" >&2; exit 2 ;;
esac
"$py" tools/check_notices.py
if [ "$phase" = all ] || [ "$phase" = base ]; then
    test ! -e "$base"
    make test
    make test-replay
    make test-replication
    make -s replay > build/replay.txt
    make -s cross-layer >> build/replay.txt
    diff -u examples/replay.expected build/replay.txt
    make reproduce JOBS="$jobs"
fi
if [ "$phase" = all ] || [ "$phase" = reserve ]; then
    test ! -e "$reserve"
    sh studies/reserve/local.sh build
    sh studies/reserve/local.sh test
    sh studies/reserve/local.sh run "$reserve" --workers "$jobs"
    sh studies/reserve/local.sh score "$reserve" "$reserve/report"
    "$py" studies/online_budget/aggregate.py "$reserve/tables" --from-report "$reserve/report"
fi
if [ "$phase" = all ] || [ "$phase" = online ]; then
    test ! -e "$online"
    sh studies/online_budget/local.sh test
    sh studies/online_budget/local.sh build
    sh studies/online_budget/local.sh smoke
    sh studies/online_budget/local.sh run "$online" --workers "$jobs"
    sh studies/online_budget/local.sh score "$online" "$online/report"
    "$py" studies/online_budget/aggregate.py "$online/tables" --from-report "$online/report"
    "$py" studies/online_budget/decisions.py "$online/report" "$online/tables/decisions.csv"
fi
