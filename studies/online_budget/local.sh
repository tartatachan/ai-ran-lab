#!/bin/sh
set -eu
umask 077
here=$(CDPATH= cd "$(dirname "$0")" && pwd)
cd "$here/../.."
out="build/online_budget"
pkg="$PWD"
default_bank="$PWD/build/reproduction"
export BUDGET_BANK="${BUDGET_BANK:-$default_bank}"
py=${PYTHON:-$PWD/.venv/bin/python}
export PYTHONPATH="$PWD:$pkg/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$out/cache" XDG_CACHE_HOME="$out/cache"
cmd=$1
shift
case "$cmd" in
    build|example)
        target=example-budget
        if [ "$cmd" = build ]; then
            "$py" -B -P -m studies.online_budget.setup
            target=online
        fi
        exec make -C "$pkg" -f Makefile -f "$here/online.mk" STUDY_DIR="$here" OUT="$out" "$target" ;;
    test) exec "$py" -B -P -m unittest studies.online_budget.test_policy studies.online_budget.test_report -v ;;
    smoke|run) exec "$py" -B -P -m studies.online_budget.run "$cmd" "$@" ;;
    score) exec "$py" -B -P -m studies.online_budget.review "$@" ;;
    *) exit 2 ;;
esac
