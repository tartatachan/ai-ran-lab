#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/../.."
py=${PYTHON:-$PWD/.venv/bin/python}
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD:$PWD/python"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/build/matplotlib" XDG_CACHE_HOME="$PWD/build/cache"
cmd=$1
shift
case "$cmd" in
    example) exec make -f Makefile -f studies/reserve/reserve.mk reserve-example ;;
    build)
        "$py" -P -B -m studies.reserve.build
        exec make -f Makefile -f studies/reserve/reserve.mk reserve ;;
    test) exec "$py" -P -B -m unittest studies.reserve.test_reserve -v ;;
    run) exec "$py" -P -B -m studies.reserve.run "$@" ;;
    score) exec "$py" -P -B -m studies.reserve.score "$@" ;;
    *) exit 2 ;;
esac
