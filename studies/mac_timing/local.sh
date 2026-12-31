#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/../.."
x="$PWD/studies/mac_timing"
pkg="$PWD"
export PYTHONPATH="$PWD:$pkg/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/build/cache" XDG_CACHE_HOME="$PWD/build/cache"
cmd=$1
shift
case "$cmd" in
  build)
    .venv/bin/python -B "$x/overlay.py"
    exec make -C "$pkg" -f Makefile -f "$x/host.mk" TIMING="$x" WORK="$PWD/build/mac_timing" pace ;;
  smoke) exec .venv/bin/python -B -P -m studies.mac_timing.runtime ;;
  aa|new) exec .venv/bin/python -B -P -m studies.mac_timing.trial "$cmd" "$@" ;;
  select|score) exec .venv/bin/python -B -P -m studies.mac_timing.review "$cmd" "$@" ;;
  test) exec .venv/bin/python -B -P -m unittest studies.mac_timing.test_host studies.mac_timing.test_analyze -v ;;
  *) exit 2 ;;
esac
