#!/bin/sh
set -eu
umask 077
cd "$(dirname "$0")/../../.."
bb="$PWD/build/mac_bounded"
pkg="$PWD"
export PYTHONPATH="$PWD/build:$PWD:$pkg/python"
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLCONFIGDIR="$PWD/build/cache" XDG_CACHE_HOME="$PWD/build/cache"
cmd=$1
shift
case "$cmd" in
  build)
    .venv/bin/python -B studies/mac_timing/bounded/prepare.py
    .venv/bin/python -B "$bb/overlay.py"
    exec make -C "$pkg" -f Makefile -f "$bb/host.mk" TIMING="$bb" WORK="$bb" pace ;;
  smoke) exec .venv/bin/python -B -P -m mac_bounded.runtime ;;
  aa) exec .venv/bin/python -B -P -m mac_bounded.trial aa "$@" ;;
  select) exec .venv/bin/python -B -P -m mac_bounded.review select "$@" ;;
  *) exit 2 ;;
esac
