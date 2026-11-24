#!/bin/bash
# Compare libfatrop variants on fatrop-qp-fast (24 random seeds, cold), alternating the
# variants over ROUNDS rounds to cancel clock drift. Variant "stock" = installed library;
# any other name V uses /tmp/fatrop_dbg/build_V/src via LD_LIBRARY_PATH.
# Run inside the container from analysis/fqp_gap:
#   bash compare_builds.sh TAG stock symb native ...   -> out/cmp_TAG_<variant>_<round>.csv
set -e
TAG=$1; shift
ROUNDS=${ROUNDS:-2}; REPS=${REPS:-5}; CORE=${CORE:-40}; SEEDS=${SEEDS:-$(seq 1 24)}
SOLVERS=${SOLVERS:-fatrop-qp-fast}
BASE_LD=/solvers/acados/lib:/usr/local/lib
for r in $(seq 1 $ROUNDS); do
  for v in "$@"; do
    if [ "$v" = stock ]; then LD=$BASE_LD; else LD=/tmp/fatrop_dbg/build_$v/src:$BASE_LD; fi
    LD_LIBRARY_PATH=$LD taskset -c $CORE python3 baseline.py --seeds $SEEDS --reps $REPS \
      --solvers $SOLVERS --out out/cmp_${TAG}_${v}_$r.csv 2>&1 | grep -v Warning | tail -1
  done
done
python3 compare_builds.py $TAG "$@"
