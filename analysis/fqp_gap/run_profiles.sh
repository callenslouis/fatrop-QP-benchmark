#!/bin/bash
# Phase 3: perf profiles of fatrop-qp-fast (PLT-free -g build, same code as installed)
# and hpipm-speed-none on a few seeds, then the per-iteration category split.
# Run inside the container from analysis/fqp_gap:  bash run_profiles.sh 1 7 5
set -e
CORE=${CORE:-40}
PERF=/tmp/perf_host/p
OUT=/tmp/fqp_gap/perf
mkdir -p $OUT out
for seed in "$@"; do
  for solver in fatrop-qp-fast hpipm-speed-none; do
    reps=$([ "$seed" = 5 ] && echo 300 || echo 1500)
    LD_LIBRARY_PATH=/tmp/fatrop_dbg/build_symb/src:$LD_LIBRARY_PATH taskset -c $CORE \
      $PERF record -q -e cycles:pp --call-graph lbr -o $OUT/${solver}_s$seed.data -- \
      python3 profile_loop.py --seed $seed --solver $solver --reps $reps 2> out/prof_${solver}_s$seed.log
    grep -v Warning out/prof_${solver}_s$seed.log
    usit=$(grep -o 'per it [0-9.]*' out/prof_${solver}_s$seed.log | awk '{print $3}')
    python3 categorize_perf.py $OUT/${solver}_s$seed.data --solver ${solver%%-*} --us-per-it $usit \
      | tee out/cat_${solver}_s$seed.txt
  done
done
