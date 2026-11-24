#!/bin/bash
# Per-iteration split of the patched fatrop-qp-fast (fatrop_qp_lean_fused.patch, build in
# /tmp/fatrop_dbg/build_qp) and hpipm-speed-none on the given seeds.
# Run inside the container from analysis/fqp_gap:  bash run_profiles_patched.sh 1 7 5
set -e
CORE=${CORE:-40}; PERF=/tmp/perf_host/p; OUT=/tmp/fqp_gap/perf
mkdir -p $OUT out
for seed in "$@"; do
  for solver in fatrop-qp-fast hpipm-speed-none; do
    reps=$([ "$seed" = 5 ] && echo 300 || echo 1500)
    LD_LIBRARY_PATH=/tmp/fatrop_dbg/build_qp/src:$LD_LIBRARY_PATH taskset -c $CORE \
      $PERF record -q -e cycles:pp --call-graph lbr -o $OUT/p_${solver}_s$seed.data -- \
      python3 profile_loop.py --seed $seed --solver $solver --reps $reps 2> out/pprof_${solver}_s$seed.log
    usit=$(grep -o 'per it [0-9.]*' out/pprof_${solver}_s$seed.log | awk '{print $3}')
    grep -v Warning out/pprof_${solver}_s$seed.log
    python3 categorize_perf.py $OUT/p_${solver}_s$seed.data --solver ${solver%%-*} --us-per-it $usit \
      > out/pcat_${solver}_s$seed.txt
  done
done
