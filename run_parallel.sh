#!/usr/bin/env bash
# Build one large dataset by running several run_worker.py processes concurrently.
#
# Usage: ./run_parallel.sh <total_problems> <nb_workers>
# Example: ./run_parallel.sh 2000 6
#
# Each worker gets an even (or near-even) share of total_problems and writes
# its own CSV under benchmark_suite/logs/ (worker_<tag>.csv). Once all
# workers finish, combine the logs with:
#   python combine_logs.py worker_w0 worker_w1 ... (or just: python combine_logs.py --latest N)

set -euo pipefail

TOTAL=${1:?total number of problems required}
WORKERS=${2:?number of parallel workers required}

PER_WORKER=$(( (TOTAL + WORKERS - 1) / WORKERS ))

echo "Running $WORKERS workers, ~$PER_WORKER problems each (total ~$((PER_WORKER * WORKERS)))"

pids=()
tags=()
for i in $(seq 1 "$WORKERS"); do
    tag="w$(printf '%02d' "$i")_$$"
    tags+=("$tag")
    python3 run_worker.py "$PER_WORKER" "$tag" &
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    wait "$pid" || fail=1
done

if [ "$fail" -ne 0 ]; then
    echo "One or more workers failed. Check output above."
    exit 1
fi

echo "All workers done. Combining logs..."
python3 combine_logs.py "${tags[@]}"
