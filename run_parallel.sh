#!/usr/bin/env bash
# Build one large dataset by running several run_worker.py processes concurrently.
#
# Usage: ./run_parallel.sh <total_problems> <nb_workers> [timeout]
# Example: ./run_parallel.sh 2000 6         # no timeout
#          ./run_parallel.sh 2000 6 30m     # kill any worker still running after 30 minutes
#
# [timeout] is passed straight to GNU `timeout` (e.g. 30m, 2h, 900 for seconds).
# A timed-out worker is sent SIGTERM, then SIGKILL 10s later if still alive;
# it saves no CSV of its own, so it's simply excluded from the combined set
# (the problems it already finished are lost, but every other worker's
# results are kept).
#
# Each worker gets an even (or near-even) share of total_problems and writes
# its own CSV under benchmark_suite/logs/ (worker_<tag>.csv). Once all
# workers finish (or time out), the per-worker CSVs are combined into
# combined.csv / combined_summary.txt and the individual worker_*.csv/.txt
# files are deleted, so only the merged dataset remains.

# Ctrl+C (or `kill`/`kill -TERM $(pgrep -f run_parallel.sh)`) manually triggers
# the same "stop now, combine what's there" path as an automatic --timeout:
# it kills every worker, then still combines and cleans up.

set -uo pipefail

TOTAL=${1:?total number of problems required}
WORKERS=${2:?number of parallel workers required}
TIMEOUT=${3:-}

PER_WORKER=$(( (TOTAL + WORKERS - 1) / WORKERS ))

echo "Running $WORKERS workers, ~$PER_WORKER problems each (total ~$((PER_WORKER * WORKERS)))"
if [ -n "$TIMEOUT" ]; then
    echo "Per-worker timeout: $TIMEOUT"
fi

pids=()
tags=()
interrupted=0

finish() {
    echo "Combining logs..."
    python3 combine_logs.py "${tags[@]}"

    echo "Cleaning up per-worker logs..."
    for tag in "${tags[@]}"; do
        rm -f "benchmark_suite/logs/worker_${tag}.csv" "benchmark_suite/logs/worker_${tag}_summary.txt"
    done
}

cleanup() {
    interrupted=1
    echo "Interrupted — killing worker processes..."
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    for pid in "${pids[@]}"; do
        wait "$pid" 2>/dev/null
    done
    finish
    exit 130
}
trap cleanup INT TERM

for i in $(seq 1 "$WORKERS"); do
    tag="w$(printf '%02d' "$i")_$$"
    tags+=("$tag")
    position=$((i - 1))
    if [ -n "$TIMEOUT" ]; then
        timeout --kill-after=10s "$TIMEOUT" python3 run_worker.py "$PER_WORKER" "$tag" "$position" &
    else
        python3 run_worker.py "$PER_WORKER" "$tag" "$position" &
    fi
    pids+=($!)
done

fail=0
for pid in "${pids[@]}"; do
    if ! wait "$pid"; then
        code=$?
        if [ "$code" -eq 124 ]; then
            echo "Worker (pid $pid) timed out — excluding it, keeping the rest"
        else
            fail=1
        fi
    fi
done

if [ "$interrupted" -ne 0 ]; then
    # cleanup's trap already handled combining and exits the shell itself
    exit 130
fi

if [ "$fail" -ne 0 ]; then
    echo "One or more workers failed (not just timed out). Check output above."
    exit 1
fi

finish
