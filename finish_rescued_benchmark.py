"""Finish a run_parallel_benchmark.py run whose results were dumped from the
still-running main process (because one worker hung and killing it would
crash the main process and lose everything).

The dump is a pickled copy of the main process's `worker_loggers` list:
one Logger per finished worker, None for workers that never finished.
This script does what run_parallel_benchmark.py would have done after its
main loop: merge, print summaries, save the combined CSV, and plot.

apt-get update && apt-get install gdb
MAIN=$(pgrep -o -f run_parallel_benchmark.py); echo $MAIN
gdb -p $MAIN -batch \
  -ex 'call (int)PyGILState_Ensure()' \
  -ex 'call (int)PyRun_SimpleString("import pickle, __main__; f = open(\"/fatrop-QP-benchmark/worker_loggers.pkl\", \"wb\"); pickle.dump(__main__.worker_loggers, f); f.close()")' \
  -ex 'call (void)PyGILState_Release($1)'
python3 finish_rescued_benchmark.py worker_loggers.pkl

Usage: python3 finish_rescued_benchmark.py [path/to/worker_loggers.pkl]
"""
import sys
import pickle
from benchmark_suite import *

dump_path = sys.argv[1] if len(sys.argv) > 1 else 'worker_loggers.pkl'
with open(dump_path, 'rb') as f:
    worker_loggers = pickle.load(f)

missing = [i for i, logger in enumerate(worker_loggers) if logger is None]
print(f"Loaded {len(worker_loggers) - len(missing)}/{len(worker_loggers)} worker results"
      + (f" (missing workers: {missing})" if missing else ""))
worker_loggers = [(i, logger) for i, logger in enumerate(worker_loggers) if logger is not None]

# same merge as run_parallel_benchmark.py: remap each worker-local problem
# index to a unique contiguous index, per problem group so the zero and warm
# records of a problem keep sharing an index
combined_logger = Logger()
for _, logger in worker_loggers:
    combined_logger.nb_warm_skipped += logger.nb_warm_skipped
    local_to_combined = {}
    for record in logger.records:
        local_idx = record['problem']
        if local_idx not in local_to_combined:
            combined_logger.problem_idx += 1
            local_to_combined[local_idx] = combined_logger.problem_idx
        record = dict(record)
        record['problem'] = local_to_combined[local_idx]
        combined_logger.records.append(record)

for i, logger in worker_loggers:
    print(f"\n=== Worker {i} summary ===")
    logger.print_summary()

print("\n=== Combined summary ===")
combined_logger.print_summary()
combined_logger.print_all_error_messages()

csv_path, summary_path = combined_logger.save()
print(f"\nLogged combined results to {csv_path}")

# one figure per initial-guess mode
plot_per_mode(plot_time_profile, combined_logger, 'time_profile', time_field='t_total', show=True)
plot_per_mode(plot_rel_error_distribution, combined_logger, 'rel_err_norm_dist', show=True)
plot_per_mode(plot_rel_error_distribution, combined_logger, 'rel_obj_diff_dist', field='rel_obj_diff', show=True)
