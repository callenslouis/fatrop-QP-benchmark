"""Combine the per-worker CSV logs from run_parallel.sh into one merged
dataset, re-derive the summary text, and (optionally) regenerate the plots
that test_workflow.py normally produces at the end of a run.

Usage:
    python combine_logs.py worker_w01_1234 worker_w02_1234 ...
    python combine_logs.py --latest 6      # combine the 6 most-recently modified worker_*.csv logs
"""
import os
import sys
import glob
import pandas as pd

from benchmark_suite import *
from benchmark_suite.logging.logger import DEFAULT_LOG_DIR

log_dir = DEFAULT_LOG_DIR

if len(sys.argv) >= 3 and sys.argv[1] == '--latest':
    n = int(sys.argv[2])
    csv_paths = sorted(glob.glob(str(log_dir / "worker_*.csv")), key=os.path.getmtime)[-n:]
else:
    tags = sys.argv[1:]
    if not tags:
        raise SystemExit(__doc__)
    csv_paths = [log_dir / f"worker_{tag}.csv" for tag in tags]

# a worker that hit --timeout or crashed never called logger.save(), so it
# has no CSV; skip it rather than failing the whole combine.
missing = [p for p in csv_paths if not os.path.exists(p)]
for p in missing:
    print(f"  (skipping missing {p}, worker likely timed out or failed)")
csv_paths = [p for p in csv_paths if os.path.exists(p)]

if not csv_paths:
    raise SystemExit("No worker CSVs found to combine.")

print("Combining:")
for p in csv_paths:
    print(f"  {p}")

dfs = []
problem_offset = 0
for p in csv_paths:
    df = pd.read_csv(p)
    df['problem'] += problem_offset
    problem_offset = df['problem'].max() + 1
    dfs.append(df)

merged = pd.concat(dfs, ignore_index=True)

logger = Logger()
logger.records = merged.to_dict('records')
logger.problem_idx = int(merged['problem'].max())

logger.print_summary()
logger.print_all_error_messages()

csv_path, summary_path = logger.save(name="combined")
print(f"\nLogged combined results to {csv_path}")
print(f"Logged combined summary to {summary_path}")

plot_time_profile(logger, time_field='t_solver_func_call', show=True)
plot_iter_profile(logger, show=True)
plot_rel_error_distribution(logger, show=True)
plot_rel_error_distribution(logger, field='rel_obj_diff', show=True)
plot_fatrop_sub_timing(logger, show=True)
