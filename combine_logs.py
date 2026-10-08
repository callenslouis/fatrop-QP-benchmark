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
from benchmark_suite.logging.logger import DEFAULT_LOG_DIR, read_log_csv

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

# the zero and warm records of one problem share its 'problem' index, so a
# constant offset per file keeps them paired
dfs = []
problem_offset = 0
for p in csv_paths:
    df = read_log_csv(p)  # old logs without 'initial_guess' are read as 'zero'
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

# one figure per initial-guess mode
plot_per_mode(plot_time_profile, logger, 'time_profile', time_field='t_solver_func_call', show=True)
plot_per_mode(plot_iter_profile, logger, 'iter_profile', show=True)
plot_per_mode(plot_rel_error_distribution, logger, 'rel_err_norm_dist', show=True)
plot_per_mode(plot_rel_error_distribution, logger, 'rel_obj_diff_dist', field='rel_obj_diff', show=True)
plot_per_mode(plot_fatrop_sub_timing, logger, 'fatrop_sub_timing', show=True)
