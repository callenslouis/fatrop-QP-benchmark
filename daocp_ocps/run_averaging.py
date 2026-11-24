"""
Average the repeated runs of run_daocp_benchmark.py per MPC step (pandas only,
so the post-processing can use it without CasADi / acados).

run_daocp_benchmark.py --runs R solves every (problem, solver) MPC loop R times,
each run an independent process; the records have a 'run' column (0..R-1). As
in the DAOCP paper, the timings are averaged over the runs per MPC step:
average_over_runs() returns one record per (scenario, solver, mpc_step) with

  - every timing column (t_* and the solver stats *_time) aggregated over the
    runs ('mean' as in the DAOCP paper, or 'median', more robust to a single
    disturbed run), plus t_algorithm_min / t_algorithm_max over the runs
  - success: True only if the step was solved successfully in every run
  - n_runs: the number of runs that reached the step (a loop can stop early)
  - all other columns from the lowest run (they are the same in every run: the
    runs are deterministic, see same_as_accuracy_run in run_daocp_benchmark.py)

Logs without a 'run' column (a single run) are returned unchanged, plus n_runs = 1.
"""

import numpy as np
import pandas as pd

KEYS = ['scenario', 'solver', 'mpc_step']


def timing_columns(df):
    return [c for c in df.columns
            if (c.startswith('t_') or c.endswith('_time')) and pd.api.types.is_numeric_dtype(df[c])]


def as_bool(series):
    if series.dtype == bool:
        return series
    return series.astype(str).str.lower() == 'true'


def number_of_runs(df):
    return int(df['run'].nunique()) if 'run' in df.columns else 1


def average_over_runs(df, how='mean'):
    """One record per (scenario, solver, mpc_step), timings aggregated over the runs."""
    if how not in ('mean', 'median'):
        raise ValueError(f"how must be 'mean' or 'median', got {how!r}")
    df = df.copy()
    df['success'] = as_bool(df['success'])
    if 'run' not in df.columns:
        return df.assign(n_runs=1)
    df = df.sort_values(KEYS + ['run'], kind='stable')
    grouped = df.groupby(KEYS, sort=False)
    # the non-timing columns: the whole record of the lowest run (groupby.first() would
    # take the first non-missing value per column, possibly from different runs)
    out = df.drop_duplicates(KEYS, keep='first').set_index(KEYS)
    times = timing_columns(df)
    out[times] = grouped[times].agg(how)
    out['t_algorithm_min'] = grouped['t_algorithm'].min()
    out['t_algorithm_max'] = grouped['t_algorithm'].max()
    out['success'] = grouped['success'].all()
    out['n_runs'] = grouped['run'].nunique()
    out = out.reset_index().drop(columns='run')
    # keep the column order of the log (KEYS moved back to their place)
    order = [c for c in df.columns if c != 'run'] + ['t_algorithm_min', 't_algorithm_max', 'n_runs']
    return out[[c for c in order if c in out.columns]]


def average_records(records, how='mean'):
    """average_over_runs() on a list of record dicts; returns a list of dicts
    (missing values as None, like the records of MpcLogger)."""
    if not records:
        return []
    df = average_over_runs(pd.DataFrame(records), how)
    return df.replace({np.nan: None}).to_dict('records')
