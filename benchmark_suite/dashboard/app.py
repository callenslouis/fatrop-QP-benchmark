"""Interactive dashboard for inspecting benchmark log CSVs.

Run with:
    streamlit run benchmark_suite/dashboard/app.py

Loads a log CSV (defaults to the most recently modified file in
benchmark_suite/logs/, switchable via a dropdown), lets the user
pick the initial-guess mode ('zero' / 'warm'; everything shown covers
that mode only), which solvers to include, filter problems by dimension ranges
(N, nx, nu, ng_eq, ng_ineq), and renders a solver profile plot
(cumulative % of problems solved vs. time or iteration count; t_algorithm
by default), in either the thesis style (plot_style_thesis.yaml, default) or
the default style (plot_style.yaml),
matching the style of benchmark_suite.post_processing.time_profile
and iter_profile.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from benchmark_suite.logging.logger import initial_guess_modes, read_log_csv
from benchmark_suite.post_processing.plot_style import (
    DEFAULT_CONFIG_PATH, get_solver_styles, line_kwargs, load_style_config,
)

LOG_DIR = Path(__file__).resolve().parents[1] / "logs"

# plot style name -> style config file (first entry is the default)
STYLE_CONFIGS = {
    "thesis": DEFAULT_CONFIG_PATH.with_name("plot_style_thesis.yaml"),
    "default": DEFAULT_CONFIG_PATH,
}

# (derived column, display name) for the always-average dimension sliders
AVG_DIM_FILTERS = [
    ("avg_nx", "nx (avg per stage)"),
    ("avg_nu", "nu (avg per stage)"),
]

# constraint dims offer two representations, toggled in the sidebar
CONSTRAINT_DIMS = [
    ("ng_eq", "ng_eq"),
    ("ng_ineq", "ng_ineq"),
]


def add_derived_columns(df):
    """Add per-stage averages and constraint-density fractions.

    nx/nu/ng_eq/ng_ineq are per-stage arrays of length N+1 (see
    Logger._problem_dims), so total_* / (N+1) gives the average value
    over the horizon. Constraint counts are also expressed as a
    fraction of (nx + nu) per stage, to surface highly- vs
    loosely-constrained problems independent of problem size.
    """
    df = df.copy()
    stages = df['N'] + 1
    df['avg_nx'] = df['total_nx'] / stages
    df['avg_nu'] = df['total_nu'] / stages
    df['avg_ng_eq'] = df['total_ng_eq'] / stages
    df['avg_ng_ineq'] = df['total_ng_ineq'] / stages
    denom = df['total_nx'] + df['total_nu']
    df['frac_ng_eq'] = df['total_ng_eq'] / denom.replace(0, np.nan)
    df['frac_ng_ineq'] = df['total_ng_ineq'] / denom.replace(0, np.nan)
    return df


st.set_page_config(page_title="Benchmark Profile", layout="wide")


# @st.cache_data
def list_log_files(log_dir):
    files = sorted(Path(log_dir).glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    # filter out worker logs (containing "worker")
    files = [p for p in files if "worker" not in p.name]
    return files


# @st.cache_data
def load_log(path_str, mtime):
    """mtime is included only to bust the cache if the file changes on disk.
    Old logs without an 'initial_guess' column are read as 'zero'."""
    return read_log_csv(path_str)


def main():
    st.title("Solver performance profile")

    log_files = list_log_files(LOG_DIR)
    if not log_files:
        st.error(f"No log CSV files found in {LOG_DIR}")
        return

    labels = [p.name for p in log_files]
    selected_label = st.sidebar.selectbox("Log file", labels, index=0)
    csv_path = log_files[labels.index(selected_label)]
    df = load_log(str(csv_path), csv_path.stat().st_mtime)

    # filter on the initial-guess mode before anything else, so that all
    # counts, sliders and profiles cover the selected mode only
    modes = initial_guess_modes(df)
    mode = st.sidebar.radio("Initial guess", options=modes, index=0, horizontal=True)
    df = df[df['initial_guess'] == mode]
    df = add_derived_columns(df)

    st.sidebar.caption(f"{len(df)} rows, {df['problem'].nunique()} problems")

    all_solvers = sorted(df['solver'].unique())
    selected_solvers = st.sidebar.multiselect(
        "Solvers", options=all_solvers, default=all_solvers,
    )

    st.sidebar.markdown("---")
    st.sidebar.subheader("Problem dimension filters")

    def add_slider(col, display_name, fmt=None):
        nonlocal mask
        if col not in df.columns or df[col].dropna().empty:
            return
        col_min = float(df[col].min())
        col_max = float(df[col].max())
        if np.isclose(col_min, col_max):
            st.sidebar.caption(f"{display_name}: {col_min:.2f} (fixed)")
            return
        slider_kwargs = dict(min_value=col_min, max_value=col_max, value=(col_min, col_max))
        if fmt is not None:
            slider_kwargs['format'] = fmt
        lo, hi = st.sidebar.slider(display_name, **slider_kwargs)
        mask &= df[col].between(lo, hi) | df[col].isna()

    mask = pd.Series(True, index=df.index)

    # N is an integer stage count, kept as-is
    if 'N' in df.columns and not df['N'].dropna().empty:
        n_min, n_max = int(df['N'].min()), int(df['N'].max())
        if n_min == n_max:
            st.sidebar.caption(f"N: {n_min} (fixed)")
        else:
            lo, hi = st.sidebar.slider("N", min_value=n_min, max_value=n_max, value=(n_min, n_max))
            mask &= df['N'].between(lo, hi) | df['N'].isna()

    for col, display_name in AVG_DIM_FILTERS:
        add_slider(col, display_name, fmt="%.1f")

    constraint_mode = st.sidebar.radio(
        "Constraint sizing (ng_eq / ng_ineq)",
        options=["Average per stage", "Fraction of (nx + nu)"],
        index=0,
    )
    for base, display_name in CONSTRAINT_DIMS:
        if constraint_mode == "Average per stage":
            add_slider(f"avg_{base}", f"{display_name} (avg per stage)", fmt="%.1f")
        else:
            add_slider(f"frac_{base}", f"{display_name} / (nx + nu)", fmt="%.2f")

    mask &= df['solver'].isin(selected_solvers)
    filtered = df[mask]

    x_field = st.sidebar.selectbox(
        "X-axis field",
        options=["t_total", "t_solver_func_call", "t_algorithm", "t_func_eval", "nb_iter"],
        index=2,
    )
    x_unit = "[-]" if x_field == "nb_iter" else "[s]"

    style_name = st.sidebar.radio("Plot style", options=list(STYLE_CONFIGS), index=0, horizontal=True)

    nb_problems = filtered['problem'].nunique()
    st.sidebar.caption(f"{nb_problems} problems match current filters")

    if filtered.empty or nb_problems == 0:
        st.warning("No data matches the current filters.")
        return

    fig, ax = plt.subplots(figsize=(10, 6))
    style_config = load_style_config(STYLE_CONFIGS[style_name])
    styles = get_solver_styles(filtered['solver'].unique(), config=style_config)

    for index, (solver_name, solver_df) in enumerate(filtered.groupby('solver')):
        values = np.sort(solver_df.loc[solver_df['success'], x_field].dropna().values)
        if len(values) == 0:
            continue
        pct_solved = 100.0 * (np.arange(1, len(values) + 1)) / nb_problems
        style = styles.get(solver_name, {})
        ax.step(values, pct_solved, where='post', label=solver_name,
                **line_kwargs(style, index))

    ax.set_xscale('log')
    ax.set_xlabel(f'{x_field} {x_unit}')
    ax.set_ylabel('problems solved [%]')
    ax.set_ylim(0, 100)
    ax.set_title(f'Solver profile ({mode} initial guess)')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, which='both', alpha=0.3)
    fig.subplots_adjust(right=0.75)

    st.pyplot(fig)

    with st.expander("Filtered data"):
        st.dataframe(filtered)


if __name__ == "__main__":
    main()
