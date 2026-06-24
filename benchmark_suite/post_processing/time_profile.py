import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, load_style_config


def plot_time_profile(logger, **kwargs):
    """Plot, for each solver, the percentage of problems solved within a given time.

    Only problems with a successful return status are counted as solved. The
    x-axis is the solve time (log scale, as is standard for solver performance
    profiles), the y-axis is the cumulative percentage of problems solved by
    that time.

    Line colors/styles come from `plot_style.yaml` (see plot_style.py):
    related solvers (e.g. fatrop / fatrop-qp, or all hpipm-* variants) share
    a hue, and linestyle is derived from variant tokens (e.g. partial
    condensing is dashed). Pass `style_config` to use an already-loaded
    config dict instead of re-reading the file.
    """
    # default params
    time_field = kwargs.get('time_field', 't_total')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)
    
    df = logger.to_dataframe()
    nb_problems = df['problem'].nunique()

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.subplots_adjust(right=0.75)

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(df['solver'].unique(), config=style_config)

    for solver_name, solver_df in df.groupby('solver'):
        times = np.sort(solver_df.loc[solver_df['success'], time_field].dropna().values)
        if len(times) == 0:
            continue
        pct_solved = 100.0 * (np.arange(1, len(times) + 1)) / nb_problems
        style = styles.get(solver_name, {})
        # repeat the last value out to the max time so unsolved problems flatten the curve
        ax.step(times, pct_solved, where='post', label=solver_name,
                 color=style.get('color'), linestyle=style.get('linestyle', 'solid'))

    ax.set_xscale('log')
    ax.set_xlabel(f'{time_field} [s]')
    ax.set_ylabel('problems solved [%]')
    ax.set_ylim(0, 100)
    ax.set_title('Solver time profile')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, which='both', alpha=0.3)

    if save:
        curr_time_string = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
        img_name = 'benchmark_suite/output/time_profile_' + str(curr_time_string)
        plt.savefig(f"{img_name}.png", dpi=300)

    if show:
        plt.show()

    return ax
