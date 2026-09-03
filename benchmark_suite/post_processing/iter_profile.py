import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, load_style_config


def plot_iter_profile(logger, **kwargs):
    """Plot, for each solver, the percentage of problems solved within a given
    number of iterations.

    Same construction as `plot_time_profile`, but with the iteration count
    (`nb_iter`) on the x-axis instead of solve time. Only problems with a
    successful return status are counted as solved, and solvers with no
    iteration data (all-NaN `nb_iter`) are skipped.

    Line colors/styles come from `plot_style.yaml` (see plot_style.py):
    related solvers (e.g. fatrop / fatrop-qp, or all hpipm-* variants) share
    a hue, and linestyle is derived from variant tokens (e.g. partial
    condensing is dashed). Pass `style_config` to use an already-loaded
    config dict instead of re-reading the file.
    """
    iter_field = kwargs.get('iter_field', 'nb_iter')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)

    df = logger.to_dataframe()
    nb_problems = df['problem'].nunique()

    if iter_field not in df.columns or df[iter_field].dropna().empty:
        return None

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.subplots_adjust(right=0.75)

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(df['solver'].unique(), config=style_config)

    for solver_name, solver_df in df.groupby('solver'):
        iters = np.sort(solver_df.loc[solver_df['success'], iter_field].dropna().values)
        if len(iters) == 0:
            continue
        pct_solved = 100.0 * (np.arange(1, len(iters) + 1)) / nb_problems
        style = styles.get(solver_name, {})
        # repeat the last value out to the max iter count so unsolved problems flatten the curve
        ax.step(iters, pct_solved, where='post', label=solver_name,
                 color=style.get('color'), linestyle=style.get('linestyle', 'solid'))

    ax.set_xscale('log')
    ax.set_xlabel(f'{iter_field} [-]')
    ax.set_ylabel('problems solved [%]')
    ax.set_ylim(0, 100)
    ax.set_title('Solver iteration profile')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, which='both', alpha=0.3)

    if save:
        curr_time_string = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
        img_name = 'benchmark_suite/output/iter_profile_' + str(curr_time_string)
        plt.savefig(f"{img_name}.png", dpi=300)

    if show:
        plt.show()

    return ax
