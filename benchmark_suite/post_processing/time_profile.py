import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, line_kwargs, load_style_config

def plot_time_profile_from_df(df, **kwargs):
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
    time_field = kwargs.get('time_field', 't_algorithm')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)
    
    nb_problems = df['problem'].nunique()

    if ax is None:
        fig, ax = plt.subplots()
        if not kwargs.get('no_legend', False):
            fig.subplots_adjust(right=0.75)

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(df['solver'].unique(), config=style_config)

    for index, (solver_name, solver_df) in enumerate(df.groupby('solver')):
        times = np.sort(solver_df.loc[solver_df['success'], time_field].dropna().values)
        if len(times) == 0:
            continue
        pct_solved = 100.0 * (np.arange(1, len(times) + 1)) / nb_problems
        style = styles.get(solver_name, {})
        # repeat the last value out to the max time so unsolved problems flatten the curve
        ax.step(times, pct_solved, where='post', label=solver_name,
                **line_kwargs(style, index))

    ax.set_xscale('log')
    ax.set_xlabel(kwargs.get('xlabel', f'{time_field} [s]'))
    ax.set_ylabel(kwargs.get('ylabel', 'problems solved [%]'))
    ax.set_ylim(0, 100)
    # ax.set_title('Solver time profile')
    if not kwargs.get('no_legend', False):
        ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, which='both', alpha=0.3)
    plt.tight_layout()

    if save:
        file_name_appendix = kwargs.get('file_name_appendix', str(datetime.now().strftime("%Y_%m_%d_%H:%M:%S")))
        output_folder = kwargs.get('output_folder', 'benchmark_suite/output')
        img_name = f'{output_folder}/time_profile_' + file_name_appendix
        plt.savefig(f"{img_name}.png", dpi=300)

    if show:
        plt.show()

    return ax

def plot_time_profile(logger, **kwargs):
    df = logger.to_dataframe()
    return plot_time_profile_from_df(df, **kwargs)