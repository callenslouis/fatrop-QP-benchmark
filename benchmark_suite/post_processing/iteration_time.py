import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, load_style_config


def plot_time_per_iteration(logger, **kwargs):
    """Plot, for each solver, the computation time at every logged iteration
    (the `problem` index in the logger), with the iteration number on the
    x-axis. Intended for closed-loop / MPC-style logs where every logged
    "problem" is one MPC iteration, so this shows how solve time evolves
    over the simulation rather than a cross-problem performance profile.

    Only successful solves are plotted; failed iterations are left as gaps.
    """
    time_field = kwargs.get('time_field', 't_total')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)
    marker = kwargs.get('marker', 'o')

    df = logger.to_dataframe()

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.subplots_adjust(right=0.75)

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(df['solver'].unique(), config=style_config)

    for solver_name, solver_df in df.groupby('solver'):
        solver_df = solver_df.sort_values('problem')
        solver_df = solver_df[solver_df['success'] & solver_df[time_field].notna()]
        if solver_df.empty:
            continue
        style = styles.get(solver_name, {})
        ax.plot(solver_df['problem'], solver_df[time_field], marker=marker,
                markersize=4, label=solver_name,
                color=style.get('color'), linestyle=style.get('linestyle', 'solid'))

    ax.set_yscale('log')
    ax.set_xlabel('MPC iteration')
    ax.set_ylabel(f'{time_field} [s]')
    ax.set_title('Solver computation time per MPC iteration')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, which='both', alpha=0.3)

    if save:
        curr_time_string = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
        img_name = 'benchmark_suite/output/time_per_iteration_' + str(curr_time_string)
        plt.savefig(f"{img_name}.png", dpi=300)

    if show:
        plt.show()

    return ax
