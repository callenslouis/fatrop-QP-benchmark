import numpy as np
import matplotlib.pyplot as plt


def plot_time_profile(logger, time_field='t_total', ax=None, show=True):
    """Plot, for each solver, the percentage of problems solved within a given time.

    Only problems with a successful return status are counted as solved. The
    x-axis is the solve time (log scale, as is standard for solver performance
    profiles), the y-axis is the cumulative percentage of problems solved by
    that time.
    """
    df = logger.to_dataframe()
    nb_problems = df['problem'].nunique()

    if ax is None:
        fig, ax = plt.subplots()

    for solver_name, solver_df in df.groupby('solver'):
        times = np.sort(solver_df.loc[solver_df['success'], time_field].dropna().values)
        if len(times) == 0:
            continue
        pct_solved = 100.0 * (np.arange(1, len(times) + 1)) / nb_problems
        # repeat the last value out to the max time so unsolved problems flatten the curve
        ax.step(times, pct_solved, where='post', label=solver_name)

    ax.set_xscale('log')
    ax.set_xlabel(f'{time_field} [s]')
    ax.set_ylabel('problems solved [%]')
    ax.set_ylim(0, 100)
    ax.set_title('Solver time profile')
    ax.legend()
    ax.grid(True, which='both', alpha=0.3)

    if show:
        plt.show()

    return ax
