import matplotlib.pyplot as plt
import pandas as pd
from datetime import datetime

from benchmark_suite.logging.logger import add_initial_guess_column, initial_guess_modes


class _ModeLog:
    """Logger stand-in serving one initial-guess mode of a log, so that both
    logger-style (plot_x(logger)) and DataFrame-style (plot_x_from_df(df))
    plot functions can be passed to plot_per_mode."""

    def __init__(self, df):
        self.df = df

    def to_dataframe(self):
        return self.df


def split_by_mode(data):
    """Yield (mode, df) for every initial-guess mode ('zero', 'warm') in data,
    a Logger(-like object with to_dataframe()) or a DataFrame. Old logs
    without an 'initial_guess' column are all 'zero'."""
    df = data if isinstance(data, pd.DataFrame) else data.to_dataframe()
    df = add_initial_guess_column(df)
    for mode in initial_guess_modes(df):
        yield mode, df[df['initial_guess'] == mode]


def plot_per_mode(plot_fn, data, name, *args, show=True, save=True, title=True,
                  output_folder='benchmark_suite/output', file_name_appendix=None,
                  use_df=False, **kwargs):
    """Call plot_fn once per initial-guess mode in data, so that zero and warm
    runs never end up in one figure. All denominators (e.g. "% problems
    solved") are then counted within one mode.

    plot_fn must accept show/save keyword arguments and return the Axes it drew
    on (all plot functions in post_processing do); it is called with save=False,
    show=False and this function adds the mode to the title and saves the figure
    as {output_folder}/{name}_{mode}_{file_name_appendix}.png. plot_fn gets a
    logger-like object, or the DataFrame of the mode if use_df=True (for the
    *_from_df functions). Returns {mode: Axes}.
    """
    if file_name_appendix is None:
        file_name_appendix = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
    axes = {}
    for mode, df_mode in split_by_mode(data):
        ax = plot_fn(df_mode if use_df else _ModeLog(df_mode), *args,
                     show=False, save=False, **kwargs)
        if kwargs.get('xlim') is not None:
            ax.set_xlim(kwargs['xlim'])
        if ax is None:
            continue
        if title:
            base_title = ax.get_title()
            ax.set_title(f"{base_title} ({mode} initial guess)" if base_title else f"{mode} initial guess")
        if save:
            ax.figure.savefig(f"{output_folder}/{name}_{mode}_{file_name_appendix}.png",
                              dpi=300, bbox_inches='tight')
        if show:
            plt.show()
        axes[mode] = ax
    return axes
