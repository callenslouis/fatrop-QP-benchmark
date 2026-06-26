import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, load_style_config


def _kde_in_log_space(data, n_points=300):
    """Estimate density of `data` using a Gaussian KDE computed in log10 space.

    Returns (y_vals, density) where y_vals are the original-scale values and
    density is normalised so its maximum is 1. Works correctly when the result
    is plotted on a log/symlog y-axis because the KDE bandwidth is chosen in
    the space that matches the axis scale.
    """
    pos = data[data > 0]
    if len(pos) < 2:
        return None, None
    log_data = np.log10(pos)
    std = np.std(log_data)
    if std == 0:
        std = 1e-3
    bw = 1.06 * std * len(log_data) ** (-0.2)   # Silverman's rule
    lo = log_data.min() - 3 * bw
    hi = log_data.max() + 3 * bw
    grid = np.linspace(lo, hi, n_points)
    # Gaussian KDE evaluated on the log-space grid
    density = np.mean(
        np.exp(-0.5 * ((grid[:, None] - log_data[None, :]) / bw) ** 2), axis=1
    )
    density /= density.max()
    return 10 ** grid, density


_FIELD_LABELS = {
    'rel_err_norm': 'relative solution error  ||x - x_ref|| / ||x_ref||',
    'rel_obj_diff': 'relative objective error  |f - f_ref| / |f_ref|',
}

_FIELD_TITLES = {
    'rel_err_norm': 'Distribution of solution relative error',
    'rel_obj_diff': 'Distribution of objective relative error',
}


def plot_rel_error_distribution(logger, solvers=None, **kwargs):
    """Plot the distribution of a relative error metric across problems for each solver.

    The KDE is computed in log10 space so the shaded violin area is correctly
    proportioned on the symlog y-axis. Individual problem points are overlaid
    as a jittered strip. Only problems where both the solver and the reference
    succeeded are included.

    Parameters
    ----------
    logger : Logger
        Populated logger instance.
    solvers : list[str] | None
        Subset of solver names to include. Defaults to all solvers in the log.
    **kwargs :
        field        – column to plot: 'rel_err_norm' (default) or 'rel_obj_diff'
        ax           – existing Axes to draw on (creates a new figure if None)
        show         – bool, default True
        save         – bool, default True
        style_config – pre-loaded style config dict
        linthresh    – linear threshold for symlog y-axis (default 1e-6)
        half_width   – max half-width of violin in axis units (default 0.35)
        jitter       – horizontal jitter width for strip plot (default 0.08)
    """
    field = kwargs.get('field', 'rel_err_norm')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)
    linthresh = kwargs.get('linthresh', 1e-6)
    half_width = kwargs.get('half_width', 0.35)
    jitter = kwargs.get('jitter', 0.08)

    df = logger.to_dataframe()
    df_ok = df[df['success'] & df['ref_success'] & df[field].notna()]

    if solvers is not None:
        df_ok = df_ok[df_ok['solver'].isin(solvers)]

    solver_names = [s for s in df['solver'].unique() if s in df_ok['solver'].unique()]
    if not solver_names:
        print("No data available for rel_err_norm distribution plot.")
        return

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(solver_names, config=style_config)

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, len(solver_names) * 0.9), 6))
        fig.subplots_adjust(bottom=0.2)

    rng = np.random.default_rng(0)

    for i, solver_name in enumerate(solver_names):
        data = df_ok.loc[df_ok['solver'] == solver_name, field].values
        print(f"{solver_name} - {len(data)}")
        if len(data) == 0:
            continue

        style = styles.get(solver_name, {})
        color = style.get('color', '#333333')

        # --- log-space KDE violin ---
        y_vals, density = _kde_in_log_space(data)
        if y_vals is not None:
            w = density * half_width
            ax.fill_betweenx(y_vals, i - w, i + w, color=color, alpha=0.45, linewidth=0)
            ax.plot(i - w, y_vals, color=color, linewidth=0.8, alpha=0.7)
            ax.plot(i + w, y_vals, color=color, linewidth=0.8, alpha=0.7)

        # median line
        median = np.median(data)
        ax.hlines(median, i - half_width * 0.6, i + half_width * 0.6,
                  colors=color, linewidths=2, zorder=4)

        # individual points with horizontal jitter
        x_jitter = rng.uniform(-jitter, jitter, size=len(data)) + i
        ax.scatter(x_jitter, data, color=color, alpha=0.7, s=18, zorder=3,
                   edgecolors='none')

    ax.set_yscale('symlog', linthresh=linthresh)
    ax.set_xticks(range(len(solver_names)))
    ax.set_xticklabels(solver_names, rotation=30, ha='right')
    ax.set_ylabel(_FIELD_LABELS.get(field, field))
    ax.set_title(_FIELD_TITLES.get(field, f'Distribution of {field}'))
    ax.grid(True, axis='y', which='both', alpha=0.3)

    if save:
        curr_time_string = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
        img_name = f'benchmark_suite/output/{field}_dist_' + curr_time_string
        plt.savefig(f"{img_name}.png", dpi=300, bbox_inches='tight')

    if show:
        plt.show()

    return ax
