import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

from benchmark_suite.post_processing.plot_style import get_solver_styles, load_style_config, solver_label


_FIELD_LABELS = {
    'rel_err_norm': 'relative solution error  ||x - x_ref|| / ||x_ref||',
    'rel_obj_diff': 'relative objective error',#  |f - f_ref| / |f_ref|',
    'max_viol': 'max. constraint violation',
    'max_viol_eq': 'max. equality constraint violation',
    'max_viol_ineq': 'max. inequality constraint violation',
}

_FIELD_TITLES = {
    'rel_err_norm': 'Distribution of solution relative error',
    'rel_obj_diff': 'Distribution of objective relative error',
    'max_viol': 'Distribution of constraint violation',
    'max_viol_eq': 'Distribution of equality constraint violation',
    'max_viol_ineq': 'Distribution of inequality constraint violation',
}

# fields measured against the reference solution: only problems the reference
# solved are plotted. The constraint violation is a property of the solution
# alone and needs no reference
_REF_FIELDS = ('rel_err_norm', 'rel_obj_diff')

def plot_rel_error_distribution_from_df(df, solvers=None, **kwargs):
    """Plot the distribution of a relative error metric across problems for each solver.

    Shows a boxplot with an overlaid jittered strip of individual problem points.
    Only problems where the solver succeeded are included, and for the fields
    measured against the reference (_REF_FIELDS) also the reference.

    Parameters
    ----------
    logger : Logger
        Populated logger instance.
    solvers : list[str] | None
        Subset of solver names to include. Defaults to all solvers in the log.
    **kwargs :
        field        – column to plot: 'rel_err_norm' (default), 'rel_obj_diff',
                       'max_viol', 'max_viol_eq' or 'max_viol_ineq'
        ax           – existing Axes to draw on (creates a new figure if None)
        show         – bool, default True
        save         – bool, default True
        output_folder – folder the figure is saved in (default 'benchmark_suite/output')
        style_config – pre-loaded style config dict
        linthresh    – linear threshold for symlog y-axis (default 1e-6)
        box_width    – width of each box (default 0.5)
        jitter       – horizontal jitter width for strip plot (default 0.08)
    """
    field = kwargs.get('field', 'rel_err_norm')
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    style_config = kwargs.get('style_config', None)
    linthresh = kwargs.get('linthresh', 1e-10)
    box_width = kwargs.get('box_width', 0.5)
    add_scatter = kwargs.get('add_scatter', True)
    jitter = kwargs.get('jitter', 0.08)

    df_ok = df[df['success'] & df[field].notna()]
    if field in _REF_FIELDS:
        df_ok = df_ok[df_ok['ref_success']]

    if solvers is not None:
        df_ok = df_ok[df_ok['solver'].isin(solvers)]

    solver_names = [s for s in df['solver'].unique() if s in df_ok['solver'].unique()]
    solver_names = [s for s in solver_names if s != 'ipopt-accurate']
    # sort solver names
    solver_names.sort(key=lambda s: (s.split('-')[0], s))
    
    if not solver_names:
        print(f"No data available for {field} distribution plot.")
        return

    if style_config is None:
        style_config = load_style_config()
    styles = get_solver_styles(solver_names, config=style_config)

    if ax is None:
        fig, ax = plt.subplots(figsize=(max(6, len(solver_names) * 0.9), 6))
        fig.subplots_adjust(bottom=0.2)

    rng = np.random.default_rng(0)
    all_data = []

    for i, solver_name in enumerate(solver_names):
        data = df_ok.loc[df_ok['solver'] == solver_name, field].values
        all_data.append(data if len(data) else [np.nan])

        style = styles.get(solver_name, {})
        color = style.get('color', '#333333')

        if len(data) == 0:
            continue

        # jittered strip
        x_jitter = rng.uniform(-jitter, jitter, size=len(data)) + i
        if add_scatter:
            ax.scatter(x_jitter, data, color=color, alpha=0.6, s=18, zorder=0,
                       edgecolors='none')

    # draw all boxplots in one call, then recolor per solver
    bp = ax.boxplot(all_data, positions=range(len(solver_names)),
                    widths=box_width, patch_artist=True,
                    showfliers=False, zorder=2)

    for i, solver_name in enumerate(solver_names):
        color = styles.get(solver_name, {}).get('color', '#333333')
        bp['boxes'][i].set_facecolor(color)
        bp['boxes'][i].set_alpha(0.35)
        bp['boxes'][i].set_edgecolor(color)
        bp['medians'][i].set_color(color)
        bp['medians'][i].set_linewidth(2)
        for part in ('whiskers', 'caps'):
            # two elements per box
            bp[part][2 * i].set_color(color)
            bp[part][2 * i + 1].set_color(color)

    # ax.set_yscale('symlog', linthresh=linthresh)
    ax.set_yscale('log')
    ax.set_xticks(range(len(solver_names)))
    ax.set_xticklabels([solver_label(s) for s in solver_names], rotation=30, ha='right')
    ax.set_ylabel(_FIELD_LABELS.get(field, field))
    # ax.set_title(_FIELD_TITLES.get(field, f'Distribution of {field}'))
    ax.grid(True, axis='y', which='both', alpha=0.3)
    plt.tight_layout()

    if save:
        file_name_appendix = kwargs.get('file_name_appendix', str(datetime.now().strftime("%Y_%m_%d_%H:%M:%S")))
        output_folder = kwargs.get('output_folder', 'benchmark_suite/output')
        img_name = f'{output_folder}/{field}_dist_' + file_name_appendix
        plt.savefig(f"{img_name}.png", dpi=300, bbox_inches='tight')

    if show:
        plt.show()

    return ax


def plot_rel_error_distribution(logger, solvers=None, **kwargs):
    df = logger.to_dataframe()
    return plot_rel_error_distribution_from_df(df, solvers=solvers, **kwargs)