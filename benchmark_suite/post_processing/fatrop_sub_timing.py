import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Known sub-timing fields per plugin, in the order they should be stacked
# (bottom to top). Add an entry here for any other opti-interface plugin
# that nests its own stats dict (stats[plugin_name]) with '*_time' fields,
# e.g. see fatrop_interface.cpp for fatrop's.
PLUGIN_TIME_FIELDS = {
    'fatrop': [
        'initialization_time',
        'eval_obj_time',
        'eval_grad_time',
        'eval_jac_time',
        'eval_cv_time',
        'eval_hess_time',
        'duinf_time',
        'compute_sd_time',
    ],
}

PLUGIN_TOTAL_FIELD = {
    'fatrop': 'time_total',
}

TIME_FIELD_LABELS = {
    'initialization_time': 'initialization',
    'eval_obj_time': 'eval obj',
    'eval_grad_time': 'eval grad',
    'eval_jac_time': 'eval jac',
    'eval_cv_time': 'eval cv',
    'eval_hess_time': 'eval hess',
    'duinf_time': 'duinf',
    'compute_sd_time': 'compute sd',
}


def plot_fatrop_sub_timing(logger, **kwargs):
    """Plot a stacked bar chart of internal sub-timings, averaged over all
    logged problems, for every solver that exposes them - i.e. every
    'opti'-interface solver (see solver_meta.yaml) whose CasADi plugin
    nests its own stats sub-dict keyed by the plugin name (stats[plugin]),
    the way fatrop does. Currently that covers fatrop / fatrop-qp /
    fatrop-opti; ipopt does not nest such a dict, so it is skipped.

    Each bar is one solver entry (as named in the SolverSuite, e.g.
    'fatrop-opti'); each stack segment is the mean wall time spent in one
    phase of that plugin's solve. Only successful solves are averaged. The
    plugin's own reported total time, if present, is not stacked; it is
    drawn as a reference marker on top of each bar since the phases do not
    necessarily sum exactly to it.
    """
    ax = kwargs.get('ax', None)
    show = kwargs.get('show', True)
    save = kwargs.get('save', True)
    solvers = kwargs.get('solvers', None)

    df = logger.to_dataframe()
    if df.empty:
        print("No data logged yet")
        return None

    df = df[df['success']]
    if solvers is not None:
        df = df[df['solver'].isin(solvers)]

    # figure out, for each logged solver entry, which plugin's sub-timing
    # columns it actually populated (a solver entry's plugin is whichever
    # PLUGIN_TIME_FIELDS key has a matching non-null column for that entry)
    entries = []  # (solver_name, plugin, time_cols, total_col)
    for solver_name, solver_df in df.groupby('solver'):
        for plugin, fields in PLUGIN_TIME_FIELDS.items():
            time_cols = [f'{plugin}_{f}' for f in fields if f'{plugin}_{f}' in df.columns]
            if not time_cols:
                continue
            if solver_df[time_cols].notna().any(axis=None):
                total_field = PLUGIN_TOTAL_FIELD.get(plugin)
                total_col = f'{plugin}_{total_field}' if total_field and f'{plugin}_{total_field}' in df.columns else None
                entries.append((solver_name, plugin, time_cols, total_col))
                break

    if not entries:
        print("No solver sub-timing data found in logger (did any solver with "
              "nested plugin stats, e.g. fatrop, run?)")
        return None

    # preserve first-seen solver order
    order = [s for s in df['solver'].unique() if s in {e[0] for e in entries}]
    entries_by_solver = {e[0]: e for e in entries}

    if ax is None:
        fig, ax = plt.subplots(figsize=(9, 6))
        fig.subplots_adjust(right=0.75)

    cmap = plt.get_cmap('tab10')
    x = np.arange(len(order))

    # union of fields across all plugins present, in first-seen order, so
    # colors/labels line up across bars from different plugins
    all_fields = []
    for s in order:
        _, plugin, time_cols, _ = entries_by_solver[s]
        for f in PLUGIN_TIME_FIELDS[plugin]:
            if f'{plugin}_{f}' in time_cols and f not in all_fields:
                all_fields.append(f)

    bottoms = np.zeros(len(order))
    for i, field in enumerate(all_fields):
        values = np.zeros(len(order))
        for j, s in enumerate(order):
            _, plugin, time_cols, _ = entries_by_solver[s]
            col = f'{plugin}_{field}'
            if col in time_cols:
                mean_val = df.loc[df['solver'] == s, col].mean()
                values[j] = mean_val if not np.isnan(mean_val) else 0.0
        ax.bar(x, values, bottom=bottoms, label=TIME_FIELD_LABELS.get(field, field), color=cmap(i % 10))
        bottoms += values

    total_x, total_y = [], []
    for j, s in enumerate(order):
        _, _, _, total_col = entries_by_solver[s]
        if total_col is not None:
            mean_total = df.loc[df['solver'] == s, total_col].mean()
            if not np.isnan(mean_total):
                total_x.append(x[j])
                total_y.append(mean_total)
    if total_x:
        ax.scatter(total_x, total_y, marker='_', s=400, color='black',
                   linewidths=2, label='reported total', zorder=3)

    ax.set_xticks(x)
    ax.set_xticklabels(order)
    ax.set_ylabel('mean wall time [s]')
    ax.set_title('Internal solver sub-timing breakdown')
    ax.legend(loc='center left', bbox_to_anchor=(1.0, 0.5))
    ax.grid(True, axis='y', alpha=0.3)

    if save:
        curr_time_string = datetime.now().strftime("%Y_%m_%d_%H:%M:%S")
        img_name = 'benchmark_suite/output/fatrop_sub_timing_' + str(curr_time_string)
        plt.savefig(f"{img_name}.png", dpi=300)

    if show:
        plt.show()

    return ax
