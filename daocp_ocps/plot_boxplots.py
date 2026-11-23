"""
Boxplots of the per-step solve time (t_algorithm) of a run_daocp_benchmark log.

One figure per scenario (case) plus an overview figure with all scenarios side
by side. Solvers are sorted by median time (fastest on top) and colored by
family; the x axis is logarithmic, in ms. By default only the warm-started MPC
steps (all steps but the first) that the solver solved successfully are shown;
the label of a solver with failed steps says how many were left out.

Usage (from the repository root):
    python3 daocp_ocps/plot_boxplots.py                       # latest combined log
    python3 daocp_ocps/plot_boxplots.py daocp_ocps/logs/combined_<stamp>.csv
    python3 daocp_ocps/plot_boxplots.py --scenarios atlas go2 --include-failed
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # files only, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / 'logs'
OUT_DIR = HERE / 'output'
REFERENCE_SOLVER = 'ipopt-accurate'

# solver family -> color (validated categorical slots 1-3, rest neutral gray)
FAMILIES = [
    ('daocp', lambda s: s.startswith('daocp'), '#2a78d6'),
    ('hpipm', lambda s: s.startswith('hpipm'), '#eb6834'),
    ('fatrop', lambda s: s.startswith('fatrop'), '#1baf7a'),
    ('other', lambda s: True, '#8a8984'),
]
TEXT = '#0b0b0b'
TEXT_SECONDARY = '#52514e'
GRID = '#e4e3df'


def family_color(solver):
    for _, match, color in FAMILIES:
        if match(solver):
            return color


def latest_combined_log():
    logs = sorted(LOG_DIR.glob('combined_*.csv'), key=lambda p: p.stat().st_mtime)
    if not logs:
        sys.exit(f"No combined_*.csv in {LOG_DIR}; pass a log file.")
    return logs[-1]


def load(paths):
    frames = [pd.read_csv(p, low_memory=False) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    if 'scenario' not in df:
        sys.exit("The log has no 'scenario' column (not a run_daocp_benchmark log?).")
    df['success'] = df['success'].astype(str).str.lower() == 'true'
    return df


def select(df, include_cold, include_reference, solvers):
    if not include_cold:
        df = df[df['initial_guess'] != 'zero']
    if not include_reference:
        df = df[df['solver'] != REFERENCE_SOLVER]
    if solvers:
        df = df[df['solver'].isin(solvers)]
    return df


def solver_stats(df, include_failed):
    """Per solver: the plotted times (ms), the number of steps and of failures."""
    stats = []
    for solver, g in df.groupby('solver'):
        n_fail = int((~g['success']).sum())
        times = g if include_failed else g[g['success']]
        t = times['t_algorithm'].to_numpy(dtype=float) * 1e3
        t = t[np.isfinite(t) & (t > 0)]
        stats.append({'solver': solver, 't': t, 'n': len(g), 'n_fail': n_fail,
                      'median': np.median(t) if len(t) else np.inf})
    return sorted(stats, key=lambda s: s['median'])


def draw(ax, stats, title, include_failed):
    plotted = [s for s in stats if len(s['t'])]
    pos = np.arange(len(plotted))[::-1]  # fastest on top
    bp = ax.boxplot([s['t'] for s in plotted], positions=pos, vert=False, widths=0.6,
                    patch_artist=True, showfliers=True, manage_ticks=False,
                    medianprops={'color': TEXT, 'linewidth': 1.5},
                    whiskerprops={'color': TEXT_SECONDARY, 'linewidth': 1},
                    capprops={'color': TEXT_SECONDARY, 'linewidth': 1},
                    flierprops={'marker': 'o', 'markersize': 2.5, 'markerfacecolor': 'none',
                                'markeredgecolor': TEXT_SECONDARY, 'alpha': 0.5})
    for box, s in zip(bp['boxes'], plotted):
        box.set_facecolor(family_color(s['solver']))
        box.set_edgecolor(family_color(s['solver']))
        box.set_alpha(0.85)

    labels = []
    for s in plotted:
        label = s['solver']
        if s['n_fail']:
            label += f"  ({s['n_fail']}/{s['n']} failed" + (")" if include_failed else ", omitted)")
        labels.append(label)
    ax.set_yticks(pos)
    ax.set_yticklabels(labels, color=TEXT)
    for tick, s in zip(ax.get_yticklabels(), plotted):
        if s['n_fail']:
            tick.set_color('#b3261e')

    ax.set_xscale('log')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.set_xlabel('t_algorithm per MPC step [ms]', color=TEXT_SECONDARY)
    ax.set_title(title, loc='left', color=TEXT, fontsize=12, fontweight='bold')
    ax.grid(axis='x', which='major', color=GRID, linewidth=0.8)
    ax.grid(axis='x', which='minor', color=GRID, linewidth=0.4, alpha=0.6)
    ax.set_axisbelow(True)
    for side in ('top', 'right', 'left'):
        ax.spines[side].set_visible(False)
    ax.spines['bottom'].set_color(TEXT_SECONDARY)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(axis='x', colors=TEXT_SECONDARY)

    # median value right of each box, on an axis-relative x so it never clips
    trans = ax.get_yaxis_transform()
    for p, s in zip(pos, plotted):
        ax.text(1.01, p, f"{s['median']:.3g} ms", transform=trans, va='center', ha='left',
                fontsize=8, color=TEXT_SECONDARY)
    ax.set_ylim(-0.7, len(plotted) - 0.3)

    missing = [s['solver'] for s in stats if not len(s['t'])]
    if missing:
        ax.text(0, -0.08 - 0.02 * len(plotted) / 10, "no successful steps: " + ", ".join(missing),
                transform=ax.transAxes, fontsize=8, color='#b3261e', va='top')


def legend(fig, solvers):
    present = []
    for name, match, color in FAMILIES:
        if any(family_color(s) == color for s in solvers):
            present.append(Patch(facecolor=color, edgecolor=color, alpha=0.85, label=name))
    fig.legend(handles=present, loc='upper right', ncol=len(present), frameon=False, fontsize=9)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='*', type=Path,
                    help="log CSV(s) of run_daocp_benchmark (default: the latest combined_*.csv)")
    ap.add_argument('--scenarios', nargs='+', help="only these scenarios (default: all in the log)")
    ap.add_argument('--solvers', nargs='+', help="only these solvers (default: all in the log)")
    ap.add_argument('--include-cold', action='store_true', help="also include the cold first MPC step")
    ap.add_argument('--include-failed', action='store_true', help="also include the times of failed steps")
    ap.add_argument('--include-reference', action='store_true', help=f"also show {REFERENCE_SOLVER}")
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    ap.add_argument('--tag', help="file name suffix (default: from the log file name)")
    args = ap.parse_args(argv)

    paths = args.logs or [latest_combined_log()]
    df = select(load(paths), args.include_cold, args.include_reference, args.solvers)
    scenarios = args.scenarios or list(dict.fromkeys(df['scenario']))
    tag = args.tag or (paths[0].stem.removeprefix('combined_') if len(paths) == 1 else 'multi')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    steps = "all steps" if args.include_cold else "warm-started steps"
    print(f"Log: {', '.join(map(str, paths))}")

    per_scenario = {}
    for sc in scenarios:
        d = df[df['scenario'] == sc]
        if d.empty:
            print(f"WARNING: no rows for scenario {sc}")
            continue
        stats = solver_stats(d, args.include_failed)
        per_scenario[sc] = stats
        n_steps = d['mpc_step'].nunique()
        fig, ax = plt.subplots(figsize=(8, 0.42 * len(stats) + 1.6))
        draw(ax, stats, f"{sc}  ({n_steps} {steps})", args.include_failed)
        legend(fig, [s['solver'] for s in stats])
        fig.tight_layout(rect=(0, 0, 0.94, 0.95))
        out = args.out_dir / f"{sc}_t_algorithm_boxplot_{tag}.png"
        fig.savefig(out, dpi=150)
        print(f"  {out}")
        plt.close(fig)

    if len(per_scenario) > 1:
        n = len(per_scenario)
        ncol = 2
        nrow = int(np.ceil(n / ncol))
        rows = max(len(s) for s in per_scenario.values())
        fig, axes = plt.subplots(nrow, ncol, figsize=(15, nrow * (0.42 * rows + 1.6)), squeeze=False)
        for ax, (sc, stats) in zip(axes.flat, per_scenario.items()):
            draw(ax, stats, sc, args.include_failed)
        for ax in axes.flat[n:]:
            ax.set_visible(False)
        legend(fig, sorted({s['solver'] for st in per_scenario.values() for s in st}))
        fig.suptitle(f"t_algorithm per MPC step ({steps})", x=0.01, ha='left', fontsize=13, color=TEXT)
        fig.tight_layout(rect=(0, 0, 0.97, 0.96), w_pad=6)
        out = args.out_dir / f"all_t_algorithm_boxplot_{tag}.png"
        fig.savefig(out, dpi=150)
        print(f"  {out}")


if __name__ == '__main__':
    main()
