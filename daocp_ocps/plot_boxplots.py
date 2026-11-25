"""
Thesis tables and figures of the DAOCP MPC benchmark (run_daocp_benchmark.py logs).

Output (default folder daocp_ocps/output-thesis, fixed file names so that the
\\includegraphics / \\input paths in the thesis stay valid when regenerating):
  table_dimensions.tex      LaTeX tabular: problem dimensions
  table_timing.tex          LaTeX tabular: per problem and solver the median
                            t_algorithm [ms] and median number of iterations
  time_vs_step_<problem>    t_algorithm per MPC step, one line per solver of
                            --time-solvers (no legend: see legend)
  legend                    the solver legend of the time_vs_step figures, one
                            page-wide strip shared by all problems
  boxplot_<problem>         boxplot of t_algorithm per solver, sorted by median
                            (fastest on top)
  boxplots_all              the boxplots of all problems in one figure: one
                            panel per problem stacked, vertical boxes, solvers
                            in table order
Figures are saved as .pdf (vector, for LaTeX) and .png. The tables are also
printed, ready to be copied (they need booktabs).

Style: the thesis style of the benchmark suite, i.e. the solver colors, line
styles and markers of benchmark_suite/post_processing/plot_style_thesis.yaml and
the document dimensions / fonts of generate_thesis_figures.py (8pt serif LaTeX
font). Every figure is \\textwidth wide and saved at its exact size in the
document, so include it unscaled: \\includegraphics{...} (or
width=\\linewidth).

Repeated runs: a log of run_daocp_benchmark.py --runs R holds every MPC loop R
times. As in the DAOCP paper, the time of every MPC step is first averaged over
the runs (--run-average mean, the default, or median; run_averaging.py), and
everything below uses these per-step averages. A step counts as solved only if
it was solved in every run. Logs of a single run are used as they are.

Statistics: by default only the warm-started MPC steps (all steps but the cold
first one) that the solver solved successfully. Steps without a successful
solve are left out of the medians and boxplots, the tables mark the solvers
concerned with a dagger and list the counts in a footnote, and the
time_vs_step lines have a gap there.

Input: log CSVs, or the archive run_<stamp>.tar.gz of a run (its combined log,
else its per-scenario logs, are read from it directly). Default: the latest run,
by the timestamp in the file names: its combined log in daocp_ocps/logs, or its
run_*.tar.gz there or in the current directory (the loose log if both exist).

Usage (from fatrop-QP-benchmark; needs a LaTeX installation, or --no-usetex):
    python3 daocp_ocps/plot_boxplots.py                       # latest run (log or archive)
    python3 daocp_ocps/plot_boxplots.py daocp_ocps/logs/combined_<stamp>.csv
    python3 daocp_ocps/plot_boxplots.py run_<stamp>.tar.gz
    python3 daocp_ocps/plot_boxplots.py --solvers fatrop fatrop-qp daocp hpipm-speed
"""

import argparse
import contextlib
import importlib.util
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')  # files only, no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.transforms import Affine2D, ScaledTranslation, blended_transform_factory
from matplotlib.ticker import AutoMinorLocator, FuncFormatter, LogLocator, NullFormatter

HERE = Path(__file__).resolve().parent
LOG_DIR = HERE / 'logs'
OUT_DIR = HERE / 'output-thesis'
POST_PROCESSING = HERE.parent / 'benchmark_suite' / 'post_processing'

sys.path.insert(0, str(HERE))  # run_averaging.py, without the daocp_ocps package (CasADi)
from run_archive import find_logs, is_archive, latest_run, open_run  # noqa: E402
from run_averaging import average_over_runs, number_of_runs  # noqa: E402


def _load_plot_style():
    """benchmark_suite/post_processing/plot_style.py, loaded from its file: importing it
    as benchmark_suite.post_processing.plot_style would run benchmark_suite/__init__.py,
    which needs acados_template (not needed here, and often not installed locally)."""
    spec = importlib.util.spec_from_file_location('thesis_plot_style', POST_PROCESSING / 'plot_style.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


plot_style = _load_plot_style()
# thesis style: fatrop / fatrop-qp / fatrop-qp-fast in color, the other solvers gray with markers
STYLE_CONFIG = plot_style.load_style_config(POST_PROCESSING / 'plot_style_thesis.yaml')

# ---------------------------------------------------------------------------
# What to show (edit here or use --solvers / --scenarios)
# ---------------------------------------------------------------------------
# problems in table / figure order, with their label in the tables and the loop type
PROBLEMS = {
    'atlas': ('Atlas', 'closed'),
    'quadruped_arm': ('Quadruped-arm', 'open'),
    'quadrotor': ('Quadrotor', 'closed'),  # the repo's figure-8 example (older logs)
    'quadrotor_challenging': ('Quad-feasible', 'closed'),
    'quadrotor_daocp_worst': ('Quad-infeasible', 'closed'),
}
# in the logs but not shown (the synthetic go2 was dropped from the benchmark)
IGNORED_PROBLEMS = {'go2'}
# solvers in table / boxplot / legend order (log names, hpipm-<mode>-none shortened to
# hpipm-<mode> as in the QP-benchmark figures); the reference ipopt-accurate is left out
SOLVERS = ['fatrop', 'fatrop-qp', 'fatrop-qp-fast', 'hpipm-speed', 'hpipm-balance', 'hpipm-robust',
           'daocp', 'piqp', 'proxqp', 'osqp', 'ipopt']
# solvers of the time_vs_step figures and their legend (11 lines in one panel are hard to tell
# apart; the tables and boxplots show all SOLVERS): the Fatrop variants, the fastest HPIPM mode,
# the fastest solver (DAOCP), the best general-purpose QP solver (PIQP) and the NLP solver IPOPT
TIME_SOLVERS = ['fatrop', 'fatrop-qp', 'fatrop-qp-fast', 'hpipm-speed', 'daocp', 'piqp', 'ipopt']
# label of a solver in the tables and figures (default: its name, as in the thesis legends)
LABELS = {}
TIME_LABEL = r'$t_\mathrm{solve}$ [ms]'  # the absolute time axis of the QP-benchmark profiles
# column separation of the tables (LaTeX default 6pt): with 4pt both fit the 120mm text width
TABCOLSEP = r'\setlength{\tabcolsep}{4pt}'

# ---------------------------------------------------------------------------
# Document dimensions and figure style: as in generate_thesis_figures.py (keep in sync;
# that module cannot be imported without acados_template)
# ---------------------------------------------------------------------------
TEXTWIDTH_PT = 341.43  # adsphd.cls 10pt: 120mm text block
PT_TO_IN = 1 / 72.27
TEXTWIDTH_IN = TEXTWIDTH_PT * PT_TO_IN
FONTSIZE_PT = 8.0  # \footnotesize of the 10pt document
PNG_DPI = 600
LINE_SCALE = 0.7
MARKER_SCALE = 0.55
NB_MARKERS = 8
FIG_WIDTH = 1.0  # fraction of \textwidth: all figures are page width
TIME_FIGSIZE = [FIG_WIDTH * TEXTWIDTH_IN, 0.55 * FIG_WIDTH * TEXTWIDTH_IN]
# label column right of the time_vs_step axes (end_labels), lengths in pt
END_LABEL_LEADER_PT = 6.0   # connector from the end of the line to the entry
END_LABEL_HANDLE_PT = 14.0  # line sample with its marker
END_LABEL_GAP_PT = 2.5      # between the parts
END_LABEL_ROW_PT = 9.0      # minimum vertical distance between entries
END_LABEL_LAST_STEPS = 5    # an entry sits at the median of the last steps of its line
# boxplots: height = BOX_ROW_PT per solver + BOX_EXTRA_PT for the axis and its label
BOX_ROW_PT = 12.0
BOX_EXTRA_PT = 30.0
# boxplots_all (all problems in one figure): BOX_PANEL_PT per problem + this for the solver names
BOX_PANEL_PT = 72.0
BOX_COMBINED_EXTRA_PT = 45.0


def latexify(usetex=True):
    """rcParams of generate_thesis_figures.latexify()."""
    plt.rcParams.update({
        'font.size': FONTSIZE_PT,
        'axes.labelsize': FONTSIZE_PT,
        'axes.titlesize': FONTSIZE_PT,
        'legend.fontsize': FONTSIZE_PT,
        'xtick.labelsize': FONTSIZE_PT,
        'ytick.labelsize': FONTSIZE_PT,
        'text.usetex': usetex,
        'font.family': 'serif',
        'figure.figsize': [TEXTWIDTH_IN, 5.0 / 7.0 * TEXTWIDTH_IN],
        'text.latex.preamble': r'\usepackage{bm}',
        'axes.linewidth': 0.5,
        'grid.linewidth': 0.4,
        'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
        'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
        'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
        'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0,
        'axes.labelpad': 2.0,
    })


def scale_lines(lines, scale=LINE_SCALE, marker_scale=MARKER_SCALE, nb_markers=NB_MARKERS):
    """generate_thesis_figures.scale_lines(): the solver styles are made for large figures."""
    for line in lines:
        line.set_linewidth(scale * line.get_linewidth())
        line.set_markersize(marker_scale * line.get_markersize())
        line.set_markeredgewidth(scale * line.get_markeredgewidth())
        markevery = line.get_markevery()
        if isinstance(markevery, tuple) and isinstance(markevery[1], float):
            start, spacing = markevery
            line.set_markevery((start / spacing / nb_markers, 1.0 / nb_markers))


def save_panel(fig, path_without_ext, figsize):
    """generate_thesis_figures.save_panel(): save at exactly figsize (no bbox 'tight', which
    would change the size and so the font size in the document) as .pdf and .png; close."""
    fig.set_size_inches(figsize)
    fig.tight_layout(pad=0.2)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    for text in [label for ax in fig.axes for label in (ax.xaxis.label, ax.yaxis.label)]:
        if not text.get_visible() or not text.get_text():
            continue
        box = text.get_window_extent(renderer)
        if (box.x0 < fig.bbox.x0 - 0.5 or box.y0 < fig.bbox.y0 - 0.5
                or box.x1 > fig.bbox.x1 + 0.5 or box.y1 > fig.bbox.y1 + 0.5):
            print(f"WARNING: {path_without_ext}: '{text.get_text()}' is cut off at the figure border")
    fig.savefig(f"{path_without_ext}.pdf")
    fig.savefig(f"{path_without_ext}.png", dpi=PNG_DPI)
    plt.close(fig)
    print(f"  {path_without_ext}.pdf / .png")


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def short_name(solver):
    """hpipm-<mode>-none -> hpipm-<mode> (as in the QP-benchmark figures)."""
    return solver[:-len('-none')] if solver.startswith('hpipm-') and solver.endswith('-none') else solver


def label(solver):
    return LABELS.get(solver, solver)


def default_input():
    """The latest run: its combined log in LOG_DIR or its archive in LOG_DIR /
    the current directory (run_archive.latest_run)."""
    path = latest_run(LOG_DIR.glob('combined_*.csv'), LOG_DIR, Path.cwd())
    if path is None:
        sys.exit(f"No combined_*.csv or run_*.tar.gz in {LOG_DIR} or the current directory; "
                 f"pass a log file or a run archive.")
    return path


def resolve_logs(inputs, stack):
    """The CSV paths to read and a description of the source: archives are
    extracted (their CSVs only) for the lifetime of stack."""
    paths, names = [], []
    for item in inputs:
        if is_archive(item):
            root = stack.enter_context(open_run(item, lambda name: name.endswith('.csv')))
            found = find_logs(root)
            if not found:
                sys.exit(f"{item}: no log CSVs in the archive")
            paths += found
            names.append(f"{item.name} ({', '.join(p.name for p in found)})")
        else:
            paths.append(item)
            names.append(item.name)
    return paths, ', '.join(names)


def load(paths, run_average='mean'):
    """The log(s), averaged over the runs per MPC step; returns (df, number of runs)."""
    df = pd.concat([pd.read_csv(p, low_memory=False) for p in paths], ignore_index=True)
    if 'scenario' not in df or 'mpc_step' not in df:
        sys.exit("The log has no 'scenario' / 'mpc_step' column (not a run_daocp_benchmark log?).")
    n_runs = number_of_runs(df)
    df = average_over_runs(df, run_average)  # also turns 'success' into bools
    df['solver'] = df['solver'].map(short_name)
    return df, n_runs


def steps_of(df, scenario, solver, include_cold):
    """Records of one solver on one problem, in MPC-step order (cold first step left out
    unless include_cold)."""
    g = df[(df['scenario'] == scenario) & (df['solver'] == solver)]
    if not include_cold:
        g = g[g['initial_guess'] != 'zero']
    return g.sort_values('mpc_step')


def stats_of(df, scenario, solver, include_cold):
    g = steps_of(df, scenario, solver, include_cold)
    ok = g[g['success']]
    t = ok['t_algorithm'].to_numpy(dtype=float) * 1e3
    return {'n': len(g), 'n_fail': len(g) - len(ok), 't': t,
            't_median': float(np.median(t)) if len(t) else math.nan,
            'iter_median': float(np.median(ok['nb_iter'])) if len(ok) else math.nan}


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def tex_escape(text):
    return str(text).replace('\\', r'\textbackslash{}').replace('_', r'\_').replace('%', r'\%') \
        .replace('&', r'\&').replace('#', r'\#')


def header_cell(*lines):
    """Multi-line header cell, as in the thesis tables (nested tabular)."""
    return lines[0] if len(lines) == 1 else r'\begin{tabular}{@{}c@{}}' + r'\\'.join(lines) + r'\end{tabular}'


def fmt_time(t_ms):
    """3 significant digits, no exponent: 0.130, 2.25, 22.9, 357."""
    if not np.isfinite(t_ms):
        return '--'
    decimals = max(0, 2 - int(math.floor(math.log10(abs(t_ms))))) if t_ms else 0
    return f"{t_ms:.{decimals}f}"


def fmt_iter(n):
    return '--' if not np.isfinite(n) else f"{n:.1f}".rstrip('0').rstrip('.')


def dimension_table(df, scenarios, source):
    """Problem dimensions (from the logged stage dimensions; the problems have stage-
    invariant n_x, n_u)."""
    rows = []
    for sc in scenarios:
        d = df[df['scenario'] == sc]
        r = d.iloc[0]
        N, nx, nu = int(r['N']), int(r['max_nx']), int(r['max_nu'])
        assert int(r['total_nx']) == (N + 1) * nx and int(r['total_nu']) == N * nu, \
            f"{sc}: stage-varying dimensions, the table assumes constant n_x, n_u"
        rows.append([tex_escape(PROBLEMS[sc][0]), N, nx, nu, int(r['total_nx'] + r['total_nu']), N * nx,
                     int(r['total_ng_eq']), int(r['total_ng_ineq']), d['mpc_step'].nunique(), PROBLEMS[sc][1]])
    head = ['Problem', '$K$', '$n_x$', '$n_u$', header_cell('Vari-', 'ables'), header_cell('Dyna-', 'mics'),
            header_cell('Equal-', 'ities$^a$'), header_cell('Inequal-', 'ities$^b$'),
            header_cell('MPC', 'steps'), 'Loop']
    lines = [f"% Problem dimensions of the DAOCP MPC benchmark ({source}); needs booktabs",
             TABCOLSEP + r'  % local to the table environment',
             r'\begin{tabular}{@{}lrrrrrrrrl@{}}', r'\toprule', ' & '.join(head) + r' \\', r'\midrule']
    lines += [' & '.join(str(v) for v in row) + r' \\' for row in rows]
    lines += [r'\bottomrule', r'\end{tabular}',
              r'% footnote (below the tabular):',
              r'{\footnotesize $^a$ Including $x_0 = \bar x_t$. \quad $^b$ One row per bounded entry '
              r'(two-sided bounds count once).}']
    return '\n'.join(lines)


def timing_table(df, scenarios, solvers, include_cold, source, n_runs=1, run_average='mean'):
    """Median t_algorithm [ms] and median number of iterations per problem and solver; the
    fastest median time per problem in bold. df: per-step averages over n_runs runs."""
    stats = {(sc, s): stats_of(df, sc, s, include_cold) for sc in scenarios for s in solvers}
    fastest = {sc: min((stats[sc, s]['t_median'] for s in solvers if np.isfinite(stats[sc, s]['t_median'])),
                       default=math.nan) for sc in scenarios}
    steps = 'all' if include_cold else 'warm-started'
    runs = f"; per MPC step the {run_average} over {n_runs} runs" if n_runs > 1 else ""
    lines = [f"% Median t_algorithm [ms] and median number of iterations over the {steps} MPC steps "
             f"solved successfully{runs} ({source}); needs booktabs",
             TABCOLSEP + r'  % local to the table environment',
             r'\begin{tabular}{@{}l' + 'rr' * len(scenarios) + '@{}}', r'\toprule',
             ' & '.join(['Solver'] + [rf'\multicolumn{{2}}{{c}}{{{tex_escape(PROBLEMS[sc][0])}}}'
                                      for sc in scenarios]) + r' \\',
             ' '.join(rf'\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}' for i in range(len(scenarios))),
             ' & '.join([''] + [r'$t$ [ms]', 'iter.'] * len(scenarios)) + r' \\', r'\midrule']
    failures = []
    for s in solvers:
        if all(stats[sc, s]['n'] == 0 for sc in scenarios):
            continue  # not in the log
        failed = [sc for sc in scenarios if stats[sc, s]['n_fail']]
        cells = [tex_escape(label(s)) + (r'$^\dagger$' if failed else '')]
        for sc in scenarios:
            st = stats[sc, s]
            t = fmt_time(st['t_median'])
            if np.isfinite(st['t_median']) and st['t_median'] == fastest[sc]:
                t = rf'\textbf{{{t}}}'
            cells += [t, fmt_iter(st['iter_median'])]
        lines.append(' & '.join(cells) + r' \\')
        failures += [f"{tex_escape(label(s))} {stats[sc, s]['n_fail']}/{stats[sc, s]['n']} "
                     f"({tex_escape(PROBLEMS[sc][0])})" for sc in failed]
    lines += [r'\bottomrule', r'\end{tabular}']
    note = rf"Medians over the {steps} MPC steps that were solved successfully; fastest median time in bold."
    if n_runs > 1:
        note = (rf"The time of every MPC step is the {run_average} over {n_runs} runs. Medians over the "
                rf"{steps} MPC steps that were solved successfully in every run; fastest median time in bold.")
    if failures:
        note += r' $^\dagger$ Steps without a successful solve (left out): ' + ', '.join(failures) + '.'
    lines += [r'% footnote (below the tabular):', r'{\footnotesize ' + note + '}']
    return '\n'.join(lines)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------
def log_axis(axis):
    """Log axis with plain tick labels (0.1, 1, 10) and unlabeled minor ticks."""
    axis.set_major_locator(LogLocator(base=10))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def end_label_positions(targets, sep, lo, hi):
    """Positions as close as possible to targets (sorted ascending), at least sep apart and
    within [lo, hi]: overlapping entries are merged into groups centered on the mean of
    their targets, then the groups are pushed inside the limits."""
    groups = [[t] for t in targets]
    merged = True
    while merged:
        merged = False
        for k in range(len(groups) - 1):
            top = np.mean(groups[k]) + (len(groups[k]) - 1) / 2 * sep
            bottom = np.mean(groups[k + 1]) - (len(groups[k + 1]) - 1) / 2 * sep
            if bottom - top < sep:
                groups[k:k + 2] = [groups[k] + groups[k + 1]]
                merged = True
                break
    pos = np.array([np.mean(g) + (j - (len(g) - 1) / 2) * sep for g in groups for j in range(len(g))])
    pos[0] = max(pos[0], lo)
    for k in range(1, len(pos)):  # forward: above the lower limit and the entry below
        pos[k] = max(pos[k], pos[k - 1] + sep)
    pos[-1] = min(pos[-1], hi)
    for k in range(len(pos) - 2, -1, -1):  # backward: below the upper limit and the entry above
        pos[k] = min(pos[k], pos[k + 1] - sep)
    return pos


def end_labels(fig, ax, ends, layout=True, row_pt=END_LABEL_ROW_PT):
    """A label column right of the (log-y) axes: per line in ends = [(line, label, y_end)] an
    entry with the line style + marker and the name, at the height where the line ends
    (spread apart where entries would overlap, with a thin connector to the end of the line).
    Drawn outside the axes (clip_on False), so tight_layout() makes room for it; call after
    the y limits are final. layout False: the figure layout (and so the axes height) is
    already final, e.g. a constrained layout drawn before."""
    if not ends:
        return
    ax.set_ylim(ax.get_ylim())  # freeze: the entries must not change the limits
    if layout:
        fig.tight_layout(pad=0.2)  # the axes height, to convert the row height to data units
    fig.canvas.draw()
    lo, hi = np.log10(ax.get_ylim())
    sep = row_pt / (ax.get_window_extent().height * 72 / fig.dpi) * (hi - lo)
    ends = sorted(ends, key=lambda e: e[2])
    targets = np.log10([e[2] for e in ends])
    pos = 10 ** end_label_positions(targets, sep, lo + sep / 2, hi - sep / 2)
    # x in pt to the right of the axes, y in data units
    x_pt = Affine2D().scale(1 / 72) + fig.dpi_scale_trans + ScaledTranslation(1, 0, ax.transAxes)
    trans = blended_transform_factory(x_pt, ax.transData)
    x0 = END_LABEL_LEADER_PT + END_LABEL_GAP_PT
    x1 = x0 + END_LABEL_HANDLE_PT
    for (line, text, y_end), y in zip(ends, pos):
        ax.add_line(Line2D([1, END_LABEL_LEADER_PT], [y_end, y], color=line.get_color(), linewidth=0.4,
                           transform=trans, clip_on=False))
        ax.add_line(Line2D([x0, (x0 + x1) / 2, x1], [y, y, y], color=line.get_color(),
                           linestyle=line.get_linestyle(), linewidth=line.get_linewidth(),
                           marker=line.get_marker(), markersize=line.get_markersize(),
                           markerfacecolor=line.get_markerfacecolor(),
                           markeredgecolor=line.get_markeredgecolor(),
                           markeredgewidth=line.get_markeredgewidth(), markevery=[1],
                           transform=trans, clip_on=False))
        ax.text(x1 + END_LABEL_GAP_PT, y, text, transform=trans, va='center', ha='left', clip_on=False)


def draw_time_vs_step(ax, df, scenario, solvers, xlabel=True, ylabel=True):
    """t_algorithm per MPC step into ax, one line per solver; failed steps are gaps. Markers are
    spaced evenly in MPC steps (NB_MARKERS per line, shifted per solver so they do not stack):
    line_kwargs() spaces them along the drawn path, which bunches them up on noisy lines.
    Returns the line ends for end_labels()."""
    styles = plot_style.get_solver_styles(solvers, config=STYLE_CONFIG)
    steps_max = 0
    ends = []
    for i, s in enumerate(solvers):
        g = steps_of(df, scenario, s, include_cold=True)
        if g.empty:
            continue
        t = np.where(g['success'], g['t_algorithm'].to_numpy(dtype=float) * 1e3, np.nan)
        line, = ax.plot(g['mpc_step'].to_numpy(), t, label=label(s), **plot_style.line_kwargs(styles[s], index=i))
        scale_lines([line])
        if line.get_marker() not in (None, 'None', ''):
            every = max(len(g) // NB_MARKERS, 1)
            line.set_markevery((int(every * (0.2 + 0.37 * i)) % every, every))
        steps_max = max(steps_max, int(g['mpc_step'].max()))
        last = t[np.isfinite(t)][-END_LABEL_LAST_STEPS:]
        if len(last):
            ends.append((line, label(s), float(np.median(last))))
    ax.set_yscale('log')
    log_axis(ax.yaxis)
    ax.set_xlim(0, steps_max)
    if xlabel:
        ax.set_xlabel('MPC step')
    if ylabel:
        ax.set_ylabel(TIME_LABEL)
    ax.grid(True, which='major', alpha=0.3)
    # extra vertical lines between the labelled MPC steps (every 10 steps for labels every 50)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.grid(True, axis='x', which='minor', alpha=0.15)
    return ends


def plot_time_vs_step(df, scenario, solvers, out_dir):
    """draw_time_vs_step() as a figure of its own (time_vs_step_<problem>), the solvers named
    in a label column on the right (end_labels)."""
    fig, ax = plt.subplots(figsize=TIME_FIGSIZE)
    ends = draw_time_vs_step(ax, df, scenario, solvers)
    end_labels(fig, ax, ends)
    save_panel(fig, out_dir / f'time_vs_step_{scenario}', TIME_FIGSIZE)


def plot_legend(df, scenarios, solvers, out_dir, max_ncol=6, pad_pt=1.0):
    """The legend of the time_vs_step figures as a separate page-wide strip (legend.pdf),
    shared by all problems: the solvers drawn in at least one of them, in `solvers` order.
    Uses the fewest columns that give the fewest rows (at most max_ncol columns, fitting the
    text width); the height is that of the legend, so include it unscaled like the figures. The entries of
    generate_thesis_figures.create_legend_figure (the lines' index-based markevery does
    not carry over to a legend handle)."""
    drawn = [s for s in solvers
             if any(not steps_of(df, sc, s, include_cold=True).empty for sc in scenarios)]
    if not drawn:
        return
    width = TEXTWIDTH_IN
    fig = plt.figure(figsize=(width, 1.0))
    renderer = fig.canvas.get_renderer()

    def make(ncol):
        return fig.legend(handles=legend_elements(drawn), loc='center', ncol=ncol, frameon=False,
                          columnspacing=1.2, handlelength=1.6, handletextpad=0.4,
                          labelspacing=0.3, borderpad=0.0, borderaxespad=0.0)

    for ncol in range(min(max_ncol, len(drawn)), 0, -1):
        legend = make(ncol)
        box = legend.get_window_extent(renderer)
        if box.width <= 0.98 * fig.bbox.width:
            break
        legend.remove()
    # balance the columns: the fewest columns that need no more rows (e.g. 11 solvers in
    # 4 columns of 3 instead of 5 columns with a single entry in the last row)
    balanced = math.ceil(len(drawn) / math.ceil(len(drawn) / ncol))
    if balanced < ncol:
        legend.remove()
        ncol = balanced
        legend = make(ncol)
        box = legend.get_window_extent(renderer)
    height = box.height / fig.dpi + 2 * pad_pt * PT_TO_IN
    fig.set_size_inches(width, height)
    path = out_dir / 'legend'
    fig.savefig(f"{path}.pdf")
    fig.savefig(f"{path}.png", dpi=PNG_DPI)
    plt.close(fig)
    print(f"  {path}.pdf / .png ({ncol} columns, {height / PT_TO_IN:.1f}pt high)")


def draw_boxes(ax, rows, pos, styles, vertical=False):
    """Boxplots of rows = [(solver, stats_of())] at the positions pos, in the solver colors:
    horizontal (time on x) or vertical (time on y); log time axis with major and minor grid
    lines."""
    kwargs = dict(positions=pos, widths=0.6, patch_artist=True, manage_ticks=False,
                  medianprops={'color': 'black', 'linewidth': 0.8},
                  whiskerprops={'linewidth': 0.5}, capprops={'linewidth': 0.5},
                  flierprops={'marker': 'o', 'markersize': 1.2, 'markeredgewidth': 0.3,
                              'markerfacecolor': 'none', 'alpha': 0.6})
    data = [st['t'] for _, st in rows]
    try:
        bp = ax.boxplot(data, orientation='vertical' if vertical else 'horizontal', **kwargs)  # mpl >= 3.10
    except TypeError:
        bp = ax.boxplot(data, vert=vertical, **kwargs)
    for i, (s, _) in enumerate(rows):
        color = styles[s]['color']
        bp['boxes'][i].set(facecolor=to_rgba(color, 0.35), edgecolor=color, linewidth=0.6)
        for part in ('whiskers', 'caps'):
            for line in bp[part][2 * i:2 * i + 2]:
                line.set_color(color)
        bp['fliers'][i].set_markeredgecolor(color)
    time_axis = 'y' if vertical else 'x'
    ax.set_yscale('log') if vertical else ax.set_xscale('log')
    log_axis(ax.yaxis if vertical else ax.xaxis)
    ax.grid(True, axis=time_axis, which='major', alpha=0.3)
    # extra grid lines at the unlabelled minor ticks (2, 3, ..., 9 times a power of 10)
    ax.grid(True, axis=time_axis, which='minor', alpha=0.15)
    ax.set_axisbelow(True)


def plot_boxplot(df, scenario, solvers, include_cold, out_dir):
    """Boxplot of t_algorithm per solver (successful steps), sorted by median time, fastest
    on top (ties keep the order of `solvers`); a dagger marks solvers with failed (left out)
    steps."""
    styles = plot_style.get_solver_styles(solvers, config=STYLE_CONFIG)
    rows = []
    for s in solvers:
        st = stats_of(df, scenario, s, include_cold)
        if len(st['t']):
            rows.append((s, st))
    rows.sort(key=lambda row: row[1]['t_median'])  # stable sort
    figsize = [FIG_WIDTH * TEXTWIDTH_IN, (BOX_ROW_PT * len(rows) + BOX_EXTRA_PT) * PT_TO_IN]
    fig, ax = plt.subplots(figsize=figsize)
    pos = np.arange(len(rows))[::-1]  # fastest on top
    draw_boxes(ax, rows, pos, styles)
    ax.set_yticks(pos)
    ax.set_yticklabels([label(s) + (r'$^\dagger$' if st['n_fail'] else '') for s, st in rows])
    ax.tick_params(axis='y', length=0)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel(TIME_LABEL)
    save_panel(fig, out_dir / f'boxplot_{scenario}', figsize)


def plot_boxplots_combined(df, scenarios, solvers, include_cold, out_dir):
    """The boxplots of all problems in one figure (boxplots_all): one full-width panel per
    problem, stacked, with vertical boxes and its own log time axis; the solvers in `solvers`
    order (the order of the timing table), named once below the bottom panel. A dagger above
    a box marks a solver with failed (left out) steps on that problem."""
    styles = plot_style.get_solver_styles(solvers, config=STYLE_CONFIG)
    stats = {sc: {s: stats_of(df, sc, s, include_cold) for s in solvers} for sc in scenarios}
    drawn = [s for s in solvers if any(len(stats[sc][s]['t']) for sc in scenarios)]
    x = {s: k for k, s in enumerate(drawn)}
    figsize = [FIG_WIDTH * TEXTWIDTH_IN, (BOX_PANEL_PT * len(scenarios) + BOX_COMBINED_EXTRA_PT) * PT_TO_IN]
    fig, axes = plt.subplots(len(scenarios), 1, sharex=True, figsize=figsize, squeeze=False)
    for ax, sc in zip(axes[:, 0], scenarios):
        rows = [(s, stats[sc][s]) for s in drawn if len(stats[sc][s]['t'])]
        draw_boxes(ax, rows, [x[s] for s, _ in rows], styles, vertical=True)
        for s, st in rows:
            if st['n_fail']:
                ax.annotate(r'$\dagger$', (x[s], st['t'].max()), xytext=(0, 1), textcoords='offset points',
                            va='bottom', ha='center', annotation_clip=False)
        ax.set_title(tex_escape(PROBLEMS[sc][0]), loc='left', pad=2)
        ax.set_ylabel(TIME_LABEL)
        ax.tick_params(axis='x', length=0)
    bottom = axes[-1, 0]
    bottom.set_xticks([x[s] for s in drawn])
    bottom.set_xticklabels([label(s) for s in drawn], rotation=40, ha='right', rotation_mode='anchor')
    bottom.set_xlim(-0.6, len(drawn) - 0.4)
    fig.align_ylabels(axes[:, 0])
    save_panel(fig, out_dir / 'boxplots_all', figsize)


def legend_elements(solvers):
    """Legend entries in the thesis style (as generate_thesis_figures.create_legend_figure)."""
    elements = plot_style.get_legend_elements(solvers, style_config=STYLE_CONFIG)
    for element, s in zip(elements, solvers):
        element.set_label(label(s))
    scale_lines(elements)
    return elements


# ---------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('logs', nargs='*', type=Path,
                    help="log CSV(s) or run archive(s) run_<stamp>.tar.gz of run_daocp_benchmark "
                         "(default: the latest run, as combined_*.csv or archive)")
    ap.add_argument('--scenarios', nargs='+', choices=list(PROBLEMS), default=None,
                    help="problems, in this order (default: all in the log, in PROBLEMS order)")
    ap.add_argument('--solvers', nargs='+', default=SOLVERS,
                    help="solvers, in this order (hpipm-<mode>-none may be written hpipm-<mode>)")
    ap.add_argument('--time-solvers', nargs='+', default=TIME_SOLVERS,
                    help="solvers of the time_vs_step figures and their legend, in this order "
                         "(default: a subset of --solvers, see TIME_SOLVERS; 'all' for all of --solvers)")
    ap.add_argument('--include-cold', action='store_true',
                    help="also count the cold first MPC step in the tables and boxplots")
    ap.add_argument('--run-average', choices=['mean', 'median'], default='mean',
                    help="how the repeated runs are averaged per MPC step (default: mean, as the DAOCP paper)")
    ap.add_argument('--out-dir', type=Path, default=OUT_DIR)
    ap.add_argument('--no-usetex', action='store_true', help="matplotlib text instead of LaTeX (no TeX install)")
    args = ap.parse_args(argv)

    with contextlib.ExitStack() as stack:
        paths, source = resolve_logs(args.logs or [default_input()], stack)
        df, n_runs = load(paths, args.run_average)
    in_log = set(df['scenario'])
    scenarios = [sc for sc in (args.scenarios or PROBLEMS) if sc in in_log]
    unknown = in_log - set(PROBLEMS) - IGNORED_PROBLEMS
    if unknown:
        print(f"WARNING: problems in the log without an entry in PROBLEMS (skipped): {sorted(unknown)}")
    solvers = [short_name(s) for s in args.solvers]
    missing = [s for s in solvers if s not in set(df['solver'])]
    if missing:
        print(f"WARNING: solvers not in the log (skipped): {missing}")
    solvers = [s for s in solvers if s not in missing]
    time_solvers = solvers if args.time_solvers == ['all'] else \
        [s for s in (short_name(s) for s in args.time_solvers) if s in solvers]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = f"{n_runs} runs, {args.run_average} per MPC step" if n_runs > 1 else "1 run"
    print(f"Log: {source} ({runs})\nProblems: {scenarios}\nSolvers: {solvers}\n"
          f"Solvers of the time_vs_step figures: {time_solvers}\n")

    for name, table in [('table_dimensions', dimension_table(df, scenarios, source)),
                        ('table_timing', timing_table(df, scenarios, solvers, args.include_cold, source,
                                                      n_runs, args.run_average))]:
        path = args.out_dir / f'{name}.tex'
        path.write_text(table + '\n')
        print(f"===== {path} =====\n{table}\n")

    latexify(usetex=not args.no_usetex)
    print("Figures:")
    for sc in scenarios:
        plot_time_vs_step(df, sc, time_solvers, args.out_dir)
        plot_boxplot(df, sc, solvers, args.include_cold, args.out_dir)
    plot_boxplots_combined(df, scenarios, solvers, args.include_cold, args.out_dir)
    plot_legend(df, scenarios, time_solvers, args.out_dir)


if __name__ == '__main__':
    main()
