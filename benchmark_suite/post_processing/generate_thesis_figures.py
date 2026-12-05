import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
    
from benchmark_suite.post_processing.time_profile import plot_time_profile_from_df
from benchmark_suite.post_processing.iter_profile import plot_iter_profile_from_df
from benchmark_suite.post_processing.plot_style import get_legend_elements, get_solver_styles, load_style_config, solver_label

# thesis-specific style: only fatrop / fatrop-qp in color, other solvers gray with markers
STYLE_CONFIG = load_style_config(Path(__file__).parent / "plot_style_thesis.yaml")
from benchmark_suite.post_processing.rel_error_dist import plot_rel_error_distribution_from_df
from benchmark_suite.post_processing.per_mode import plot_per_mode, split_by_mode
from benchmark_suite.post_processing.performance_profile import performance_ratios
from benchmark_suite.logging.logger import read_log_csv

# problem subsets of the figures (file name appendix -> filter on the log)
SUBSETS = {
    'all': lambda d: d,
    'no_ineq': lambda d: d[d['max_ng_ineq'] == 0],
    'many_ineq': lambda d: d[d['max_ng_ineq'] >= 0.5 * (d['max_nx'] + d['max_nu'])],
    'small': lambda d: d[(d['max_nx'] <= 5) & (d['max_nu'] <= 5)],
    'large': lambda d: d[(d['max_nx'] >= 15) & (d['max_nu'] >= 15)],
}

# LaTeX document dimensions, in TeX points: check with \the\textwidth, \the\textheight and
# \makeatletter\f@size\makeatother. adsphd.cls (10pt report) sets a 120mm x 180mm text block
# on its 160mm x 240mm paper.
TEXTWIDTH_PT = 341.43  # 120mm
TEXTHEIGHT_PT = 512.15  # 180mm
PT_TO_IN = 1 / 72.27  # TeX points -> inches
TEXTWIDTH_IN = TEXTWIDTH_PT * PT_TO_IN
# font size of the text in the figures: \footnotesize of a 10pt document. Every figure is
# saved at exactly the size it takes up in the document, so include it unscaled
# (\includegraphics{...} or width=\linewidth in a subfigure of the width below) to keep this size.
FONTSIZE_PT = 8.0
# PNG resolution: the panels are small (~2.3in wide), so 600dpi keeps the thin lines sharp.
# The PDFs are vector graphics and are sharp at any zoom: prefer them in LaTeX.
PNG_DPI = 600

# panel widths as a fraction of \linewidth = the subfigure widths in LaTeX, e.g.
# \begin{subfigure}{0.49\linewidth}\includegraphics[width=\linewidth]{time_profile_zero_all}\end{subfigure}\hfill
PROFILE_WIDTH = 0.49  # time / iteration profiles: 3 x 2 grid (3 rows, 2 columns), one cell is the legend
COMPARE_WIDTH = 0.49  # fatrop vs fatrop-qp histograms: 1 x 2 grid
# The profile figures fill a page: \textheight minus everything that is not a panel, divided over
# the 3 rows. That overhead (3 rows of subcaptions + the 4-line figure caption) was measured in
# adsphd.cls with the figure code of methods_qp.tex as 123pt; remeasure when the captions change:
# \setbox0\vbox{<figure body, \includegraphics -> \rule{\linewidth}{0pt}>}\showthe\dimexpr\ht0+\dp0
PROFILE_FIGURE_OVERHEAD_PT = 123.0
PROFILE_HEIGHT_PT = (TEXTHEIGHT_PT - PROFILE_FIGURE_OVERHEAD_PT) / 3 - 2.0  # 2pt margin per row
# figure sizes [width, height] in inches
PROFILE_FIGSIZE = [PROFILE_WIDTH * TEXTWIDTH_IN, PROFILE_HEIGHT_PT * PT_TO_IN]
COMPARE_FIGSIZE = [COMPARE_WIDTH * TEXTWIDTH_IN, 0.8 * COMPARE_WIDTH * TEXTWIDTH_IN]
# the solver styles (plot_style.py / plot_style_thesis.yaml) are made for large figures:
# scale their line widths and marker sizes down to the panels
LINE_SCALE = 0.7
MARKER_SCALE = 0.55
NB_MARKERS = 8  # markers per line (plot_style.py: 10)

def latexify():
    params = {#'backend': 'ps',
              'font.size': FONTSIZE_PT,
              'axes.labelsize': FONTSIZE_PT,
              'axes.titlesize': FONTSIZE_PT,
              'legend.fontsize': FONTSIZE_PT,
              'xtick.labelsize': FONTSIZE_PT,
              'ytick.labelsize': FONTSIZE_PT,
              'text.usetex': True,
              'font.family': 'serif',
              # default (full-width) size, for the figures that are not in a grid
              'figure.figsize': [TEXTWIDTH_IN, 5.0 / 7.0 * TEXTWIDTH_IN],
              'text.latex.preamble': r'\usepackage{bm}',
              # thinner axes and ticks to match the small figures
              'axes.linewidth': 0.5,
              'grid.linewidth': 0.4,
              'xtick.major.width': 0.5, 'ytick.major.width': 0.5,
              'xtick.minor.width': 0.4, 'ytick.minor.width': 0.4,
              'xtick.major.size': 2.5, 'ytick.major.size': 2.5,
              'xtick.minor.size': 1.5, 'ytick.minor.size': 1.5,
              'xtick.major.pad': 2.0, 'ytick.major.pad': 2.0,
              'axes.labelpad': 2.0,
              }

    plt.rcParams.update(params)


def scale_lines(lines, scale=LINE_SCALE, marker_scale=MARKER_SCALE, nb_markers=NB_MARKERS):
    for line in lines:
        line.set_linewidth(scale * line.get_linewidth())
        line.set_markersize(marker_scale * line.get_markersize())
        line.set_markeredgewidth(scale * line.get_markeredgewidth())
        markevery = line.get_markevery()
        # (start, spacing) in axes fractions from line_kwargs(): keep the relative start offset
        if isinstance(markevery, tuple) and isinstance(markevery[1], float):
            start, spacing = markevery
            line.set_markevery((start / spacing / nb_markers, 1.0 / nb_markers))


def save_panel(fig, path_without_ext, figsize):
    """Save fig at exactly figsize (no bbox_inches='tight', which would change the size and
    so the font size in the document), as vector PDF and as PNG; close it."""
    fig.set_size_inches(figsize)
    fig.tight_layout(pad=0.2)
    # tight_layout cannot fix a label that is longer than the figure is wide / tall (the labels
    # are centered on the axes): it would be cut off at the figure border
    fig.canvas.draw()  # places the axis labels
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
 
def load_log(path_str):
    return read_log_csv(path_str)

# the Fatrop-QP variants that are compared to Fatrop (the reference)
FATROP_QP_VARIANTS = ['fatrop-qp', 'fatrop-qp-fast']


def compare_to_fatrop(df, variants=FATROP_QP_VARIANTS):
    """One row per problem on which fatrop and all variants succeeded (and the reference solve),
    so that all variants are compared on the same problems. Columns t_algorithm_<solver> and
    nb_iter_<solver> for fatrop and every variant, and per variant the relative differences
    to fatrop (the reference) rel_t_algorithm_<variant> and rel_nb_iter_<variant>.
    df must hold a single initial-guess mode."""
    df_ok = df[df['success'] & df['ref_success']]
    df_compare = None
    for solver in ['fatrop'] + list(variants):
        df_solver = df_ok.loc[df_ok['solver'] == solver, ['problem', 't_algorithm', 'nb_iter']]
        df_solver = df_solver.rename(columns={'t_algorithm': f't_algorithm_{solver}',
                                              'nb_iter': f'nb_iter_{solver}'})
        # inner merge: only problems where all solvers succeeded
        df_compare = df_solver if df_compare is None else pd.merge(df_compare, df_solver, on='problem')
    for variant in variants:
        for field in ['t_algorithm', 'nb_iter']:
            df_compare[f'rel_{field}_{variant}'] = \
                (df_compare[f'{field}_{variant}'] - df_compare[f'{field}_fatrop']) / df_compare[f'{field}_fatrop']
    return df_compare


def plot_compare_fatrop_and_fatrop_qp(df, folder, mode, variants=FATROP_QP_VARIANTS):
    # compare relative t_algorithm and nb_iter of the fatrop-qp variants to fatrop on the problems
    # where all succeeded, within one initial-guess mode (df must hold a single mode)
    df_compare = compare_to_fatrop(df, variants)

    # one histogram of the relative differences (in %) per metric, the variants on top of each other
    styles = get_solver_styles(variants, config=STYLE_CONFIG)
    x_lim = (-100, 150)  # rel. difference is >= -100 %, clip the long right tail for readability
    bin_width = 5
    # bin edges offset by half a bin so that a bar is centered on 0 (equal performance)
    bins = np.arange(x_lim[0] - bin_width / 2, x_lim[1] + bin_width, bin_width)
    metrics = [('rel_t_algorithm', '$(t - t_\\mathrm{fatrop}) / t_\\mathrm{fatrop}$ [\\%]'),
               ('rel_nb_iter', '$(n - n_\\mathrm{fatrop}) / n_\\mathrm{fatrop}$ [\\%]')]

    print(f"\n{' and '.join(variants)} vs fatrop (reference), {mode} initial guess, "
          f"{len(df_compare)} problems where all succeeded:")
    for field, xlabel in metrics:
        fig, ax = plt.subplots(figsize=COMPARE_FIGSIZE)
        for variant in variants:
            values = 100 * df_compare[f'{field}_{variant}'].values
            print(f"  {variant} {field}: median {np.median(values):.1f} %, mean {np.mean(values):.1f} %, "
                  f"min {np.min(values):.1f} %, max {np.max(values):.1f} %, "
                  f"< 0: {np.sum(values < 0)}, = 0: {np.sum(values == 0)}, > 0: {np.sum(values > 0)}, "
                  f"> {x_lim[1]} % (clipped): {np.sum(values > x_lim[1])}")
            color = styles[variant]['color']
            clipped = np.clip(values, *x_lim)
            # light fill + outline: overlapping bars stay readable
            ax.hist(clipped, bins=bins, color=color, alpha=0.3, linewidth=0)
            ax.hist(clipped, bins=bins, histtype='step', color=color, linewidth=0.8, label=solver_label(variant))
        ax.axvline(0, color='black', linewidth=0.6)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel('number of problems')
        ax.grid(True, axis='y', alpha=0.3)
        ax.legend(loc='upper right', frameon=False, handlelength=1.2, handletextpad=0.4)
        save_panel(fig, f'{folder}/fatrop_vs_fatrop_qp_{field}_{mode}', COMPARE_FIGSIZE)

    # number of iterations on the problems where a variant needs as many iterations as fatrop
    for variant in variants:
        df_same_iter = df_compare[df_compare['nb_iter_fatrop'] == df_compare[f'nb_iter_{variant}']]
        iter_counts = df_same_iter['nb_iter_fatrop'].value_counts().sort_index()
        print(f"Problems where {variant} and fatrop have the same number of iterations:")
        for nb_iter, count in iter_counts.items():
            print(f"  {nb_iter} iterations: {count} problems ({count / len(df_same_iter) * 100:.1f} %)")

    return df_compare


def _share(n, total):
    """'p % (n/total)', the share of n in total."""
    return f"{100.0 * n / total:.1f} % ({n}/{total})" if total else f"- (0/0)"


def _fastest_share(df, solver):
    """Share of the problems in df (a single mode) on which solver has the smallest t_algorithm
    among the successful solvers, i.e. its time performance profile at tau = 1. Ties count for
    every tied solver; problems that no solver solved count in the denominator."""
    ratios = performance_ratios(df, 't_algorithm')
    nb_fastest = int((ratios[solver] == 1.0).sum()) if solver in ratios.columns else 0
    return _share(nb_fastest, len(ratios))


def print_thesis_statistics(data, mode='zero'):
    """Print the numbers quoted in the thesis text for one initial-guess mode."""
    df = dict(split_by_mode(data))[mode]
    print(f"\n===== thesis statistics: {mode} initial guess =====")

    print("Fastest solver (smallest t_algorithm = time performance profile at tau = 1), share of problems:")
    for solver in ['daocp', 'hpipm-speed'] + FATROP_QP_VARIANTS:
        print(f"  {solver} fastest, all problems: {_fastest_share(df, solver)}")
    print(f"  piqp fastest, small problems: {_fastest_share(SUBSETS['small'](df), 'piqp')}")
    for solver in ['daocp', 'hpipm-speed'] + FATROP_QP_VARIANTS:
        print(f"  {solver} fastest, no ineq: {_fastest_share(SUBSETS['no_ineq'](df), solver)}, "
              f"many ineq: {_fastest_share(SUBSETS['many_ineq'](df), solver)}")

    # fatrop-qp variants vs fatrop, on the problems where fatrop and all variants succeeded
    comp_no_ineq = compare_to_fatrop(SUBSETS['no_ineq'](df))
    comp = compare_to_fatrop(df)
    for variant in FATROP_QP_VARIANTS:
        nb_more_iter = int((comp_no_ineq[f'nb_iter_{variant}'] > comp_no_ineq['nb_iter_fatrop']).sum())
        print(f"  {variant} needs more iterations than fatrop, no ineq (all succeeded): "
              f"{_share(nb_more_iter, len(comp_no_ineq))}")

    print(f"Fatrop-QP variants vs Fatrop, all problems, {len(comp)} problems where all succeeded:")
    n_f = comp['nb_iter_fatrop']
    for variant in FATROP_QP_VARIANTS:
        n_qp = comp[f'nb_iter_{variant}']
        rel_t, rel_n = comp[f'rel_t_algorithm_{variant}'], comp[f'rel_nb_iter_{variant}']
        print(f"  {variant}:")
        print(f"    median reduction in t_algorithm, (t_fatrop - t_{variant}) / t_fatrop: "
              f"{-100 * rel_t.median():.1f} %")
        print(f"    {variant} slower than fatrop: {_share(int((rel_t > 0).sum()), len(comp))}")
        print(f"    median reduction in nb_iter, (n_fatrop - n_{variant}) / n_fatrop: "
              f"{-100 * rel_n.median():.1f} %")
        same = n_f == n_qp
        print(f"    same iteration count: {_share(int(same.sum()), len(comp))}")
        print(f"    of those, both 1 iteration: {_share(int((same & (n_f == 1)).sum()), int(same.sum()))}")
        double = n_qp == 2 * n_f  # relative iteration count +100 %
        print(f"    of the problems with +100 % iterations, fatrop 1 and {variant} 2: "
              f"{_share(int((double & (n_f == 1)).sum()), int(double.sum()))}")
    # the two variants against each other
    if len(FATROP_QP_VARIANTS) == 2:
        a, b = FATROP_QP_VARIANTS
        rel_t_ab = (comp[f't_algorithm_{b}'] - comp[f't_algorithm_{a}']) / comp[f't_algorithm_{a}']
        print(f"  {b} vs {a}: median reduction in t_algorithm, (t_{a} - t_{b}) / t_{a}: "
              f"{-100 * rel_t_ab.median():.1f} %, {b} slower: {_share(int((rel_t_ab > 0).sum()), len(comp))}, "
              f"same iteration count: {_share(int((comp[f'nb_iter_{a}'] == comp[f'nb_iter_{b}']).sum()), len(comp))}")


# 'performance': Dolan-More performance profiles (ratio to the best solver per problem);
# 'absolute': % of problems solved against the absolute solve time / iteration count.
# Both write the same file names (time_profile_*, iter_profile_*).
# Iterations stay absolute: an iteration costs very different amounts in an interior-point,
# active-set or ADMM solver, so ratios of iteration counts across solvers are not meaningful.
TIME_PROFILE = 'performance'
ITER_PROFILE = 'absolute'

# per profile: x-axis label and limits of the time and iteration profiles. The
# performance-ratio limits are shared by all subsets and modes so that the figures
# can be compared; the largest ratios in the full log are ~5e2.
PROFILE_AXES = {
    'performance': {
        'time': dict(xlabel='performance ratio $\\tau$ [-]', xlim=(1, 1e3)),
        # iteration ratios are (n_iter + 1) / (min_s n_iter + 1): mention in the caption
        'iter': dict(xlabel='performance ratio $\\tau$ [-]', xlim=(1, 1e3)),
    },
    'absolute': {
        'time': dict(xlabel='$t_\\mathrm{solve}$ [s]', xlim=(2*1e-5, 3*1e0)),
        'iter': dict(xlabel='number of iterations', xlim=(0.8, 8*1e2)),
    },
}


def plot(data, file_name_appendix, folder, time_profile=TIME_PROFILE, iter_profile=ITER_PROFILE):
    # one figure per initial-guess mode, each one cell of the 3 x 2 grid in the thesis
    profiles = [
        (plot_time_profile_from_df, 'time_profile', time_profile,
         dict(time_field='t_algorithm', **PROFILE_AXES[time_profile]['time'])),
        (plot_iter_profile_from_df, 'iter_profile', iter_profile,
         PROFILE_AXES[iter_profile]['iter']),
    ]
    for plot_fn, name, profile, axes_kwargs in profiles:
        axes = plot_per_mode(plot_fn, data, name, use_df=True,
                             profile=profile,
                             show=False, save=False,
                             no_legend=True,
                             ylabel='problems solved [\\%]',
                             file_name_appendix=file_name_appendix,
                             output_folder=folder,
                             style_config=STYLE_CONFIG,
                             title=False,
                             **axes_kwargs)
        for mode, ax in axes.items():
            scale_lines(ax.get_lines())
            save_panel(ax.figure, f"{folder}/{name}_{mode}_{file_name_appendix}", PROFILE_FIGSIZE)


def create_legend_figure(data, folder, figsize=PROFILE_FIGSIZE, fontsize_pt=FONTSIZE_PT):
    """The legend of the profiles, as the sixth cell of their 3 x 2 grid: same size as a profile
    panel, so that the grid lines up. Uses the most columns and the largest font (at most
    fontsize_pt) with which the legend fits in the cell."""
    legend_elements = get_legend_elements(sorted(data['solver'].unique()), style_config=STYLE_CONFIG)
    scale_lines(legend_elements)
    fig = plt.figure(figsize=figsize)
    renderer = fig.canvas.get_renderer()
    candidates = [(ncol, fs) for fs in (fontsize_pt, fontsize_pt - 1, fontsize_pt - 2) for ncol in (2, 1)]
    for ncol, fs in candidates:
        legend = fig.legend(handles=legend_elements, loc='center', ncol=ncol, fontsize=fs,
                            frameon=False, columnspacing=0.6, handlelength=1.2, handletextpad=0.3,
                            labelspacing=0.25, borderpad=0.0, borderaxespad=0.0)
        bbox = legend.get_window_extent(renderer)
        if bbox.width <= 0.98 * fig.bbox.width and bbox.height <= 0.98 * fig.bbox.height:
            break
        legend.remove()
    else:
        print("legend: does not fit in a profile panel, even at the smallest font size")
    print(f"legend: {ncol} column(s), {fs:g}pt font")
    fig.savefig(f"{folder}/legend.pdf")
    fig.savefig(f"{folder}/legend.png", dpi=PNG_DPI)
    plt.close(fig)

if __name__ == "__main__":
    script_folder = Path(__file__).parent
    # log_path = script_folder / ".." / "logs" / "fatrop_qp_benchmark_results_fast_new.csv"
    log_path = script_folder / ".." / "logs" / "fatrop_qp_benchmark_latest.csv"
    # log_path = script_folder / ".." / "logs" / "fatrop_qp_benchmark_fast_lu.csv"
    figure_path = script_folder / ".." / "output-thesis"
    figure_path.mkdir(exist_ok=True)
    
    data = load_log(log_path)
    latexify()
    
    # discard full condensing and no condensing variants
    data = data[~data['solver'].str.contains('full|partial')]
    # hpipm-<mode>-none -> hpipm-<mode>
    data['solver'] = data['solver'].str.replace(r'^(hpipm-\w+)-none$', r'\1', regex=True)
    print(data['solver'].unique())
    
    # obtain a legend figure
    create_legend_figure(data, figure_path)
        
    plot(data, file_name_appendix='all', folder=figure_path)
    plot_per_mode(plot_rel_error_distribution_from_df, data, 'rel_obj_diff_dist', use_df=True,
                  solvers=None, show=False, save=True,
                  file_name_appendix='all', field='rel_obj_diff', add_scatter=True,
                  output_folder=figure_path, style_config=STYLE_CONFIG)
    # logs written before the constraint violation was logged have no max_viol
    if 'max_viol' in data.columns and data['max_viol'].notna().any():
        plot_per_mode(plot_rel_error_distribution_from_df, data, 'constraint_viol_dist', use_df=True,
                      solvers=None, show=False, save=True,
                      file_name_appendix='all', field='max_viol', add_scatter=True,
                      output_folder=figure_path, style_config=STYLE_CONFIG)
    else:
        print(f"{log_path.name} has no constraint violation (max_viol): skipping constraint_viol_dist")
    for mode, data_mode in split_by_mode(data):
        plot_compare_fatrop_and_fatrop_qp(data_mode, figure_path, mode)
    
    # subsets: no inequalities, many (ng_ineq >= 0.5*(nx + nu)), small and large problems
    for name in ['no_ineq', 'many_ineq', 'small', 'large']:
        plot(SUBSETS[name](data), file_name_appendix=name, folder=figure_path)

    print_thesis_statistics(data, mode='zero')
    print_thesis_statistics(data, mode='warm')