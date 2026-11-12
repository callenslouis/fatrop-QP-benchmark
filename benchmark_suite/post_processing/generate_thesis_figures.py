import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
    
from benchmark_suite.post_processing.time_profile import plot_time_profile_from_df
from benchmark_suite.post_processing.iter_profile import plot_iter_profile_from_df
from benchmark_suite.post_processing.plot_style import get_legend_elements, get_solver_styles, load_style_config

# thesis-specific style: only fatrop / fatrop-qp in color, other solvers gray with markers
STYLE_CONFIG = load_style_config(Path(__file__).parent / "plot_style_thesis.yaml")
from benchmark_suite.post_processing.rel_error_dist import plot_rel_error_distribution_from_df
from benchmark_suite.post_processing.per_mode import plot_per_mode, split_by_mode
from benchmark_suite.logging.logger import read_log_csv

# LaTeX document dimensions, in TeX points: check with \the\textwidth and \makeatletter\f@size\makeatother
TEXTWIDTH_PT = 276.0  # article class on a5paper without the geometry package
FONTSIZE_PT = 10.0

def latexify():
    params = {#'backend': 'ps',
              'axes.labelsize': 15,
              'axes.titlesize': 15,
              'legend.fontsize': 15,
              'xtick.labelsize': 15,
              'ytick.labelsize': 15,
              'text.usetex': True,
              'font.family': 'serif',
              'figure.figsize': [5, 5],
              'text.latex.preamble': r'\usepackage{bm}',
              }

    plt.rcParams.update(params)
 
def load_log(path_str):
    return read_log_csv(path_str)

def plot_compare_fatrop_and_fatrop_qp(df, folder, mode):
    # compare relative t_algorithm and nb_iter of fatrop and fatrop-qp for problems where both succeeded,
    # within one initial-guess mode (df must hold a single mode)
    df_ok = df[df['success'] & df['ref_success']]
    
    df_fatrop = df_ok[df_ok['solver'] == 'fatrop']
    df_fatrop_qp = df_ok[df_ok['solver'] == 'fatrop-qp']
    
    # compute relative differences
    df_compare = pd.merge(df_fatrop, df_fatrop_qp, on='problem', suffixes=('_fatrop', '_fatrop_qp'))
    df_compare['rel_t_algorithm'] = (df_compare['t_algorithm_fatrop_qp'] - df_compare['t_algorithm_fatrop']) / df_compare['t_algorithm_fatrop']
    df_compare['rel_nb_iter'] = (df_compare['nb_iter_fatrop_qp'] - df_compare['nb_iter_fatrop']) / df_compare['nb_iter_fatrop']
    
    # make plots: one histogram of the relative differences (in %) per metric
    color = get_solver_styles(['fatrop'], config=STYLE_CONFIG)['fatrop']['color']
    x_lim = (-100, 150)  # rel. difference is >= -100 %, clip the long right tail for readability
    bin_width = 5
    # bin edges offset by half a bin so that a bar is centered on 0 (equal performance)
    bins = np.arange(x_lim[0] - bin_width / 2, x_lim[1] + bin_width, bin_width)
    metrics = [('rel_t_algorithm', '$(t_\\mathrm{fatrop\\textrm{-}qp} - t_\\mathrm{fatrop}) / t_\\mathrm{fatrop}$ [\\%]'),
               ('rel_nb_iter', '$(n_\\mathrm{fatrop\\textrm{-}qp} - n_\\mathrm{fatrop}) / n_\\mathrm{fatrop}$ [\\%]')]

    print(f"fatrop-qp vs fatrop (reference), {mode} initial guess, {len(df_compare)} problems where both succeeded:")
    for field, xlabel in metrics:
        values = 100 * df_compare[field].values
        print(f"  {field}: median {np.median(values):.1f} %, mean {np.mean(values):.1f} %, "
              f"min {np.min(values):.1f} %, max {np.max(values):.1f} %, "
              f"< 0: {np.sum(values < 0)}, = 0: {np.sum(values == 0)}, > 0: {np.sum(values > 0)}, "
              f"> {x_lim[1]} % (clipped): {np.sum(values > x_lim[1])}")

        fig, ax = plt.subplots()
        ax.hist(np.clip(values, *x_lim), bins=bins, color=color, alpha=0.8, edgecolor='white', linewidth=0.5)
        ax.axvline(0, color='black', linewidth=1)
        ax.set_xlim(bins[0], bins[-1])
        ax.set_xlabel(xlabel)
        ax.set_ylabel('number of problems')
        ax.grid(True, axis='y', alpha=0.3)
        # ax.set_title(f'{mode} initial guess')
        fig.tight_layout()
        plt.savefig(f'{folder}/fatrop_vs_fatrop_qp_{field}_{mode}.png', dpi=300, bbox_inches='tight')
        plt.close(fig)

    # for the case where both solvers succeeded and have the same number of iterations, count how many iterations there were. For each number of iterations, print a count of how many times both solvers had that number of iterations at the same problem. This is useful to see if there are any patterns in the number of iterations where both solvers succeed. Also show percentage
    df_same_iter = df_compare[df_compare['nb_iter_fatrop'] == df_compare['nb_iter_fatrop_qp']]
    iter_counts = df_same_iter['nb_iter_fatrop'].value_counts().sort_index()
    print("Number of problems where both solvers succeeded and had the same number of iterations:")
    for nb_iter, count in iter_counts.items():
        print(f"  {nb_iter} iterations: {count} problems ({count / len(df_same_iter) * 100:.1f} %)")

    return df_compare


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
    # one figure per initial-guess mode
    plot_per_mode(plot_time_profile_from_df, data, 'time_profile', use_df=True,
                  profile=time_profile,
                  time_field='t_algorithm',
                  show=False, save=True,
                  no_legend=True,
                  ylabel='problems solved [\\%]',
                  file_name_appendix=file_name_appendix,
                  output_folder=folder,
                  style_config=STYLE_CONFIG,
                  title=False,
                  **PROFILE_AXES[time_profile]['time'])
    plot_per_mode(plot_iter_profile_from_df, data, 'iter_profile', use_df=True,
                  profile=iter_profile,
                  show=False, save=True,
                  no_legend=True,
                  ylabel='problems solved [\\%]',
                  file_name_appendix=file_name_appendix,
                  output_folder=folder,
                  style_config=STYLE_CONFIG,
                  title=False,
                  **PROFILE_AXES[iter_profile]['iter'])
    
def create_legend_figure(data, folder, textwidth_pt=TEXTWIDTH_PT, fontsize_pt=FONTSIZE_PT):
    # legend as wide (= as few rows) as fits in \textwidth, with text at the LaTeX font size;
    # include it unscaled in LaTeX (\includegraphics{legend.pdf}) so that the font sizes match
    legend_elements = get_legend_elements(sorted(data['solver'].unique()), style_config=STYLE_CONFIG)
    textwidth_in = textwidth_pt / 72.27  # TeX points -> inches
    fig = plt.figure(figsize=(textwidth_in, 2))
    renderer = fig.canvas.get_renderer()
    # for ncol in range(len(legend_elements), 0, -1):
    #     legend = fig.legend(handles=legend_elements, loc='center', ncol=ncol, fontsize=fontsize_pt,
    #                         frameon=False, columnspacing=1.0, handlelength=1.5, handletextpad=0.5,
    #                         borderpad=0.0)
    #     if legend.get_window_extent(renderer).width / fig.dpi <= textwidth_in:
    #         break
    #     legend.remove()
    # print(f"legend: {ncol} columns, {legend.get_window_extent(renderer).width / fig.dpi * 72.27:.0f}pt wide "
    #       f"(textwidth {textwidth_pt}pt)")
    legend = fig.legend(handles=legend_elements, loc='center', ncol=2, fontsize=fontsize_pt,
                        frameon=False, columnspacing=1.0, handlelength=1.5, handletextpad=0.5,
                        borderpad=0.0)
    fig.savefig(f"{folder}/legend.pdf", bbox_inches='tight', pad_inches=0.01)
    plt.close(fig)

if __name__ == "__main__":
    script_folder = Path(__file__).parent
    log_path = script_folder / ".." / "logs" / "fatrop_qp_benchmark_results_fast_new.csv"
    figure_path = script_folder / ".." / "output-thesis"
    figure_path.mkdir(exist_ok=True)
    
    data = load_log(log_path)
    latexify()
    
    # discard full condensing and no condensing variants
    data = data[~data['solver'].str.contains('full|partial')]
    # show fatrop-qp-fast as fatrop-qp, ignoring the original fatrop-qp
    data = data[data['solver'] != 'fatrop-qp']
    data.loc[data['solver'] == 'fatrop-qp-fast', 'solver'] = 'fatrop-qp'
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
    
    # filter on problems with no inequalities
    data_no_ineq = data[data['max_ng_ineq'] == 0]
    plot(data_no_ineq, file_name_appendix='no_ineq', folder=figure_path)
    
    # filter on problems with ng_ineq >= 0.5*(nx + nu)
    data_no_ineq = data[data['max_ng_ineq'] >= 0.5 * (data['max_nx'] + data['max_nu'])]
    plot(data_no_ineq, file_name_appendix='many_ineq', folder=figure_path)
    
    # filter on small problems
    data_small = data[(data['max_nx'] <= 5) & (data['max_nu'] <= 5)]
    plot(data_small, file_name_appendix='small', folder=figure_path)
    
    # filter on large problems
    data_large = data[(data['max_nx'] >= 15) & (data['max_nu'] >= 15)]
    plot(data_large, file_name_appendix='large', folder=figure_path)