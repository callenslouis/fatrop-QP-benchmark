"""Print a LaTeX tabular comparing the solve time from the zero initial guess with that
from the warm start, per solver (thesis Sec. "QP benchmark: warm starting").

Per solver, only the problems that the solver solves from both initial guesses (and on which
the reference solve succeeded) are used, so that each row compares the same problems:
  - median t_solve (t_algorithm) from the zero initial guess and from the warm start,
  - median over these problems of the relative change (t_warm - t_zero) / t_zero.

Standalone (pandas only), so that it runs without acados installed.
Usage: python benchmark_suite/post_processing/warm_start_table.py [log.csv]
"""
import sys
from pathlib import Path

import pandas as pd

DEFAULT_LOG = Path(__file__).parent / ".." / "logs" / "fatrop_qp_benchmark_latest.csv"

# as SOLVER_LABELS in plot_style.py
LABELS = {
    'fatrop': 'Fatrop', 'fatrop-qp': 'Fatrop-QP', 'fatrop-qp-fast': 'Fatrop-QP-relaxed',
    'hpipm-speed': 'HPIPM-Speed', 'hpipm-balance': 'HPIPM-Balance', 'hpipm-robust': 'HPIPM-Robust',
    'daocp': 'DAOCP', 'piqp': 'PIQP', 'proxqp': 'ProxQP', 'osqp': 'OSQP',
    'ipopt': 'IPOPT', 'ipopt-accurate': 'IPOPT-accurate',
}

# row order, and the part of the warm start each solver uses
SOLVERS = [
    ('fatrop', 'primal'),
    ('fatrop-qp', 'primal'),
    ('fatrop-qp-fast', 'primal'),
    ('daocp', 'active set'),
    ('hpipm-speed', 'primal + dual'),
    ('hpipm-balance', 'primal + dual'),
    ('hpipm-robust', 'primal + dual'),
    ('piqp', 'primal + dual'),
    ('proxqp', 'primal + dual'),
    ('osqp', 'primal + dual'),
    ('ipopt', 'primal + dual'),
    ('ipopt-accurate', 'primal + dual'),
]


def main(log_path=DEFAULT_LOG):
    data = pd.read_csv(log_path, low_memory=False)
    data = data[~data['solver'].str.contains('full|partial')]
    data['solver'] = data['solver'].str.replace(r'^(hpipm-\w+)-none$', r'\1', regex=True)
    data = data[data['success'] & data['ref_success']]

    cols = ['problem', 'solver', 't_algorithm']
    zero = data.loc[data['initial_guess'] == 'zero', cols]
    warm = data.loc[data['initial_guess'] == 'warm', cols]
    paired = zero.merge(warm, on=['problem', 'solver'], suffixes=('_zero', '_warm'))
    paired['rel'] = (paired['t_algorithm_warm'] - paired['t_algorithm_zero']) / paired['t_algorithm_zero']

    rows = []
    for solver, guess in SOLVERS:
        p = paired[paired['solver'] == solver]
        if p.empty:
            continue
        rows.append(f"        {LABELS[solver]} & {guess} & "
                    f"{1e3 * p['t_algorithm_zero'].median():.2f} & "
                    f"{1e3 * p['t_algorithm_warm'].median():.2f} & "
                    f"${100 * p['rel'].median():.0f}$ \\\\")
        print(f"% {solver}: {len(p)} problems solved from both initial guesses", file=sys.stderr)

    print("    \\begin{tabular}{l|c|ccc}")
    print("        \\toprule")
    print("        Solver & Warm start & \\multicolumn{2}{c}{Median $t_\\mathrm{solve}$ [ms]} & Median change \\\\")
    print("        & used & Zero & Warm & [\\%] \\\\")
    print("        \\midrule")
    print("\n".join(rows))
    print("        \\bottomrule")
    print("    \\end{tabular}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DEFAULT_LOG)
