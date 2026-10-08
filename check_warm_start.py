"""Check that every solver really uses the warm start.

Solves a few random problems cold (zero initial guess), then warm-starts every
solver from the UNPERTURBED solution (primal and multipliers) of the reference
solver's cold solve, and prints the iteration counts cold vs. warm. A solver
that is truly warm-started should need (almost) no iterations; a solver whose
warm count is close to its cold count ignores (part of) the warm start, see
'warm_start_used' and the warm_start_opts comment in solver_meta.yaml.

What to expect (see the warm_start_opts comment in solver_meta.yaml):
  - ipopt, ipopt-accurate, osqp, qpoases, proxqp, piqp, hpipm-*: primal + dual
    warm start -> (almost) no iterations; osqp checks termination only every 25
    iterations, so 25 is its floor; qpoases counts working-set changes
  - daocp: working set seeded from the multipliers -> ~0 iterations
  - qpoases, proxqp, piqp, daocp and hpipm need the patched image (patches/*warm_start*);
    without it they warn and are not (hpipm: only dual) warm-started
  - fatrop, fatrop-qp, fatrop-opti: primal only (duals are reset) -> fewer
    iterations, not ~0
  (clarabel is left out: its CasADi plugin is a stub)

Usage:
    python check_warm_start.py [--nb-problems 3] [--perturbation 0] [--solvers ipopt osqp ...]

Note: fatrop-opti and fatrop-qp in one script can segfault (known issue); if
that happens, run fatrop-opti on its own with --solvers fatrop-opti.
"""
import argparse

import numpy as np
import pandas as pd

from benchmark_suite import *

DEFAULT_SOLVERS = ['ipopt', 'ipopt-accurate', 'fatrop-opti', 'fatrop', 'fatrop-qp', 'osqp', 'proxqp', 'piqp',
                   'daocp', 'qpoases']

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument('--nb-problems', type=int, default=3)
parser.add_argument('--perturbation', type=float, default=0.0,
                    help='relative warm-start perturbation (default 0: the exact reference solution)')
parser.add_argument('--solvers', nargs='+', default=DEFAULT_SOLVERS)
parser.add_argument('--no-hpipm', action='store_true', help='skip the hpipm-{mode}-{condensing} variants')
parser.add_argument('--verbose', action='store_true', help='show solver output')
args = parser.parse_args()

og = OptiGenerator(use_last_seed=False, save_seed=False)
suite = SolverSuite(args.solvers, initial_guesses=('zero', 'warm'), warm_start_perturbation=args.perturbation)
if not args.no_hpipm:
    suite.add_hpipm_variants()
suite.silent = not args.verbose
logger = Logger(reference_solver=suite.reference_solver)

for i in range(args.nb_problems):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite, problem=og)
    print(f"problem {i}: N = {og.sampler.N}, nx = {og.sampler.nx[0]}, nu = {og.sampler.nu[0]}, "
          f"ng_eq = {og.sampler.ng_eq[0]}, ng_ineq = {og.sampler.ng_ineq[0]}"
          + ("" if 'warm' in suite.results else "  -> reference failed, no warm start"))

df = logger.to_dataframe()
cols = ['problem', 'solver', 'nb_iter', 'success', 'rel_err_norm']
paired = pd.merge(df.loc[df['initial_guess'] == 'zero', cols],
                  df.loc[df['initial_guess'] == 'warm', cols + ['warm_start_used']],
                  on=['problem', 'solver'], suffixes=('_cold', '_warm'))

table = paired.groupby('solver', sort=False).agg(
    warm_start_used=('warm_start_used', 'first'),
    iter_cold=('nb_iter_cold', lambda v: ' '.join(f'{x:.0f}' if pd.notna(x) else '-' for x in v)),
    iter_warm=('nb_iter_warm', lambda v: ' '.join(f'{x:.0f}' if pd.notna(x) else '-' for x in v)),
    success_cold=('success_cold', 'sum'),
    success_warm=('success_warm', 'sum'),
    max_rel_err_warm=('rel_err_norm_warm', 'max'),
)
print(f"\nWarm start = reference ({suite.reference_solver}) cold solution, "
      f"perturbation {args.perturbation}. Iterations per problem, cold vs. warm:")
with pd.option_context('display.width', 200, 'display.max_columns', None):
    print(table)
logger.print_all_error_messages()
