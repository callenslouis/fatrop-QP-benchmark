from benchmark_suite import *
from tqdm import tqdm

USE_LAST_SEED = 0
SAVE_SEED = 0
og = OptiGenerator(USE_LAST_SEED, SAVE_SEED)
og.generate()
og.generate_acados()

nb_problems = 100
SILENT = True if nb_problems > 10 else 0

# suite = SolverSuite(['piqp', 'fatrop-opti'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'piqp', 'ipopt', 'ipopt-accurate', 'qpoases', 'proxqp', 'osqp'])
# suite = SolverSuite(['fatrop-opti'])
# suite = SolverSuite(['fatrop', 'fatrop-opti', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'qpoases', 'proxqp', 'osqp', 'piqp'])
suite = SolverSuite(['fatrop', 'fatrop-opti', 'ipopt', 'ipopt-accurate', 'fatrop-qp', 'proxqp', 'osqp', 'piqp'])
suite.add_hpipm_variants()

suite.silent = SILENT
logger = Logger()

def loop_body(og, suite, logger):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite)

if SILENT:
    for _ in tqdm(range(nb_problems)):
        loop_body(og, suite, logger)
else:
    for i in range(nb_problems):
        print(f"Solving problem {i}/{nb_problems}")
        loop_body(og, suite, logger)
        suite.print_summary()

logger.print_summary()
logger.print_all_error_messages()

if nb_problems > 1:
    plot_time_profile(logger, time_field='t_solver_func_call', show=True)
    # plot_time_profile(logger, time_field='t_solver_func_call')
    plot_iter_profile(logger, show=True)
    plot_rel_error_distribution(logger, show=True)
    plot_rel_error_distribution(logger, field='rel_obj_diff', show=True)
    # plot_rel_error_distribution(logger, solvers=['fatrop', 'ipopt'], show=True)
    plot_fatrop_sub_timing(logger, show=True)