from benchmark_suite import *
from tqdm import tqdm

og = OptiGenerator()
og.generate()
og.generate_acados()

SILENT = True

# suite = SolverSuite(['hpipm-fast-none', 'hpipm-fast-partial', 'hpipm-fast-full'])
# suite = SolverSuite(['hpipm-fast-none'])
# suite = SolverSuite(['fatrop', 'fatrop-qp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp', 'qrqp', 'daqp'])

suite = SolverSuite(['ipopt', 'fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 'daqp', 'hpipm-fast-none', 'hpipm-fast-partial', 'hpipm-fast-full', 'hpipm-robust-none', 'hpipm-robust-partial', 'hpipm-robust-full', 'hpipm-balance-none', 'hpipm-balance-partial', 'hpipm-balance-full'], silent=SILENT)

logger = Logger()

def loop_body(og, suite, logger):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite)

nb_problems = 100
if SILENT:
    for _ in tqdm(range(nb_problems)):
        loop_body(og, suite, logger)
else:
    for i in range(nb_problems):
        print(f"Solving problem {i}/{nb_problems}")
        loop_body(og, suite, logger)

# suite.print_summary()
# suite.print_solutions()

logger.print_summary()
logger.print_all_error_messages()
# plot_time_profile(logger)
plot_time_profile(logger, time_field='t_total', show=False)
plot_time_profile(logger, time_field='t_solver_func_call')