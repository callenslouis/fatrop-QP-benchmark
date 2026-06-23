from benchmark_suite import *

og = OptiGenerator()
og.generate()
og.generate_acados()


# suite = SolverSuite(['hpipm-fast-none', 'hpipm-fast-partial', 'hpipm-fast-full'])
suite = SolverSuite(['fatrop-qp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp'])
# suite = SolverSuite(['fatrop', 'fatrop-qp', 'hpipm-fast', 'hpipm-balance', 'hpipm-robust', 'qpoases', 'proxqp', 'osqp', 'qrqp', 'daqp'])

# suite = SolverSuite(['ipopt', 'fatrop', 'fatrop-qp', 'qpoases', 'proxqp', 'clarabel', 'daqp', 'hpipm-fast-none', 'hpipm-fast-partial', 'hpipm-fast-full', 'hpipm-robust-none', 'hpipm-robust-partial', 'hpipm-robust-full', 'hpipm-balance-none', 'hpipm-balance-partial', 'hpipm-balance-full'])

logger = Logger()
for _ in range(1):
    og.generate()
    og.generate_acados()
    suite.solve(og)
    logger.log(suite)

suite.print_summary()
# suite.print_solutions()

logger.print_summary()
plot_time_profile(logger)